import { cp, mkdir, mkdtemp, readFile, realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import Tools from '@deepseek-ai/dsh-tools'
import Subprocess from '@deepseek-ai/dsh-subprocess-local'
import DynamicCordisRunner from '@deepseek-ai/dsh-cordis-host-runner'
import * as plugin from '../src/index.js'

/**
 * SIM end to end: the real default loop with a scripted worker, the real evaluator, the
 * real dynamic plugin runner and the Python SIM core.
 */

const FIXTURE_TASK = fileURLToPath(new URL('./fixtures/task/', import.meta.url))
const FIXTURE_ROOT = fileURLToPath(new URL('../.test-runs/', import.meta.url))

/** A select provider that always picks the best alive candidate. */
const GREEDY = `
  return {
    name: 'greedy-select',
    inject: ['evolve'],
    apply(ctx) {
      ctx.effect(() => ctx.evolve.register('select', {
        name: 'greedy',
        async select(population) {
          const rows = (await population.rows()).filter(r => r.survival === 'yes')
          return rows.reduce((a, b) => (b.fitness > a.fitness ? b : a)).id
        },
      }))
    },
  }
`

let ctx: Context
let evolve: any
let home: string
let step: number
const saved = { sim: process.env.EVOLVE_SIM, home: process.env.EVOLVE_SIM_HOME, bench: process.env.EVOLVE_SIM_BENCHMARK }

async function bump(dir: string, by: number): Promise<void> {
  const source = await readFile(join(dir, 'solution.py'), 'utf8')
  const val = Number(/^VALUE = (-?\d+)$/m.exec(source)![1])
  await writeFile(join(dir, 'solution.py'), source.replace(/^VALUE = -?\d+$/m, `VALUE = ${String(val + by)}`), 'utf8')
}

async function newTask(): Promise<any> {
  const task = await realpath(await mkdtemp(join(FIXTURE_ROOT, 'sim-task-')))
  await cp(FIXTURE_TASK, task, { recursive: true })
  const id = `S-${task.slice(-6)}`
  return { id, steer() {}, inject() {}, session: { id, header: { cwd: task } } }
}

function call(name: string, args: object, agent: any): Promise<any> {
  return ctx.tools.get(name)!.execute(args as never, {
    agent, callId: `call-${name}`, name, signal: new AbortController().signal,
  } as never) as Promise<any>
}

function render(name: string, args: object, value: any): string {
  return (ctx.tools.get(name) as any).output.render(args, value)[0].text
}

async function simFile(agent: any): Promise<any> {
  return JSON.parse(await readFile(join(agent.session.header.cwd, 'run', 'sim', 'sim.json'), 'utf8'))
}

async function contextText(agent: any): Promise<string> {
  const assembly = await (ctx as any).systemPrompt.assemble({ agent })
  return JSON.stringify(assembly.contexts)
}

beforeEach(async () => {
  await mkdir(FIXTURE_ROOT, { recursive: true })
  home = await realpath(await mkdtemp(join(FIXTURE_ROOT, 'sim-home-')))
  process.env.EVOLVE_SIM = '1'
  process.env.EVOLVE_SIM_HOME = home
  process.env.EVOLVE_SIM_BENCHMARK = 'fixture-bench'
  step = -1
  ctx = new Context()
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(Tools)
  await ctx.plugin(Subprocess)
  await ctx.plugin({
    name: 'test-subagents',
    apply: (scope: Context) => {
      scope.provide('subagents', {
        getProvider: (name: string) => (name === 'candidate-builder' ? { name } : undefined),
        async start(_name: string, request: any) {
          await bump(request.confine.root, step)
          return { id: 'w', result: Promise.resolve({ output: [{ type: 'text', text: 'ok' }], stopReason: 'completed' }), async dispose() {} }
        },
      })
    },
  })
  await ctx.plugin(DynamicCordisRunner)
  await ctx.plugin(plugin)
  evolve = ctx.get('evolve')
})

afterEach(async () => {
  await ctx.fiber.dispose()
  for (const [key, value] of [['EVOLVE_SIM', saved.sim], ['EVOLVE_SIM_HOME', saved.home], ['EVOLVE_SIM_BENCHMARK', saved.bench]] as const) {
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
})

describe('SIM in the search', () => {
  it('records chunks, judges an activated change, and shows the memory to the orchestrator only', async () => {
    const agent = await newTask()
    step = -1
    const first = await call('evolve_run', { max_budget: 20, candidates: 4 }, agent)
    expect(first.sim.round).toBe(1)
    expect(render('evolve_run', {}, first)).toMatch(/SIM chunk 0: n=4, improve_rate=0\.0/)

    const defined = await call('evolve_define', {
      name: 'greedy', purpose: 'exploit the best parent', host_code: GREEDY,
      problem: 'parent selection ignores fitness', module: 'select',
      predictions: [{ metric: 'improve_rate', direction: 'up' }], risks: [{ metric: 'fail_rate', direction: 'up' }],
    }, agent)
    expect(defined.warnings).toEqual([])
    expect(defined.sim).toMatchObject({ attempt_id: 'A1', problem_id: 'P1', problem_created: true })

    const activated = await call('evolve_activate', { plugin_id: defined.plugin_id }, agent)
    expect(activated.ok).toBe(true)
    expect(activated.sim.attempt_id).toBe('A1')

    step = 10
    const second = await call('evolve_run', { max_budget: 20, candidates: 4 }, agent)
    expect(second.sim.summary).toMatch(/A1 \(P1\): pending → helped/)

    await call('evolve_deactivate', { plugin_id: defined.plugin_id }, agent)
    const sim = await simFile(agent)
    const attempt = sim.problems[0].attempts[0]
    expect(attempt).toMatchObject({ verdict: 'helped', change_verdict: 'EFFECTIVE', final: true, status: 'reverted', slots: ['select'] })

    const chunks = (await readFile(join(agent.session.header.cwd, 'run', 'sim', 'chunks.jsonl'), 'utf8')).trim().split('\n').map(l => JSON.parse(l))
    expect(chunks.map(c => c.new_ids)).toEqual([
      ['c000000', 'c000001', 'c000002', 'c000003', 'c000004'],
      ['c000005', 'c000006', 'c000007', 'c000008'],
    ])
    expect(chunks[1].plugins).toEqual([{ plugin_id: defined.plugin_id, package_id: defined.package_id }])
    expect(chunks[1].providers.select.at(-1)).toBe('greedy')

    expect(await contextText(agent)).toContain('Self-improvement memory (SIM)')
    const worker = { ...agent, id: 'W', session: { id: 'W', header: { cwd: join(agent.session.header.cwd, 'run', 'candidates', 'c000001') } } }
    expect(await contextText(worker)).not.toContain('Self-improvement memory')

    const concluded = await call('sim_conclude', {
      attempt_id: 'A1', decision: 'keep', note: 'clear improvement',
      reply: '<edits>\ncomponent: select\ncandidates: A1\nchange: greedy parent\nobserved: improve_rate 0 -> 1\nverdict: helped\n</edits>\n'
        + '<experience>\ncue: improvements are rare while parents are drawn at random\nlesson: in select, prefer the best alive parent\n'
        + 'evidence: A1 improve_rate 0.0 -> 1.0\nconfidence: medium\n</experience>',
    }, agent)
    expect(concluded).toMatchObject({ verdict: 'helped', lesson_id: 'L1' })
    expect((await call('sim_status', {}, agent)).text).toContain('L1')
  })

  it('exports at budget exhaustion and a later task inherits the full memory and harness', async () => {
    const a = await newTask()
    step = 1
    const defined = await call('evolve_define', {
      name: 'greedy', purpose: 'exploit', host_code: GREEDY, problem: 'parent selection ignores fitness',
    }, a)
    await call('evolve_activate', { plugin_id: defined.plugin_id }, a)
    const done = await call('evolve_run', { max_budget: 3 }, a)
    expect(done.remaining).toBe(0)
    expect(done.sim.export.path).toContain('fixture-bench')
    expect(render('evolve_run', {}, done)).toContain('SIM exported:')
    await call('evolve_deactivate', { plugin_id: defined.plugin_id }, a)

    const b = await newTask()
    const inherited = await call('sim_inherit', { mode: 'full' }, b)
    expect(inherited.problems).toEqual(['P1'])
    expect(inherited.plugins).toEqual([expect.objectContaining({ ok: true, changed: { select: expect.anything() } })])
    expect(evolve.providerStacks().select.at(-1)).toBe('greedy')
    const sim = await simFile(b)
    expect(sim.carried_from).toHaveLength(1)
    expect(sim.inherited.mode).toBe('full')
    expect(await contextText(b)).toContain('Carried from')
  })

  it('reverting a change in sim_conclude deactivates its plugin', async () => {
    const agent = await newTask()
    step = 1
    await call('evolve_run', { max_budget: 10, candidates: 3 }, agent)
    const defined = await call('evolve_define', { name: 'g', purpose: 'p', host_code: GREEDY, problem: 'P-less selection' }, agent)
    await call('evolve_activate', { plugin_id: defined.plugin_id }, agent)
    const out = await call('sim_conclude', { attempt_id: 'A1', decision: 'revert', reply: 'NO_ENTRY' }, agent)
    expect(out.deactivated.ok).toBe(true)
    expect(evolve.providerStacks().select).toEqual(['fitness-proportional'])
    const attempt = (await simFile(agent)).problems[0].attempts[0]
    expect(attempt).toMatchObject({ decision: 'revert', status: 'reverted' })
  })
})
