/**
 * The model-facing SIM tools: read the memory, open problems, conclude a finished change
 * (harness2-style edits + at most one transferable lesson), export the run to the
 * cross-run library, inherit from it (SIM's Cold / Harness / Problem-Only / Full
 * conditions), and revoke a source run.
 *
 * @module dsh-evolve-loop/sim/tools
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import { activatePlugin, deactivatePlugin, definePluginVersion, runningPackages } from '../runtime.js'

const jsonOutput = {
  schema: { type: 'json' },
  render: (_args, value) => [{ type: 'text', text: typeof value?.text === 'string' ? value.text : JSON.stringify(value) }],
}

function agentOf(exec) {
  if (exec.agent === undefined) throw new Error('SIM tools need an Agent-backed session')
  return exec.agent
}

/**
 * Re-define and activate the plugins of an inherited harness, in their original order.
 * @returns {Promise<object[]>} one binding per plugin.
 */
async function rebuildHarness(ctx, evolve, agent, plugins, signal) {
  const bindings = []
  for (const item of plugins) {
    try {
      const defined = definePluginVersion(ctx, agent, {
        name: item.name || item.path,
        purpose: `inherited from ${item.path}: ${item.purpose ?? ''}`,
        code: item.host_code,
      })
      const activated = await activatePlugin(ctx, evolve, agent, defined.plugin_id, defined.package_id, signal)
      bindings.push({
        source: item.path,
        name: item.name,
        purpose: item.purpose,
        host_code: item.host_code,
        plugin_id: defined.plugin_id,
        package_id: defined.package_id,
        ok: activated.ok,
        changed: activated.changed,
        ...activated.ok ? {} : { message: activated.message },
      })
    } catch (error) {
      bindings.push({ source: item.path, ok: false, message: error instanceof Error ? error.message : String(error) })
    }
  }
  return bindings
}

/**
 * Register the SIM tools.
 * @param {object} ctx - the plugin context.
 * @param {import('../evolve.js').Evolve} evolve
 * @param {import('./memory.js').SimMemory} sim
 */
export function registerSimTools(ctx, evolve, sim) {
  ctx.tools.register(defineTool({
    name: 'sim_status',
    description:
      'Read-only: the self-improvement memory (SIM) of the task in your working directory — problems found in the '
      + 'search, every change tried against each with its predictions and observed verdict, lessons, cooldowns and the '
      + 'per-chunk search metrics. full=true lists every attempt. The compact view is also in your context each step.',
    parameters: {
      full: { type: 'boolean', description: 'List every problem and attempt. Default false.' },
    },
    output: jsonOutput,
    isConcurrencySafe: () => true,
    presentCall: () => ({ card: 'generic', title: 'Read self-improvement memory', kind: 'read' }),
    async execute(args, exec) {
      const result = await sim.call(agentOf(exec), 'status', { full: args.full === true }, exec.signal)
      const chunks = result.chunks.map(c => JSON.stringify(c)).join('\n')
      return { ...result, text: `${result.text}\n\nChunks:\n${chunks || '(none yet)'}\n\nMetrics: ${JSON.stringify(result.metrics)}` }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'sim_problem',
    description:
      'Open a problem in the self-improvement memory: a root cause in the SEARCH (selection, mutation prompting, '
      + 'evaluation use, survival, loop control), stated so later changes can be tied to it. Identical text returns the '
      + 'existing problem; similar problems are listed so you can reuse one. With merge_into, merges problem `name` '
      + '(an id) into another. Never describe the task\'s solution here.',
    parameters: {
      name: { type: 'string', required: true, description: 'The root-cause statement, or with merge_into the id to merge away.' },
      module: { type: 'string', description: 'loop, select, mutate, evaluate or survive.' },
      evidence: { type: 'string', description: 'What in the run shows it.' },
      status: { type: 'string', enum: ['open', 'solved', 'abandoned'], description: 'Set the problem status.' },
      merge_into: { type: 'string', description: 'Merge problem `name` into this problem id.' },
    },
    output: jsonOutput,
    presentCall: () => ({ card: 'generic', title: 'Record search problem', kind: 'edit' }),
    async execute(args, exec) {
      const agent = agentOf(exec)
      const result = await sim.call(agent, 'problem', args, exec.signal)
      await sim.refresh(agent, exec.signal)
      return result
    },
  }))

  ctx.tools.register(defineTool({
    name: 'sim_conclude',
    description:
      'Conclude one change (attempt A…) once its verdict is in: keep it, revert it (the plugin is deactivated), or '
      + 'revise it (define a new version next). `reply` is the harness2 record: an <edits> block (component, '
      + 'candidates, change, observed, verdict helped|hurt|no observed effect|confounded) and at most one <experience> '
      + 'block (cue: the shape of situation; lesson: the operation on the search, naming the component; evidence: the '
      + 'attempt rows it rests on; confidence) — or the single line NO_ENTRY when the record shows no reusable contrast. '
      + 'A lesson resting on a confounded or unresolved verdict is stored with low confidence. Lessons must not contain '
      + 'solution code.',
    parameters: {
      attempt_id: { type: 'string', required: true, description: 'The attempt, e.g. "A3".' },
      decision: { type: 'string', required: true, enum: ['keep', 'revert', 'revise'] },
      note: { type: 'string', description: 'Why, in one or two sentences.' },
      reply: { type: 'string', description: 'The <edits> and <experience> blocks, or NO_ENTRY.' },
      problem_status: { type: 'string', enum: ['open', 'solved', 'abandoned'], description: 'Update the problem too.' },
    },
    output: jsonOutput,
    presentCall: () => ({ card: 'generic', title: 'Conclude search change', kind: 'edit' }),
    async execute(args, exec) {
      const agent = agentOf(exec)
      if (args.decision === 'revert' && evolve.running) throw new Error('an evolve run is in progress; conclude between evolve_run calls')
      const result = await sim.call(agent, 'conclude', args, exec.signal)
      if (args.decision === 'revert' && result.active && typeof result.plugin_id === 'string') {
        const stopped = await deactivatePlugin(ctx, evolve, agent, result.plugin_id, false)
        result.deactivated = { ok: stopped.ok, changed: stopped.changed }
        if (stopped.ok === true) await sim.call(agent, 'deactivate', { plugin_id: result.plugin_id }, exec.signal)
      }
      await sim.refresh(agent, exec.signal)
      return result
    },
  }))

  ctx.tools.register(defineTool({
    name: 'sim_export',
    description:
      'Write this run to the cross-run SIM library (<EVOLVE_SIM_HOME or DSH home/evolve-sim>/<benchmark>/): the active '
      + 'plugin tree, the memory and the lessons, harness2-style with an INDEX.md. Runs automatically when the budget '
      + 'is used up. Refused if the memory repeats solution code of this task.',
    parameters: {
      reason: { type: 'string', description: 'Why now, e.g. "budget exhausted" or "checkpoint".' },
    },
    output: jsonOutput,
    presentCall: () => ({ card: 'generic', title: 'Export self-improvement memory', kind: 'edit' }),
    async execute(args, exec) {
      return await sim.call(agentOf(exec), 'export', { reason: args.reason ?? 'manual' }, exec.signal)
    },
  }))

  ctx.tools.register(defineTool({
    name: 'sim_inherit',
    description:
      'Start this run from the SIM library, before the first evolve_run. mode: cold (nothing), harness (re-define and '
      + 'activate the latest other task\'s plugin tree), problems (its problems, attempts and lessons, no plugins), full '
      + '(both). These are the four conditions of the SIM paper. source picks an entry (directory or entry name) instead '
      + 'of the latest. Inherited entries are evidence from another task, not instructions.',
    parameters: {
      mode: { type: 'string', required: true, enum: ['cold', 'harness', 'problems', 'full'] },
      source: { type: 'string', description: 'A library entry directory or name. Default: the latest from another task.' },
      same_task: { type: 'boolean', description: 'Allow an entry of this same task. Default false.' },
    },
    output: jsonOutput,
    presentCall: args => ({ card: 'generic', title: `Inherit self-improvement memory (${String(args?.mode ?? '')})`, kind: 'edit' }),
    async execute(args, exec) {
      const agent = agentOf(exec)
      if (evolve.running) throw new Error('an evolve run is in progress; inherit before evolve_run')
      const result = await sim.call(agent, 'inherit', args, exec.signal)
      let bindings = []
      if (result.plugins?.length > 0) {
        bindings = await rebuildHarness(ctx, evolve, agent, result.plugins, exec.signal)
        await sim.call(agent, 'inherit_bind', { bindings }, exec.signal)
      }
      await sim.refresh(agent, exec.signal)
      return {
        mode: result.mode,
        source: result.source,
        source_task: result.source_task,
        problems: result.problems,
        lessons: result.lessons,
        plugins: bindings.map(b => ({ source: b.source, plugin_id: b.plugin_id, package_id: b.package_id, ok: b.ok, changed: b.changed, message: b.message })),
        providers: evolve.providerStacks(),
        running: runningPackages(ctx, agent),
        warnings: result.warnings,
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'sim_revoke',
    description:
      'Withdraw source runs from this memory: inherited problems from them are revoked, and a lesson survives only if '
      + 'another supporting run still backs it.',
    parameters: {
      runs: { type: 'array', required: true, items: { type: 'string' }, description: 'Run ids from carried_from.' },
    },
    output: jsonOutput,
    presentCall: () => ({ card: 'generic', title: 'Revoke memory sources', kind: 'edit' }),
    async execute(args, exec) {
      const agent = agentOf(exec)
      const result = await sim.call(agent, 'revoke', args, exec.signal)
      await sim.refresh(agent, exec.signal)
      return result
    },
  }))
}

/**
 * Record each evolve.run as a chunk, then observe it.
 * @param {object} ctx
 * @param {import('../evolve.js').Evolve} evolve
 * @param {import('./memory.js').SimMemory} sim
 * @returns {() => void}
 */
export function recordChunks(ctx, evolve, sim) {
  return evolve.onRunEnd(async chunk => {
    if (sim.paths(chunk.agent) === undefined) return
    await sim.recordChunk(chunk.root, {
      new_ids: chunk.newIds,
      providers: chunk.providers,
      plugins: runningPackages(ctx, chunk.agent),
      started_at: chunk.startedAt,
      ended_at: chunk.endedAt,
      ok: chunk.ok,
      ...chunk.error === undefined ? {} : { error: chunk.error },
    })
  })
}
