/**
 * The EVOLVE search plugin: provides the `evolve` service, the model-facing `evolve_run` and `evolve_status`
 * tools, and the runtime tools that change the search with dynamic plugins (see ./runtime.js).
 *
 * Exposes swappable service providers on ctx.evolve ('loop' / 'evolve-loop', 'select', 'mutate', 'evaluate', 'survive').
 *
 * @module dsh-evolve-loop
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import { budgetReport } from './budget.js'
import { runPaths } from './candidates.js'
import { Evolve, DEFAULT_MAX_POPULATION, DEFAULT_K } from './evolve.js'
import { registerRuntimeTools } from './runtime.js'
import { SimMemory } from './sim/memory.js'
import { recordChunks, registerSimTools } from './sim/tools.js'

export const name = 'dsh-evolve-loop'
export const inject = ['tools', 'subagents']

// Appended to every evolve_run result, whichever loop provider produced it.
const RUN_REMINDER = 'Reminder: before changing the search, load the improving-the-search-strategy skill again; '
  + 'its content may no longer be in your context.'
const SIM_REMINDER = 'SIM: read the verdicts above before the next change; conclude finished attempts with sim_conclude '
  + '(skill using-self-improvement-memory).'

/**
 * Provide the `evolve` service and register `evolve_run`, `evolve_status`, the runtime tools and the SIM tools.
 * @param {object} ctx - the plugin context.
 */
export function apply(ctx) {
  const evolve = new Evolve(ctx)
  ctx.provide('evolve', evolve)
  const sim = new SimMemory(ctx)
  sim.registerContext()
  recordChunks(ctx, evolve, sim)

  ctx.tools.register(defineTool({
    name: 'evolve_run',
    description:
      'Run the evolutionary search on the task in your working directory, and wait until it stops. '
      + 'Its state lives in run/ inside the task. When the population is empty, the baseline c000000 is created, '
      + 'evaluated and recorded without spending budget. Each search iteration selects a parent, generates a new '
      + 'candidate, scores it with the task\'s evaluator (evaluator/evaluator.py, settings in task.json), records it '
      + 'in population.jsonl, and culls excess candidates. '
      + 'Returns the best candidate ID, its fitness, and remaining budget: { best_id, best_fitness, remaining }. '
      + 'All search components (evolve-loop, select, mutate, evaluate, survive) are swappable via ctx.evolve.register().',
    parameters: {
      max_budget: {
        type: 'integer',
        required: true,
        description: 'Total number of new candidates for the whole run, from the user\'s instruction.',
      },
      max_population: {
        type: 'integer',
        description: `How many alive candidates the population may hold before it is culled. Default ${DEFAULT_MAX_POPULATION}.`,
      },
      k: {
        type: 'integer',
        description: `How many candidates a cull keeps. Default ${DEFAULT_K}.`,
      },
      candidates: {
        type: 'integer',
        description: 'The most new candidates this call may create. Default: until the budget is used.',
      },
    },
    output: {
      schema: { type: 'json' },
      render(_args, value) {
        const { sim: memory, ...rest } = value ?? {}
        const summary = value && typeof value.best_id === 'string' && typeof value.best_fitness === 'number'
          ? `Best candidate ${value.best_id} (fitness ${value.best_fitness}); ${value.remaining} of budget remaining.`
          : JSON.stringify(rest)
        const simText = memory === undefined
          ? ''
          : `\n\n${memory.error ? `SIM unavailable: ${memory.error}` : memory.summary || 'SIM: no new observations.'}`
            + (memory.export ? `\nSIM exported: ${memory.export.path ?? memory.export.error}` : '')
            + `\n${SIM_REMINDER}`
        return [{ type: 'text', text: `${summary}${simText}\n\n${RUN_REMINDER}` }]
      },
    },
    async execute(args, exec) {
      const result = await evolve.run({
        maxBudget: args.max_budget,
        ...(args.max_population === undefined ? {} : { maxPopulation: args.max_population }),
        ...(args.k === undefined ? {} : { k: args.k }),
        ...(args.candidates === undefined ? {} : { candidates: args.candidates }),
      }, exec)
      if (result === undefined || result === null) return null
      const observed = await sim.safe(exec.agent, 'observe', {}, exec.signal)
      if (observed === undefined) return result
      const memory = observed.error ? { error: observed.error } : { summary: observed.summary, round: observed.round, pending: observed.pending_conclusions }
      if (result.remaining === 0 && !observed.error) {
        memory.export = await sim.safe(exec.agent, 'export', { reason: 'budget exhausted' }, exec.signal)
      }
      return { ...result, sim: memory }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'evolve_status',
    description:
      'Read-only: show the providers and the budget of the evolve search, without running anything. '
      + '`providers` lists, for each step (loop, select, mutate, evaluate, survive), the provider names stacked in that '
      + 'slot from bottom to top; the last name is the active one. Providers belong to this DSH process. '
      + '`budget` is the candidate budget of the task in your working directory: { max, used, remaining }; null before '
      + 'the first evolve_run on this task; { error } if it cannot be read. For the population, read run/population.jsonl.',
    parameters: {},
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    isConcurrencySafe: () => true,
    presentCall: () => ({ card: 'generic', title: 'Read evolve status', kind: 'read' }),
    async execute(_args, exec) {
      const { task, root } = runPaths(exec.agent)
      let budget
      try {
        budget = await budgetReport(root)
      } catch (error) {
        budget = { error: error instanceof Error ? error.message : String(error) }
      }
      return { task, providers: evolve.providerStacks(), budget }
    },
  }))

  registerRuntimeTools(ctx, evolve, sim)
  registerSimTools(ctx, evolve, sim)
}
