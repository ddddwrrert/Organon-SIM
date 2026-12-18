/**
 * SIM in the plugin: the orchestrator's Self-Improvement Memory (arXiv 2611.18856).
 *
 * The memory is read only by the orchestrator: its compact index is a system-prompt
 * context that renders for an agent whose working directory is a task with a SIM file, so
 * workers (confined to candidate directories) never see it. It records search mechanisms —
 * problems in the search, the plugin versions tried against them, predictions and observed
 * verdicts — never the task's solution.
 *
 * Every SIM step is best-effort: a SIM failure is reported beside a tool's result and
 * never fails the search tool itself.
 *
 * @module dsh-evolve-loop/sim/memory
 */

import { appendFile, mkdir, readFile, stat } from 'node:fs/promises'
import { isAbsolute, join } from 'node:path'
import { simCall } from './bridge.js'

export const SIM_CONTEXT = 'evolve:sim'
/** After SUBAGENT_DELEGATION (120): runtime context travels after the retained history. */
export const SIM_CONTEXT_ORDER = 130
export const CHUNKS_FILE = join('sim', 'chunks.jsonl')

/** SIM is on unless EVOLVE_SIM=0. */
export function simEnabled() {
  return process.env.EVOLVE_SIM !== '0'
}

function pathsOf(agent) {
  const task = agent?.session?.header?.cwd
  if (typeof task !== 'string' || !isAbsolute(task)) return undefined
  return { task, root: join(task, 'run') }
}

async function exists(path) {
  try {
    await stat(path)
    return true
  } catch {
    return false
  }
}

export class SimMemory {
  ctx
  /** task directory -> rendered index */
  #index = new Map()

  constructor(ctx) {
    this.ctx = ctx
  }

  get enabled() {
    return simEnabled()
  }

  /**
   * The task paths of an agent that SIM applies to, or undefined.
   * @param {object} agent
   */
  paths(agent) {
    return this.enabled ? pathsOf(agent) : undefined
  }

  context(agent) {
    return {
      session: agent?.session?.id ?? agent?.id,
      model: agent?.options?.model,
      benchmark: process.env.EVOLVE_SIM_BENCHMARK,
    }
  }

  /** Run a SIM command for an agent; throws on failure. */
  async call(agent, command, payload = {}, signal) {
    const paths = this.paths(agent)
    if (paths === undefined) throw new Error('SIM needs an agent whose working directory is an absolute task path (and EVOLVE_SIM not 0)')
    return await simCall(this.ctx, command, paths, payload, this.context(agent), signal)
  }

  /**
   * Run a SIM command and refresh the index; never throws.
   * @returns {Promise<object|undefined>} the result, `{ error }` on failure, undefined when SIM does not apply.
   */
  async safe(agent, command, payload = {}, signal) {
    if (this.paths(agent) === undefined) return undefined
    try {
      const result = await this.call(agent, command, payload, signal)
      await this.refresh(agent, signal)
      return result
    } catch (error) {
      return { error: error instanceof Error ? error.message : String(error) }
    }
  }

  /** Re-render the cached index for this agent's task. */
  async refresh(agent, signal) {
    const paths = this.paths(agent)
    if (paths === undefined) return
    try {
      if (!(await exists(join(paths.root, 'sim')))) {
        this.#index.delete(paths.task)
        return
      }
      const { text } = await simCall(this.ctx, 'render', paths, {}, this.context(agent), signal)
      this.#index.set(paths.task, text)
    } catch {
      // keep the previous index
    }
  }

  /** The index text for one assembly; empty for workers and tasks without SIM. */
  indexFor(agent) {
    const paths = this.paths(agent)
    if (paths === undefined) return ''
    if (!this.#index.has(paths.task)) {
      // First assembly after a restart: render in the background for the next step.
      this.#index.set(paths.task, '')
      void this.refresh(agent)
    }
    return this.#index.get(paths.task) ?? ''
  }

  /**
   * Append one chunk row (one evolve_run call) to run/sim/chunks.jsonl.
   * @param {string} root - the run directory.
   * @param {object} row
   */
  async recordChunk(root, row) {
    if (!this.enabled) return
    await mkdir(join(root, 'sim'), { recursive: true })
    const file = join(root, CHUNKS_FILE)
    let index = 0
    try {
      index = (await readFile(file, 'utf8')).split('\n').filter(line => line.trim() !== '').length
    } catch (error) {
      if (error.code !== 'ENOENT') throw error
    }
    await appendFile(file, `${JSON.stringify({ index, ...row })}\n`, 'utf8')
  }

  /** Register the orchestrator-only system-prompt context. */
  registerContext() {
    this.ctx.inject(['systemPrompt'], scope => {
      scope.systemPrompt.context({
        name: SIM_CONTEXT,
        order: SIM_CONTEXT_ORDER,
        text: context => this.indexFor(context.agent),
      })
    })
  }
}
