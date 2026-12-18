/**
 * The bridge to the SIM core (src/sim_py): one Python process per operation, run through
 * the subprocess service exactly as the default evaluate provider runs the evaluator. The
 * request goes in a JSON file under run/sim/.requests/; the reply is the last stdout line.
 *
 * @module dsh-evolve-loop/sim/bridge
 */

import { mkdir, rm, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'

export const SIM_CLI = fileURLToPath(new URL('../sim_py/sim_cli.py', import.meta.url))
const STDOUT_MAX_BYTES = 4 * 1024 * 1024
const STDERR_MAX_BYTES = 64 * 1024
const GRACE_MS = 2000
const LIMIT_MS = 120_000

/**
 * Where the cross-run SIM library lives: EVOLVE_SIM_HOME, else <DSH home>/evolve-sim.
 * @param {object} ctx - the plugin context.
 * @returns {string}
 */
export function simHome(ctx) {
  if (process.env.EVOLVE_SIM_HOME) return process.env.EVOLVE_SIM_HOME
  const home = ctx.get('profileContext')?.home ?? process.env.DSH_HOME ?? join(homedir(), '.dsh')
  return join(home, 'evolve-sim')
}

/**
 * Run one SIM command.
 * @param {object} ctx - the plugin context.
 * @param {string} command - a command of simcore/cli.py.
 * @param {{ task: string, root: string }} paths - the task and its run directory.
 * @param {object} payload - command arguments.
 * @param {object} context - { session, model, benchmark }.
 * @param {AbortSignal} [signal]
 * @returns {Promise<object>} the command's result; throws with the SIM error otherwise.
 */
export async function simCall(ctx, command, paths, payload, context, signal) {
  const subprocess = ctx.get('subprocess')
  if (subprocess === undefined) throw new Error('SIM needs the subprocess service')
  const python = await subprocess.resolveExecutable('python', undefined, signal)
  const dir = join(paths.root, 'sim', '.requests')
  await mkdir(dir, { recursive: true })
  const file = join(dir, `${randomUUID()}.json`)
  const request = {
    command,
    run_dir: paths.root,
    task_dir: paths.task,
    sim_home: simHome(ctx),
    context: { ...context, sim_home: simHome(ctx) },
    ...payload,
  }
  await writeFile(file, JSON.stringify(request), 'utf8')
  try {
    const handle = subprocess.spawn({
      argv: [python, '-B', SIM_CLI, file],
      cwd: paths.task,
      env: { PYTHONIOENCODING: 'utf-8' },
      stdio: { stdin: 'ignore', stdout: { maxBytes: STDOUT_MAX_BYTES }, stderr: { maxBytes: STDERR_MAX_BYTES } },
      graceMs: GRACE_MS,
      signal: signal === undefined ? AbortSignal.timeout(LIMIT_MS) : AbortSignal.any([signal, AbortSignal.timeout(LIMIT_MS)]),
    })
    const outcome = await handle.done
    const stdout = handle.collected.stdout.readFrom(0).text.trim()
    if (outcome.exitCode !== 0 || stdout === '') {
      const stderr = handle.collected.stderr.readFrom(0).text.trim()
      throw new Error(`SIM ${command} did not run (exit ${String(outcome.exitCode ?? outcome.signal)})`
        + (stderr === '' ? '' : `:\n${stderr.slice(-2000)}`))
    }
    const reply = JSON.parse(stdout.split(/\r?\n/).pop())
    if (!reply.ok) throw new Error(`SIM ${command}: ${reply.error}`)
    return reply.result
  } finally {
    await rm(file, { force: true })
  }
}
