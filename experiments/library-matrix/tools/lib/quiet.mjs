// Opt-in macOS measurement policy. No priority changes, preference changes or forced starts.
// Aggregate CPU seconds from the process table, rather than the decaying %cpu column.
// Include CPU use by processes that appear mid-interval. Jobs which start and exit
// between polls can be missed. Report system-wide busy time alongside this estimate.
import { execFileSync } from 'node:child_process'
import { cpus } from 'node:os'
import { basename } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

// The concurrent runner is the direct parent of all its workers.
// Its CPU still appears in total busy time. Only unrelated jobs go into foreign.
export const parallel = Number(process.env.MIRES_MATRIX_WORKERS ?? 0)
if (parallel && (!Number.isSafeInteger(parallel) || parallel < 2 || parallel > cpus().length ||
    process.env.MIRES_MATRIX_PARENT !== String(process.ppid))) throw Error('Invalid worker group')
const owner = parallel ? process.ppid : process.pid

function onMains() {
  return execFileSync('pmset', ['-g', 'batt'], { encoding: 'utf8' }).includes('AC Power')
}

function snapshot() {
  const rows = new Map()
  const start = performance.now()
  const usage = cpus().reduce((sum, { times: t }) => sum + t.user + t.nice + t.sys + t.irq, 0)
  const listing = execFileSync('ps', ['-Ao', 'pid=,ppid=,time=,comm='], { encoding: 'utf8', maxBuffer: 1 << 25 })
  for (const line of listing.split('\n')) {
    const pieces = /^\s*(\d+)\s+(\d+)\s+([\d:.]+)\s+(.+)$/.exec(line)
    if (!pieces) continue
    const seconds = pieces[3].split(':').reduce((sum, field) => sum * 60 + Number(field), 0)
    rows.set(Number(pieces[1]), { parent: Number(pieces[2]), seconds, name: basename(pieces[4]) })
  }
  if (!rows.has(process.pid)) throw Error('Missing CPU data for benchmark process')
  return { rows, usage, at: (start + performance.now()) / 2, mains: onMains() }
}

function outsideCpu(before, after, safari) {
  const seconds = (after.at - before.at) / 1000
  let foreign = 0
  let systemUI = 0
  let webkit = 0
  for (const [id, row] of after.rows) {
    let pid = id
    for (let level = 0; pid > 1 && pid !== owner && level < 64; level++) pid = after.rows.get(pid)?.parent ?? 0
    if (pid === owner) continue
    const delta = Math.max(0, row.seconds - (before.rows.get(id)?.seconds ?? 0))
    if (row.name === 'WindowServer') systemUI += delta
    // The headed Safari app and its XPC services are not children of the runner.
    else if ((safari || parallel) && (row.name === 'Safari' || row.name.startsWith('com.apple.WebKit.'))) webkit += delta
    else foreign += delta
  }
  const cpu = value => Math.round(100 * value / seconds)
  return { seconds, mains: before.mains && after.mains, foreign: cpu(foreign), systemUI: cpu(systemUI),
    webkit: cpu(webkit), total: cpu((after.usage - before.usage) / 1000) }
}

const limit = parallel ? 300 : 130  // 100 is one fully occupied logical CPU
const quiet = reading => reading.mains && reading.foreign <= limit
export async function controlledRun(engine, invoke, ready) {
  if (process.platform !== 'darwin') throw Error('--controlled requires macOS CPU and power readings')
  let before = snapshot()
  let start
  let waits = 0
  let visible = true
  do {
    if (ready) {
      const probe = await ready()
      if (probe.result.status !== 'ok') return probe
      visible = !probe.result.hidden
    }
    await delay(parallel ? (waits ? 1200 : 400) : (waits ? 4000 : 1200))
    const next = snapshot()
    start = outsideCpu(before, next, false)
    before = next
    if ((!quiet(start) || !visible) && waits++ % 15 === 0) console.log('Waiting for AC and quiet CPU', JSON.stringify(start))
  } while (!quiet(start) || !visible)
  const readings = []
  let failure
  function sample() {
    try {
      const after = snapshot()
      readings.push(outsideCpu(before, after, engine === 'safari'))
      before = after
    } catch (error) { failure = error }
  }
  const timer = setInterval(sample, 4000)
  let value
  try { value = await invoke() } finally { clearInterval(timer) }
  sample()
  if (failure) throw failure
  const seconds = readings.reduce((sum, reading) => sum + reading.seconds, 0)
  const meanCpu = readings.reduce((sum, reading) => sum + reading.foreign * reading.seconds, 0) / seconds
  const accepted = readings.every(reading => reading.mains) && meanCpu <= limit && !value.result.hidden
  value.result.control = { limit, start, waits, readings, meanCpu, accepted }
  if (parallel) value.result.control.parallel = { workers: parallel, group: owner }
  if (!accepted && ['ok', 'aa-out-of-range'].includes(value.result.status)) {
    value.result.status = 'disturbed'
    delete value.result.comparisons
  }
  return value
}
