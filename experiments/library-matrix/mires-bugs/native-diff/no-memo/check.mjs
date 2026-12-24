import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads'

// Start the observation window after module loading. Bound startup separately so
// a missing import, crash or stalled worker cannot count as a diverging Rust call.
async function invoke(file, which) {
  const worker = new Worker(new URL(import.meta.url), { workerData: { file, which } })
  let timer
  try {
    return await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(new Error('worker startup timed out')), 10000)
      worker.once('error', reject)
      worker.once('exit', code => reject(new Error(`worker exited early (${code})`)))
      worker.on('message', message => {
        if (message.kind === 'ready') {
          clearTimeout(timer)
          timer = setTimeout(() => resolve({ kind: 'still running' }), 500)
        } else {
          resolve(message)
        }
      })
    })
  } finally {
    clearTimeout(timer)
    await worker.terminate()
  }
}

if (isMainThread) {
  const [profile, file] = process.argv.slice(2)
  assert.deepEqual(await invoke(file, 0), { kind: 'return', value: null })
  const panic = await invoke(file, 3)
  assert.equal(panic.kind, 'throw')
  assert.match(panic.message, /unavailable/)
  const plain = await invoke(file, 2)
  assert.deepEqual(plain, { kind: 'still running' })
  const marked = await invoke(file, 1)
  if (profile === 'release-speed') {
    assert.deepEqual(marked, { kind: 'return', value: 0 }, 'recheck the no_memo divergence bug')
    console.log(`${profile}: reproduced no_memo returning 0, controls passed`)
  } else {
    assert.deepEqual(marked, plain)
    console.log(`${profile}: no_memo and plain calls both still running after 500 ms, controls passed`)
  }
} else {
  const { inspect, pushMarkers } = await import(pathToFileURL(workerData.file))
  if (workerData.which === 0) {
    const values = []
    assert.equal(pushMarkers(values), values)
    assert.deepEqual(values, [
      'before', '__mires_react_no_memo_v1', 'prefix__mires_react_no_memo_v1_suffix',
      '__mires_react_no_memo_v2', 'after',
    ])
  }
  parentPort.postMessage({ kind: 'ready' })
  try {
    parentPort.postMessage({ kind: 'return', value: inspect(workerData.which) })
  } catch (error) {
    parentPort.postMessage({ kind: 'throw', message: String(error) })
  }
}
