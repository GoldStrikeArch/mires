import assert from 'node:assert/strict'
import { test } from 'node:test'
import { runCell } from './timing-protocol.mjs'

function compare(candidate) {
  const input = { text: 'sample' }
  const arms = [candidate, 'export function run(input) { return input.text }'].map((source, i) => ({
    key: String(i), label: String(i), url: 'data:text/javascript,' + encodeURIComponent(source),
  }))
  return runCell({ workload: 'marked', seed: 1, arms, input, samples: 2, warmups: 1, minSampleMs: 1 })
}

test('every call gets a fresh input and both orders are sampled', async () => {
  const cell = await compare(`
    const seen = new WeakSet()
    export function run(input) {
      if (seen.has(input)) throw Error('reused input')
      seen.add(input)
      return input.text
    }`)
  assert.equal(cell.status, 'ok', cell.error?.message)
  assert.deepEqual(cell.order.sort(), ['01', '10'])
})

test('passing only the first call cannot qualify a timed arm', async () => {
  for (const value of ["'wrong'", 'Promise.resolve(input.text)']) {
    const cell = await compare(`
      let first = true
      export function run(input) {
        if (!first) return ${value}
        first = false
        return input.text
      }`)
    assert.equal(cell.checksumsAgree, true)
    assert.equal(cell.status, 'error')
    assert.equal(cell.ratio, undefined)
  }
})
