// Standalone diagnostic. Count writes keyed by the input, excluding schema
// caches and any incidental WeakMaps. Never instrument a timed run.
import assert from 'node:assert/strict'
import { config } from '../../node_modules/zod/matrix-entry.mjs'
import { run as reference } from './reference.mjs'
import { run as interpreted } from './restricted.mjs'
import { run as tree } from './elm-control.mjs'
import { eventDefs, events, eventsSchema, recordSchema, records } from './generate.mjs'

function countWrites(run, input, expected) {
  const keys = new WeakSet()
  function collect(value) {
    if (!value || typeof value !== 'object' || keys.has(value)) return
    keys.add(value)
    for (const child of Object.values(value)) collect(child)
  }
  collect(input.values)

  let writes = 0
  const set = WeakMap.prototype.set
  let actual
  try {
    WeakMap.prototype.set = function (key, value) {
      if (keys.has(key)) writes++
      return set.call(this, key, value)
    }
    actual = run(input)
  } finally {
    WeakMap.prototype.set = set
  }
  assert.deepEqual(actual, expected)
  return writes
}

for (const [name, input] of [
  ['records', { schema: recordSchema, values: records(1, 1000), detail: true }],
  ['unions', { schema: eventsSchema, defs: eventDefs, values: events(1, 1000), detail: true }],
]) {
  const expected = reference(input)
  const withMemo = countWrites(interpreted, input, expected)
  const before = { ...config() }
  const withoutMemo = countWrites(tree, input, expected)
  assert.deepEqual(config(), before)
  assert.equal(withMemo > 0, name === 'unions')
  assert.equal(withoutMemo, 0)
  console.log(name, { withMemo, withoutMemo })
}

// A failed schema build must leave the regular parser configured as before.
const before = { ...config() }
assert.throws(() => tree({ schema: { type: 'string', checks: [{ check: 'regex', pattern: '[' }] }, values: [] }), SyntaxError)
assert.deepEqual(config(), before)
