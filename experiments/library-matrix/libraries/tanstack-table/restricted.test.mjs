// Run with node --test libraries/tanstack-table/restricted.test.mjs
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { variant } from './bench-variant.mjs'
import { run as reference } from './reference.mjs'
import { run } from './restricted.mjs'

const { cases } = JSON.parse(readFileSync(new URL('./corpus.json', import.meta.url), 'utf8'))

function check(input) {
  const expected = reference(structuredClone(input))
  const candidate = structuredClone(input)
  const actual = run(candidate)
  assert.deepEqual(candidate, input)
  assert.equal(actual.length, expected.length)
  for (let i = 0; i < expected.length; i++) {
    assert.deepEqual(actual[i], expected[i], `seed ${input.seed} salt ${input.salt} step ${i} ${expected[i][0]}`)
  }
}

for (const { id, input } of cases) {
  test(id, () => check(input))
  if (id.startsWith('bench-')) {
    test(`${id} variants including visible cells`, () => {
      for (const salt of [1, 29, 65537]) {
        check({ ...variant(input, salt), detail: true })
      }
    })
  }
}

test('repeated updates, aggregate sorts, page boundaries and regrouping', () => {
  const script = [
    'expand', 'expand', 'sort', 'sort', 'group', 'open', 'open', 'multisort', 'multisort',
    'collapse', 'collapse', 'group', 'group', 'page', 'expand', 'page', 'page',
    'filter', 'narrow', 'search', 'unsearch', 'unsearch', 'unfilter', 'unfilter',
    'group', 'expand', 'multisort', 'page', 'unsort', 'unsort', 'ungroup', 'ungroup',
  ]
  for (const seed of [0, 1, 3, 11, 42, -1, 0x7fffffff, 0xffffffff]) {
    for (const [rows, pageSize] of [[0, 1], [1, 1], [37, 5], [100, 1], [128, 512]]) {
      check({ seed, salt: 17, rows, pageSize, repeat: 2, script, detail: true })
    }
  }
})
