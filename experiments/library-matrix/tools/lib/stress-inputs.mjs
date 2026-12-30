// Use one source of inputs for the untimed control checker and stress timer.
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { harnessRoot, loadCorpus, readJson } from './registry.mjs'

export function stressPath(id) {
  return ['stress.mjs', 'stress.json'].map(name => resolve(harnessRoot, 'libraries', id, name)).find(existsSync)
}

export async function loadCases(library, suite, count) {
  const path = stressPath(library.id)
  assert(path, 'No stress workloads for ' + library.id)
  const { variant } = await import(pathToFileURL(library.benchVariantPath))
  const cases = suite === 'corpus'
    ? loadCorpus(library).cases.filter(item => library.bench.cases.includes(item.id))
    : path.endsWith('.json') ? readJson(path).cases : await (await import(pathToFileURL(path))).load(count)
  const ids = new Set()
  return cases.map(({ id, note, input, inputs }) => {
    assert(!ids.has(id), 'Duplicate stress case ' + id)
    ids.add(id)
    const seeds = inputs ?? Array.from({ length: count }, (_, k) => k ? variant(structuredClone(input), k) : input)
    assert.equal(seeds.length, count, 'Missing seeds for ' + id)
    return { id, note, inputs: seeds }
  })
}
