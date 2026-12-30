// Compares results in full where the harness only sees hashes: node libraries/zod/verify.mjs [language,...]
//   1. both interpreted JavaScript controls against the full package on every corpus case;
//   2. the controls and each selected port on the stress inputs with `detail`, in slices;
//   3. the messages of the errors that the reference throws, which tools/check.mjs does not compare.
import { readFileSync } from 'node:fs'
import { load } from './stress.mjs'

const url = (path) => new URL(path, import.meta.url)
const reference = await import('./reference.mjs')
const controls = [
  { language: 'restricted', port: await import('./restricted.mjs'), wrong: [] },
  { language: 'elm-control', port: await import('./elm-control.mjs'), wrong: [] },
]
const { cases } = JSON.parse(readFileSync(url('corpus.json')))
const languages = process.argv[2]?.split(',') ?? ['rust', 'rescript', 'melange', 'jsoo', 'scalajs', 'dart', 'kotlin', 'gopherjs', 'elm']
const portPath = (language) => url(`../../ports/zod/${language}/dist/index.min.js`)

function attempt({ run }, input) {
  try {
    return { text: JSON.stringify(run(input)) }
  } catch (error) {
    return { thrown: error instanceof Error ? error.message : String(error) }
  }
}

let failures = 0
const report = (ok, line) => {
  if (!ok) failures++
  console.log(ok ? 'ok  ' : 'FAIL', line)
}

const differing = cases.filter(({ input }) => {
  const expected = attempt(reference, input)
  return controls.some(({ port }) => {
    const actual = attempt(port, input)
    return expected.text !== actual.text || expected.thrown !== actual.thrown
  })
})
report(!differing.length, `controls: ${cases.length} corpus cases ${differing.map(({ id }) => id)}`)

const throwing = cases.map(({ id, input }) => ({ id, input, ...attempt(reference, input) })).filter(({ thrown }) => thrown !== undefined)
const size = 5000
const slices = load(1).flatMap(({ id, inputs: [{ values, ...input }] }) =>
  Array.from({ length: Math.ceil(values.length / size) }, (_, k) => ({ id: `${id}/${k}`, input: { ...input, detail: true, values: values.slice(k * size, (k + 1) * size) } })))

const ports = await Promise.all(languages.map(async (language) => ({ language, port: await import(portPath(language)), wrong: [] })))
ports.push(...controls)
for (const { id, input } of slices) {
  const { text } = attempt(reference, input)
  if (text === undefined) throw Error('Unexpected reference failure on ' + id)
  for (const { port, wrong } of ports) if (attempt(port, input).text !== text) wrong.push(id)
}
for (const { language, port, wrong } of ports) {
  report(!wrong.length, `${language}: ${slices.length} slices of ${size} values in full ${wrong}`)
  for (const { id, input, thrown } of throwing) {
    const own = attempt(port, input).thrown
    if (own === undefined) report(false, `${language}: ${id} should have thrown`)
    else if (!own.includes(thrown)) console.log('note', `${language}: ${id} threw ${JSON.stringify(own)}, reference threw ${JSON.stringify(thrown)}`)
  }
}
process.exitCode = failures ? 1 : 0
