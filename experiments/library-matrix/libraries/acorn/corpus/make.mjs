// Writes ../corpus.json from the lists in this directory and the real sources in node_modules.
import { readFileSync, writeFileSync } from 'node:fs'

import * as errors from './errors.mjs'
import { mutations, program } from './program.mjs'
import * as valid from './valid.mjs'

const modulesRoot = new URL('../../../node_modules/', import.meta.url)
const installed = (path) => readFileSync(new URL(path, modulesRoot), 'utf8')

const input = (sources, options = {}) => ({
  sources, sourceType: 'script', ecmaVersion: 2026, locations: false, ranges: false, comments: false, detail: false, ...options,
})
const everything = { locations: true, ranges: true, comments: true, detail: true }
const module = { sourceType: 'module' }
const { es5, es2015, modules, ...scripts } = valid
const allScripts = Object.values(scripts).flat()
const mutated = (seed, sources) => sources.flatMap((source, index) => (source ? mutations(seed + index, source, 4) : []))

const cases = [
  ['empty', 'an empty program', input([''], everything)],
  ['one-token', 'one identifier, and no sources at all is an empty list', input(['a'], { detail: true })],
  ['no-sources', 'nothing to parse', input([])],
  ['expressions', 'every expression form', input(valid.expressions, { detail: true })],
  ['corners', 'paths the other lists do not reach', input(valid.corners, everything)],
  ['templates', 'template literals, tagged and untagged', input(valid.templates, { detail: true, locations: true })],
  ['statements', 'every statement form, with locations, ranges and comments', input(valid.statements, everything)],
  ['classes', 'class members, private names, static blocks', input(valid.classes, { detail: true })],
  ['modules', 'imports, exports, attributes, top-level await, using', input(modules, { ...module, ...everything })],
  ['text', 'non-ASCII and astral text, lone-surrogate escapes, UTF-16 positions', input(valid.text, everything)],
  ['regexps', 'regular expression validation: groups, names, u and v flags, properties', input(valid.regexps, { detail: true })],
  ['es5', 'accepted by ecmaVersion 5', input(es5, { ecmaVersion: 5, detail: true })],
  ['es2015', 'accepted by ecmaVersion 2015', input(es2015, { ecmaVersion: 2015, detail: true })],
  ['scripts-as-modules', 'script sources under module rules', input(allScripts, { ...module, ranges: true })],
  ['modules-as-scripts', 'module sources under script rules', input(modules)],
  ['errors-tokens', 'tokenizer errors and positions', input(errors.tokens)],
  ['errors-expressions', 'expression and pattern errors', input(errors.expressions)],
  ['errors-corners', 'error paths the other lists do not reach', input(errors.corners)],
  ['errors-statements', 'statement, scope and strict-mode errors', input(errors.statements)],
  ['errors-classes', 'class and private-name errors', input(errors.classes)],
  ['errors-modules', 'module errors', input(errors.modules, module)],
  ['errors-regexps', 'regular expression errors', input(errors.regexps)],
  ...Object.entries(errors.editions).map(([ecmaVersion, sources]) => [
    `edition-${ecmaVersion}`, `syntax at the edge of ecmaVersion ${ecmaVersion}`, input([...sources, ...allScripts], { ecmaVersion: Number(ecmaVersion) }),
  ]),
  ['mutated-scripts', 'random token edits of the valid scripts', input(mutated(100, allScripts))],
  ['mutated-modules', 'random token edits of the valid modules', input(mutated(900, modules), module)],
  ['generated-tree', 'a small generated program, whole tree', input([program(11, 1500)], everything)],
  ['generated', 'generated programs, digests with every option', input([program(12, 60000), program(13, 60000)], { ...everything, detail: false })],
  ...[false, true].map(detail => [
    detail ? 'bom-detail' : 'bom-digest', 'leading U+FEFF in a string value, comment and regular expression',
    input(['"\ufeff"', '//\ufeff\nx', '/\ufeff/u'], { comments: true, detail }),
  ]),
  ['bench-small', 'react-dom server, production build', input([installed('react-dom/cjs/react-dom-server.node.production.js')])],
  ['bench-medium', 'react-dom client, development build', input([installed('react-dom/cjs/react-dom-client.development.js')])],
  ['bench-large', 'react-dom, Rollup, Terser, xterm.js and JSZip bundles', input([
    'react-dom/cjs/react-dom-client.development.js', 'react-dom/cjs/react-dom-client.production.js', 'rollup/dist/shared/rollup.js',
    'terser/dist/bundle.min.js', '@xterm/xterm/lib/xterm.js', 'jszip/dist/jszip.js',
  ].map(installed))],
]

const file = { schema: 1, library: 'acorn', cases: cases.map(([id, note, value]) => ({ id, note, input: value })) }
writeFileSync(new URL('../corpus.json', import.meta.url), `${JSON.stringify(file)}\n`)
