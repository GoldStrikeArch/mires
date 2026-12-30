// Random schemas and values, compared in full with the package: node libraries/zod/fuzz.mjs [count] [seed] [language,...]
import { existsSync } from 'node:fs'
import { mulberry32 } from './generate.mjs'

const [count = '3000', seed = '1', names] = process.argv.slice(2)
const languages = names?.split(',') ?? ['rust', 'rescript', 'melange', 'jsoo', 'scalajs', 'dart', 'kotlin', 'gopherjs', 'elm']
const next = mulberry32(Number(seed))
const below = (n) => Math.floor(next() * n)
const pick = (list) => list[below(list.length)]
const chance = (p) => next() < p
const many = (max, make) => Array.from({ length: below(max + 1) }, make)

const texts = ['', 'a', 'ab', 'abc', 'abcdef', ' a ', 'A', '1', '12', '1.5', '-3', 'x@y.zz', 'https://a.b/c', 'http:', '🚀', '🚀🚀', '\ud83d', 'é', 'Infinity', '0x1f', 'null']
const numbers = [0, 1, 2, 3, 5, 10, -1, 0.5, 1.25, 0.1, 1e21, 9007199254740993, -7]
const keys = ['a', 'b', 'c', '1', '0', 'length', 'kind']
const literals = ['a', 'b', '1', 1, 2, true, null]

function value(depth) {
  const kind = below(depth > 0 ? 9 : 5)
  if (kind === 0) return pick(numbers)
  if (kind === 1) return pick([true, false, null])
  if (kind < 5) return pick(texts)
  if (kind < 7) return many(4, () => value(depth - 1))
  return Object.fromEntries(many(4, () => [pick(keys), value(depth - 1)]))
}

const params = () => ({ ...(chance(0.15) ? { message: pick(['No', 'Wrong value']) } : {}), ...(chance(0.15) ? { abort: true } : {}) })
const lengthCheck = () => ({ check: pick(['minLength', 'maxLength', 'length']), value: below(5), ...params() })
const textCheck = () => pick([
  lengthCheck, lengthCheck,
  () => ({ check: pick(['startsWith', 'endsWith', 'includes']), value: pick(['a', 'b', '1', '']), ...params() }),
  () => ({ check: pick(['trim', 'toLowerCase']) }),
  () => ({ check: 'regex', pattern: pick(['^[a-z]*$', '[/\\/]|a', '^.$']), flags: pick(['', 'i', 'g']), ...params() }),
  () => ({ check: 'refine', name: 'noSpaces', ...params(), ...(chance(0.3) ? { path: ['x', 1] } : {}) }),
])()
const numberCheck = () => pick([
  () => ({ check: pick(['gt', 'gte', 'lt', 'lte']), value: pick(numbers), ...params() }),
  () => ({ check: 'multipleOf', value: pick([0.1, 0.5, 2, 3]), ...params() }),
  () => ({ check: 'refine', name: 'even', ...params() }),
  lengthCheck,
])()
const checks = (make) => (chance(0.4) ? { checks: [make(), ...many(2, make)] } : {})

const leaves = [
  () => ({ type: 'string', ...(chance(0.2) ? { coerce: true } : {}), ...params(), ...checks(textCheck) }),
  () => ({ type: 'string', ...checks(textCheck) }),
  () => ({ type: 'number', ...(chance(0.2) ? { coerce: true } : {}), ...params(), ...checks(numberCheck) }),
  () => ({ type: 'int', ...params(), ...checks(numberCheck) }),
  () => ({ type: 'boolean', ...(chance(0.3) ? { coerce: true } : {}), ...params() }),
  () => ({ type: pick(['email', 'url', 'uuid']), ...params(), ...checks(textCheck) }),
  () => ({ type: pick(['null', 'undefined', 'never', 'any', 'unknown']), ...checks(lengthCheck) }),
  () => ({ type: 'literal', values: [pick(literals), ...many(2, () => pick(literals))], ...params() }),
  () => ({ type: 'enum', values: [...new Set([pick(keys), ...many(3, () => pick(keys))])], ...params() }),
]
const shape = (depth) => Object.fromEntries(many(4, () => [pick(keys), schema(depth - 1)]))
const branches = [
  (d) => ({ type: 'array', element: schema(d - 1), ...params(), ...checks(lengthCheck) }),
  (d) => ({ type: 'tuple', items: many(3, () => schema(d - 1)), ...(chance(0.3) ? { rest: schema(d - 1) } : {}), ...params(), ...checks(lengthCheck) }),
  (d) => ({ type: 'object', shape: shape(d), ...(chance(0.2) ? { catchall: schema(d - 1) } : { mode: pick(['strip', 'strict', 'loose']) }), ...params(), ...checks(lengthCheck) }),
  (d) => ({ type: 'object', shape: shape(d), mode: pick(['strip', 'strict', 'loose']) }),
  (d) => ({ type: 'record', key: pick([{ type: 'string' }, { type: 'enum', values: ['a', '1'] }, { type: 'number' }, { type: 'string', checks: [textCheck()] }, { type: 'literal', values: ['a', 1] }]), value: schema(d - 1), ...params() }),
  (d) => ({ type: 'union', options: [schema(d - 1), ...many(2, () => schema(d - 1))], ...params(), ...checks(lengthCheck) }),
  (d) => ({ type: 'discriminatedUnion', discriminator: 'kind', options: ['a', 'b', 1].slice(0, 1 + below(3)).map((tag) => ({ type: 'object', shape: { ...shape(d), kind: { type: 'literal', values: [tag] } }, mode: pick(['strip', 'strict']) })), ...params() }),
  (d) => ({ type: 'intersection', left: schema(d - 1), right: schema(d - 1), ...checks(lengthCheck) }),
  (d) => ({ type: 'optional', inner: schema(d - 1), ...checks(lengthCheck) }),
  (d) => ({ type: 'optional', inner: schema(d - 1) }),
  (d) => ({ type: 'nullable', inner: schema(d - 1), ...checks(lengthCheck) }),
  (d) => ({ type: 'default', inner: schema(d - 1), value: value(1) }),
  (d) => ({ type: 'catch', inner: schema(d - 1), value: value(1) }),
  (d) => ({ type: 'pipe', in: schema(d - 1), out: chance(0.4) ? { type: 'transform', name: 'wrap' } : schema(d - 1) }),
  () => ({ type: 'pipe', in: { type: 'string', ...checks(textCheck) }, out: { type: 'pipe', in: { type: 'transform', name: pick(['size', 'upper', 'split', 'toNumber']) }, out: schema(0) } }),
  () => ({ type: 'ref', name: pick(['first', 'second']) }),
]
const schema = (depth) => (depth > 0 && chance(0.7) ? pick(branches)(depth) : pick(leaves)())

// Mostly values that fit, so that the checks behind the type are reached.
function fitting(s, defs, depth = 0) {
  if (chance(0.15) || depth > 5) return value(1)
  const fit = (inner) => fitting(inner, defs, depth + 1)
  switch (s.type) {
    case 'number': case 'int': return pick(numbers)
    case 'boolean': return chance(0.5)
    case 'null': return null
    case 'any': case 'unknown': return value(2)
    case 'literal': case 'enum': return pick(s.values)
    case 'array': return many(4, () => fit(s.element))
    case 'tuple': return [...s.items.map(fit), ...(s.rest ? many(2, () => fit(s.rest)) : [])].slice(0, chance(0.2) ? 1 : 9)
    case 'object': return Object.fromEntries([...Object.entries(s.shape).filter(() => chance(0.85)).map(([key, inner]) => [key, fit(inner)]), ...many(1, () => [pick(keys), value(1)])])
    case 'record': return Object.fromEntries(many(3, () => [pick(['a', '1', 'b', '2.5']), fit(s.value)]))
    case 'union': case 'discriminatedUnion': return fit(pick(s.options))
    case 'intersection': { const [a, b] = [fit(s.left), fit(s.right)]; return a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b) ? { ...a, ...b } : a }
    case 'optional': case 'nullable': case 'default': case 'catch': return fit(s.inner)
    case 'pipe': return fit(s.in)
    case 'ref': return fit(defs[s.name])
    default: return pick(texts)
  }
}

const load = (path) => import(new URL(path, import.meta.url))
const reference = await load('./reference.mjs')
const ports = await Promise.all(languages.map((l) => [l, `../../ports/zod/${l}/dist/index.min.js`]).filter(([, path]) => existsSync(new URL(path, import.meta.url)))
  .map(async ([language, path]) => ({ language, port: await load(path), wrong: 0, first: null })))
const attempt = ({ run }, input) => {
  try {
    return JSON.stringify(run(input))
  } catch {
    return 'threw'
  }
}

let threw = 0
let issues = 0
let valid = 0
for (let round = 0; round < Number(count); round++) {
  const defs = { first: schema(2), second: schema(2) }
  const input = { schema: schema(3), defs, detail: true }
  // One value a call: a value that makes the package throw must not hide the others.
  for (const single of Array.from({ length: 6 }, () => fitting(input.schema, defs))) {
    const call = { ...input, values: [single] }
    const expected = attempt(reference, call)
    if (expected === 'threw') threw++
    else if (expected.includes('"valid":1')) valid++
    else issues++
    for (const arm of ports) {
      const actual = attempt(arm.port, call)
      if (actual === expected) continue
      arm.wrong++
      const size = JSON.stringify(call).length
      if (!arm.first || size < arm.first.size) arm.first = { size, call, expected, actual }
    }
  }
}
console.log(`${count} schemas, seed ${seed}: ${valid} valid, ${issues} invalid, ${threw} threw`)
for (const { language, wrong, first } of ports) {
  console.log(wrong ? 'FAIL' : 'ok  ', language, wrong)
  if (first) console.log(`  input ${JSON.stringify(first.call)}\n  npm   ${first.expected}\n  port  ${first.actual}`)
}
process.exitCode = ports.some(({ wrong }) => wrong) ? 1 : 0
