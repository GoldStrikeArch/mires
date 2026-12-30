// Builds the described schema with Zod's combinators, parses every value and digests the results.
import { refinements, superRefinements, transforms } from './functions.mjs'

const params = ({ message, abort, path }) => ({
  ...(message === undefined ? {} : { error: message }), ...(abort ? { abort } : {}), ...(path ? { path } : {}),
})

const checks = (z) => ({
  minLength: (d) => z.minLength(d.value, params(d)),
  maxLength: (d) => z.maxLength(d.value, params(d)),
  length: (d) => z.length(d.value, params(d)),
  regex: (d) => z.regex(new RegExp(d.pattern, d.flags), params(d)),
  startsWith: (d) => z.startsWith(d.value, params(d)),
  endsWith: (d) => z.endsWith(d.value, params(d)),
  includes: (d) => z.includes(d.value, params(d)),
  trim: () => z.trim(),
  toLowerCase: () => z.toLowerCase(),
  gt: (d) => z.gt(d.value, params(d)),
  gte: (d) => z.gte(d.value, params(d)),
  lt: (d) => z.lt(d.value, params(d)),
  lte: (d) => z.lte(d.value, params(d)),
  multipleOf: (d) => z.multipleOf(d.value, params(d)),
  refine: (d) => z.refine(refinements[d.name], params(d)),
  superRefine: (d) => z.superRefine(superRefinements[d.name]),
})

const object = {
  strip: (z, shape, d) => z.object(shape, params(d)),
  strict: (z, shape, d) => z.strictObject(shape, params(d)),
  loose: (z, shape, d) => z.looseObject(shape, params(d)),
}

const types = (z, build, named) => ({
  string: (d) => (d.coerce ? z.coerce : z).string(params(d)),
  number: (d) => (d.coerce ? z.coerce : z).number(params(d)),
  boolean: (d) => (d.coerce ? z.coerce : z).boolean(params(d)),
  int: (d) => z.int(params(d)),
  email: (d) => z.email(params(d)),
  url: (d) => z.url(params(d)),
  uuid: (d) => z.uuid(params(d)),
  null: (d) => z.null(params(d)),
  undefined: (d) => z.undefined(params(d)),
  any: () => z.any(),
  unknown: () => z.unknown(),
  never: (d) => z.never(params(d)),
  literal: (d) => z.literal(d.values, params(d)),
  enum: (d) => z.enum(d.values, params(d)),
  array: (d) => z.array(build(d.element), params(d)),
  tuple: (d) => (d.rest ? z.tuple(d.items.map(build), build(d.rest), params(d)) : z.tuple(d.items.map(build), params(d))),
  object(d) {
    const shape = Object.fromEntries(Object.entries(d.shape).map(([key, field]) => [key, build(field)]))
    return d.catchall ? z.object(shape, params(d)).catchall(build(d.catchall)) : object[d.mode ?? 'strip'](z, shape, d)
  },
  record: (d) => z.record(build(d.key), build(d.value), params(d)),
  union: (d) => z.union(d.options.map(build), params(d)),
  discriminatedUnion: (d) => z.discriminatedUnion(d.discriminator, d.options.map(build), params(d)),
  intersection: (d) => z.intersection(build(d.left), build(d.right)),
  optional: (d) => z.optional(build(d.inner)),
  nullable: (d) => z.nullable(build(d.inner)),
  default: (d) => z._default(build(d.inner), d.value),
  catch: (d) => z.catch(build(d.inner), d.value),
  transform: (d) => z.transform(transforms[d.name]),
  pipe: (d) => z.pipe(build(d.in), build(d.out)),
  ref: (d) => z.lazy(() => named(d.name)),
})

function schemas(z) {
  const makeCheck = checks(z)
  return ({ schema, defs = {} }) => {
    const definitions = new Map()
    const build = (d) => {
      const base = make[d.type](d)
      return d.checks ? base.check(...d.checks.map((check) => makeCheck[check.check](check))) : base
    }
    const make = types(z, build, (name) => definitions.get(name))
    for (const [name, d] of Object.entries(defs)) definitions.set(name, build(d))
    return build(schema)
  }
}

const mix = (hash, word) => Math.imul(hash ^ word, 16777619)

function mixText(hash, text) {
  const { length } = text
  hash = mix(hash, length)
  if (length === 0) return hash
  hash = mix(hash, text.charCodeAt(0))
  hash = mix(hash, text.charCodeAt(length >> 1))
  return mix(hash, text.charCodeAt(length - 1))
}

// A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits.
function mixNumber(hash, number) {
  const low = number - Math.floor(number / 2147483648) * 2147483648
  const whole = Math.floor(low)
  return mix(mix(hash, whole), Math.floor((low - whole) * 1024))
}

function mixValue(hash, value) {
  if (value === undefined) return mix(hash, 1)
  if (value === null) return mix(hash, 2)
  if (typeof value === 'boolean') return mix(hash, value ? 4 : 3)
  if (typeof value === 'number') return mixNumber(mix(hash, 5), value)
  if (typeof value === 'string') return mixText(mix(hash, 6), value)
  if (Array.isArray(value)) {
    hash = mix(mix(hash, 7), value.length)
    for (const item of value) hash = mixValue(hash, item)
    return hash
  }
  const keys = Object.keys(value)
  hash = mix(mix(hash, 8), keys.length)
  for (const key of keys) hash = mixValue(mixText(hash, key), value[key])
  return hash
}

function mixIssues(hash, issues) {
  hash = mix(hash, issues.length)
  for (const issue of issues) {
    hash = mix(mixText(hash, issue.code), issue.path.length)
    for (const key of issue.path) hash = typeof key === 'number' ? mix(hash, key) : mixText(hash, key)
    hash = mixText(hash, issue.message)
    if (issue.errors) for (const branch of issue.errors) hash = mixIssues(hash, branch)
    if (issue.issues) hash = mixIssues(hash, issue.issues)
  }
  return hash
}

const fields = ['expected', 'received', 'format', 'origin', 'minimum', 'maximum', 'inclusive', 'exact', 'divisor', 'prefix',
  'suffix', 'includes', 'pattern', 'keys', 'values', 'discriminator', 'options', 'note', 'errors', 'issues']

// Zod's own property order depends on where an issue was raised; the output uses one order.
function show(issue) {
  const shown = { code: issue.code }
  for (const field of fields) {
    if (issue[field] === undefined) continue
    shown[field] = field === 'errors' ? issue.errors.map((branch) => branch.map(show)) : field === 'issues' ? issue.issues.map(show) : issue[field]
  }
  return { ...shown, path: issue.path, message: issue.message }
}

export function program(z) {
  const buildSchema = schemas(z)
  return (input) => {
    const { values, repeat = 1, salt = 0, detail = false } = input
    const schema = buildSchema(input)
    const results = []
    let valid = 0
    let issues = 0
    let data = mix(-2128831035, salt)
    let errors = data
    for (let round = 0; round < repeat; round++) {
      for (const value of values) {
        const result = z.safeParse(schema, value)
        if (result.success) {
          valid++
          data = mixValue(data, result.data)
          if (detail) results.push({ success: true, data: result.data })
        } else {
          issues += result.error.issues.length
          errors = mixIssues(errors, result.error.issues)
          if (detail) results.push({ success: false, issues: result.error.issues.map(show), flat: z.flattenError(result.error) })
        }
      }
    }
    return { valid, invalid: values.length * repeat - valid, issues, data, errors, ...(detail ? { results } : {}) }
  }
}
