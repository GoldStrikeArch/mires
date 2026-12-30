// Seeded inputs for the bench and stress cases: account records, and events with many unions.

export const mulberry32 = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}

const words = ['amber', 'birch', 'cobalt', 'delta', 'ember', 'fjord', 'garnet', 'harbor', 'indigo', 'juniper', 'krill', 'lagoon',
  'maple', 'nimbus', 'onyx', 'prairie', 'quartz', 'raven', 'saffron', 'tundra', 'umber', 'velvet', 'willow', 'zephyr', 'münster', 'été', '東京', '🚀']
const plain = words.slice(0, 24)

function source(seed) {
  const random = mulberry32(seed)
  const below = (n) => Math.floor(random() * n)
  const pick = (list) => list[below(list.length)]
  const hex = (n) => Array.from({ length: n }, () => below(16).toString(16)).join('')
  return { random, below, pick, hex, many: (n, make) => Array.from({ length: n }, (_, i) => make(i)) }
}

const str = (...checks) => ({ type: 'string', ...(checks.length ? { checks } : {}) })
const num = (...checks) => ({ type: 'number', ...(checks.length ? { checks } : {}) })
const min = (value) => ({ check: 'minLength', value })
const max = (value) => ({ check: 'maxLength', value })
const optional = (inner) => ({ type: 'optional', inner })

export const recordSchema = {
  type: 'object',
  shape: {
    id: { type: 'int', checks: [{ check: 'gt', value: 0 }] },
    key: { type: 'uuid' },
    name: str({ check: 'trim' }, min(1), max(60)),
    email: { type: 'email' },
    role: { type: 'enum', values: ['owner', 'admin', 'editor', 'viewer'] },
    active: { type: 'boolean' },
    website: optional({ type: 'url' }),
    address: {
      type: 'object',
      shape: {
        street: str(min(1)), city: str(min(1), max(40)), zip: str({ check: 'regex', pattern: '^\\d{5}$' }),
        geo: optional({ type: 'tuple', items: [num({ check: 'gte', value: -90 }, { check: 'lte', value: 90 }), num({ check: 'gte', value: -180 }, { check: 'lte', value: 180 })] }),
      },
    },
    tags: { type: 'array', element: str(min(1), max(24)), checks: [max(8)] },
    scores: { type: 'record', key: str(), value: num({ check: 'gte', value: 0 }, { check: 'lte', value: 100 }) },
    orders: {
      type: 'array',
      element: {
        type: 'object',
        shape: {
          sku: str({ check: 'startsWith', value: 'SKU-' }), qty: { type: 'int', checks: [{ check: 'gte', value: 1 }] },
          price: num({ check: 'gte', value: 0 }, { check: 'multipleOf', value: 0.01 }),
          status: { type: 'default', inner: { type: 'enum', values: ['new', 'paid', 'sent'] }, value: 'new' },
        },
      },
    },
    note: { type: 'nullable', inner: str(max(200)) },
    settings: { type: 'object', mode: 'strict', shape: { theme: { type: 'default', inner: str(), value: 'system' }, digest: { type: 'boolean' } } },
  },
}

const faults = [
  (r) => { r.id = -r.id }, (r) => { r.key = r.key.slice(1) }, (r) => { r.name = '   ' }, (r) => { r.email = r.email.replace('@', ' at ') },
  (r) => { r.role = 'guest' }, (r) => { r.active = 'yes' }, (r) => { r.website = 'not a url' }, (r) => { if (r.address) r.address.zip = '1234' },
  (r) => { delete r.address?.city }, (r) => { if (Array.isArray(r.tags)) r.tags.push('') }, (r) => { r.scores.extra = 101 }, (r) => { r.orders.push({ sku: 'X-1', qty: 1.5, price: 0.005 }) },
  (r) => { r.note = 7 }, (r) => { r.settings.colour = 'red' }, (r) => { r.address = null }, (r) => { r.tags = 'none' },
]

/** `count` account records; one in ten has one or two faults. */
export function records(seed, count) {
  const { random, below, pick, hex, many } = source(seed)
  const price = () => below(100000) / 100
  return many(count, (i) => {
    const [a, b] = [pick(plain), pick(plain)]
    const record = {
      id: i + 1, key: `${hex(8)}-${hex(4)}-4${hex(3)}-a${hex(3)}-${hex(12)}`, name: ` ${pick(words)} ${pick(words)}`, email: `${a}.${b}${below(1000)}@${pick(plain)}.example`,
      role: pick(['owner', 'admin', 'editor', 'viewer']), active: random() < 0.7,
      address: { street: `${below(400)} ${pick(words)} st`, city: pick(words), zip: String(10000 + below(90000)) },
      tags: many(below(5), () => pick(words)), scores: Object.fromEntries(many(below(4), () => [pick(plain), below(1001) / 10])),
      orders: many(below(4), () => ({ sku: `SKU-${below(10000)}`, qty: 1 + below(9), price: price(), ...(random() < 0.6 ? { status: pick(['new', 'paid', 'sent']) } : {}) })),
      note: random() < 0.5 ? null : `${a} ${pick(words)} ${b}`, settings: { digest: random() < 0.5, ...(random() < 0.5 ? { theme: 'dark' } : {}) },
    }
    if (random() < 0.4) record.website = `https://${a}.example/${b}?page=${below(50)}`
    if (random() < 0.5) record.address.geo = [below(18000) / 100 - 90, below(36000) / 100 - 180]
    if (i % 10 === 9) for (let n = 1 + below(2); n > 0; n--) pick(faults)(record)
    return record
  })
}

const literal = (value) => ({ type: 'literal', values: [value] })
const shape = (kind, fields) => ({ type: 'object', shape: { kind: literal(kind), ...fields } })
const point = { type: 'tuple', items: [num(), num()] }

// `figure` is a plain union, so every option before the matching one is parsed and fails. `payload`
// is the recursive JSON value of Zod's own `json()`.
export const eventSchema = {
  type: 'discriminatedUnion',
  discriminator: 'type',
  options: [
    { type: 'object', shape: { type: literal('draw'), figure: { type: 'ref', name: 'figure' }, layer: { type: 'union', options: [{ type: 'int' }, str(min(1)), { type: 'null' }] } } },
    { type: 'object', shape: { type: literal('group'), figures: { type: 'array', element: { type: 'ref', name: 'figure' } }, locked: optional({ type: 'boolean' }) } },
    { type: 'object', shape: { type: { type: 'literal', values: ['sync', 'push'] }, payload: { type: 'ref', name: 'json' } } },
    { type: 'object', shape: { type: literal('move'), by: { type: 'union', options: [point, { type: 'object', shape: { dx: num(), dy: num() } }] }, target: { type: 'union', options: [{ type: 'uuid' }, { type: 'int' }] } } },
    {
      type: 'intersection',
      left: { type: 'object', shape: { type: literal('share'), to: { type: 'union', options: [{ type: 'email' }, str({ check: 'startsWith', value: '#' })] } } },
      right: { type: 'object', shape: { access: { type: 'enum', values: ['read', 'write'] }, until: { type: 'nullable', inner: num() } } },
    },
  ],
}
// An intersection has no discriminator values of its own, so the shared event sits beside the union.
const shared = eventSchema.options.pop()
export const eventsSchema = { type: 'union', options: [eventSchema, shared] }

export const eventDefs = {
  figure: {
    type: 'union',
    options: [
      shape('circle', { centre: point, r: num({ check: 'gt', value: 0 }) }), shape('rect', { from: point, to: point, fill: optional(str()) }),
      shape('line', { points: { type: 'array', element: point, checks: [min(2)] } }), shape('text', { at: point, text: str(max(80)), size: { type: 'default', inner: num(), value: 12 } }),
      shape('set', { items: { type: 'array', element: { type: 'ref', name: 'figure' } } }),
    ],
  },
  json: {
    type: 'union',
    options: [str(), num(), { type: 'boolean' }, { type: 'null' }, { type: 'array', element: { type: 'ref', name: 'json' } }, { type: 'record', key: str(), value: { type: 'ref', name: 'json' } }],
  },
}

/** `count` events; one in ten is wrong somewhere inside a union. */
export function events(seed, count) {
  const { random, below, pick, hex, many } = source(seed)
  const at = () => [below(2000) - 1000, below(2000) / 2]
  const figure = (depth) => {
    const kind = pick(depth > 0 ? ['circle', 'rect', 'line', 'text', 'set'] : ['circle', 'rect', 'line', 'text'])
    if (kind === 'circle') return { kind, centre: at(), r: 1 + below(50) }
    if (kind === 'rect') return { kind, from: at(), to: at(), ...(random() < 0.5 ? { fill: pick(words) } : {}) }
    if (kind === 'line') return { kind, points: many(2 + below(4), at) }
    if (kind === 'text') return { kind, at: at(), text: `${pick(words)} ${pick(words)}`, ...(random() < 0.5 ? { size: 8 + below(20) } : {}) }
    return { kind, items: many(1 + below(3), () => figure(depth - 1)) }
  }
  const json = (depth) => {
    const kind = below(depth > 0 ? 7 : 4)
    if (kind === 0) return pick(words)
    if (kind === 1) return below(10000) / 8
    if (kind === 2) return random() < 0.5
    if (kind === 3) return null
    if (kind === 4) return many(below(4), () => json(depth - 1))
    return Object.fromEntries(many(1 + below(4), () => [pick(plain), json(depth - 1)]))
  }
  const wrong = [
    (e) => { e.type = 'unknown' }, (e) => { delete e.type },
    (e) => { if (e.figure) e.figure.kind = 'blob'; else e.type = 7 },
    (e) => { if (e.figures?.length) e.figures[0].kind = 'circle'; else e.layer = '' },
    (e) => { if (e.by) e.by = [1]; else if (e.to) e.to = 'nobody'; else e.figure = null },
  ]
  return many(count, (i) => {
    const type = pick(['draw', 'draw', 'group', 'sync', 'push', 'move', 'share'])
    const event = { type }
    if (type === 'draw') Object.assign(event, { figure: figure(2), layer: pick([below(9), pick(words), null]) })
    else if (type === 'group') event.figures = many(1 + below(4), () => figure(1))
    else if (type === 'move') Object.assign(event, { by: random() < 0.5 ? at() : { dx: below(9), dy: below(9) }, target: random() < 0.5 ? below(1000) : `${hex(8)}-${hex(4)}-4${hex(3)}-a${hex(3)}-${hex(12)}` })
    else if (type === 'share') Object.assign(event, { to: random() < 0.5 ? `#${pick(plain)}` : `${pick(plain)}@${pick(plain)}.example`, access: pick(['read', 'write']), until: random() < 0.5 ? null : below(100000) })
    else event.payload = json(3)
    if (i % 10 === 9) pick(wrong)(event)
    return event
  })
}
