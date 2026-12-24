import RBush from '../../node_modules/rbush/matrix-entry.mjs'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (hash, value) => (Math.imul(hash, 31) + value) | 0

export function run(input) {
  const next = mulberry32(input.seed)
  const int = (n) => Math.floor(next() * n)
  let id = 0
  const box = (size) => {
    const minX = next() * input.world + input.salt
    const minY = next() * input.world + input.salt
    return { minX, minY, maxX: minX + next() * size, maxY: minY + next() * size, id: id++ }
  }
  const tree = new RBush(input.maxEntries)
  const live = []
  const out = []
  for (const size of input.loads) {
    const items = []
    for (let i = 0; i < size; i++) items.push(box(input.size))
    for (const item of items) live.push(item)
    tree.load(items)
  }
  let hits = 0
  let hash = 0
  let collisions = 0
  for (let round = 0; round < input.rounds; round++) {
    for (let i = 0; i < input.inserts; i++) {
      const item = box(input.size)
      live.push(item)
      tree.insert(item)
    }
    for (let i = 0; i < input.removes && live.length > 0; i++) {
      const index = int(live.length)
      const item = live[index]
      live[index] = live[live.length - 1]
      live.pop()
      tree.remove(item)
    }
    for (let i = 0; i < input.searches; i++) {
      const found = tree.search(box(input.query))
      hits += found.length
      for (const item of found) hash = mix(hash, item.id)
    }
    for (let i = 0; i < input.collides; i++) if (tree.collides(box(input.query))) collisions++
    if (input.detail) out.push([hits, hash, collisions])
  }
  const all = tree.all()
  let order = 0
  for (const item of all) order = mix(order, item.id)
  const root = tree.toJSON()
  out.push([hits, hash, collisions, all.length, order, root.height, root.minX, root.minY, root.maxX, root.maxY])
  if (input.detail) {
    const visit = (node) => {
      out.push([node.height, node.leaf, node.children.length, node.minX, node.minY, node.maxX, node.maxY])
      if (!node.leaf) for (const child of node.children) visit(child)
    }
    visit(root)
  }
  return out
}
