// Entry of the ReScript port: the seeded program of libraries/rbush/reference.mjs. The input
// record is the corpus object itself (no conversion). The result is a JS array of rows.

type input = {
  seed: int,
  salt: float,
  maxEntries: int,
  world: float,
  size: float,
  loads: array<int>,
  rounds: int,
  inserts: int,
  removes: int,
  searches: int,
  collides: int,
  query: float,
  detail: bool,
}

/** A cell of a result row: a number or a boolean. */
type cell
external cell: 'a => cell = "%identity"

/** A seeded generator of [0, 1). `Math.Int.imul` and `+` on `int` wrap to 32 bits. */
let mulberry32 = seed => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(
      Int.bitwiseXor(s, Int.shiftRightUnsigned(s, 15)),
      Int.bitwiseOr(1, s),
    )
    let t = Int.bitwiseXor(
      t + Math.Int.imul(Int.bitwiseXor(t, Int.shiftRightUnsigned(t, 7)), Int.bitwiseOr(61, t)),
      t,
    )
    let r = Int.bitwiseXor(t, Int.shiftRightUnsigned(t, 14))
    // the unsigned reading of r
    (r < 0 ? Int.toFloat(r) +. 4294967296. : Int.toFloat(r)) /. 4294967296.
  }
}

let mix = (hash, value) => Math.Int.imul(hash, 31) + value

let run = (input: input) => {
  let next = mulberry32(input.seed)
  let id = ref(0)
  let box = (size): RBush.item => {
    let minX = next() *. input.world +. input.salt
    let minY = next() *. input.world +. input.salt
    let maxX = minX +. next() *. size
    let maxY = minY +. next() *. size
    let itemId = id.contents
    id := itemId + 1
    {minX, minY, maxX, maxY, id: itemId}
  }
  let tree = RBush.make(input.maxEntries)
  let live = []
  let out = []

  input.loads->Array.forEach(size => {
    let items = []
    for _ in 1 to size {
      items->Array.push(box(input.size))
    }
    items->Array.forEach(item => live->Array.push(item))
    tree->RBush.load(items)
  })

  let hits = ref(0)
  let hash = ref(0)
  let collisions = ref(0)
  for _ in 1 to input.rounds {
    for _ in 1 to input.inserts {
      let item = box(input.size)
      live->Array.push(item)
      tree->RBush.insert(item)
    }
    let removed = ref(0)
    while removed.contents < input.removes && Array.length(live) > 0 {
      let length = Array.length(live)
      let index = Math.Int.floor(next() *. Int.toFloat(length))
      let item = live->Array.getUnsafe(index)
      live->Array.setUnsafe(index, live->Array.getUnsafe(length - 1))
      live->Array.pop->ignore
      tree->RBush.remove(item)
      removed := removed.contents + 1
    }
    for _ in 1 to input.searches {
      let found = tree->RBush.search((box(input.query) :> RBush.box))
      hits := hits.contents + Array.length(found)
      found->Array.forEach(item => hash := mix(hash.contents, item.id))
    }
    for _ in 1 to input.collides {
      if tree->RBush.collides((box(input.query) :> RBush.box)) {
        collisions := collisions.contents + 1
      }
    }
    if input.detail {
      out->Array.push([cell(hits.contents), cell(hash.contents), cell(collisions.contents)])
    }
  }

  let all = tree->RBush.all
  let order = ref(0)
  all->Array.forEach(item => order := mix(order.contents, item.id))
  let root = tree.data
  out->Array.push([
    cell(hits.contents),
    cell(hash.contents),
    cell(collisions.contents),
    cell(Array.length(all)),
    cell(order.contents),
    cell(root.height),
    cell(root.minX),
    cell(root.minY),
    cell(root.maxX),
    cell(root.maxY),
  ])
  if input.detail {
    let rec visit = (node: RBush.node) => {
      let leaf = switch node.children {
      | Items(_) => true
      | Nodes(_) => false
      }
      out->Array.push([
        cell(node.height),
        cell(leaf),
        cell(RBush.childCount(node)),
        cell(node.minX),
        cell(node.minY),
        cell(node.maxX),
        cell(node.maxY),
      ])
      switch node.children {
      | Nodes(nodes) => nodes->Array.forEach(visit)
      | Items(_) => ()
      }
    }
    visit(root)
  }
  out
}
