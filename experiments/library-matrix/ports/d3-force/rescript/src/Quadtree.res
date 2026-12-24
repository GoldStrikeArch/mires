// The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (`addAll`, `add`),
// cover.js, quad.js, visit.js and visitAfter.js.

/** A simulation node. `index`, `vx` and `vy` are set when the simulation takes the node. */
type node = {
  mutable index: int,
  mutable x: float,
  mutable y: float,
  mutable vx: float,
  mutable vy: float,
}

/** A node of the tree. d3 makes a leaf an object and an internal node an array of four, and the
forces annotate both: many-body writes `x`, `y` and `value`, collide writes `r`. */
type rec quad =
  | Leaf({
      data: node,
      mutable next: option<quad>,
      mutable x: float,
      mutable y: float,
      mutable value: float,
      mutable r: float,
    })
  | Internal({
      children: array<option<quad>>,
      mutable x: float,
      mutable y: float,
      mutable value: float,
      mutable r: float,
    })

type t = {
  getX: node => float,
  getY: node => float,
  mutable x0: float,
  mutable y0: float,
  mutable x1: float,
  mutable y1: float,
  mutable root: option<quad>,
}

/** quad.js: a tree node and its bounds, on the stack of a traversal. */
type frame = {node: quad, x0: float, y0: float, x1: float, y1: float}

let internal = children => Internal({children, x: 0., y: 0., value: 0., r: 0.})
let empty = () => [None, None, None, None]

/** `bottom << 1 | right` */
let quadrant = (right, bottom) => (bottom ? 2 : 0) + (right ? 1 : 0)

let cover = (tree: t, x, y) =>
  if !(Float.isNaN(x) || Float.isNaN(y)) {
    let x0 = ref(tree.x0)
    let y0 = ref(tree.y0)
    let x1 = ref(tree.x1)
    let y1 = ref(tree.y1)
    if Float.isNaN(x0.contents) {
      // Integer extents, so that doubling them later is exact.
      x0 := Math.floor(x)
      x1 := x0.contents +. 1.
      y0 := Math.floor(y)
      y1 := y0.contents +. 1.
    } else {
      let extent = x1.contents -. x0.contents
      let z = ref(extent == 0. ? 1. : extent)
      let node = ref(tree.root)
      while x0.contents > x || x >= x1.contents || y0.contents > y || y >= y1.contents {
        let i = quadrant(x < x0.contents, y < y0.contents)
        let children = empty()
        children->Array.setUnsafe(i, node.contents)
        node := Some(internal(children))
        z := z.contents *. 2.
        switch i {
        | 0 =>
          x1 := x0.contents +. z.contents
          y1 := y0.contents +. z.contents
        | 1 =>
          x0 := x1.contents -. z.contents
          y1 := y0.contents +. z.contents
        | 2 =>
          x1 := x0.contents +. z.contents
          y0 := y1.contents -. z.contents
        | _ =>
          x0 := x1.contents -. z.contents
          y0 := y1.contents -. z.contents
        }
      }
      switch tree.root {
      | Some(Internal(_)) => tree.root = node.contents
      | _ => ()
      }
    }
    tree.x0 = x0.contents
    tree.y0 = y0.contents
    tree.x1 = x1.contents
    tree.y1 = y1.contents
  }

let leaf = (data, next) => Leaf({data, next, x: 0., y: 0., value: 0., r: 0.})

/** `parent ? parent[i] = quad : tree._root = quad` */
let place = (tree: t, parent, i, quad) =>
  switch parent {
  | Some(children) => children->Array.setUnsafe(i, Some(quad))
  | None => tree.root = Some(quad)
  }

let add = (tree: t, x, y, d) =>
  if !(Float.isNaN(x) || Float.isNaN(y)) {
    let x0 = ref(tree.x0)
    let y0 = ref(tree.y0)
    let x1 = ref(tree.x1)
    let y1 = ref(tree.y1)
    let node = ref(tree.root)
    let parent = ref(None)
    let i = ref(0)

    // Find the existing leaf for the new point, or its empty place.
    let searching = ref(true)
    while searching.contents {
      switch node.contents {
      | Some(Internal({children})) =>
        let xm = (x0.contents +. x1.contents) /. 2.
        let right = x >= xm
        if right {
          x0 := xm
        } else {
          x1 := xm
        }
        let ym = (y0.contents +. y1.contents) /. 2.
        let bottom = y >= ym
        if bottom {
          y0 := ym
        } else {
          y1 := ym
        }
        i := quadrant(right, bottom)
        parent := Some(children)
        node := children->Array.getUnsafe(i.contents)
      | _ => searching := false
      }
    }

    switch node.contents {
    | None => place(tree, parent.contents, i.contents, leaf(d, None))
    | Some(Internal(_)) => ()
    | Some(Leaf({data}) as old) =>
      let xp = tree.getX(data)
      let yp = tree.getY(data)
      if x == xp && y == yp {
        // Exactly coincident with the existing point: chain the leaves.
        place(tree, parent.contents, i.contents, leaf(d, Some(old)))
      } else {
        // Otherwise, split the leaf until the old and new point are separated.
        let splitting = ref(true)
        while splitting.contents {
          let children = empty()
          place(tree, parent.contents, i.contents, internal(children))
          parent := Some(children)
          let xm = (x0.contents +. x1.contents) /. 2.
          let right = x >= xm
          if right {
            x0 := xm
          } else {
            x1 := xm
          }
          let ym = (y0.contents +. y1.contents) /. 2.
          let bottom = y >= ym
          if bottom {
            y0 := ym
          } else {
            y1 := ym
          }
          i := quadrant(right, bottom)
          let j = quadrant(xp >= xm, yp >= ym)
          if i.contents != j {
            children->Array.setUnsafe(j, Some(old))
            children->Array.setUnsafe(i.contents, Some(leaf(d, None)))
            splitting := false
          }
        }
      }
    }
  }

@get_index external unsafeGet: (Float64Array.t, int) => float = ""

let addAll = (tree: t, data) => {
  let n = data->Array.length
  let xz = Float64Array.fromLength(n)
  let yz = Float64Array.fromLength(n)
  let x0 = ref(infinity)
  let y0 = ref(infinity)
  let x1 = ref(neg_infinity)
  let y1 = ref(neg_infinity)

  // Compute the points and their extent.
  for i in 0 to n - 1 {
    let d = data->Array.getUnsafe(i)
    let x = tree.getX(d)
    let y = tree.getY(d)
    if Float.isNaN(x) || Float.isNaN(y) {
      xz->TypedArray.set(i, nan)
    } else {
      xz->TypedArray.set(i, x)
      yz->TypedArray.set(i, y)
      if x < x0.contents {
        x0 := x
      }
      if x > x1.contents {
        x1 := x
      }
      if y < y0.contents {
        y0 := y
      }
      if y > y1.contents {
        y1 := y
      }
    }
  }

  // Expand the tree to cover the new points, then add them.
  if !(x0.contents > x1.contents || y0.contents > y1.contents) {
    cover(tree, x0.contents, y0.contents)
    cover(tree, x1.contents, y1.contents)
    for i in 0 to n - 1 {
      add(tree, xz->unsafeGet(i), yz->unsafeGet(i), data->Array.getUnsafe(i))
    }
  }
}

let quadtree = (nodes, getX, getY) => {
  let tree = {getX, getY, x0: nan, y0: nan, x1: nan, y1: nan, root: None}
  tree->addAll(nodes)
  tree
}

let pushChild = (quads, child, x0, y0, x1, y1) =>
  switch child {
  | Some(node) => quads->Array.push({node, x0, y0, x1, y1})
  | None => ()
  }

/** Pre-order on an explicit stack; `callback` returns true to skip the children. */
let visit = (tree: t, callback) => {
  let quads = []
  quads->pushChild(tree.root, tree.x0, tree.y0, tree.x1, tree.y1)
  let visiting = ref(true)
  while visiting.contents {
    switch quads->Array.pop {
    | None => visiting := false
    | Some({node, x0, y0, x1, y1}) =>
      if !callback(node, x0, y0, x1, y1) {
        switch node {
        | Internal({children}) =>
          let xm = (x0 +. x1) /. 2.
          let ym = (y0 +. y1) /. 2.
          quads->pushChild(children->Array.getUnsafe(3), xm, ym, x1, y1)
          quads->pushChild(children->Array.getUnsafe(2), x0, ym, xm, y1)
          quads->pushChild(children->Array.getUnsafe(1), xm, y0, x1, ym)
          quads->pushChild(children->Array.getUnsafe(0), x0, y0, xm, ym)
        | Leaf(_) => ()
        }
      }
    }
  }
}

/** Post-order: the reverse of the order in which a stack walk meets the nodes. */
let visitAfter = (tree: t, callback) => {
  let quads = []
  let next = []
  quads->pushChild(tree.root, tree.x0, tree.y0, tree.x1, tree.y1)
  let visiting = ref(true)
  while visiting.contents {
    switch quads->Array.pop {
    | None => visiting := false
    | Some({node, x0, y0, x1, y1} as q) =>
      switch node {
      | Internal({children}) =>
        let xm = (x0 +. x1) /. 2.
        let ym = (y0 +. y1) /. 2.
        quads->pushChild(children->Array.getUnsafe(0), x0, y0, xm, ym)
        quads->pushChild(children->Array.getUnsafe(1), xm, y0, x1, ym)
        quads->pushChild(children->Array.getUnsafe(2), x0, ym, xm, y1)
        quads->pushChild(children->Array.getUnsafe(3), xm, ym, x1, y1)
      | Leaf(_) => ()
      }
      next->Array.push(q)
    }
  }
  visiting := true
  while visiting.contents {
    switch next->Array.pop {
    | None => visiting := false
    | Some({node, x0, y0, x1, y1}) => callback(node, x0, y0, x1, y1)
    }
  }
}
