// core/collision, core/geometry and core/layout.
open Model

let collides = (a: layoutItem, b: layoutItem) =>
  a.i !== b.i &&
  !(a.x +. a.w <= b.x) &&
  !(a.x >= b.x +. b.w) &&
  !(a.y +. a.h <= b.y) &&
  !(a.y >= b.y +. b.h)

let firstCollision = (layout: layout, item) => layout->Array.find(other => collides(other, item))
let allCollisions = (layout: layout, item) => layout->Array.filter(other => collides(other, item))

// The direction in which a layout is compacted, and the one across it.
type axis = {
  isVertical: bool,
  pos: layoutItem => float,
  setPos: (layoutItem, float) => unit,
  size: layoutItem => float,
  cross: layoutItem => float,
  crossSize: layoutItem => float,
  compare: (layoutItem, layoutItem) => float,
}
let vertical = {
  isVertical: true,
  pos: item => item.y,
  setPos: (item, y) => item.y = y,
  size: item => item.h,
  cross: item => item.x,
  crossSize: item => item.w,
  compare: (a, b) => a.y !== b.y ? a.y -. b.y : a.x -. b.x,
}
let horizontal = {
  isVertical: false,
  pos: item => item.x,
  setPos: (item, x) => item.x = x,
  size: item => item.w,
  cross: item => item.y,
  crossSize: item => item.h,
  compare: (a, b) => a.x !== b.x ? a.x -. b.x : a.y -. b.y,
}

let bottom = (layout: layout) => {
  let max = ref(0.)
  layout->Array.forEach(item =>
    if item.y +. item.h > max.contents {
      max := item.y +. item.h
    }
  )
  max.contents
}
let statics = (layout: layout) => layout->Array.filter(item => item.static)
let cloneItem = (item: layoutItem) => {...item, i: item.i}
let clone = (layout: layout) => layout->Array.map(cloneItem)
let findById = (layout: layout, id) => layout->Array.find(item => item.i === id)

// The layout with a changed copy of an item, and that copy.
let withLayoutItem = (layout: layout, id, change) =>
  findById(layout, id)->Option.map(found => {
    let item = cloneItem(found)
    change(item)
    (layout->Array.map(other => other.i === item.i ? item : other), item)
  })

// Replaces geometry that is not a number, and `y: Infinity` by the rows below the layout. Returns
// the layout itself when there is nothing to replace.
let normalize = (layout: layout, ~appendAtBottom=true) => {
  let output = ref(None)
  let edited = () =>
    switch output.contents {
    | Some(copy) => copy
    | None =>
      let copy = layout->Array.copy
      output := Some(copy)
      copy
    }
  let bottom = ref(0.)
  let append = ref(false)
  let finite = (value, fallback) => Float.isFinite(value) ? value : fallback
  layout->Array.forEachWithIndex((item, index) => {
    let x = finite(item.x, 0.)
    let y = Float.isFinite(item.y) || item.y === infinity ? item.y : 0.
    let w = finite(item.w, 1.)
    let h = finite(item.h, 1.)
    if y === infinity {
      append := true
    } else {
      bottom := Math.max(bottom.contents, y +. h)
    }
    if !(x === item.x && y === item.y && w === item.w && h === item.h) {
      edited()->Array.setUnsafe(index, {...item, x, y, w, h})
    }
  })
  if append.contents && appendAtBottom {
    let copy = edited()
    copy->Array.forEachWithIndex((item, index) =>
      if item.y === infinity {
        copy->Array.setUnsafe(index, {...item, y: bottom.contents})
        bottom := bottom.contents +. item.h
      }
    )
  }
  output.contents->Option.getOr(layout)
}
let normalizeInPlace = (layout: layout, ~appendAtBottom) => {
  let normalized = normalize(layout, ~appendAtBottom)
  if normalized !== layout {
    layout->Array.forEachWithIndex((item, index) => {
      let from = normalized->Array.getUnsafe(index)
      if from !== item {
        item.x = from.x
        item.y = from.y
        item.w = from.w
        item.h = from.h
      }
    })
  }
}

@val @scope("Number") external isInteger: float => bool = "isInteger"

// `y + steps`, rounded as if the rows had been added one at a time.
let advanceRows = (y, steps) =>
  if isInteger(y) || !Float.isFinite(steps) {
    y +. steps
  } else {
    let y = ref(y)
    let steps = ref(steps)
    let result = ref(None)
    if y.contents < 0. {
      let advance = Math.min(steps.contents, Math.ceil(-.y.contents))
      y := y.contents +. advance
      steps := steps.contents -. advance
    }
    while result.contents === None && steps.contents > 0. {
      if isInteger(y.contents) {
        result := Some(y.contents +. steps.contents)
      } else {
        let boundary =
          y.contents < 1. ? 1. : Math.pow(2., ~exp=Math.floor(Math.log2(y.contents)) +. 1.)
        let withinRange = Math.min(steps.contents, Math.ceil(boundary -. y.contents) -. 1.)
        if withinRange > 0. {
          y := y.contents +. withinRange
          steps := steps.contents -. withinRange
        }
        if steps.contents > 0. {
          y := y.contents +. 1.
          steps := steps.contents -. 1.
        }
      }
    }
    result.contents->Option.getOr(y.contents)
  }

type blocker = {item: layoutItem, order: int}

// Moves a static item down until it is free of the items before it.
let correctStatic = (item: layoutItem, colliders: layout) => {
  let blockers = []
  colliders->Array.forEachWithIndex((other, order) =>
    if other.i !== item.i && !(other.x +. other.w <= item.x || other.x >= item.x +. item.w) {
      blockers->Array.push({item: other, order})
    }
  )
  blockers->Array.sort((a, b) => a.item.y -. b.item.y)
  let active = []
  let next = ref(0)
  let settled = ref(false)
  while !settled.contents {
    while (
      next.contents < blockers->Array.length &&
        !(item.y +. item.h <= (blockers->Array.getUnsafe(next.contents)).item.y)
    ) {
      let blocker = blockers->Array.getUnsafe(next.contents)
      let low = ref(0)
      let high = ref(active->Array.length)
      while low.contents < high.contents {
        let mid = (low.contents + high.contents) / 2
        if (active->Array.getUnsafe(mid)).order < blocker.order {
          low := mid + 1
        } else {
          high := mid
        }
      }
      active->Array.splice(~start=low.contents, ~remove=0, ~insert=[blocker])
      next := next.contents + 1
    }
    let passed = () =>
      switch active[0] {
      | Some({item: first}) => item.y >= first.y +. first.h
      | None => false
      }
    while passed() {
      active->Array.shift->ignore
    }
    switch active[0] {
    | None => settled := true
    | Some({item: first}) =>
      item.y = advanceRows(item.y, Math.max(1., Math.ceil(first.y +. first.h -. item.y)))
    }
  }
}

let correctBounds = (layout: layout, ~cols) => {
  normalizeInPlace(layout, ~appendAtBottom=false)
  let collidesWith = statics(layout)
  layout->Array.forEach(item => {
    if item.x +. item.w > cols {
      item.x = cols -. item.w
    }
    if item.x < 0. {
      item.x = 0.
      item.w = cols
    }
    if item.y === infinity {
      item.y = bottom(collidesWith->Array.filter(other => Float.isFinite(other.y)))
    }
    if item.static {
      correctStatic(item, collidesWith)
    } else {
      collidesWith->Array.push(item)
    }
  })
  layout
}
