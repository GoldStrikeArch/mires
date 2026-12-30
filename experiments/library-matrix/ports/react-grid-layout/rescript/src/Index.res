// The user of program.mjs: random drags, resizes and edits through DOM events.
open Model
open Dashboard
open Random

@val @scope("document") external createElement: string => Dom.element = "createElement"
@send external appendChild: (Dom.element, Dom.element) => unit = "appendChild"
@send external removeNode: Dom.element => unit = "remove"
@send external querySelectorAll: (Dom.element, string) => array<Dom.element> = "querySelectorAll"
@get external innerHTML: Dom.element => string = "innerHTML"
@get external childElementCount: Dom.element => int = "childElementCount"
@get external children: Dom.element => array<Dom.element> = "children"
@get external firstElementChild: Dom.element => Dom.element = "firstElementChild"
@get external lastElementChild: Dom.element => Dom.element = "lastElementChild"
@get @scope("style") external cssText: Dom.element => string = "cssText"
@set @scope("style") external setCssText: (Dom.element, string) => unit = "cssText"
@get @scope("style") external height: Dom.element => string = "height"
type mouseInit = {
  bubbles: bool,
  cancelable: bool,
  button: int,
  clientX: float,
  clientY: float,
}
type keyInit = {bubbles: bool, cancelable: bool, key: string}
type event
@new external mouseEvent: (string, mouseInit) => event = "MouseEvent"
@new external keyboardEvent: (string, keyInit) => event = "KeyboardEvent"
@send external dispatchEvent: (Dom.element, event) => bool = "dispatchEvent"
@module("react-dom") external flushSync: (unit => unit) => unit = "flushSync"

type input = {
  seed: int,
  salt: int,
  tiles: int,
  columns: array<int>,
  width: int,
  rowHeight: float,
  margin: (float, float),
  padding: Null.t<(float, float)>,
  height: Null.t<int>,
  compactors: array<string>,
  constraints: string,
  step: float,
  strategy: string,
  rtl: bool,
  bounded: bool,
  scroll: bool,
  handles: int,
  statics: int,
  variety: int,
  wild: bool,
  fractions: bool,
  prefix: string,
  ticks: int,
  reach: int,
  steps: int,
  script: array<string>,
  stride: int,
  detail: bool,
}
type entry
external row: ((string, int, int, int, string, int, int, int, int, int)) => entry = "%identity"
external html: string => entry = "%identity"
external error: ((string, string)) => entry = "%identity"

let titles = [
  "Revenue",
  "Größe",
  "売上",
  "Traffic 📈",
  "Обзор",
  "Errors & <alerts>",
  "Latency",
  "Café",
]
let keys = ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"]
let allHandles = [SE, SW, NE, NW, S, N, E, W]

// Grid units are whole numbers or quarters.
let hashCell = (hash, x, y, w, h) =>
  hash
  ->mix(Float.toInt(x *. 4.))
  ->mix(Float.toInt(y *. 4.))
  ->mix(Float.toInt(w *. 4.))
  ->mix(Float.toInt(h *. 4.))
let hashItem = (hash, item: option<layoutItem>) =>
  switch item {
  | Some({x, y, w, h}) => hashCell(hash, x, y, w, h)
  | None => mix(hash, -1)
  }
let hashPlaceholder = (hash, placeholder: option<placeholder>) =>
  switch placeholder {
  | Some({x, y, w, h}) => hashCell(hash, x, y, w, h)
  | None => mix(hash, -1)
  }
let hashLayout = (hash, layout: layout) =>
  layout->Array.reduce(hash, (hash, item) =>
    hash
    ->hashString(item.i)
    ->hashItem(Some(item))
    ->mix((item.static ? 2 : 0) + (item.moved ? 1 : 0))
  )

let makeCompactor = name =>
  if name === "default" {
    None
  } else {
    let mode = name->String.split("-")
    let compactType = switch mode[0] {
    | Some("vertical") => Vertical
    | Some("horizontal") => Horizontal
    | _ => Free
    }
    let allowOverlap = mode[1] === Some("overlap")
    let preventCollision = mode[1] === Some("fixed")
    Some(Compaction.compactorFor(compactType, ~allowOverlap, ~preventCollision))
  }
let makeConstraints = (name, step) =>
  switch name {
  | "snap" => [...Constraints.default, Constraints.snapToGrid(step, 1.)]
  | "aspect" => [Constraints.gridBounds, Constraints.minMaxSize, Constraints.aspectRatio(4. /. 3.)]
  | "container" => [Constraints.containerBounds, Constraints.minMaxSize]
  | _ => Constraints.default
  }
// Counts how often an item is styled: once per item render and once per painted pointer move.
let countingStrategy = (name, log): Positions.strategy => {
  let base = switch name {
  | "absolute" => Positions.absoluteStrategy
  | "scaled" => Positions.scaledStrategy(0.5)
  | _ => Positions.transformStrategy
  }
  {
    ...base,
    calcStyle: rect => {
      log.styled = log.styled + 1
      base.calcStyle(rect)
    },
  }
}

let play = (input: input, constraints) => {
  let random = mulberry32(input.seed)
  let int = n => Float.toInt(Math.floor(random() *. Int.toFloat(n)))
  let content = mulberry32(input.seed + input.salt)
  let pick = n => Float.toInt(Math.floor(content() *. Int.toFloat(n)))
  let float = n => Int.toFloat(pick(n))

  let makeItem = (i, cols, rows) => {
    let w = Math.Int.min(cols, 1 + pick(4))
    let x = float(cols - w + 1)
    let y = float(rows)
    let h = 1. +. float(3)
    let static = pick(100) < input.statics
    let item = {...newItem(i, ~x, ~y, ~w=Int.toFloat(w), ~h), static}
    let item = if pick(100) < input.variety {
      switch pick(8) {
      | 0 => {...item, minW: Some(2.), maxW: Some(5.)}
      | 1 => {...item, minH: Some(2.), maxH: Some(4.)}
      | 2 => {...item, isDraggable: Some(false)}
      | 3 => {...item, isResizable: Some(false)}
      | 4 => {...item, resizeHandles: Some([E, SW])}
      | 5 => {...item, constraints: Some([Constraints.snapToGrid(2., 1.)])}
      | 6 => {...item, isBounded: Some(false)}
      | _ => {...item, static: true, isDraggable: Some(true)}
      }
    } else {
      item
    }
    let item = if input.wild {
      switch pick(8) {
      | 0 => {...item, x: -3.}
      | 1 => {...item, w: Int.toFloat(cols + 4)}
      | 2 => {...item, y: infinity}
      | 3 => {...item, h: 0.}
      | 4 => {...item, x: nan, w: -.infinity}
      | 5 => {...item, minW: Some(6.), maxW: Some(3.)}
      | 6 => {...item, y: -2., maxH: Some(0.)}
      | _ => item
      }
    } else {
      item
    }
    if input.fractions {
      item.x = item.x +. float(4) /. 4.
      item.y = item.y +. float(4) /. 4.
      item.h = item.h +. float(4) /. 4.
    }
    item
  }
  let makeTile = n => {
    let title = `${titles->Array.getUnsafe(pick(titles->Array.length))} ${Int.toString(n)}`
    let text = `Value ${Int.toString(pick(1000))}`
    let red = Int.toString(pick(256))
    let green = Int.toString(pick(256))
    let blue = Int.toString(pick(256))
    let color = `rgb(${red}, ${green}, ${blue})`
    {id: `${input.prefix}${Int.toString(n)}`, title, text, color, grid: None}
  }
  // About as many rows as a full grid of these tiles has.
  let rowsFor = (count, cols) => 1 + count * 5 / cols
  let makeLayout = (tiles: array<tile>, cols) =>
    tiles->Array.map(tile => makeItem(tile.id, cols, rowsFor(tiles->Array.length, cols)))

  let nextTile = ref(input.tiles)
  let cols = ref(input.columns->Array.getUnsafe(0))
  let mode = ref(0)
  let hash = ref(0)
  let tiles = Array.fromInitializer(~length=input.tiles, makeTile)
  let log = {tiles: 0, styled: 0, changes: 0, events: 0}
  let listen = kind => (layout, before, after, placeholder, _) => {
    log.events = log.events + 1
    hash :=
      hash.contents
      ->mix(kind)
      ->mix(layout->Array.length)
      ->hashItem(before)
      ->hashItem(after)
      ->hashPlaceholder(placeholder)
  }
  let setup = {
    tiles,
    layout: makeLayout(tiles, cols.contents),
    cols: Int.toFloat(cols.contents),
    width: Int.toFloat(input.width),
    compactor: makeCompactor(input.compactors->Array.getUnsafe(0)),
    constraints,
    log,
    autoSize: input.height === Null.null,
    style: switch input.height {
    | Null => dict{"position": "relative"}
    | Value(height) => dict{"position": "relative", "height": `${Int.toString(height)}px`}
    },
    grid: {
      cols: 0.,
      rowHeight: input.rowHeight,
      margin: input.margin,
      containerPadding: input.padding,
      direction: input.rtl ? Rtl : Ltr,
    },
    drag: {bounded: input.bounded},
    resize: {handles: allHandles->Array.slice(~start=0, ~end=input.handles)},
    strategy: countingStrategy(input.strategy, log),
    onDragStart: listen(1),
    onDrag: listen(2),
    onDragStop: listen(3),
    onResizeStart: listen(4),
    onResize: listen(5),
    onResizeStop: listen(6),
  }

  let app = {React.current: None}
  let pulse: React.ref<update<int>> = {current: _ => ()}
  let host = createElement("div")
  let overflow = input.scroll ? "auto" : "visible"
  let scale = input.strategy === "scaled" ? "; transform: scale(0.5); transform-origin: 0px 0px" : ""
  host->setCssText(
    `position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: ${overflow}${scale}`,
  )
  Page.body->appendChild(host)
  let root = ReactDOM.Client.createRoot(host)
  let settle = () =>
    for _ in 1 to 2 {
      flushSync(() => pulse.current(n => n + 1))
    }
  let mouse = (target, name, x, y) =>
    flushSync(() =>
      target
      ->dispatchEvent(
        mouseEvent(name, {bubbles: true, cancelable: true, button: 0, clientX: x, clientY: y}),
      )
      ->ignore
    )
  let finish = () => {
    flushSync(() => root->ReactDOM.Client.Root.unmount())
    host->removeNode
  }
  let session = () => {
    flushSync(() =>
      root->ReactDOM.Client.Root.render(
        <>
          <Dashboard setup app />
          <Pulse pulse />
        </>,
      )
    )
    settle()
    let grid = host->firstElementChild
    let current = () => app.current->Option.getOrThrow

    // Presses at a point of `target`, moves the pointer in one general direction and releases it.
    let gesture = (tile, target, across, down) => {
      let rect = Page.rectOf(target)
      let x = ref(Math.round(rect.left +. rect.width *. across))
      let y = ref(Math.round(rect.top +. rect.height *. down))
      let vx = int(2 * input.reach + 1) - input.reach
      let vy = int(2 * input.reach + 1) - input.reach
      mouse(target, "mousedown", x.contents, y.contents)
      for _ in 1 to input.ticks {
        x := x.contents +. Int.toFloat(vx + int(9) - 4)
        y := y.contents +. Int.toFloat(vy + int(9) - 4)
        mouse(target, "mousemove", x.contents, y.contents)
        hash :=
          hash.contents->hashString(tile->cssText)->hashString(grid->lastElementChild->cssText)
      }
      mouse(target, "mouseup", x.contents, y.contents)
    }
    let randomTile = () => grid->children->Array.getUnsafe(int(grid->childElementCount))
    let randomHandle = tile => {
      let handles = tile->querySelectorAll(".react-resizable-handle")
      handles->Array.length === 0
        ? None
        : Some(handles->Array.getUnsafe(int(handles->Array.length)))
    }

    let out = []
    let look = op => {
      let {tiles, layout} = current()
      hash := hash.contents->hashLayout(layout)
      let items = grid->children
      let count = items->Array.length
      let n = ref(0)
      while n.contents < count {
        hash := hash.contents->hashString(items->Array.getUnsafe(n.contents)->cssText)
        n := n.contents + input.stride
      }
      out->Array.push(
        row((
          op,
          tiles->Array.length,
          layout->Array.length,
          count,
          grid->height,
          log.tiles,
          log.styled,
          log.changes,
          log.events,
          hash.contents,
        )),
      )
      if input.detail {
        out->Array.push(html(host->innerHTML))
      }
    }
    let edit = change => {
      flushSync(change)
      settle()
    }
    let step = op => {
      let {tiles, layout, setTiles, setLayout, setCols, setWidth, setCompactor} = current()
      let count = tiles->Array.length
      switch op {
      | "drag" if count > 0 =>
        let tile = randomTile()
        let across = random()
        let down = random()
        gesture(tile, tile->firstElementChild, across, down)
        settle()
      | "resize" if count > 0 =>
        let tile = randomTile()
        randomHandle(tile)->Option.forEach(handle => {
          gesture(tile, handle, 0.5, 0.5)
          settle()
        })
      | "key" if count > 0 =>
        randomHandle(randomTile())->Option.forEach(handle => {
          let key = keys->Array.getUnsafe(int(keys->Array.length))
          edit(() =>
            handle
            ->dispatchEvent(keyboardEvent("keydown", {bubbles: true, cancelable: true, key}))
            ->ignore
          )
        })
      | "add" =>
        let tile = makeTile(nextTile.contents)
        nextTile := nextTile.contents + 1
        let kind = int(3)
        let tile = if kind === 1 {
          let {x, y, w, h} = makeItem(tile.id, cols.contents, rowsFor(count, cols.contents))
          let grid = {x, y, w, h, minW: Some(1.), maxW: Some(6.), minH: None, maxH: Some(4.)}
          {...tile, grid: Some(grid)}
        } else {
          tile
        }
        edit(() => {
          setTiles(current => [...current, tile])
          if kind === 2 {
            setLayout(current => {
              let item = makeItem(tile.id, cols.contents, 1)
              [...current, {...item, x: 0., y: infinity}]
            })
          }
        })
      | "remove" if count > 0 =>
        let {id} = tiles->Array.getUnsafe(int(count))
        edit(() => setTiles(current => current->Array.filter(tile => tile.id !== id)))
      | "rename" if count > 0 =>
        let {id} = tiles->Array.getUnsafe(int(count))
        let text = `Value ${Int.toString(pick(1000))}`
        edit(() =>
          setTiles(current => current->Array.map(tile => tile.id === id ? {...tile, text} : tile))
        )
      | "static" if layout->Array.length > 0 =>
        let {i} = layout->Array.getUnsafe(int(layout->Array.length))
        edit(() =>
          setLayout(current =>
            current->Array.map(item => item.i === i ? {...item, static: !item.static} : item)
          )
        )
      | "load" =>
        edit(() => {
          let layout = makeLayout(tiles, cols.contents)
          setLayout(_ => layout)
        })
      | "cols" =>
        cols := input.columns->Array.getUnsafe(int(input.columns->Array.length))
        edit(() => setCols(_ => Int.toFloat(cols.contents)))
      | "width" =>
        let width = Int.toFloat(input.width - 40 * int(6))
        edit(() => setWidth(_ => width))
      | "compactor" =>
        mode := mod(mode.contents + 1, input.compactors->Array.length)
        let compactor = makeCompactor(input.compactors->Array.getUnsafe(mode.contents))
        edit(() => setCompactor(_ => compactor))
      | _ => ()
      }
    }

    look("mount")
    for n in 0 to input.steps - 1 {
      let op = input.script->Array.getUnsafe(mod(n, input.script->Array.length))
      step(op)
      look(op)
    }
    out
  }
  try {
    let out = session()
    finish()
    out
  } catch {
  | failure =>
    finish()
    throw(failure)
  }
}

let run = (input: input) =>
  switch makeConstraints(input.constraints, input.step) {
  | constraints => play(input, constraints)
  | exception Constraints.InvalidStep(message) => [error(("error", message))]
  }
