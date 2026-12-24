// The "variable" list of the TanStack Virtual documentation and its seeded user, after
// libraries/tanstack-virtual/reference.mjs.
let mulberry32 = (seed: int) => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(s ^^^ s >>> 15, 1 ||| s)
    let t = (t + Math.Int.imul(t ^^^ t >>> 7, 61 ||| t)) ^^^ t
    let bits = Int.toFloat(t ^^^ t >>> 14)
    (bits < 0. ? bits + 4294967296. : bits) / 4294967296.
  }
}

let mix = (hash, value) => Float.toInt(Int.toFloat(Math.Int.imul(hash, 31)) + value)

// These records keep the reference's attribute and style order, which the bindings' types do not.
type buttonProps = {@as("type") type_: string, onClick: unit => unit, children: React.element}
type listStyle = {height: string, width: string, overflow: string}
type listProps = {
  ref: React.ref<Nullable.t<Dom.element>>,
  className: string,
  style: listStyle,
  children: React.element,
}
type sizerStyle = {height: string, width: string, position: string}
type sizerProps = {style: sizerStyle, children: array<React.element>}
type rowStyle = {
  position: string,
  top: int,
  left: int,
  width: string,
  height: string,
  transform: string,
}
type rowProps = {className: string, style: rowStyle, children: string}
@module("react/jsx-runtime")
external jsxButton: (@as("button") _, buttonProps) => React.element = "jsx"
@module("react/jsx-runtime") external jsxList: (@as("div") _, listProps) => React.element = "jsx"
@module("react/jsx-runtime") external jsxSizer: (@as("div") _, sizerProps) => React.element = "jsx"
@module("react/jsx-runtime")
external jsxRow: (@as("div") _, rowProps, int) => React.element = "jsx"

let px = value => `${Float.toString(value)}px`

let keepScroll = (_, _, _) => false

module List = {
  @react.component
  let make = (
    ~sizes: array<float>,
    ~initialCount,
    ~chunk,
    ~height,
    ~overscan,
    ~handle: ref<option<Virtualizer.t>>,
  ) => {
    let parentRef = React.useRef(Nullable.null)
    let (count, setCount) = React.useState(() => initialCount)
    let virtualizer = UseVirtualizer.useVirtualizer({
      count,
      getScrollElement: () => parentRef.current->Nullable.toOption,
      estimateSize: index => sizes->Array.getUnsafe(index),
      overscan: Some(overscan),
      initialOffset: None,
      onChange: None,
    })
    virtualizer.shouldAdjustScrollPositionOnItemSizeChange = Some(keepScroll)
    handle := Some(virtualizer)
    <div className="app">
      {jsxButton({
        type_: "button",
        onClick: () => setCount(value => value + chunk),
        children: React.string("Load more"),
      })}
      {jsxList({
        ref: parentRef,
        className: "list",
        style: {height: px(height), width: "400px", overflow: "auto"},
        children: jsxSizer({
          style: {
            height: px(virtualizer->Virtualizer.getTotalSize),
            width: "100%",
            position: "relative",
          },
          children: virtualizer
          ->Virtualizer.getVirtualItems
          ->Array.map(item =>
            jsxRow(
              {
                className: mod(item.index, 2) !== 0 ? "odd" : "even",
                style: {
                  position: "absolute",
                  top: 0,
                  left: 0,
                  width: "100%",
                  height: px(item.size),
                  transform: `translateY(${Float.toString(item.start)}px)`,
                },
                children: `Row ${Int.toString(item.index)}`,
              },
              item.index,
            )
          ),
        }),
      })}
    </div>
  }
}

type input = {
  seed: int,
  salt: int,
  count: int,
  chunk: int,
  grows: int,
  height: float,
  overscan: int,
  steps: int,
  detail: bool,
}
type entry
external html: string => entry = "%identity"
external summary: ((int, int, int, int, float, option<float>, float, int)) => entry = "%identity"
external total: ((int, int)) => entry = "%identity"

let alignOf = (index): Virtualizer.align =>
  switch index {
  | 0 => Start
  | 1 => Center
  | 2 => End
  | _ => Auto
  }
external alignName: Virtualizer.align => string = "%identity"

let run = (input: input) => {
  let {count, chunk, grows, height, overscan, steps} = input
  let random = mulberry32(input.seed)
  let int = n => Float.toInt(random() * Int.toFloat(n))
  let content = mulberry32(input.seed + input.salt)
  let sizes = Array.fromInitializer(~length=count + chunk * grows, _ =>
    24. + Math.floor(content() * 57.)
  )
  let handle = ref(None)
  let host = Page.createElement("div")
  Page.appendChild(Page.body, host)
  let root = ReactDOM.Client.createRoot(host)
  let finish = () => {
    Page.flushSync(() => root->ReactDOM.Client.Root.unmount())
    Page.remove(host)
  }
  let out = []
  try {
    Page.flushSync(() =>
      root->ReactDOM.Client.Root.render(
        <List sizes initialCount=count chunk height overscan handle />,
      )
    )
    let button = host->Page.querySelector("button")
    let list = host->Page.querySelector(".list")
    let virtualizer = handle.contents->Option.getOrThrow
    let hash = ref(0)
    let rendered = ref(0)
    let rows = ref(count)
    let look = () => {
      let items = virtualizer->Virtualizer.getVirtualItems
      rendered := rendered.contents + Array.length(items)
      for i in 0 to Array.length(items) - 1 {
        let item = items->Array.getUnsafe(i)
        hash := mix(mix(mix(hash.contents, Int.toFloat(item.index)), item.start), item.size)
      }
    }
    let scrollTo = top => {
      list->Page.setScrollTop(top)
      list->Page.dispatchEvent(Page.event("scroll"))
      look()
    }
    look()
    if input.detail {
      out->Array.push(html(Page.innerHTML(host)))
    }
    for step in 0 to steps - 1 {
      let op = int(100)
      if op < 35 {
        let reach = virtualizer->Virtualizer.getTotalSize - height - 8.
        scrollTo(8. + Math.floor(random() * reach))
      } else if op < 65 {
        let direction = int(2) === 0 ? 1. : -1.
        for _ in 1 to 4 + int(8) {
          let top = Page.scrollTop(list)
          scrollTo(top + direction * Int.toFloat(8 + int(120)))
        }
      } else if op < 85 {
        let items = virtualizer->Virtualizer.getVirtualItems
        let changes = 1 + int(6)
        Page.flushSync(() =>
          for _ in 1 to changes {
            let index = (items->Array.getUnsafe(int(Array.length(items)))).index
            virtualizer->Virtualizer.resizeItem(index, Int.toFloat(24 + int(120)))
          }
        )
        look()
      } else if op < 95 {
        let index = int(rows.contents)
        let align = alignOf(int(4))
        let (offset, align) =
          virtualizer->Virtualizer.getOffsetForIndex(index, align)->Option.getOrThrow
        hash := mix(hash.contents, Int.toFloat(String.length(alignName(align))))
        scrollTo(Math.floor(offset))
      } else if op < 98 {
        if rows.contents < Array.length(sizes) {
          rows := rows.contents + chunk
          Page.flushSync(() => Page.click(button))
          look()
        }
      } else {
        Page.flushSync(() => virtualizer->Virtualizer.measure)
        look()
      }
      if input.detail || mod(step, 50) === 49 {
        let items = virtualizer->Virtualizer.getVirtualItems
        out->Array.push(
          summary((
            op,
            rows.contents,
            (items->Array.getUnsafe(0)).index,
            (items->Array.getUnsafe(Array.length(items) - 1)).index,
            virtualizer->Virtualizer.getTotalSize,
            virtualizer.scrollOffset,
            Page.scrollTop(list),
            hash.contents,
          )),
        )
      }
      if input.detail {
        out->Array.push(html(Page.innerHTML(host)))
      }
    }
    out->Array.push(total((rendered.contents, hash.contents)))
    finish()
    out
  } catch {
  | error =>
    finish()
    throw(error)
  }
}
