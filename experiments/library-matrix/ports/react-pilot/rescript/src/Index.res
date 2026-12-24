// The React pilot (libraries/react-pilot/reference.mjs) on @rescript/react.
@val @scope("document") external createElement: string => Dom.element = "createElement"
@val @scope("document") external body: Dom.element = "body"
@send external appendChild: (Dom.element, Dom.element) => unit = "appendChild"
@send external remove: Dom.element => unit = "remove"
@send external click: Dom.element => unit = "click"
@send external querySelector: (Dom.element, string) => Dom.element = "querySelector"
@send external querySelectorAll: (Dom.element, string) => array<Dom.element> = "querySelectorAll"
@get external innerHTML: Dom.element => string = "innerHTML"
@get external textContent: Dom.element => string = "textContent"
@set external setTitle: (Dom.element, string) => unit = "title"
@module("react-dom") external flushSync: (unit => unit) => unit = "flushSync"

let effects = ref(0)

module Item = {
  @react.component
  let make = React.memo((~id: int, ~active: bool, ~select: int => unit) =>
    <li className={active ? "active" : ""} onClick={_ => select(id)}>
      {React.string("item ")}
      {React.int(id)}
    </li>
  )
}

module App = {
  @react.component
  let make = (~count) => {
    let (clicks, setClicks) = React.useState(() => 0)
    let (selected, setSelected) = React.useState(() => -1)
    let select = React.useCallback(id => setSelected(_ => id), [])
    let button = React.useRef(Nullable.null)
    React.useEffect(() => {
      effects := effects.contents + 1
      button.current->Nullable.forEach(element => setTitle(element, `clicked ${Int.toString(clicks)}`))
      None
    }, [clicks])
    <div>
      <button ref={ReactDOM.Ref.domRef(button)} onClick={_ => setClicks(n => n + 1)}>
        {React.int(clicks)}
      </button>
      <ul style={{height: `${Int.toString(count)}px`}}>
        {Array.fromInitializer(~length=count + clicks, id =>
          <Item key={Int.toString(id)} id active={id === selected} select />
        )->React.array}
      </ul>
    </div>
  }
}

type input = {count: int, clicks: int}
type row
external text: string => row = "%identity"
external int: int => row = "%identity"
external pair: ((int, string)) => row = "%identity"

let run = input => {
  effects := 0
  let host = createElement("div")
  appendChild(body, host)
  let root = ReactDOM.Client.createRoot(host)
  let finish = () => {
    flushSync(() => root->ReactDOM.Client.Root.unmount())
    remove(host)
  }
  try {
    flushSync(() => root->ReactDOM.Client.Root.render(<App count={input.count} />))
    let out = [text(innerHTML(host))]
    for i in 0 to input.clicks - 1 {
      flushSync(() => click(querySelector(host, "button")))
      let items = querySelectorAll(host, "li")
      let index = mod(i * 7, Array.length(items))
      flushSync(() => click(items->Array.getUnsafe(index)))
      out->Array.push(pair((Array.length(items), textContent(querySelector(host, ".active")))))
    }
    out->Array.push(text(innerHTML(host)))
    out->Array.push(int(effects.contents))
    finish()
    out
  } catch {
  | error =>
    finish()
    throw(error)
  }
}
