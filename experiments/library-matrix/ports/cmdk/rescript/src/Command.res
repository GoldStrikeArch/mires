// The components of cmdk around the menu of Menu.res.
module Primitive = {
  // @radix-ui/react-primitive: a component around each element, which copies its props.
  @val external copy: (@as(json`{}`) _, {..} as 'props) => 'props = "Object.assign"
  @module("react/jsx-runtime") external div: (@as("div") _, {..}) => React.element = "jsx"
  @module("react/jsx-runtime") external input: (@as("input") _, {..}) => React.element = "jsx"
  @module("react/jsx-runtime") external label: (@as("label") _, {..}) => React.element = "jsx"
  let makeDiv = props => div(copy(props))
  let makeInput = props => input(copy(props))
}

// @radix-ui/react-id
let useId = () => `radix-${React.useId()}`

// Keeps the value of the latest committed render.
let useAsRef = value => {
  let latest = React.useRef(value)
  React.useLayoutEffectOnEveryRender(() => {
    latest.current = value
    None
  })
  latest
}

let useLazyRef = init => {
  let ref = React.useRef(None)
  switch ref.current {
  | Some(value) => value
  | None =>
    let value = init()
    ref.current = Some(value)
    value
  }
}

module MenuContext = {
  let context: React.Context.t<option<Menu.t>> = React.createContext(None)
  module Provider = {
    let make = React.Context.provider(context)
  }
}
let useMenu = () => React.useContext(MenuContext.context)->Option.getOrThrow

// Runs a selector against the state of the menu.
let useCommandState = (select: Menu.state => 'snapshot) => {
  let menu = useMenu()
  React.useSyncExternalStore(~subscribe=menu.subscribe, ~getSnapshot=() => select(menu.state))
}

type nodeRef = React.ref<Null.t<Page.element>>

// Tells the menu the value of an item or a group: `text`, else the rendered text of `source`.
let useValue = (id, element: nodeRef, text, source: nodeRef, aliases) => {
  let current = React.useRef(None)
  let menu = useMenu()
  React.useLayoutEffectOnEveryRender(() => {
    let value = switch (text, source.current) {
    | (Some(text), _) => Some(text->String.trim)
    | (None, Value(source)) => Some(source->Page.textContent->String.trim)
    | (None, Null) => current.current
    }
    menu->Menu.setText(id, value, aliases->Array.map(alias => alias->String.trim))
    // A group without a heading has no value, which upstream writes as "undefined".
    element.current->Null.forEach(element =>
      element->Page.setAttribute(Menu.valueAttribute, value->Option.getOr("undefined"))
    )
    current.current = value
    None
  })
  current
}

// The text of a child that is text.
let textOf = (children: React.element) =>
  switch Type.Classify.classify(children) {
  | String(text) => Some(text)
  | _ => None
  }

module Root = {
  let hiddenLabel = {
    "position": "absolute",
    "width": "1px",
    "height": "1px",
    "padding": "0",
    "margin": "-1px",
    "overflow": "hidden",
    "clip": "rect(0, 0, 0, 0)",
    "whiteSpace": "nowrap",
    "borderWidth": "0",
  }

  @react.component
  let make = (~label, ~className, ~options: Menu.options, ~children) => {
    let ids: Menu.ids = {list: useId(), label: useId(), input: useId()}
    let (scheduled, reschedule) = React.useState(() => Object.make())
    let menu = useLazyRef(() => Menu.make(options, ids, () => reschedule(_ => Object.make())))
    React.useLayoutEffectOnEveryRender(() => {
      menu.options = options
      None
    })
    React.useLayoutEffect(() => {
      menu->Menu.runTasks
      None
    }, [scheduled])
    React.useLayoutEffect(() => {
      options.value->Option.forEach(value => {
        menu.state.value = Some(value->String.trim)
        menu->Menu.emit
      })
      None
    }, [options.value])
    React.useLayoutEffect(() => {
      menu->Menu.schedule(ScrollOnMount, () => menu->Menu.scrollToSelected)
      None
    }, [])

    React.jsx(
      Primitive.makeDiv,
      {
        "tabIndex": -1,
        "className": className,
        "cmdk-root": "",
        "onKeyDown": event => menu->Menu.onKeyDown(event),
        "children": (
          Primitive.label({
            "cmdk-label": "",
            "htmlFor": ids.input,
            "id": ids.label,
            "style": hiddenLabel,
            "children": React.string(label),
          }),
          <MenuContext.Provider value=Some(menu)> children </MenuContext.Provider>,
        ),
      },
    )
  }
}
