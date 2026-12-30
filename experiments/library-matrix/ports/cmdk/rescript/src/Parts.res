// The parts of a command menu: input, list, items, groups, separator and the empty message.
open Command

type group = {id: string, forceMount: bool}
module GroupContext = {
  let context: React.Context.t<option<group>> = React.createContext(None)
  module Provider = {
    let make = React.Context.provider(context)
  }
}

module Item = {
  @react.component
  let make = (~value=?, ~keywords=[], ~forceMount=?, ~disabled, ~onSelect, ~children) => {
    let id = useId()
    let element = React.useRef(Null.null)
    let group = React.useContext(GroupContext.context)
    let menu = useMenu()
    let latestOnSelect = useAsRef(onSelect)
    let forceMount =
      forceMount->Option.getOr(group->Option.mapOr(false, group => group.forceMount))

    React.useLayoutEffect(
      () => forceMount ? None : Some(menu->Menu.addItem(id, group->Option.map(group => group.id))),
      [forceMount],
    )

    let text = value->Option.isSome ? value : textOf(children)
    let current = useValue(id, element, text, element, keywords)
    // Absent while nothing is selected, so that every item renders when the selection comes back.
    let selected = useCommandState(state =>
      switch state.value {
      | None | Some("") => None
      | value => Some(value === current.current)
      }
    )
    let render = useCommandState(state =>
      forceMount ||
      !menu.options.shouldFilter ||
      state.search === "" ||
      state.filtered.items->Map.get(id)->Option.mapOr(false, score => score > 0.)
    )

    let select = () => menu->Menu.setValue(current.current, ~scroll=false)
    let choose = () => {
      select()
      latestOnSelect.current(current.current->Option.getOr(""))
    }
    React.useEffect(() =>
      switch element.current {
      | Value(element) if !disabled =>
        element->Page.addEventListener("cmdk-item-select", choose)
        Some(() => element->Page.removeEventListener("cmdk-item-select", choose))
      | _ => None
      }
    , (render, onSelect, disabled))

    if render {
      let selected = selected->Option.getOr(false)
      React.jsx(
        Primitive.makeDiv,
        {
          "ref": element,
          "id": id,
          "cmdk-item": "",
          "role": "option",
          "aria-disabled": disabled,
          "aria-selected": selected,
          "data-disabled": disabled,
          "data-selected": selected,
          "onPointerMove": disabled || menu.options.disablePointerSelection ? None : Some(select),
          "onClick": disabled ? None : Some(choose),
          "children": children,
        },
      )
    } else {
      React.null
    }
  }
}

module Group = {
  @react.component
  let make = (~heading: option<React.element>, ~forceMount, ~className, ~children) => {
    let id = useId()
    let element = React.useRef(Null.null)
    let headingElement = React.useRef(Null.null)
    let headingId = useId()
    let menu = useMenu()
    let render = useCommandState(state =>
      forceMount ||
      !menu.options.shouldFilter ||
      state.search === "" ||
      state.filtered.groups->Set.has(id)
    )
    React.useLayoutEffect(() => Some(menu->Menu.addGroup(id)), [])
    useValue(id, element, heading->Option.flatMap(textOf), headingElement, [])->ignore
    let group = React.useMemo(() => Some({id, forceMount}), [forceMount])

    React.jsx(
      Primitive.makeDiv,
      {
        "ref": element,
        "className": className,
        "cmdk-group": "",
        "role": "presentation",
        "hidden": render ? None : Some(true),
        "children": (
          heading->Option.map(heading =>
            Primitive.div({
              "ref": headingElement,
              "cmdk-group-heading": "",
              "aria-hidden": true,
              "id": headingId,
              "children": heading,
            })
          ),
          Primitive.div({
            "cmdk-group-items": "",
            "role": "group",
            "aria-labelledby": heading->Option.map(_ => headingId),
            "children": <GroupContext.Provider value=group> children </GroupContext.Provider>,
          }),
        ),
      },
    )
  }
}

module Separator = {
  @react.component
  let make = (~alwaysRender) => {
    let render = useCommandState(state => state.search === "")
    alwaysRender || render
      ? React.jsx(Primitive.makeDiv, {"cmdk-separator": "", "role": "separator"})
      : React.null
  }
}

module Input = {
  @react.component
  let make = (~value: option<string>, ~onValueChange, ~placeholder, ~autoFocus) => {
    let menu = useMenu()
    let search = useCommandState(state => state.search)
    let selectedItemId = useCommandState(state => state.selectedItemId)
    React.useEffect(() => {
      value->Option.forEach(value => menu->Menu.setSearch(value))
      None
    }, [value])
    React.jsx(
      Primitive.makeInput,
      {
        "autoFocus": autoFocus,
        "placeholder": placeholder,
        "cmdk-input": "",
        "autoComplete": "off",
        "autoCorrect": "off",
        "spellCheck": false,
        "aria-autocomplete": "list",
        "role": "combobox",
        "aria-expanded": true,
        "aria-controls": menu.ids.list,
        "aria-labelledby": menu.ids.label,
        "aria-activedescendant": selectedItemId,
        "id": menu.ids.input,
        "type": "text",
        "value": value->Option.getOr(search),
        "onChange": (event: Page.changeEvent) => {
          if value->Option.isNone {
            menu->Menu.setSearch(event.target->Page.inputValue)
          }
          onValueChange(event.target->Page.inputValue)
        },
      },
    )
  }
}

// Publishes the height of `content` as a style property of `wrapper`.
let observeHeight = (content, wrapper) => {
  let frame = ref(None)
  let observer = Page.resizeObserver(() => {
    frame := Some(
        Page.requestAnimationFrame(() => {
          let height = content->Page.offsetHeight->Int.toFloat->Float.toFixed(~digits=1)
          wrapper->Page.setProperty("--cmdk-list-height", `${height}px`)
        }),
      )
  })
  observer->Page.observe(content)
  () => {
    Page.cancelAnimationFrame(frame.contents)
    observer->Page.unobserve(content)
  }
}

module List = {
  @react.component
  let make = (~style: JsxDOM.style, ~children) => {
    let wrapper = React.useRef(Null.null)
    let height = React.useRef(Null.null)
    let selectedItemId = useCommandState(state => state.selectedItemId)
    let menu = useMenu()
    React.useEffect(() =>
      switch (height.current, wrapper.current) {
      | (Null.Value(content), Null.Value(wrapper)) => Some(observeHeight(content, wrapper))
      | _ => None
      }
    , [])
    let sizer = element => {
      height.current = element
      menu.list = element
    }
    React.jsx(
      Primitive.makeDiv,
      {
        "ref": wrapper,
        "style": style,
        "cmdk-list": "",
        "role": "listbox",
        "tabIndex": -1,
        "aria-activedescendant": selectedItemId,
        "aria-label": "Suggestions",
        "id": menu.ids.list,
        "children": Primitive.div({"ref": sizer, "cmdk-list-sizer": "", "children": children}),
      },
    )
  }
}

module Empty = {
  @react.component
  let make = (~className, ~children) => {
    let render = useCommandState(state => state.filtered.count === 0)
    render
      ? React.jsx(
          Primitive.makeDiv,
          {
            "className": className,
            "cmdk-empty": "",
            "role": "presentation",
            "children": children,
          },
        )
      : React.null
  }
}
