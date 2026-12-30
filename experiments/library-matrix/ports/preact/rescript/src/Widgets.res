// The stateful tree, the form and the error boundaries.
open Vnode
open Journal

let theme = Context.make("light")

type branchProps = {path: string, depth: int, breadth: int}

let openSlot = Hooks.slot()
let countSlot = Hooks.slot()
let buttonSlot = Hooks.slot()
let labelSlot = Hooks.slot()
let bumpSlot = Hooks.slot()

let branch = Component.recursive((branch, {path, depth, breadth}) => {
  let theme = Hooks.useContext(theme)
  let (isOpen, setOpen) = Hooks.useState(openSlot, depth > 1)
  let (count, add) = Hooks.useReducer(countSlot, (n, step) => n + step, 0)
  let button = Hooks.useRef(buttonSlot, None)
  let label = Hooks.useMemo(
    labelSlot,
    () => `${path}/${Int.toString(count)}`,
    [DepString(path), DepInt(count)],
  )
  let bump = Hooks.useCallback(
    bumpSlot,
    _ => {
      add(1)
      add(depth)
    },
    [DepInt(depth)],
  )
  Hooks.useLayoutEffect(() => {
    record(`${isOpen ? "open" : "shut"} ${path}`)
    Some(() => record(`toggle ${path}`))
  }, [DepString(path), DepBool(isOpen)])
  Hooks.useEffect(() => {
    button.contents->Option.forEach(button => button->Browser.setTitle(label))
    record(`count ${label}`)
    Some(() => record(`leave ${label}`))
  }, [DepString(label)])
  let children =
    isOpen && depth > 0
      ? Array.fromInitializer(~length=breadth, i =>
          branch(~key=Id(i), {path: `${path}.${Int.toString(i)}`, depth: depth - 1, breadth})
        )
      : []
  element(
    "li",
    dict{
      "className": String(theme),
      "style": Style(
        dict{
          "paddingLeft": Null.make(`${Int.toString(depth * 8)}px`),
          "--level": Null.make(Int.toString(depth)),
          "color": isOpen ? Null.make("green") : Null.null,
        },
      ),
    },
    List([
      element(
        "button",
        ~ref=Object(button),
        dict{"type": String("button"), "className": String("bump"), "onClick": Handler(bump)},
        Text(label),
      ),
      element(
        "a",
        dict{
          "className": String("toggle"),
          "aria-expanded": Bool(isOpen),
          "onClick": Handler(_ => setOpen(value => !value)),
        },
        Text(isOpen ? "-" : "+"),
      ),
      children->Array.length > 0 ? element("ul", Dict.make(), List(children)) : Empty,
    ]),
  )
})

type formState = {text: string, checked: bool, edits: int}

let formClass = Component.class()
let update = (this, change, ~callback=?) => this->Component.update(formClass, change, ~callback?)

let form = formClass->Component.define(
  ~initialState=_ => {text: "", checked: false, edits: 0},
  ~didMount=_ => record("form mounted"),
  ~didUpdate=((oldHint, old), (hint, state)) =>
    record(`form ${oldHint} ${Int.toString(old.edits)} > ${hint} ${Int.toString(state.edits)}`),
  ~willUnmount=_ => record("form unmounted"),
  ~render=(this, hint, {text, checked, edits}) =>
    fragment([
      element(
        "input",
        dict{
          "id": String("text"),
          "type": String("text"),
          "placeholder": String(hint),
          "value": String(text),
          "onInput": Handler(
            event => {
              this->update(state => {...state, text: event->Host.target->Host.value ++ "!"})
              this->update(state => {...state, edits: state.edits + 1})
            },
          ),
        },
        Empty,
      ),
      element(
        "input",
        dict{
          "id": String("check"),
          "type": String("checkbox"),
          "checked": Bool(checked),
          "onChange": Handler(
            _ =>
              this->update(
                state => {...state, checked: !state.checked},
                ~callback=() => record("checked"),
              ),
          ),
        },
        Empty,
      ),
      element(
        "label",
        dict{
          "id": String("force"),
          "tabIndex": Int(edits),
          "style": checked
            ? String("color: red")
            : Style(dict{"color": Null.make("blue"), "fontWeight": Null.make("bold")}),
          "onClick": checked
            ? Null
            : Handler(_ => this->Component.forceUpdate(~callback=() => record("forced"))),
        },
        Text(text),
      ),
      checked
        ? element(
            "svg",
            dict{"className": String("mark"), "viewBox": String("0 0 8 8")},
            element("path", dict{"d": String("M1 4l2 2 4-4")}, Empty),
          )
        : Empty,
    ]),
)

exception Blown(string)

let message = error =>
  switch error {
  | Blown(message) => message
  | _ => "unexpected"
  }

let boundaryClass = Component.class()

let boundary = boundaryClass->Component.define(
  ~initialState=_ => None,
  ~stateFromError=(_, error) => Some(message(error)),
  ~didCatch=(_, error) => record(`caught ${message(error)}`),
  ~render=(this, content, error) =>
    switch error {
    | None => content
    | Some(error) =>
      element(
        "p",
        dict{"role": String("alert")},
        List([
          Text(error),
          element(
            "button",
            dict{
              "type": String("button"),
              "className": String("retry"),
              "onClick": Handler(_ => this->Component.update(boundaryClass, _ => None)),
            },
            Text("retry"),
          ),
        ]),
      )
    },
)

type fuse = Render | Layout | Effect

let fuseName = kind =>
  switch kind {
  | Render => "render"
  | Layout => "layout"
  | Effect => "effect"
  }

let heatSlot = Hooks.slot()

let fuse = Component.functional(kind => {
  let (heat, setHeat) = Hooks.useState(heatSlot, 0)
  let blow = at =>
    if at === kind && heat === 2 {
      throw(Blown(`${fuseName(kind)} fuse`))
    }
  blow(Render)
  Hooks.useLayoutEffect(() => {
    blow(Layout)
    None
  }, [DepInt(heat)])
  Hooks.useEffect(() => {
    blow(Effect)
    None
  }, [DepInt(heat)])
  element(
    "button",
    dict{
      "type": String("button"),
      "className": String("fuse"),
      "onClick": Handler(_ => setHeat(value => value + 1)),
    },
    Text(`${fuseName(kind)} ${Int.toString(heat)}`),
  )
})
