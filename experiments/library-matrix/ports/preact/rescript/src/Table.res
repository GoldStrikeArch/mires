// The table's components.
open Vnode
open Journal

let button = Component.functional(((id, press)) =>
  element(
    "button",
    dict{"type": String("button"), "className": String("btn"), "id": String(id), "onClick": Handler(_ => press())},
    Text(id),
  )
)

type toolbarProps = {size: int, dispatch: Store.action => unit, toggleTheme: unit => unit}

let toolbar = Component.functional(({size, dispatch, toggleTheme}) => {
  let commands: array<(string, Store.action)> = [
    ("create", Create(size)),
    ("append", Append(size)),
    ("update", Update),
    ("edit", Edit),
    ("shuffle", Shuffle),
    ("swap", Swap),
    ("insert", Insert),
    ("drop", Drop),
    ("reverse", Reverse),
    ("clear", Clear),
  ]
  element(
    "div",
    dict{"className": String("toolbar")},
    List([
      List(commands->Array.map(((id, action)) => button(~key=Name(id), (id, () => dispatch(action))))),
      button(("theme", toggleTheme)),
    ]),
  )
})

type rowProps = {item: Store.row, selected: bool, dispatch: Store.action => unit}

let row = Component.class()->Component.define(
  ~initialState=_ => (),
  ~shouldUpdate=((props, _), (next, _)) => next.item !== props.item || next.selected !== props.selected,
  ~render=(_, {item, selected, dispatch}, ()) =>
    element(
      "tr",
      dict{"className": String(selected ? "danger" : "")},
      List([
        element("td", dict{"className": String("col-md-1")}, Text(Int.toString(item.id))),
        element(
          "td",
          dict{"className": String("col-md-4")},
          element("a", dict{"onClick": Handler(_ => dispatch(Select(item.id)))}, Text(item.label)),
        ),
        element(
          "td",
          dict{"className": String("col-md-1")},
          element(
            "a",
            dict{"onClick": Handler(_ => dispatch(Remove(item.id)))},
            element(
              "span",
              dict{"className": String("glyphicon glyphicon-remove"), "aria-hidden": String("true")},
              Empty,
            ),
          ),
        ),
        element("td", dict{"className": String("col-md-6")}, Empty),
      ]),
    ),
)

// An array with keys, text, holes and an unkeyed nested list whose element types change.
let stats = Component.functional(((count, selected)) => {
  let digits = Int.toString(count + selected)->String.split("")
  List([
    element("b", ~key=Name("count"), Dict.make(), Text(Int.toString(count))),
    Text(" rows"),
    selected !== 0
      ? element(
          "i",
          ~key=Name("selected"),
          dict{"title": mod(selected, 2) === 0 ? String("even") : Null},
          List([Text("row "), Text(Int.toString(selected))]),
        )
      : Empty,
    Empty,
    List(
      digits->Array.map(digit =>
        switch digit {
        | "0" | "2" | "4" | "6" | "8" => element("u", Dict.make(), Text(digit))
        | _ => element("s", Dict.make(), Text(digit))
        }
      ),
    ),
  ])
})

let allGroups = [0, 1, 2, 3, 4, 5, 6]
let ghost = Component.functional(() => Empty)

let trace = Callback(
  list => {
    record(list === None ? "list detached" : "list attached")
    None
  },
)

let order = Hooks.slot()

// Keyed fragments of zero to three nodes, sampled and reordered by a click.
let groups = Component.functional(() => {
  let (order, setOrder) = Hooks.useState(order, allGroups)
  let length = Int.toString(order->Array.length)
  let rule = Callback(
    _ => {
      record(`rule after ${length}`)
      Some(() => record(`no rule after ${length}`))
    },
  )
  element(
    "dl",
    ~ref=trace,
    Dict.make(),
    List([
      element(
        "button",
        dict{
          "type": String("button"),
          "id": String("mix"),
          "onClick": Handler(_ => setOrder(_ => Store.sample(allGroups, 2))),
        },
        Text("mix"),
      ),
      List(
        order->Array.map(group => {
          let name = Int.toString(group)
          fragment(
            ~key=Id(group),
            [
              mod(group, 4) === 1 ? ghost() : element("dt", Dict.make(), Text(`term ${name}`)),
              mod(group, 3) === 0 ? Empty : element("dd", Dict.make(), Text(`text ${name}`)),
              mod(group, 2) === 0 ? Text(`(${name})`) : Empty,
            ],
          )
        }),
      ),
      element("hr", ~ref=rule, Dict.make(), Empty),
    ]),
  )
})
