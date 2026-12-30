open Vnode

type props = {size: int, depth: int, breadth: int, hint: string}
type theme = Light | Dark

let themeName = theme =>
  switch theme {
  | Light => "light"
  | Dark => "dark"
  }

let themeSlot = Hooks.slot()
let tableSlot = Hooks.slot()
let toggleSlot = Hooks.slot()
let toolbarSlot = Hooks.slot()

let app = Component.functional(({size, depth, breadth, hint}) => {
  let (theme, setTheme) = Hooks.useState(themeSlot, Light)
  let ({Store.rows: rows, selected}, dispatch) = Hooks.useReducer(tableSlot, Store.reduce, Store.emptyTable)
  let toggleTheme = Hooks.useCallback(toggleSlot, () => setTheme(theme => theme === Light ? Dark : Light), [])
  let toolbar = Hooks.useMemo(
    toolbarSlot,
    () => Table.toolbar({size, dispatch, toggleTheme}),
    [DepInt(size)],
  )
  Widgets.theme->Context.provider(
    ~value=themeName(theme),
    [
      element(
        "div",
        dict{"className": String("container")},
        List([
          toolbar,
          element("p", Dict.make(), Table.stats((rows->Array.length, selected))),
          element(
            "table",
            dict{"className": String("table table-hover table-striped test-data")},
            element(
              "tbody",
              Dict.make(),
              List(
                rows->Array.map(item =>
                  Table.row(~key=Id(item.id), {item, selected: item.id === selected, dispatch})
                ),
              ),
            ),
          ),
          element("ul", dict{"className": String("tree")}, Widgets.branch({path: "0", depth, breadth})),
          Widgets.form(hint),
          Table.groups(),
          List(
            [Widgets.Render, Layout, Effect]->Array.map(kind =>
              Widgets.boundary(~key=Name(Widgets.fuseName(kind)), Widgets.fuse(kind))
            ),
          ),
        ]),
      ),
    ],
  )
})
