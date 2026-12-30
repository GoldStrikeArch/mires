package preact

import scala.language.implicitConversions

final class AppProps(val size: Int, val depth: Int, val breadth: Int, val hint: String)

val App = component[AppProps]: props =>
  val (theme, setTheme) = useState("light")
  val (table, dispatch) = useReducer(Store.reduce, Store.emptyTable)
  val toggleTheme = useCallback()(() => setTheme(theme => if theme == "light" then "dark" else "light"))
  val toolbar = useMemo(props.size)(Toolbar(ToolbarProps(props.size, dispatch, toggleTheme)))
  val rows = table.rows.map: row =>
    TableRow(RowProps(row, row.id == table.selected, dispatch), Some(Key.Id(row.id)))
  val fuses = FuseKind.values.toSeq.map: kind =>
    Boundary(BoundaryProps(Fuse(FuseProps(kind))), Some(Key.Name(kind.id)))
  Theme.provide(theme):
    h("div", "className" := "container")(
      toolbar,
      h("p")(Stats(StatsProps(table.rows.size, table.selected))),
      h("table", "className" := "table table-hover table-striped test-data")(h("tbody")(rows)),
      h("ul", "className" := "tree")(Branch(BranchProps("0", props.depth, props.breadth))),
      Form(FormProps(props.hint)),
      Groups(()),
      fuses)
