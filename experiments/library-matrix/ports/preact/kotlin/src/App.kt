internal class AppProps(val size: Int, val depth: Int, val breadth: Int, val hint: String)

internal val App = component<AppProps> { props ->
    val (theme, setTheme) = useState("light")
    val (table, dispatch) = useReducer(emptyTable, ::reduce)
    val toggleTheme = useCallback { setTheme { if (it == "light") "dark" else "light" } }
    val toolbar = useMemo(props.size) { Toolbar(ToolbarProps(props.size, dispatch, toggleTheme)) }
    val (rows, selected) = table.rows to table.selected
    Theme.provider(theme,
        h("div", { attr("className", "container") },
            toolbar,
            h("p", Stats(StatsProps(rows.size, selected))),
            h("table", { attr("className", "table table-hover table-striped test-data") },
                h("tbody", Children(rows.map { TableRow(RowProps(it, it.id == selected, dispatch), Id(it.id)) }))),
            h("ul", { attr("className", "tree") }, Branch(BranchProps("0", props.depth, props.breadth))),
            Form(FormProps(props.hint)),
            Groups(Unit),
            Children(FuseKind.entries.map { Boundary(BoundaryProps(Fuse(FuseProps(it))), Name(it.id)) })))
}
