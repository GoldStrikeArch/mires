package main

type appProps struct {
	size, depth, breadth int
	hint                 string
}

var app = function(func(props *appProps) (child, error) {
	class, setTheme := useState("light")
	table, dispatch := useReducer(reduce, &table{})
	toggleTheme := useCallback(func() {
		setTheme(func(theme string) string {
			if theme == "light" {
				return "dark"
			}
			return "light"
		})
	})
	tools := useMemo(func() *vnode {
		return toolbar.of(&toolbarProps{props.size, dispatch, toggleTheme})
	}, props.size)

	rows := make(children, len(table.rows))
	for i, row := range table.rows {
		rows[i] = tableRow.keyed(idKey(row.id), &rowProps{row, row.id == table.selected, dispatch})
	}
	var fuses children
	for _, kind := range []fuseKind{renderFuse, layoutFuse, effectFuse} {
		fuses = append(fuses, boundary.keyed(nameKey(kind), &boundaryProps{fuse.of(&fuseProps{kind})}))
	}
	return theme.provide(class, h("div", attributes{{"className", text("container")}},
		tools,
		h("p", nil, stats.of(&statsProps{len(table.rows), table.selected})),
		h("table", attributes{{"className", text("table table-hover table-striped test-data")}},
			h("tbody", nil, rows)),
		h("ul", attributes{{"className", text("tree")}},
			branch.of(&branchProps{"0", props.depth, props.breadth})),
		form.of(&formProps{props.hint}),
		groups.of(&empty{}),
		fuses)), nil
})
