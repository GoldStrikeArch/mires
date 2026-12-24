// The keyed `react-hooks` entry of js-framework-benchmark in Kotlin/JS: the four components and the
// driver of libraries/js-framework/reference.mjs.
@file:OptIn(ExperimentalJsExport::class)

internal external interface RowProps {
    var item: Row
    var selected: Boolean
    var dispatch: (Action) -> Unit
}

internal external interface ButtonProps {
    var id: String
    var title: String
    var cb: () -> Unit
}

internal external interface JumbotronProps {
    var dispatch: (Action) -> Unit
}

/** A plain JS object filled in place, the usual way to write props. */
internal inline fun <T : Any> props(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)

/** Props of an HTML element. */
internal external interface Html {
    var type: String
    var className: String
    var id: String
    var onClick: () -> Unit
    var children: Any
}

private fun icon(name: String): dynamic = jsx("span", props<Html> {
    className = name
    asDynamic()["aria-hidden"] = "true"
})

private val RowView = memo<RowProps>({ p ->
    val item = p.item
    val dispatch = p.dispatch
    jsxs("tr", props<Html> {
        className = if (p.selected) "danger" else ""
        children = arrayOf<Any>(
            jsx("td", props<Html> {
                className = "col-md-1"
                children = item.id
            }),
            jsx("td", props<Html> {
                className = "col-md-4"
                children = jsx("a", props<Html> {
                    onClick = { dispatch(Action.Select(item.id)) }
                    children = item.label
                })
            }),
            jsx("td", props<Html> {
                className = "col-md-1"
                children = jsx("a", props<Html> {
                    onClick = { dispatch(Action.Remove(item.id)) }
                    children = icon("glyphicon glyphicon-remove")
                })
            }),
            jsx("td", props<Html> { className = "col-md-6" }),
        )
    })
}, { prev, next -> prev.selected == next.selected && prev.item === next.item })

private val Button: (ButtonProps) -> dynamic = { p ->
    jsx("div", props<Html> {
        className = "col-sm-6 smallpad"
        children = jsx("button", props<Html> {
            type = "button"
            className = "btn btn-primary btn-block"
            id = p.id
            onClick = p.cb
            children = p.title
        })
    })
}

private val Jumbotron = memo<JumbotronProps>({ p ->
    val dispatch = p.dispatch
    fun button(id: String, title: String, action: Action): dynamic = jsx(Button, props<ButtonProps> {
        this.id = id
        this.title = title
        cb = { dispatch(action) }
    })
    jsx("div", props<Html> {
        className = "jumbotron"
        children = jsxs("div", props<Html> {
            className = "row"
            children = arrayOf<Any>(
                jsx("div", props<Html> {
                    className = "col-md-6"
                    children = jsx("h1", props<Html> { children = "React Hooks keyed" })
                }),
                jsx("div", props<Html> {
                    className = "col-md-6"
                    children = jsxs("div", props<Html> {
                        className = "row"
                        children = arrayOf<Any>(
                            button("run", "Create 1,000 rows", Action.Run),
                            button("runlots", "Create 10,000 rows", Action.RunLots),
                            button("add", "Append 1,000 rows", Action.Add),
                            button("update", "Update every 10th row", Action.Update),
                            button("clear", "Clear", Action.Clear),
                            button("swaprows", "Swap Rows", Action.SwapRows),
                        )
                    })
                }),
            )
        })
    })
}, { _, _ -> true })

private val store: (State, Action) -> State = ::reducer

private val Main: (Any) -> dynamic = {
    val hook = useReducer(store, initialState)
    val state = hook[0].unsafeCast<State>()
    val dispatch = hook[1].unsafeCast<(Action) -> Unit>()
    val data = state.data
    val selected = state.selected
    jsxs("div", props<Html> {
        className = "container"
        children = arrayOf<Any>(
            jsx(Jumbotron, props<JumbotronProps> { this.dispatch = dispatch }),
            jsx("table", props<Html> {
                className = "table table-hover table-striped test-data"
                children = jsx("tbody", props<Html> {
                    children = Array<Any>(data.size) { index ->
                        val item = data[index]
                        jsx(RowView, props<RowProps> {
                            this.item = item
                            this.selected = selected == item.id
                            this.dispatch = dispatch
                        }, item.id)
                    }
                })
            }),
            icon("preloadicon glyphicon glyphicon-remove"),
        )
    })
}

external interface Input {
    val seed: Int
    val salt: Int
    val rows: Int
    val repeat: Int
    val script: Array<String>
    val detail: Boolean
}

@JsExport
fun run(input: Input): Array<Any> {
    reset(input.seed + input.salt, 1 + input.salt, input.rows)
    val pick = Mulberry32(input.seed)
    val host = document.createElement("div")
    document.body.appendChild(host)
    val root = createRoot(host)
    fun click(node: Node) = flushSync { node.click() }
    try {
        flushSync { root.render(jsx(Main, props<Any> {})) }
        val out = arrayListOf<Any>()
        if (input.detail) out.add(host.innerHTML)
        val body = host.querySelector("tbody")
        fun text(index: Int): String = body.children.item(index).textContent
        repeat(input.repeat) {
            for (op in input.script) {
                if (op == "select" || op == "remove") {
                    val count = body.childElementCount
                    if (count > 0) {
                        val row = body.children.item((pick.next() * count).toInt())
                        click(row.querySelectorAll("a").item(if (op == "select") 0 else 1))
                    }
                } else {
                    click(host.querySelector("#$op"))
                }
                val count = body.childElementCount
                out.add(
                    if (count == 0) {
                        arrayOf<Any>(0)
                    } else {
                        arrayOf<Any>(
                            count, text(0), text(count / 2), text(count - 1), body.querySelectorAll(".danger").length,
                        )
                    }
                )
                if (input.detail) out.add(host.innerHTML)
            }
        }
        return out.toTypedArray()
    } finally {
        flushSync { root.unmount() }
        host.remove()
    }
}
