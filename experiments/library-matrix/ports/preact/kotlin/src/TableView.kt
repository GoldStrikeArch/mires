// The table of js-framework-benchmark, its toolbar and its statistics.

private class ButtonProps(val id: String, val press: () -> Unit)

private val Button = component<ButtonProps> { props ->
    h("button", {
        attr("type", "button")
        attr("className", "btn")
        attr("id", props.id)
        on("onClick") { props.press() }
    }, Text(props.id))
}

internal class ToolbarProps(val size: Int, val dispatch: (Action) -> Unit, val toggleTheme: () -> Unit)

internal val Toolbar = component<ToolbarProps> { props ->
    h("div", { attr("className", "toolbar") },
        Children(Command.entries.map { command ->
            Button(ButtonProps(command.id) { props.dispatch(Action.Run(command, props.size)) }, Name(command.id))
        }),
        Button(ButtonProps("theme", props.toggleTheme)))
}

internal class RowProps(val item: Row, val isSelected: Boolean, val dispatch: (Action) -> Unit)

private class RowComponent(props: RowProps) : Component<RowProps, Unit>(props, Unit), ShouldUpdate<RowProps, Unit> {
    override fun shouldComponentUpdate(nextProps: RowProps, nextState: Unit) =
        nextProps.item !== props.item || nextProps.isSelected != props.isSelected

    override fun render(): Child {
        val item = props.item
        val dispatch = props.dispatch
        return h("tr", { attr("className", if (props.isSelected) "danger" else "") },
            h("td", { attr("className", "col-md-1") }, Text(item.id.toString())),
            h("td", { attr("className", "col-md-4") },
                h("a", { on("onClick") { dispatch(Action.Select(item.id)) } }, Text(item.label))),
            h("td", { attr("className", "col-md-1") },
                h("a", { on("onClick") { dispatch(Action.Remove(item.id)) } },
                    h("span", {
                        attr("className", "glyphicon glyphicon-remove")
                        attr("aria-hidden", "true")
                    }))),
            h("td", { attr("className", "col-md-6") }))
    }
}

internal val TableRow = ComponentType(::RowComponent)

internal class StatsProps(val count: Int, val selected: Int)

/** A list with keys, text, holes and an unkeyed nested list whose element types change. */
internal val Stats = component<StatsProps> { props ->
    val (count, selected) = props.count to props.selected
    Children(listOf(
        h("b", { key = Name("count") }, Text(count.toString())),
        Text(" rows"),
        if (selected != 0) {
            h("i", {
                key = Name("selected")
                attr("title", if (selected % 2 == 0) "even" else null)
            }, Text("row "), Text(selected.toString()))
        } else {
            null
        },
        null,
        Children((count + selected).toString().map { digit ->
            h(if (digit.digitToInt() % 2 == 0) "u" else "s", Text(digit.toString()))
        }),
    ))
}
