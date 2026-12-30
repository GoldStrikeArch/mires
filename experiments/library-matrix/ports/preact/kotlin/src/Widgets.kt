// The stateful tree around the table: hooks, context, a form, reordered fragments and errors.

/** What effects, lifecycles and refs report to the driver. */
internal object Journal {
    var entries = ArrayList<String>()
        private set

    fun record(entry: String) {
        entries.add(entry)
    }

    fun clear() {
        entries = ArrayList()
    }
}

internal val Theme = Context("light")

internal class BranchProps(val path: String, val depth: Int, val breadth: Int)

internal val Branch: ComponentType<BranchProps> = component { props ->
    val path = props.path
    val depth = props.depth
    val theme = useContext(Theme)
    val (isOpen, setOpen) = useState(depth > 1)
    val (count, add) = useReducer(0) { sum, step: Int -> sum + step }
    val button = useRef<DomNode?>(null)
    val label = useMemo(path, count) { "$path/$count" }
    val bump = useCallback(depth) { _: Event ->
        add(1)
        add(depth)
    }
    useLayoutEffect(path, isOpen) {
        Journal.record("${if (isOpen) "open" else "shut"} $path");
        { Journal.record("toggle $path") }
    }
    useEffect(label) {
        button.current?.title = label
        Journal.record("count $label");
        { Journal.record("leave $label") }
    }
    val children = if (isOpen && depth > 0) {
        List(props.breadth) { Branch(BranchProps("$path.$it", depth - 1, props.breadth), Id(it)) }
    } else {
        emptyList()
    }
    h("li", {
        attr("className", theme)
        attr("style", Value.Style(mapOf(
            "paddingLeft" to "${depth * 8}px",
            "--level" to depth.toString(),
            "color" to if (isOpen) "green" else null,
        )))
    },
        h("button", {
            attr("type", "button")
            attr("className", "bump")
            ref(button)
            on("onClick", bump)
        }, Text(label)),
        h("a", {
            attr("className", "toggle")
            attr("aria-expanded", isOpen)
            on("onClick") { setOpen { !it } }
        }, Text(if (isOpen) "-" else "+")),
        if (children.isEmpty()) null else h("ul", Children(children)))
}

internal class FormProps(val hint: String)
internal data class FormState(val text: String = "", val isChecked: Boolean = false, val edits: Int = 0)

private class FormComponent(props: FormProps) :
    Component<FormProps, FormState>(props, FormState()), DidMount, DidUpdate<FormProps, FormState>, WillUnmount {
    override fun componentDidMount() = Journal.record("form mounted")

    override fun componentDidUpdate(oldProps: FormProps, oldState: FormState) =
        Journal.record("form ${oldProps.hint} ${oldState.edits} > ${props.hint} ${state.edits}")

    override fun componentWillUnmount() = Journal.record("form unmounted")

    override fun render(): Child {
        val (text, isChecked, edits) = state
        return fragment(null,
            h("input", {
                attr("id", "text")
                attr("type", "text")
                attr("placeholder", props.hint)
                attr("value", text)
                on("onInput") { event ->
                    setState { it.copy(text = event.target.value + "!") }
                    setState { it.copy(edits = it.edits + 1) }
                }
            }),
            h("input", {
                attr("id", "check")
                attr("type", "checkbox")
                attr("checked", isChecked)
                on("onChange") { setState({ Journal.record("checked") }) { it.copy(isChecked = !it.isChecked) } }
            }),
            h("label", {
                attr("id", "force")
                attr("tabIndex", edits)
                if (isChecked) {
                    attr("style", "color: red")
                    attr("onClick", null as Value?)
                } else {
                    attr("style", Value.Style(mapOf("color" to "blue", "fontWeight" to "bold")))
                    on("onClick") { forceUpdate { Journal.record("forced") } }
                }
            }, Text(text)),
            if (isChecked) {
                h("svg", {
                    attr("className", "mark")
                    attr("viewBox", "0 0 8 8")
                }, h("path", { attr("d", "M1 4l2 2 4-4") }))
            } else {
                null
            })
    }
}

internal val Form = ComponentType(::FormComponent)

private val Ghost = component<Unit> { null }
private val allGroups = List(7) { it }

private val trace: (DomNode?) -> Cleanup? = { list ->
    Journal.record(if (list != null) "list attached" else "list detached")
    null
}

/** Keyed fragments of zero to three nodes, sampled and reordered by a click. */
internal val Groups = component<Unit> {
    val (order, setOrder) = useState(allGroups)
    h("dl", { ref(trace) },
        h("button", {
            attr("type", "button")
            attr("id", "mix")
            on("onClick") { setOrder { allGroups.sample(2) } }
        }, Text("mix")),
        Children(order.map { group ->
            fragment(Id(group),
                if (group % 4 == 1) Ghost(Unit) else h("dt", Text("term $group")),
                if (group % 3 == 0) null else h("dd", Text("text $group")),
                if (group % 2 == 0) Text("($group)") else null)
        }),
        h("hr", {
            ref {
                Journal.record("rule after ${order.size}");
                { Journal.record("no rule after ${order.size}") }
            }
        }))
}

internal class BoundaryProps(val child: Child)

private class BoundaryComponent(props: BoundaryProps) :
    Component<BoundaryProps, String?>(props, null), DerivesStateFromError<String?>, DidCatch {
    override fun getDerivedStateFromError(state: String?, error: Throwable) = error.message

    override fun componentDidCatch(error: Throwable) = Journal.record("caught ${error.message}")

    override fun render(): Child {
        val error = state ?: return props.child
        return h("p", { attr("role", "alert") },
            Text(error),
            h("button", {
                attr("type", "button")
                attr("className", "retry")
                on("onClick") { setState { null } }
            }, Text("retry")))
    }
}

internal val Boundary = ComponentType(::BoundaryComponent)

internal enum class FuseKind {
    RENDER, LAYOUT, EFFECT;

    val id = name.lowercase()
}

internal class FuseProps(val kind: FuseKind)

/** Throws on its third click: in the render, the layout effect or the effect. */
internal val Fuse = component<FuseProps> { props ->
    val kind = props.kind
    val (heat, setHeat) = useState(0)
    fun blow(at: FuseKind) {
        if (at == kind && heat == 2) error("${kind.id} fuse")
    }
    blow(FuseKind.RENDER)
    useLayoutEffect(heat) {
        blow(FuseKind.LAYOUT)
        null
    }
    useEffect(heat) {
        blow(FuseKind.EFFECT)
        null
    }
    h("button", {
        attr("type", "button")
        attr("className", "fuse")
        on("onClick") { setHeat { it + 1 } }
    }, Text("${kind.id} $heat"))
}
