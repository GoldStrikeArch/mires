// The React pilot (libraries/react-pilot/reference.mjs) in Kotlin/JS.
@file:OptIn(ExperimentalJsExport::class)

private var effects = 0

internal external interface ItemProps {
    var id: Int
    var active: Boolean
    var select: (Int) -> Unit
}

internal external interface AppProps {
    var count: Int
}

/** A plain JS object filled in place, the usual way to write props. */
internal inline fun <T : Any> props(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)

/** Props of an HTML element. */
internal external interface Html {
    var className: String
    var onClick: () -> Unit
    var ref: Ref<Node?>
    var style: Style
    var children: Any
}

internal external interface Style {
    var height: String
}

private val Item = memo<ItemProps> { p ->
    val id = p.id
    val select = p.select
    jsxs("li", props<Html> {
        this.className = if (p.active) "active" else ""
        this.onClick = { select(id) }
        this.children = arrayOf<Any>("item ", id)
    })
}

private val App: (AppProps) -> dynamic = { p ->
    val count = p.count
    val clicksState = useState(0)
    val selectedState = useState(-1)
    val clicks = clicksState[0].unsafeCast<Int>()
    val setClicks = clicksState[1]
    val selected = selectedState[0].unsafeCast<Int>()
    val setSelected = selectedState[1]
    val select = useCallback<(Int) -> Unit>({ id -> setSelected(id) }, emptyArray<Any>())
    val button = useRef<Node?>(null)
    useEffect({
        effects++
        button.current!!.title = "clicked $clicks"
        undefined
    }, arrayOf<Any>(clicks))
    val items = Array<Any>(count + clicks) { id ->
        jsx(Item, props<ItemProps> {
            this.id = id
            this.active = id == selected
            this.select = select
        }, id)
    }
    jsxs("div", props<Html> {
        this.children = arrayOf<Any>(
            jsx("button", props<Html> {
                this.ref = button
                this.onClick = { setClicks({ n: Int -> n + 1 }) }
                this.children = clicks
            }),
            jsx("ul", props<Html> {
                this.style = props<Style> { height = "${count}px" }
                this.children = items
            }),
        )
    })
}

external interface Input {
    val count: Int
    val clicks: Int
}

@JsExport
fun run(input: Input): Array<Any> {
    effects = 0
    val host = document.createElement("div")
    document.body.appendChild(host)
    val root = createRoot(host)
    try {
        flushSync { root.render(jsx(App, props<AppProps> { count = input.count })) }
        val out = arrayListOf<Any>(host.innerHTML)
        for (i in 0 until input.clicks) {
            flushSync { host.querySelector("button").click() }
            val items = host.querySelectorAll("li")
            flushSync { items.item(i * 7 % items.length).click() }
            out.add(arrayOf<Any>(items.length, host.querySelector(".active").textContent))
        }
        out.add(host.innerHTML)
        out.add(effects)
        return out.toTypedArray()
    } finally {
        flushSync { root.unmount() }
        host.remove()
    }
}
