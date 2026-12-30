/** Typed state, contexts and effects over React's hooks, and the hooks of cmdk. */

/** A state value and the function that updates it. */
internal class State<T>(val value: T, val update: Update<T>) {
    operator fun component1(): T = value
    operator fun component2(): Update<T> = update
}

internal typealias Update<T> = (transform: (T) -> T) -> Unit

internal fun <T> useValueState(initial: () -> T): State<T> {
    val pair = useState(initial)
    return State(pair[0].unsafeCast<T>(), pair[1].unsafeCast<Update<T>>())
}

internal fun useElementRef(): Ref<Element?> = useRef(null)

/** Keeps the value of the latest committed render. */
internal fun <T> useAsRef(value: T): Ref<T> {
    val latest = useRef(value)
    useLayoutEffect({ latest.current = value; undefined })
    return latest
}

/** @radix-ui/react-id */
internal fun useRadixId() = "radix-${useId()}"

private val menuContext = createContext<Menu>()

internal fun provideMenu(menu: Menu, children: Any?) = provide(menuContext, menu, children)

internal fun useMenu(): Menu = checkNotNull(useContext(menuContext)) { "a part of a command menu needs a root" }

/** Runs [select] against the state of the menu. React compares the results, so they are plain values. */
internal fun <T> useCommandState(select: (MenuState) -> T): T {
    val menu = useMenu()
    val snapshot = { select(menu.state) }
    return useSyncExternalStore(menu.subscribe, snapshot, snapshot)
}

/** Tells the menu the value of an item or a group: [text], else the rendered text of [source]. */
internal fun useItemValue(
    id: String,
    element: Ref<Element?>,
    text: String?,
    source: Ref<Element?>,
    keywords: List<String> = emptyList(),
): Ref<String?> {
    val current = useRef<String?>(null)
    val menu = useMenu()
    useLayoutEffect({
        val value = text?.trim() ?: source.current?.textContent?.trim() ?: current.current
        menu.setText(id, value, keywords.map { it.trim() })
        // A group without a heading has no value, which upstream writes as "undefined".
        element.current?.setAttribute(VALUE_ATTRIBUTE, value ?: "undefined")
        current.current = value
        undefined
    })
    return current
}

internal class RootProps(val label: String, val className: String, val options: MenuOptions, val children: Any?)

internal val commandRoot = Component<RootProps> { props ->
    val options = props.options
    val ids = MenuIds(list = useRadixId(), label = useRadixId(), input = useRadixId())
    val (scheduled, reschedule) = useValueState { Any() }
    val created = useRef<Menu?>(null)
    val menu = created.current ?: Menu(options, ids) { reschedule { Any() } }.also { created.current = it }

    useLayoutEffect({ menu.options = options; undefined })
    useLayoutEffect({ menu.runTasks(); undefined }, arrayOf(scheduled))
    useLayoutEffect({
        if (options.value != null) {
            menu.state.value = options.value.trim()
            menu.emit()
        }
        undefined
    }, arrayOf(options.value))
    useLayoutEffect({ menu.scheduleFirstScroll(); undefined }, emptyArray<Any?>())

    rootElement(props.className, menu::onKeyDown, props.label, ids, provideMenu(menu, props.children))
}
