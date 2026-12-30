/** The application of program.mjs: a command palette over a catalogue in state. */

/** What the rows report: renders of item contents, selections and value changes. */
internal class Log {
    var rendered = 0
    var selects = 0
    var changes = 0
    var hash = 0
}

internal class Setup(
    val catalog: Catalog,
    val log: Log,
    val filter: Filter,
    val filtering: Boolean,
    val loop: Boolean,
    val vim: Boolean,
    val keyboardOnly: Boolean,
    val pinned: Boolean,
    val controlled: Boolean,
    val controlledSearch: Boolean,
)

/** The state of the latest render, for the user that the program plays. */
internal class App {
    lateinit var catalog: Catalog
    lateinit var setCatalog: Update<Catalog>
    lateinit var setFiltering: Update<Boolean>
    lateinit var setPulse: Update<Int>
}

/** A filter an application might pass instead of command-score: every typed word must occur. */
internal fun wordFilter(value: String, search: String, keywords: List<String>): Double {
    val words = search.lowercase().split(" ").filter { it.isNotEmpty() }
    fun matches(text: String) = words.all { it in text.lowercase() }
    return if (matches(value)) 1.0 else if (keywords.any(::matches)) 0.5 else 0.0
}

private class LabelProps(val command: Command, val log: Log)

private val commandLabel = Component<LabelProps> { props ->
    props.log.rendered++
    fragment(textElement("span", props.command.name), textElement("kbd", props.command.shortcut))
}

private val noResults = Component<Unit> {
    val search = useCommandState { it.search }
    "No command matches “$search”"
}

private val count = Component<Unit> {
    val count = useCommandState { it.count }
    textElement("footer", "$count commands")
}

private fun item(command: Command, onSelect: (String) -> Unit, log: Log): ReactElement {
    fun label() = commandLabel(LabelProps(command, log))
    val (id, name, kind, keywords, _, disabled) = command
    val props = when (kind) {
        CommandKind.TextChild -> ItemProps(null, emptyList(), disabled, onSelect, name)
        CommandKind.ExplicitValue -> ItemProps("$name ", keywords, disabled, onSelect, label())
        CommandKind.ElementChild -> ItemProps(null, keywords, disabled, onSelect, label())
    }
    return commandItem(props, key = id)
}

private fun listChildren(catalog: Catalog, setup: Setup, onSelect: (String) -> Unit): Array<ReactElement> {
    fun items(commands: List<Command>) = commands.map { item(it, onSelect, setup.log) }.toTypedArray()
    val groups = catalog.groups.map { group ->
        val heading = when (group.style) {
            HeadingStyle.Missing -> null
            HeadingStyle.Element -> textElement("strong", group.title)
            HeadingStyle.Title -> group.title
        }
        commandGroup(GroupProps(heading, group.pinned, "group", items(group.commands)), key = group.id)
    }
    return arrayOf(
        commandEmpty(EmptyProps("empty", noResults(Unit)), key = "empty"),
        *items(catalog.loose),
        commandSeparator(SeparatorProps(alwaysRender = setup.pinned), key = "separator"),
        *groups.toTypedArray(),
    )
}

internal class PaletteProps(val setup: Setup, val app: App)

internal val palette = Component<PaletteProps> { props ->
    val setup = props.setup
    val log = setup.log
    val (catalog, setCatalog) = useValueState { setup.catalog }
    val (filtering, setFiltering) = useValueState { setup.filtering }
    val (value, setValue) = useValueState { "" }
    val (search, setSearch) = useValueState { "" }
    props.app.catalog = catalog
    props.app.setCatalog = setCatalog
    props.app.setFiltering = setFiltering

    val onValueChange = useCallback({ next: String ->
        log.changes++
        setValue { next }
    }, arrayOf(log))
    val onSearchChange = useCallback({ next: String -> setSearch { next } }, emptyArray<Any?>())
    val onSelect = useCallback({ selected: String ->
        log.selects++
        log.hash = hashString(log.hash, selected)
    }, arrayOf(log))
    val list = useMemo({ listChildren(catalog, setup, onSelect) }, arrayOf(catalog, setup, onSelect, log))

    val options = MenuOptions(
        value = value.takeIf { setup.controlled },
        onValueChange = onValueChange,
        filter = setup.filter,
        shouldFilter = filtering,
        loop = setup.loop,
        disablePointerSelection = setup.keyboardOnly,
        vimBindings = setup.vim,
    )
    val input = InputProps(
        value = search.takeIf { setup.controlledSearch },
        onValueChange = onSearchChange,
        placeholder = "Type a command",
        autoFocus = true,
    )
    val children = arrayOf(
        commandInput(input, key = "input"),
        commandList(ListProps("400px", list), key = "list"),
        count(Unit, key = "count"),
    )
    commandRoot(RootProps("Command palette", "palette", options, children))
}

/** An update that takes the ones waiting from passive effects along. */
internal val pulse = Component<App> { app ->
    app.setPulse = useValueState { 0 }.update
    null
}
