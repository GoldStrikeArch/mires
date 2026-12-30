/** The state of a command menu, its scheduled work and the selection in the DOM. */
import kotlin.math.max

private const val GROUP = """[cmdk-group=""]"""
private const val GROUP_ITEMS = """[cmdk-group-items=""]"""
private const val GROUP_HEADING = """[cmdk-group-heading=""]"""
private const val ITEM = """[cmdk-item=""]"""
private const val SELECTED_ITEM = """$ITEM[aria-selected="true"]"""
private const val VALID_ITEM = """$ITEM:not([aria-disabled="true"])"""
internal const val SELECT_EVENT = "cmdk-item-select"
internal const val VALUE_ATTRIBUTE = "data-value"

/** Rates a value and its keywords for a search. Zero hides the item. */
internal typealias Filter = (value: String, search: String, keywords: List<String>) -> Double

internal class MenuOptions(
    /** The selected value, if the application controls it. */
    val value: String?,
    val onValueChange: (String) -> Unit,
    val filter: Filter,
    val shouldFilter: Boolean,
    val loop: Boolean,
    val disablePointerSelection: Boolean,
    val vimBindings: Boolean,
)

internal class MenuState(var value: String?) {
    var search = ""
    var selectedItemId: String? = null
    var count = 0

    /** Scores by item. */
    val scores = mutableMapOf<String, Double>()

    /** The groups with a visible item. */
    var groups = mutableSetOf<String>()
}

internal class MenuIds(val list: String, val label: String, val input: String)

/** Work for the next layout effect. There is one task of each kind at most. */
private enum class Task { SelectFirst, SortRescored, AddItems, RemoveItem, ScrollToSelected, ScrollOnMount, ReportSelected }

private enum class Direction { Next, Previous }

private class ItemText(val value: String, val keywords: List<String>)

internal class Menu(var options: MenuOptions, val ids: MenuIds, private val reschedule: () -> Unit) {
    val state = MenuState(options.value ?: "")
    var list: Element? = null
    private val items = mutableSetOf<String>()
    private val groups = mutableMapOf<String, MutableSet<String>>()
    private val texts = mutableMapOf<String, ItemText>()
    private val listeners = mutableSetOf<() -> Unit>()
    private var tasks = mutableMapOf<Task, () -> Unit>()

    // The store

    /** One function per menu, so that React subscribes once. */
    val subscribe: (() -> Unit) -> (() -> Unit) = { listener ->
        listeners.add(listener)
        val unsubscribe = { listeners.remove(listener); Unit }
        unsubscribe
    }

    fun emit() = listeners.forEach { it() }

    fun setSearch(search: String) {
        if (state.search == search) return
        state.search = search
        filterItems()
        sort()
        schedule(Task.SelectFirst) { selectFirstItem() }
        emit()
    }

    fun setValue(value: String?, scroll: Boolean = true) {
        if (state.value == value) return
        state.value = value
        focusInput()
        schedule(Task.ReportSelected) {
            state.selectedItemId = selected?.id
            emit()
        }
        if (scroll) schedule(Task.ScrollToSelected) { scrollToSelected() }
        if (options.value != null) options.onValueChange(value.orEmpty()) else emit()
    }

    private fun focusInput() {
        val active = document.activeElement ?: return
        if (!active.hasAttribute("cmdk-input") && !active.hasAttribute("cmdk-root")) return
        (document.getElementById(ids.input) ?: document.getElementById(ids.list))?.focus()
    }

    // Scheduled work

    private fun schedule(task: Task, run: () -> Unit) {
        tasks[task] = run
        reschedule()
    }

    fun scheduleFirstScroll() = schedule(Task.ScrollOnMount) { scrollToSelected() }

    /**
     * Also runs the tasks that a task adds, which a Kotlin iterator does not allow. One that takes the
     * place of a finished task is lost.
     */
    fun runTasks() {
        var finished = 0
        while (finished < tasks.size) tasks.values.elementAt(finished++)()
        tasks = mutableMapOf()
    }

    // Items and groups

    fun setText(id: String, value: String?, keywords: List<String>) {
        if (value == null || value == texts[id]?.value) return
        texts[id] = ItemText(value, keywords)
        state.scores[id] = score(value, keywords)
        schedule(Task.SortRescored) {
            sort()
            emit()
        }
    }

    /** Returns the function that removes the item. */
    fun addItem(id: String, group: String?): () -> Unit {
        items.add(id)
        if (group != null) groups.getOrPut(group) { mutableSetOf() }.add(id)
        schedule(Task.AddItems) {
            filterItems()
            sort()
            if (state.value.isNullOrEmpty()) selectFirstItem()
            emit()
        }
        return {
            texts.remove(id)
            items.remove(id)
            state.scores.remove(id)
            val selected = selected
            schedule(Task.RemoveItem) {
                filterItems()
                if (selected?.getAttribute("id") == id) selectFirstItem()
                emit()
            }
        }
    }

    /** Returns the function that removes the group. */
    fun addGroup(id: String): () -> Unit {
        groups.getOrPut(id) { mutableSetOf() }
        return {
            texts.remove(id)
            groups.remove(id)
        }
    }

    // Scores, filtering and order

    private fun scoreOf(id: String?) = state.scores[id] ?: 0.0

    fun isShown(id: String) = scoreOf(id) > 0

    private fun score(value: String, keywords: List<String>) =
        if (value.isEmpty()) 0.0 else options.filter(value, state.search, keywords)

    private val isIdle get() = state.search.isEmpty() || !options.shouldFilter

    private fun filterItems() {
        if (isIdle) {
            state.count = items.size
            return
        }
        state.groups = mutableSetOf()
        var count = 0
        for (id in items) {
            val value = texts[id]?.value.orEmpty()
            val keywords = texts[id]?.keywords.orEmpty()
            val rank = score(value, keywords)
            state.scores[id] = rank
            if (rank > 0) count++
        }
        for ((id, members) in groups) {
            if (members.any(::isShown)) state.groups.add(id)
        }
        state.count = count
    }

    /** Moves the items into the order of their scores, and the groups into that of their best items. */
    private fun sort() {
        val list = list
        if (isIdle || list == null) return
        val best = state.groups.map { id ->
            id to groups[id].orEmpty().fold(0.0) { best, item -> max(scoreOf(item), best) }
        }

        for (item in validItems.sortedByDescending { scoreOf(it.getAttribute("id")) }) {
            val parent = item.closest(GROUP_ITEMS) ?: list
            val child = if (item.parentElement == parent) item else item.closest("$GROUP_ITEMS > *")
            child?.let(parent::appendChild)
        }

        for ((id, _) in best.sortedByDescending { (_, score) -> score }) {
            val element = list.querySelector("""$GROUP[$VALUE_ATTRIBUTE="${encodeURIComponent(id)}"]""")
            element?.parentElement?.appendChild(element)
        }
    }

    // The selection

    private val selected get() = list?.querySelector(SELECTED_ITEM)

    private val validItems get() = list?.queryAll(VALID_ITEM).orEmpty()

    private fun selectFirstItem() {
        val first = validItems.find { it.getAttribute("aria-disabled") != "true" }
        setValue(first?.getAttribute(VALUE_ATTRIBUTE)?.ifEmpty { null })
    }

    private fun scrollToSelected() {
        val item = selected ?: return
        if (item.parentElement?.firstChild == item) {
            // The first item of a group: the heading should be in view too.
            item.closest(GROUP)?.querySelector(GROUP_HEADING)?.scrollToNearest()
        }
        item.scrollToNearest()
    }

    private fun select(item: Element?) {
        if (item != null) setValue(item.getAttribute(VALUE_ATTRIBUTE))
    }

    /** Counts the items and then queries them again, as cmdk does. */
    private fun selectEnd(direction: Direction) {
        val index = if (direction == Direction.Next) validItems.lastIndex else 0
        select(validItems.getOrNull(index))
    }

    private fun selectBeside(direction: Direction) {
        val selected = selected
        val items = validItems
        val index = items.indexOfFirst { it == selected } + if (direction == Direction.Next) 1 else -1
        select(
            when {
                options.loop && index < 0 -> items.lastOrNull()
                options.loop && index == items.size -> items.firstOrNull()
                else -> items.getOrNull(index)
            },
        )
    }

    private fun siblingGroup(group: Element, direction: Direction): Element? {
        fun step(element: Element) =
            if (direction == Direction.Next) element.nextElementSibling else element.previousElementSibling
        return generateSequence(step(group), ::step).find { it.matches(GROUP) }
    }

    private fun selectInNextGroup(direction: Direction) {
        var group = selected?.closest(GROUP)
        var item: Element? = null
        while (group != null && item == null) {
            group = siblingGroup(group, direction)
            item = group?.querySelector(VALID_ITEM)
        }
        if (item != null) select(item) else selectBeside(direction)
    }

    private fun move(event: KeyEvent, direction: Direction) {
        event.preventDefault()
        when {
            event.metaKey -> selectEnd(direction)
            event.altKey -> selectInNextGroup(direction)
            else -> selectBeside(direction)
        }
    }

    fun onKeyDown(event: KeyEvent) {
        if (event.defaultPrevented || event.nativeEvent.isComposing || event.keyCode == 229) return
        val isVimKey = options.vimBindings && event.ctrlKey
        when (event.key) {
            "n", "j" -> if (isVimKey) move(event, Direction.Next)
            "ArrowDown" -> move(event, Direction.Next)
            "p", "k" -> if (isVimKey) move(event, Direction.Previous)
            "ArrowUp" -> move(event, Direction.Previous)
            "Home" -> {
                event.preventDefault()
                selectEnd(Direction.Previous)
            }
            "End" -> {
                event.preventDefault()
                selectEnd(Direction.Next)
            }
            "Enter" -> {
                event.preventDefault()
                selected?.dispatchEvent(Event(SELECT_EVENT))
            }
        }
    }
}
