/** The user of program.mjs, who types, presses keys, clicks and edits the commands through DOM events. */
import kotlin.math.floor
import kotlin.math.min

private const val HOST_STYLE =
    "position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif"
private const val TYPOS = "etaoinshrdlu-_ .é"

internal sealed interface StepOutput

internal class Row(
    val op: String,
    val typed: String,
    val items: Int,
    val footer: String,
    val selected: String?,
    val isActive: Boolean,
    val isEmpty: Boolean,
    val scrollTop: Double,
    val rendered: Int,
    val selects: Int,
    val changes: Int,
    val hash: Int,
) : StepOutput

internal class Markup(val html: String) : StepOutput

internal fun runProgram(input: Input): List<StepOutput> {
    val user = User(input)
    try {
        return user.play()
    } finally {
        user.leave()
    }
}

/** React's ids count up for the lifetime of the page: number them by first appearance. */
private fun normaliseIds(html: String): String {
    val seen = mutableMapOf<String, Int>()
    return Regex("radix-_r_([^_]*)_").replace(html) { match ->
        "#${seen.getOrPut(match.groupValues[1]) { seen.size }}"
    }
}

/** The characters, which can be two units long. */
private fun characters(text: String): List<String> = buildList {
    var start = 0
    while (start < text.length) {
        val end = if (text[start].isHighSurrogate() && start + 1 < text.length) start + 2 else start + 1
        add(text.substring(start, end))
        start = end
    }
}

private class User(private val input: Input) {
    private val random = mulberry32(input.seed)
    private val generator = CatalogGenerator(
        random = mulberry32(input.seed + input.salt),
        distinct = input.distinct,
        disabledShare = input.disabled,
        blank = input.blank,
        pinned = input.pinned,
    )
    private val app = App()
    private val log = Log()
    private val host = document.createElement("div")
    private val root: Root
    private val box by lazy { host.querySelector("[cmdk-input]")!! }
    private val list by lazy { host.querySelector("[cmdk-list]")!! }
    private val output = mutableListOf<StepOutput>()
    private var filtering = input.filtering

    /** The characters the user is still going to type. */
    private var target = emptyList<String>()

    init {
        host.style.cssText = HOST_STYLE
        document.body.appendChild(host)
        root = createRoot(host)
    }

    fun play(): List<StepOutput> {
        val setup = Setup(
            catalog = generator.newCatalog(input.commands, input.groups),
            log = log,
            filter = if (input.filter == "words") ::wordFilter else ::commandScore,
            filtering = input.filtering,
            loop = input.loop,
            vim = input.vim,
            keyboardOnly = input.keyboardOnly,
            pinned = input.pinned,
            controlled = input.controlled,
            controlledSearch = input.controlledSearch,
        )
        act { root.render(fragment(palette(PaletteProps(setup, app)), pulse(app))) }
        look("mount")
        for (n in 0 until input.steps) {
            val op = input.script[n % input.script.size]
            step(op)
            look(op)
        }
        return output
    }

    fun leave() {
        flushSync { root.unmount() }
        host.remove()
    }

    private fun act(action: () -> Unit) {
        flushSync(action)
        repeat(2) { flushSync { app.setPulse { it + 1 } } }
    }

    // What the page shows

    private fun look(op: String) {
        val items = list.queryAll("[cmdk-item]")
        for (n in items.indices step input.stride) {
            log.hash = hashString(mix(log.hash, n), items[n].getAttribute(VALUE_ATTRIBUTE).orEmpty())
        }
        for (group in list.queryAll("[cmdk-group]")) {
            val hash = hashString(log.hash, group.getAttribute(VALUE_ATTRIBUTE).orEmpty())
            log.hash = mix(hash, if (group.hidden) 1 else 0)
        }
        val selected = list.querySelector("""[cmdk-item][aria-selected="true"]""")
        val active = box.getAttribute("aria-activedescendant")
        output += Row(
            op = op,
            typed = box.value,
            items = items.size,
            footer = host.querySelector("footer")!!.textContent,
            selected = selected?.getAttribute(VALUE_ATTRIBUTE),
            isActive = active != null && active == selected?.id,
            isEmpty = list.querySelector("[cmdk-empty]") != null,
            scrollTop = floor(list.scrollTop + 0.5),
            rendered = log.rendered,
            selects = log.selects,
            changes = log.changes,
            hash = log.hash,
        )
        if (input.detail) output += Markup(normaliseIds(host.innerHTML))
    }

    // What the user does

    private fun int(count: Int) = (random() * count).toInt()

    /** Replaces the end of the text, as typing, pasting and deleting do, and tells the page. */
    private fun edit(start: Int, text: String) = act {
        box.setRangeText(text, start, box.value.length, "end")
        box.dispatchEvent(Event("input", props { bubbles = true }))
    }

    private fun append(text: String) = edit(box.value.length, text)

    private fun press(
        key: String,
        ctrl: Boolean = false,
        alt: Boolean = false,
        meta: Boolean = false,
        composing: Boolean = false,
    ) {
        val event = KeyboardEvent("keydown", props {
            bubbles = true
            cancelable = true
            this.key = key
            ctrlKey = ctrl
            altKey = alt
            metaKey = meta
            isComposing = composing
        })
        act { box.dispatchEvent(event) }
    }

    private fun point(event: () -> Event) {
        val items = list.queryAll("[cmdk-item]")
        if (items.isEmpty()) return
        val item = items[int(min(items.size, 40))]
        act { item.dispatchEvent(event()) }
    }

    /** Some of the characters of a command's name, in order: what a user remembers of it. */
    private fun chooseTarget(): List<String> {
        val commands = app.catalog.commands
        if (commands.isEmpty()) return listOf("?")
        val name = commands[generator.pick(commands.size)].name
        val text = if (generator.pick(4) == 0) name else name.lowercase()
        return characters(text).filter { generator.pick(100) < input.recall }.ifEmpty { listOf("e") }.take(input.length)
    }

    private fun change(update: (Catalog) -> Catalog) = act { app.setCatalog(update) }

    private fun randomCommand(): Command? {
        val commands = app.catalog.commands
        return if (commands.isEmpty()) null else commands[int(commands.size)]
    }

    private fun randomPlace() = int(app.catalog.groups.size + 1)

    private fun step(op: String) {
        when (op) {
            "type" -> {
                if (target.isEmpty()) target = chooseTarget()
                val character = target.first()
                target = target.drop(1)
                append(character)
            }
            "typo" -> append(TYPOS[generator.pick(TYPOS.length)].toString())
            "back" -> {
                val text = box.value
                edit(text.length - characters(text).lastOrNull().orEmpty().length, "")
            }
            "clear" -> {
                target = emptyList()
                edit(0, "")
            }
            "paste" -> {
                val text = chooseTarget().joinToString("")
                target = emptyList()
                edit(0, text)
            }
            "down" -> press("ArrowDown")
            "up" -> press("ArrowUp")
            "ctrl-n", "ctrl-p", "ctrl-j", "ctrl-k" -> press(op.removePrefix("ctrl-"), ctrl = true)
            "alt-down" -> press("ArrowDown", alt = true)
            "alt-up" -> press("ArrowUp", alt = true)
            "meta-down" -> press("ArrowDown", meta = true)
            "meta-up" -> press("ArrowUp", meta = true)
            "home" -> press("Home")
            "end" -> press("End")
            "enter" -> press("Enter")
            "compose" -> press("Enter", composing = true)
            "letter" -> press("n")
            "hover" -> point { PointerEvent("pointermove", props { bubbles = true }) }
            "click" -> point { MouseEvent("click", props { bubbles = true; cancelable = true }) }
            "add" -> {
                val command = generator.newCommand()
                val place = randomPlace()
                change { it.withCommand(place, command) }
            }
            "remove" -> randomCommand()?.let { command -> change { it.withoutCommand(command.id) } }
            "regroup" -> randomCommand()?.let { command ->
                val place = randomPlace()
                change { it.withoutCommand(command.id).withCommand(place, command) }
            }
            "rename" -> randomCommand()?.let { command ->
                val renamed = command.copy(name = generator.newName())
                change { it.replaceCommand(renamed) }
            }
            "disable" -> randomCommand()?.let { command ->
                val toggled = command.copy(disabled = !command.disabled)
                change { it.replaceCommand(toggled) }
            }
            "add-group" -> {
                val group = generator.newGroup(2)
                change { it.withGroup(group) }
            }
            "drop-group" -> {
                val groups = app.catalog.groups
                if (groups.isNotEmpty()) {
                    val id = groups[int(groups.size)].id
                    change { it.withoutGroup(id) }
                }
            }
            "filtering" -> {
                filtering = !filtering
                val next = filtering
                act { app.setFiltering { next } }
            }
            else -> error("unknown operation $op")
        }
    }
}
