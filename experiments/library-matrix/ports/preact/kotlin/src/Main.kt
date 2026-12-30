// The driver of libraries/preact/app.mjs: it clicks through the app and reports what the DOM shows.
@file:OptIn(ExperimentalJsExport::class)

internal external interface PageNode : DomNode {
    val children: PageNodes
    val childNodes: PageNodes
    val nodeName: String
    val isConnected: Boolean
    val textContent: String
    val innerHTML: String
    override val firstChild: PageNode
    fun appendChild(node: DomNode)
    fun querySelector(selector: String): PageNode
    fun querySelectorAll(selector: String): PageNodes
    fun click()
    fun dispatchEvent(event: InputEvent): Boolean
}

internal external interface PageNodes {
    val length: Int
    fun item(index: Int): PageNode
}

internal external interface EventInit {
    var bubbles: Boolean
}

@JsName("Event")
internal external class InputEvent(type: String, init: EventInit)

internal external interface MutationRecord {
    val type: String
    val target: PageNode
    val addedNodes: PageNodes
    val removedNodes: PageNodes
    val attributeName: String
}

internal external interface ObserverInit {
    var attributes: Boolean
    var characterData: Boolean
    var childList: Boolean
    var subtree: Boolean
}

internal external class MutationObserver(callback: () -> Unit) {
    fun observe(node: DomNode, init: ObserverInit)
    fun takeRecords(): Array<MutationRecord>
    fun disconnect()
}

public external interface Input {
    public val seed: Int
    public val salt: Int
    public val rows: Int
    public val depth: Int
    public val breadth: Int
    public val text: String
    public val repeat: Int
    public val script: Array<String>
    public val detail: Boolean
}

/** A plain JS object filled in place. */
private inline fun <T : Any> jsObject(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)

/**
 * Synchronous rendering as `act` in preact/test-utils does it: Preact hands over its flushes, the
 * driver runs them once the event has been dispatched.
 */
private object Scheduler {
    private var rerender: (() -> Unit)? = null
    private var effects: (() -> Unit)? = null

    fun install() {
        CurrentHooks.install()
        Options.debounceRendering = { rerender = it }
        Options.requestAnimationFrame = { effects = it }
    }

    fun settle() {
        while (true) {
            val flush = rerender?.also { rerender = null } ?: effects?.also { effects = null } ?: return
            flush()
        }
    }
}

private const val SAMPLED = 8

private class Sample(val node: PageNode, val id: String)

private class Session(private val input: Input) {
    private val random = Random(input.seed)
    private val host = document.createElement("div").unsafeCast<PageNode>()
    private val root = Root(host)
    private val observer = MutationObserver {}
    private var mounts = 0
    private val out = ArrayList<Any>()

    private fun mount() {
        mounts++
        root.render(App(AppProps(input.rows, input.depth, input.breadth, "mount $mounts")))
    }

    private fun clickAny(selector: String) {
        val nodes = host.querySelectorAll(selector)
        if (nodes.length > 0) nodes.item(random.below(nodes.length)).click()
    }

    private fun perform(step: String) {
        when (step) {
            "select" -> clickAny(".col-md-4 a")
            "remove" -> clickAny(".col-md-1 a")
            "bump", "toggle", "fuse", "retry" -> clickAny(".$step")
            "type" -> {
                val field = host.querySelector("#text")
                field.value += input.text
                field.dispatchEvent(InputEvent("input", jsObject { bubbles = true }))
            }
            "render" -> mount()
            "remount" -> {
                root.render(null)
                mount()
            }
            else -> host.querySelector("#$step").click()
        }
    }

    private fun rows() = host.querySelector("tbody").children

    private fun sampleRows(): List<Sample> {
        val rows = rows()
        return List(minOf(SAMPLED, rows.length)) {
            val node = rows.item(it * rows.length / SAMPLED)
            Sample(node, node.firstChild.textContent)
        }
    }

    private fun report(before: List<Sample>) {
        val rows = rows()
        val kept = before.count { it.node.isConnected && it.node.firstChild.textContent == it.id }
        val line = arrayListOf<Any>(rows.length, kept, host.querySelectorAll(".danger").length, Journal.entries.size)
        if (rows.length > 0) {
            listOf(0, rows.length / 2, rows.length - 1).mapTo(line) { rows.item(it).textContent }
        }
        out.add(line.toTypedArray())
        if (input.detail) {
            out.add(host.innerHTML)
            out.add(observer.takeRecords().joinToString(" ", transform = ::describe))
        }
    }

    private fun describe(record: MutationRecord): String {
        val target = record.target
        return when (record.type) {
            "childList" -> "${target.nodeName}+${record.addedNodes.length}-${record.removedNodes.length}"
            "attributes" -> "${target.nodeName}@${record.attributeName}"
            else -> "~${target.data}"
        }
    }

    private fun play() {
        mount()
        Scheduler.settle()
        report(emptyList())
        repeat(input.repeat) {
            for (step in input.script) {
                val before = sampleRows()
                perform(step)
                Scheduler.settle()
                report(before)
            }
        }
        out.add(hashText(0, host.innerHTML))
    }

    fun run(): Array<Any> {
        document.body.unsafeCast<PageNode>().appendChild(host)
        if (input.detail) {
            observer.observe(host, jsObject {
                attributes = true
                characterData = true
                childList = true
                subtree = true
            })
        }
        try {
            play()
        } finally {
            root.render(null)
            Scheduler.settle()
            observer.disconnect()
            host.remove()
        }
        val journal = Journal.entries
        out.add(arrayOf<Any>(host.childNodes.length, journal.size, journal.fold(0, ::hashText)))
        if (input.detail) out.add(journal.toTypedArray())
        return out.toTypedArray()
    }
}

@JsExport
public fun run(input: Input): Array<Any> {
    seed(input.seed + input.salt, 1 + input.salt)
    Journal.clear()
    Scheduler.install()
    return Session(input).run()
}
