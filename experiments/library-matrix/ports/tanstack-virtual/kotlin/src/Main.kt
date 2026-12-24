// The "variable" list of the TanStack Virtual documentation and its seeded user, after
// libraries/tanstack-virtual/reference.mjs.
@file:OptIn(ExperimentalJsExport::class)

import kotlin.math.floor
import kotlin.math.truncate

internal class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val bits = (t xor (t ushr 14)).toDouble()
        return (if (bits < 0.0) bits + 4294967296.0 else bits) / 4294967296.0
    }

    fun int(n: Int): Int = (next() * n).toInt()
}

/** `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. */
private fun mix(hash: Int, value: Double): Int {
    // The remainder has the sign of the sum, so it takes one step at most to the int range.
    val sum = truncate(hash * 31 + value) % 4294967296.0
    return when {
        sum >= 2147483648.0 -> (sum - 4294967296.0).toInt()
        sum < -2147483648.0 -> (sum + 4294967296.0).toInt()
        else -> sum.toInt()
    }
}

private class Handle {
    var current: Virtualizer? = null
}

private external interface ListProps {
    var sizes: DoubleArray
    var initialCount: Int
    var chunk: Int
    var height: Double
    var overscan: Int
    var handle: Handle
}

/** Props of an HTML element. */
private external interface Html {
    var ref: Ref<Node?>
    var type: String
    var className: String
    var style: Style
    var onClick: () -> Unit
    var children: Any
}

private external interface Style {
    var position: String
    var top: Int
    var left: Int
    var width: String
    var height: String
    var overflow: String
    var transform: String
}

private fun row(item: VirtualItem): Any = jsx("div", props<Html> {
    className = if (item.index % 2 != 0) "odd" else "even"
    style = props {
        position = "absolute"
        top = 0
        left = 0
        width = "100%"
        height = "${item.size}px"
        transform = "translateY(${item.start}px)"
    }
    children = "Row ${item.index}"
}, item.index).unsafeCast<Any>()

private fun list(p: ListProps): dynamic {
    val sizes = p.sizes
    val chunk = p.chunk
    val parentRef = useRef<Node?>(null)
    val counter = useState { p.initialCount }
    val setCount = counter[1]
    val virtualizer = useVirtualizer(
        Config(
            count = counter[0].unsafeCast<Int>(),
            getScrollElement = { parentRef.current },
            estimateSize = { index -> sizes[index] },
            overscan = p.overscan,
        )
    )
    virtualizer.shouldAdjustScrollPositionOnItemSizeChange = { _, _, _ -> false }
    p.handle.current = virtualizer
    return jsxs("div", props<Html> {
        className = "app"
        children = arrayOf<Any>(
            jsx("button", props<Html> {
                type = "button"
                onClick = { setCount({ value: Int -> value + chunk }) }
                children = "Load more"
            }),
            jsx("div", props<Html> {
                ref = parentRef
                className = "list"
                style = props {
                    height = "${p.height}px"
                    width = "400px"
                    overflow = "auto"
                }
                children = jsx("div", props<Html> {
                    style = props {
                        height = "${virtualizer.getTotalSize()}px"
                        width = "100%"
                        position = "relative"
                    }
                    val items = virtualizer.getVirtualItems()
                    children = Array(items.size) { k -> row(items[k]) }
                })
            }),
        )
    })
}

external interface Input {
    val seed: Int
    val salt: Int
    val count: Int
    val chunk: Int
    val grows: Int
    val height: Double
    val overscan: Int
    val steps: Int
    val detail: Boolean
}

@JsExport
fun run(input: Input): Array<Any> {
    val count = input.count
    val chunk = input.chunk
    val height = input.height
    val random = Mulberry32(input.seed)
    val content = Mulberry32(input.seed + input.salt)
    val sizes = DoubleArray(count + chunk * input.grows) { 24 + floor(content.next() * 57) }
    val handle = Handle()
    val host = document.createElement("div")
    document.body.appendChild(host)
    val root = createRoot(host)
    try {
        flushSync {
            root.render(jsx(::list, props<ListProps> {
                this.sizes = sizes
                this.initialCount = count
                this.chunk = chunk
                this.height = height
                this.overscan = input.overscan
                this.handle = handle
            }))
        }
        val out = arrayListOf<Any>()
        val button = host.querySelector("button")
        val list = host.querySelector(".list")
        val virtualizer = handle.current!!
        var hash = 0
        var rendered = 0
        var rows = count
        fun look() {
            val items = virtualizer.getVirtualItems()
            rendered += items.size
            for (item in items) hash = mix(mix(mix(hash, item.index.toDouble()), item.start), item.size)
        }
        fun scrollTo(top: Double) {
            list.scrollTop = top
            list.dispatchEvent(Event("scroll"))
            look()
        }
        look()
        if (input.detail) out.add(host.innerHTML)
        for (step in 0 until input.steps) {
            val op = random.int(100)
            if (op < 35) {
                val reach = virtualizer.getTotalSize() - height - 8
                scrollTo(8 + floor(random.next() * reach))
            } else if (op < 65) {
                val direction = if (random.int(2) == 0) 1 else -1
                repeat(4 + random.int(8)) {
                    scrollTo(list.scrollTop + direction * (8 + random.int(120)))
                }
            } else if (op < 85) {
                val items = virtualizer.getVirtualItems()
                val changes = 1 + random.int(6)
                flushSync {
                    repeat(changes) {
                        val index = items[random.int(items.size)].index
                        virtualizer.resizeItem(index, (24 + random.int(120)).toDouble())
                    }
                }
                look()
            } else if (op < 95) {
                val index = random.int(rows)
                val (offset, align) = virtualizer.getOffsetForIndex(index, Align.entries[random.int(4)])!!
                hash = mix(hash, align.label.length.toDouble())
                scrollTo(floor(offset))
            } else if (op < 98) {
                if (rows < sizes.size) {
                    rows += chunk
                    flushSync { button.click() }
                    look()
                }
            } else {
                flushSync { virtualizer.measure() }
                look()
            }
            if (input.detail || step % 50 == 49) {
                val items = virtualizer.getVirtualItems()
                out.add(
                    arrayOf<Any?>(
                        op, rows, items[0].index, items[items.size - 1].index, virtualizer.getTotalSize(),
                        virtualizer.scrollOffset, list.scrollTop, hash,
                    )
                )
            }
            if (input.detail) out.add(host.innerHTML)
        }
        out.add(arrayOf<Any>(rendered, hash))
        return out.toTypedArray()
    } finally {
        flushSync { root.unmount() }
        host.remove()
    }
}
