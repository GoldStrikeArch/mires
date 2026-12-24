// The driver of libraries/react-flow/reference.mjs: it builds a graph, mounts the application and clicks, drags, pans
// and edits.
@file:OptIn(ExperimentalJsExport::class)

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.sqrt

external interface Input {
    val seed: Int
    val salt: Int
    val nodes: Int
    val extraEdges: Int
    val width: Double
    val height: Double
    val visibleOnly: Boolean
    val steps: Int
    val ticks: Int
    val script: Array<String>
    val detail: Boolean
}

private class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val bits = (t xor (t ushr 14)).toDouble()
        return (if (bits < 0.0) bits + 4294967296.0 else bits) / 4294967296.0
    }

    /** A whole number below `n`. */
    fun below(n: Double): Int = floor(next() * n).toInt()
    fun below(n: Int): Int = floor(next() * n).toInt()
}

private fun hashString(start: Int, s: String): Int {
    var hash = start
    for (char in s) hash = hash * 31 + char.code
    return hash
}

@JsExport
fun run(input: Input): Array<Any> = Run(input).run()

private class Run(private val input: Input) {
    private val random = Mulberry32(input.seed)
    private val content = Mulberry32(input.seed + input.salt)
    private val columns = ceil(sqrt(input.nodes.toDouble())).toInt()
    private val initialNodes = ArrayList<FlowNode>()
    private val initialEdges = ArrayList<FlowEdge>()
    private val stores = Stores(Transform(0.0, 0.0, 1.0), input.width, input.height)
    private val handle = AppHandle()
    private var nodeCount: Int
    private var edgeCount: Int

    init {
        for (i in 0 until input.nodes) initialNodes.add(makeNode(i))
        for (i in 1 until input.nodes) {
            val source = max(0, i - 1 - random.below(columns + 1))
            initialEdges.add(FlowEdge("e${initialEdges.size}", "n$source", "n$i"))
            if (random.below(100) < input.extraEdges) {
                initialEdges.add(FlowEdge("e${initialEdges.size}", "n${random.below(i)}", "n$i"))
            }
        }
        nodeCount = initialNodes.size
        edgeCount = initialEdges.size
    }

    private fun makeNode(i: Int): FlowNode {
        val width = 100.0 + content.below(80)
        val height = 36.0 + content.below(20)
        val x = (i % columns) * 220.0 + content.below(40)
        val y = (i / columns) * 130.0 + content.below(40)
        return FlowNode(
            id = "n$i", position = XYPosition(x, y), data = NodeData("Node $i"), width = width, height = height,
            handles = arrayOf(
                NodeHandle(null, HandleType.Target, Position.Top, width / 2 - 3, -3.0, 6.0, 6.0),
                NodeHandle(null, HandleType.Source, Position.Bottom, width / 2 - 3, height - 3, 6.0, 6.0),
            ),
        )
    }

    fun run(): Array<Any> {
        val host = document.createElement("div")
        document.body.appendChild(host)
        val root = createRoot(host)
        try {
            flushSync {
                root.render(jsx(App, props<AppProps> {
                    initialNodes = this@Run.initialNodes
                    initialEdges = this@Run.initialEdges
                    handle = this@Run.handle
                    stores = this@Run.stores
                    onlyRenderVisibleElements = input.visibleOnly
                }))
            }
            return steps(host)
        } finally {
            flushSync { root.unmount() }
            host.remove()
        }
    }

    private fun click(element: Node) {
        flushSync { element.dispatchEvent(MouseEvent("click", props { bubbles = true })) }
    }

    private fun steps(host: Node): Array<Any> {
        val out = arrayListOf<Any>()
        val viewport = host.querySelector(".react-flow__viewport")
        val edgeLayer = viewport.children.item(0)
        val nodeLayer = viewport.children.item(1)
        fun randomChild(layer: Node): Node = layer.children.item(random.below(layer.childElementCount))
        var hash = 0

        fun look(op: String) {
            val nodeTotal = nodeLayer.childElementCount
            val edgeTotal = edgeLayer.childElementCount
            if (nodeTotal > 0) hash = hashString(hash, randomChild(nodeLayer).style.transform)
            if (edgeTotal > 0) hash = hashString(hash, randomChild(edgeLayer).querySelector("path").getAttribute("d"))
            val nodes = stores.nodesStore.state
            val edges = stores.edgesStore.state
            out.add(
                arrayOf<Any>(
                    op, nodes.nodes.size, nodes.nodeLookup.size, edges.edges.size, edges.connectionLookup.size, nodeTotal,
                    edgeTotal, viewport.style.transform, hash,
                )
            )
            if (input.detail) out.add(host.innerHTML)
        }

        look("mount")
        for (step in 0 until input.steps) {
            val op = input.script[step % input.script.size]
            when (op) {
                "drag" -> drag(nodeLayer)
                "select" -> if (nodeLayer.childElementCount > 0) click(randomChild(nodeLayer))
                "edge" -> if (edgeLayer.childElementCount > 0) {
                    click(randomChild(edgeLayer).querySelector(".react-flow__edge-interaction"))
                }
                "pan" -> pan()
                "zoom" -> zoom()
                "label" -> label()
                "add" -> add()
                "remove" -> remove()
            }
            look(op)
        }
        return out.toTypedArray()
    }

    /** The selected nodes, or a random visible one, follow the pointer. */
    private fun drag(nodeLayer: Node) {
        val nodeLookup = stores.nodesStore.state.nodeLookup
        val items = stringMap<DragItem>()
        for (node in nodeLookup.values) if (node.selected == true) items[node.id] = DragItem(node.position)
        if (items.size == 0 && nodeLayer.childElementCount > 0) {
            val id = nodeLayer.children.item(random.below(nodeLayer.childElementCount)).getAttribute("data-id")
            items[id] = DragItem(nodeLookup[id]!!.position)
        }
        for (tick in input.ticks downTo 0) {
            val dx = random.below(21) - 8
            val dy = random.below(17) - 6
            for (entry in items) {
                val position = entry.value.position
                entry.setValue(DragItem(XYPosition(position.x + dx, position.y + dy)))
            }
            flushSync { stores.updateNodePositions(items, tick > 0) }
        }
    }

    private fun pan() {
        val viewportStore = stores.viewportStore
        repeat(input.ticks) {
            val transform = viewportStore.state.transform
            val x = transform.x - random.below(60) + 20
            val y = transform.y - random.below(40) + 12
            val next = Transform(x, y, transform.zoom)
            flushSync { viewportStore.setState(viewportStore.state.copy(next)) }
        }
    }

    private fun zoom() {
        val viewportStore = stores.viewportStore
        val zoom = doubleArrayOf(0.5, 0.75, 1.0, 1.25)[random.below(4)]
        val span = columns * 130 * zoom
        flushSync {
            val x = -random.below(span).toDouble()
            val y = -random.below(span).toDouble()
            viewportStore.setState(viewportStore.state.copy(Transform(x, y, zoom)))
        }
    }

    private fun label() {
        val changes = ArrayList<DataChange>()
        val nodes = handle.current.nodes
        if (nodes.isNotEmpty()) {
            repeat(5) {
                val id = nodes[random.below(nodes.size)].id
                changes.add(DataChange(id, NodeData("Renamed $id ${content.below(1000)}")))
            }
        }
        flushSync { handle.current.setNodes { current -> NodeChangeset(changes).applyTo(current) } }
    }

    private fun add() {
        val nodes = handle.current.nodes
        val added = ArrayList<AddChange<FlowNode>>()
        val edges = ArrayList<FlowEdge>()
        repeat(5) {
            val node = makeNode(nodeCount++)
            val source = if (nodes.isNotEmpty()) nodes[random.below(nodes.size)].id else node.id
            added.add(AddChange(node.id, node))
            edges.add(FlowEdge("e${edgeCount++}", source, node.id))
        }
        flushSync {
            handle.current.setNodes { current -> NodeChangeset(added).applyTo(current) }
            handle.current.setEdges { current -> current + edges }
        }
    }

    private fun remove() {
        val nodes = handle.current.nodes
        if (nodes.size <= 1) return
        val id = nodes[random.below(nodes.size)].id
        flushSync {
            handle.current.setNodes { current -> NodeChangeset(listOf(RemoveChange(id))).applyTo(current) }
            handle.current.setEdges { current -> current.filter { it.source != id && it.target != id } }
        }
    }
}
