// Graph of @dagrejs/graphlib 4: a directed or undirected (multi)graph keyed by string ids. The maps
// are the string-keyed ones of the standard library: they iterate in insertion order, and a key that is
// removed and added again moves to the end.
package dagre

/** The name under which [Graph.children] lists the nodes without a parent. */
const val ROOT_ID = "\u0000"

private const val DELIMITER = "\u0001"
private const val DEFAULT_EDGE_NAME = "\u0000"

class Edge(val v: String, val w: String, val name: String?)

private fun edgeId(directed: Boolean, v: String, w: String, name: String?): String {
    val swap = !directed && v > w
    val first = if (swap) w else v
    val second = if (swap) v else w
    return first + DELIMITER + second + DELIMITER + (name ?: DEFAULT_EDGE_NAME)
}

/** A graph with a label of type [G], node labels [N] and edge labels [E]. */
class Graph<G, N : Any, E : Any>(
    val label: G,
    private val directed: Boolean = true,
    val multigraph: Boolean = false,
    private val compound: Boolean = false,
    /** Gives the label of a node that is created without one. */
    private val defaultNodeLabel: ((v: String) -> N?)? = null,
) {
    private val nodes = linkedStringMapOf<N?>()
    private val inEdges = linkedStringMapOf<LinkedHashMap<String, Edge>>()
    private val outEdges = linkedStringMapOf<LinkedHashMap<String, Edge>>()
    private val preds = linkedStringMapOf<LinkedHashMap<String, Int>>()
    private val sucs = linkedStringMapOf<LinkedHashMap<String, Int>>()
    private val edgeObjs = linkedStringMapOf<Edge>()
    private val edgeLabels = linkedStringMapOf<E>()
    private val parents = linkedStringMapOf<String>()
    private val childSets = linkedStringMapOf<LinkedHashSet<String>>()

    var nodeCount = 0
        private set
    var edgeCount = 0
        private set

    init {
        if (compound) childSets[ROOT_ID] = linkedStringSetOf()
    }

    // --- nodes

    fun nodes(): ArrayList<String> = ArrayList(nodes.keys)

    fun sources(): ArrayList<String> = nodes().filterTo(ArrayList()) { inEdges(it).isEmpty() }

    fun setNode(v: String, label: N) {
        if (nodes.containsKey(v)) nodes[v] = label else addNode(v, label)
    }

    /** `setNode(v)`: adds the node with the default label unless it exists. */
    fun ensureNode(v: String) {
        if (!nodes.containsKey(v)) addNode(v, defaultNodeLabel?.invoke(v))
    }

    private fun addNode(v: String, label: N?) {
        nodes[v] = label
        if (compound) {
            parents[v] = ROOT_ID
            childSets[v] = linkedStringSetOf()
            childSets[ROOT_ID]!!.add(v)
        }
        inEdges[v] = linkedStringMapOf()
        preds[v] = linkedStringMapOf()
        outEdges[v] = linkedStringMapOf()
        sucs[v] = linkedStringMapOf()
        nodeCount++
    }

    fun node(v: String): N = nodes[v]!!

    fun nodeOrNull(v: String): N? = nodes[v]

    fun hasNode(v: String): Boolean = nodes.containsKey(v)

    fun removeNode(v: String) {
        if (!nodes.containsKey(v)) return
        nodes.remove(v)
        if (compound) {
            removeFromParentsChildList(v)
            parents.remove(v)
            for (child in children(v)) setParent(child, ROOT_ID)
            childSets.remove(v)
        }
        for (id in ArrayList(inEdges[v]!!.keys)) removeEdge(edgeObjs[id]!!)
        inEdges.remove(v)
        preds.remove(v)
        for (id in ArrayList(outEdges[v]!!.keys)) removeEdge(edgeObjs[id]!!)
        outEdges.remove(v)
        sucs.remove(v)
        nodeCount--
    }

    // --- hierarchy

    fun setParent(v: String, parent: String) {
        check(compound) { "Cannot set parent in a non-compound graph" }
        if (parent != ROOT_ID) {
            var p: String? = parent
            while (p != null) {
                check(p != v) { "Setting $parent as parent of $v would create a cycle" }
                p = parent(p)
            }
            ensureNode(parent)
        }
        ensureNode(v)
        removeFromParentsChildList(v)
        parents[v] = parent
        childSets[parent]!!.add(v)
    }

    private fun removeFromParentsChildList(v: String) {
        childSets[parents[v]!!]!!.remove(v)
    }

    fun parent(v: String): String? {
        if (!compound) return null
        val parent = parents[v]
        return if (parent == ROOT_ID) null else parent
    }

    fun children(v: String): ArrayList<String> {
        if (compound) {
            val children = childSets[v]
            return if (children != null) ArrayList(children) else ArrayList()
        }
        return if (v == ROOT_ID) nodes() else ArrayList()
    }

    // --- neighbours

    fun predecessors(v: String): ArrayList<String> = ArrayList(preds[v]!!.keys)

    fun successors(v: String): ArrayList<String> = ArrayList(sucs[v]!!.keys)

    fun neighbors(v: String): ArrayList<String> {
        val all = linkedStringSetOf().apply { addAll(predecessors(v)) }
        for (w in successors(v)) all.add(w)
        return ArrayList(all)
    }

    /** The nodes that a traversal goes to from [v]. */
    fun next(v: String): ArrayList<String> = if (directed) successors(v) else neighbors(v)

    // --- edges

    fun edges(): ArrayList<Edge> = ArrayList(edgeObjs.values)

    fun setEdge(v: String, w: String, label: E, name: String? = null) {
        val id = edgeId(directed, v, w, name)
        if (edgeLabels.containsKey(id)) {
            edgeLabels[id] = label
            return
        }
        check(name == null || multigraph) { "Cannot set a named edge when isMultigraph = false" }
        ensureNode(v)
        ensureNode(w)
        edgeLabels[id] = label
        val edge = if (!directed && v > w) Edge(w, v, name) else Edge(v, w, name)
        edgeObjs[id] = edge
        increment(preds[edge.w]!!, edge.v)
        increment(sucs[edge.v]!!, edge.w)
        inEdges[edge.w]!![id] = edge
        outEdges[edge.v]!![id] = edge
        edgeCount++
    }

    fun edge(e: Edge): E = edgeLabels[edgeId(directed, e.v, e.w, e.name)]!!

    fun edge(v: String, w: String): E? = edgeLabels[edgeId(directed, v, w, null)]

    fun hasEdge(v: String, w: String): Boolean = edgeLabels.containsKey(edgeId(directed, v, w, null))

    fun removeEdge(e: Edge) {
        val id = edgeId(directed, e.v, e.w, e.name)
        val edge = edgeObjs[id] ?: return
        val v = edge.v
        val w = edge.w
        edgeLabels.remove(id)
        edgeObjs.remove(id)
        decrement(preds[w]!!, v)
        decrement(sucs[v]!!, w)
        inEdges[w]!!.remove(id)
        outEdges[v]!!.remove(id)
        edgeCount--
    }

    fun inEdges(v: String): ArrayList<Edge> = if (directed) ArrayList(inEdges[v]!!.values) else nodeEdges(v)

    fun outEdges(v: String): ArrayList<Edge> = if (directed) ArrayList(outEdges[v]!!.values) else nodeEdges(v)

    fun nodeEdges(v: String): ArrayList<Edge> {
        val all = linkedStringMapOf<Edge>()
        all.putAll(inEdges[v]!!)
        all.putAll(outEdges[v]!!)
        return ArrayList(all.values)
    }
}

private fun increment(counts: LinkedHashMap<String, Int>, key: String) {
    val count = counts[key]
    counts[key] = if (count == null) 1 else count + 1
}

private fun decrement(counts: LinkedHashMap<String, Int>, key: String) {
    val count = counts[key]!!
    if (count == 1) counts.remove(key) else counts[key] = count - 1
}

// --- traversals

/** Nodes of [graph] in depth-first pre-order from [starts]. */
fun preorder(graph: Graph<*, *, *>, starts: ArrayList<String>): ArrayList<String> = traverse(graph, starts, false)

/** Nodes of [graph] in depth-first post-order from [starts]. */
fun postorder(graph: Graph<*, *, *>, starts: ArrayList<String>): ArrayList<String> = traverse(graph, starts, true)

private class Frame(val node: String, val neighbors: ArrayList<String>) {
    var next = 0
}

private fun traverse(graph: Graph<*, *, *>, starts: ArrayList<String>, post: Boolean): ArrayList<String> {
    val visited = stringSetOf()
    val result = ArrayList<String>()
    for (start in starts) {
        check(graph.hasNode(start)) { "Graph does not have node: $start" }
        if (visited.contains(start)) continue
        val stack = ArrayList<Frame>()
        fun enter(v: String) {
            visited.add(v)
            if (!post) result.add(v)
            stack.add(Frame(v, graph.next(v)))
        }
        enter(start)
        while (stack.size > 0) {
            val frame = stack[stack.size - 1]
            if (frame.next < frame.neighbors.size) {
                val w = frame.neighbors[frame.next++]
                if (!visited.contains(w)) enter(w)
            } else {
                stack.removeAt(stack.size - 1)
                if (post) result.add(frame.node)
            }
        }
    }
    return result
}
