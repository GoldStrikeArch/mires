// The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.
package force

import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sqrt

/** d3's force function and its `initialize` method. */
interface Force {
    fun initialize(nodes: Array<Node>, random: Random)
    fun apply(alpha: Double)
}

class ManyBody(private val strength: Double, theta: Double, distanceMax: Double = Double.POSITIVE_INFINITY) : Force {
    private var nodes = emptyArray<Node>()
    private var random: Random = { 0.0 }
    private var strengths = DoubleArray(0)
    private val distanceMin2 = 1.0
    private val distanceMax2 = distanceMax * distanceMax
    private val theta2 = theta * theta

    override fun initialize(nodes: Array<Node>, random: Random) {
        this.nodes = nodes
        this.random = random
        strengths = DoubleArray(nodes.size)
        for (node in nodes) strengths[node.index] = strength
    }

    override fun apply(alpha: Double) {
        val nodes = nodes
        val tree = Quadtree(nodes, { it.x }, { it.y })
        tree.visitAfter { quad, _, _, _, _ -> accumulate(quad) }
        for (node in nodes) {
            tree.visit { quad, x1, _, x2, _ -> apply(quad, x1, x2, node, alpha) }
        }
    }

    private fun accumulate(quad: Quad) {
        var strength = 0.0
        val children = quad.children
        if (children != null) {
            // For internal nodes, accumulate forces from child quadrants.
            var weight = 0.0
            var x = 0.0
            var y = 0.0
            for (i in 0 until 4) {
                val q = children[i] ?: continue
                val c = abs(q.value)
                if (c != 0.0) {
                    strength += q.value
                    weight += c
                    x += c * q.x
                    y += c * q.y
                }
            }
            quad.x = x / weight
            quad.y = y / weight
        } else {
            // For leaf nodes, accumulate forces from coincident quadrants.
            quad.x = quad.data!!.x
            quad.y = quad.data.y
            var q: Quad? = quad
            while (q != null) {
                strength += strengths[q.data!!.index]
                q = q.next
            }
        }
        quad.value = strength
    }

    private fun apply(quad: Quad, x1: Double, x2: Double, node: Node, alpha: Double): Boolean {
        val value = quad.value
        if (value == 0.0) return true

        var x = quad.x - node.x
        var y = quad.y - node.y
        val w = x2 - x1
        var l = x * x + y * y

        // Apply the Barnes-Hut approximation if possible.
        // Limit forces for very close nodes; randomize direction if coincident.
        if (w * w / theta2 < l) {
            if (l < distanceMax2) {
                if (x == 0.0) {
                    x = jiggle(random)
                    l += x * x
                }
                if (y == 0.0) {
                    y = jiggle(random)
                    l += y * y
                }
                if (l < distanceMin2) l = sqrt(distanceMin2 * l)
                node.vx += x * value * alpha / l
                node.vy += y * value * alpha / l
            }
            return true
        }

        // Otherwise, process points directly.
        if (quad.children != null || l >= distanceMax2) return false

        // Limit forces for very close nodes; randomize direction if coincident.
        if (quad.data !== node || quad.next != null) {
            if (x == 0.0) {
                x = jiggle(random)
                l += x * x
            }
            if (y == 0.0) {
                y = jiggle(random)
                l += y * y
            }
            if (l < distanceMin2) l = sqrt(distanceMin2 * l)
        }

        var q: Quad? = quad
        while (q != null) {
            val data = q.data!!
            if (data !== node) {
                val s = strengths[data.index] * alpha / l
                node.vx += x * s
                node.vy += y * s
            }
            q = q.next
        }
        return false
    }
}

/** A link by node ids, as the caller gives it. */
class LinkIds(val source: Int, val target: Int)

/** A link whose ends are resolved: d3 replaces the ids in the link by the nodes. */
class ResolvedLink(val index: Int, val source: Node, val target: Node)

class Link(private val ids: List<LinkIds>, private val distance: Double, private val iterations: Int) : Force {
    private var links = emptyArray<ResolvedLink>()
    private var random: Random = { 0.0 }
    private var strengths = DoubleArray(0)
    private var distances = DoubleArray(0)
    private var bias = DoubleArray(0)

    override fun initialize(nodes: Array<Node>, random: Random) {
        this.random = random
        val m = ids.size
        val nodeById = HashMap<Int, Node>()
        for (node in nodes) nodeById[node.index] = node
        fun find(id: Int): Node = nodeById[id] ?: error("node not found: $id")
        val count = IntArray(nodes.size)
        links = Array(m) { i ->
            val link = ResolvedLink(i, find(ids[i].source), find(ids[i].target))
            count[link.source.index]++
            count[link.target.index]++
            link
        }
        bias = DoubleArray(m) { i ->
            val source = count[links[i].source.index]
            val target = count[links[i].target.index]
            source.toDouble() / (source + target)
        }
        strengths = DoubleArray(m) { i -> 1.0 / min(count[links[i].source.index], count[links[i].target.index]) }
        distances = DoubleArray(m) { distance }
    }

    override fun apply(alpha: Double) {
        val links = links
        val strengths = strengths
        val distances = distances
        val bias = bias
        for (k in 0 until iterations) {
            for (i in links.indices) {
                val source = links[i].source
                val target = links[i].target
                var x = target.x + target.vx - source.x - source.vx
                if (x == 0.0 || x.isNaN()) x = jiggle(random)
                var y = target.y + target.vy - source.y - source.vy
                if (y == 0.0 || y.isNaN()) y = jiggle(random)
                var l = sqrt(x * x + y * y)
                l = (l - distances[i]) / l * alpha * strengths[i]
                x *= l
                y *= l
                var b = bias[i]
                target.vx -= x * b
                target.vy -= y * b
                b = 1.0 - b
                source.vx += x * b
                source.vy += y * b
            }
        }
    }
}

class Collide(private val radius: Double, private val iterations: Int) : Force {
    private var nodes = emptyArray<Node>()
    private var random: Random = { 0.0 }
    private var radii = DoubleArray(0)
    private val strength = 1.0

    override fun initialize(nodes: Array<Node>, random: Random) {
        this.nodes = nodes
        this.random = random
        radii = DoubleArray(nodes.size)
        for (node in nodes) radii[node.index] = radius
    }

    private fun prepare(quad: Quad) {
        val children = quad.children
        if (children == null) {
            quad.r = radii[quad.data!!.index]
            return
        }
        quad.r = 0.0
        for (i in 0 until 4) {
            val q = children[i]
            if (q != null && q.r > quad.r) quad.r = q.r
        }
    }

    override fun apply(alpha: Double) {
        val nodes = nodes
        for (k in 0 until iterations) {
            val tree = Quadtree(nodes, { it.x + it.vx }, { it.y + it.vy })
            tree.visitAfter { quad, _, _, _, _ -> prepare(quad) }
            for (node in nodes) {
                val ri = radii[node.index]
                val ri2 = ri * ri
                val xi = node.x + node.vx
                val yi = node.y + node.vy
                tree.visit { quad, x0, y0, x1, y1 ->
                    val data = quad.data
                    val rj = quad.r
                    val r = ri + rj
                    if (data != null) {
                        if (data.index > node.index) collide(node, data, xi, yi, ri2, rj, r)
                        false
                    } else {
                        x0 > xi + r || x1 < xi - r || y0 > yi + r || y1 < yi - r
                    }
                }
            }
        }
    }

    /** Pushes two overlapping nodes apart: the body of `apply` for a leaf. */
    private fun collide(node: Node, data: Node, xi: Double, yi: Double, ri2: Double, rj: Double, r: Double) {
        var x = xi - data.x - data.vx
        var y = yi - data.y - data.vy
        var l = x * x + y * y
        if (l < r * r) {
            if (x == 0.0) {
                x = jiggle(random)
                l += x * x
            }
            if (y == 0.0) {
                y = jiggle(random)
                l += y * y
            }
            l = sqrt(l)
            l = (r - l) / l * strength
            x *= l
            y *= l
            val rj2 = rj * rj
            var share = rj2 / (ri2 + rj2)
            node.vx += x * share
            node.vy += y * share
            share = 1.0 - share
            data.vx -= x * share
            data.vy -= y * share
        }
    }
}

class PositionX(private val x: Double, private val strength: Double) : Force {
    private var nodes = emptyArray<Node>()
    private var strengths = DoubleArray(0)
    private var xz = DoubleArray(0)

    override fun initialize(nodes: Array<Node>, random: Random) {
        this.nodes = nodes
        xz = DoubleArray(nodes.size) { x }
        strengths = DoubleArray(nodes.size) { i -> if (xz[i].isNaN()) 0.0 else strength }
    }

    override fun apply(alpha: Double) {
        val nodes = nodes
        val xz = xz
        val strengths = strengths
        for (i in nodes.indices) {
            val node = nodes[i]
            node.vx += (xz[i] - node.x) * strengths[i] * alpha
        }
    }
}

class PositionY(private val y: Double, private val strength: Double) : Force {
    private var nodes = emptyArray<Node>()
    private var strengths = DoubleArray(0)
    private var yz = DoubleArray(0)

    override fun initialize(nodes: Array<Node>, random: Random) {
        this.nodes = nodes
        yz = DoubleArray(nodes.size) { y }
        strengths = DoubleArray(nodes.size) { i -> if (yz[i].isNaN()) 0.0 else strength }
    }

    override fun apply(alpha: Double) {
        val nodes = nodes
        val yz = yz
        val strengths = strengths
        for (i in nodes.indices) {
            val node = nodes[i]
            node.vy += (yz[i] - node.y) * strengths[i] * alpha
        }
    }
}

class Center(private val x: Double, private val y: Double) : Force {
    private var nodes = emptyArray<Node>()
    private val strength = 1.0

    override fun initialize(nodes: Array<Node>, random: Random) {
        this.nodes = nodes
    }

    override fun apply(alpha: Double) {
        val nodes = nodes
        val n = nodes.size
        var sx = 0.0
        var sy = 0.0
        for (node in nodes) {
            sx += node.x
            sy += node.y
        }
        sx = (sx / n - x) * strength
        sy = (sy / n - y) * strength
        for (node in nodes) {
            node.x -= sx
            node.y -= sy
        }
    }
}
