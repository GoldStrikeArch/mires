// The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (`addAll`, `add`),
// cover.js, quad.js, visit.js and visitAfter.js.
package force

import kotlin.math.floor

/** A simulation node. The simulation sets [index], [vx] and [vy] when it takes the node. */
class Node(var x: Double, var y: Double) {
    var index = 0
    var vx = Double.NaN
    var vy = Double.NaN
}

/**
 * A node of the tree: internal if it has [children], a leaf otherwise. The forces annotate both:
 * many-body writes [x], [y] and [value], collide writes [r].
 */
class Quad(val children: Array<Quad?>?, val data: Node?) {
    var next: Quad? = null
    var x = 0.0
    var y = 0.0
    var value = 0.0
    var r = 0.0
}

/** quad.js: a tree node and its bounds, on the stack of a traversal. */
class Frame(val node: Quad, val x0: Double, val y0: Double, val x1: Double, val y1: Double)

/** `bottom << 1 | right` */
private fun quadrant(right: Boolean, bottom: Boolean): Int = (if (bottom) 2 else 0) + (if (right) 1 else 0)

class Quadtree(data: Array<Node>, private val x: (Node) -> Double, private val y: (Node) -> Double) {
    var x0 = Double.NaN
        private set
    var y0 = Double.NaN
        private set
    var x1 = Double.NaN
        private set
    var y1 = Double.NaN
        private set
    var root: Quad? = null
        private set

    init {
        addAll(data)
    }

    private fun cover(x: Double, y: Double) {
        if (x.isNaN() || y.isNaN()) return
        var x0 = this.x0
        var y0 = this.y0
        var x1 = this.x1
        var y1 = this.y1
        if (x0.isNaN()) {
            // Integer extents, so that doubling them later is exact.
            x0 = floor(x)
            x1 = x0 + 1.0
            y0 = floor(y)
            y1 = y0 + 1.0
        } else {
            var z = x1 - x0
            if (z == 0.0) z = 1.0
            var node = root
            while (x0 > x || x >= x1 || y0 > y || y >= y1) {
                val i = quadrant(x < x0, y < y0)
                val children = arrayOfNulls<Quad>(4)
                children[i] = node
                node = Quad(children, null)
                z *= 2.0
                when (i) {
                    0 -> { x1 = x0 + z; y1 = y0 + z }
                    1 -> { x0 = x1 - z; y1 = y0 + z }
                    2 -> { x1 = x0 + z; y0 = y1 - z }
                    else -> { x0 = x1 - z; y0 = y1 - z }
                }
            }
            if (root?.children != null) root = node
        }
        this.x0 = x0
        this.y0 = y0
        this.x1 = x1
        this.y1 = y1
    }

    private fun add(x: Double, y: Double, d: Node) {
        if (x.isNaN() || y.isNaN()) return
        var x0 = this.x0
        var y0 = this.y0
        var x1 = this.x1
        var y1 = this.y1
        val leaf = Quad(null, d)
        var node = root
        if (node == null) {
            root = leaf
            return
        }

        // Find the existing leaf for the new point, or add it.
        var parent: Array<Quad?>? = null
        var i = 0
        while (true) {
            val children = node!!.children ?: break
            val xm = (x0 + x1) / 2.0
            val right = x >= xm
            if (right) x0 = xm else x1 = xm
            val ym = (y0 + y1) / 2.0
            val bottom = y >= ym
            if (bottom) y0 = ym else y1 = ym
            parent = children
            i = quadrant(right, bottom)
            node = children[i]
            if (node == null) {
                children[i] = leaf
                return
            }
        }

        // Is the new point exactly coincident with the existing point?
        val old = node!!
        val xp = this.x(old.data!!)
        val yp = this.y(old.data)
        if (x == xp && y == yp) {
            leaf.next = old
            if (parent != null) parent[i] = leaf else root = leaf
            return
        }

        // Otherwise, split the leaf node until the old and new point are separated.
        while (true) {
            val children = arrayOfNulls<Quad>(4)
            val split = Quad(children, null)
            if (parent != null) parent[i] = split else root = split
            parent = children
            val xm = (x0 + x1) / 2.0
            val right = x >= xm
            if (right) x0 = xm else x1 = xm
            val ym = (y0 + y1) / 2.0
            val bottom = y >= ym
            if (bottom) y0 = ym else y1 = ym
            i = quadrant(right, bottom)
            val j = quadrant(xp >= xm, yp >= ym)
            if (i != j) {
                children[j] = old
                children[i] = leaf
                return
            }
        }
    }

    private fun addAll(data: Array<Node>) {
        val n = data.size
        val xz = DoubleArray(n)
        val yz = DoubleArray(n)
        var x0 = Double.POSITIVE_INFINITY
        var y0 = Double.POSITIVE_INFINITY
        var x1 = Double.NEGATIVE_INFINITY
        var y1 = Double.NEGATIVE_INFINITY

        // Compute the points and their extent.
        for (i in 0 until n) {
            val d = data[i]
            val x = this.x(d)
            val y = this.y(d)
            if (x.isNaN() || y.isNaN()) {
                xz[i] = Double.NaN
                continue
            }
            xz[i] = x
            yz[i] = y
            if (x < x0) x0 = x
            if (x > x1) x1 = x
            if (y < y0) y0 = y
            if (y > y1) y1 = y
        }

        // If there were no (valid) points, abort.
        if (x0 > x1 || y0 > y1) return

        // Expand the tree to cover the new points, then add them.
        cover(x0, y0)
        cover(x1, y1)
        for (i in 0 until n) add(xz[i], yz[i], data[i])
    }

    /** Pre-order on an explicit stack; [callback] returns true to skip the children. */
    inline fun visit(callback: (quad: Quad, x0: Double, y0: Double, x1: Double, y1: Double) -> Boolean) {
        val quads = ArrayList<Frame>()
        root?.let { quads.add(Frame(it, x0, y0, x1, y1)) }
        while (quads.size > 0) {
            val q = quads.removeAt(quads.size - 1)
            val node = q.node
            val x0 = q.x0
            val y0 = q.y0
            val x1 = q.x1
            val y1 = q.y1
            if (callback(node, x0, y0, x1, y1)) continue
            val children = node.children ?: continue
            val xm = (x0 + x1) / 2.0
            val ym = (y0 + y1) / 2.0
            children[3]?.let { quads.add(Frame(it, xm, ym, x1, y1)) }
            children[2]?.let { quads.add(Frame(it, x0, ym, xm, y1)) }
            children[1]?.let { quads.add(Frame(it, xm, y0, x1, ym)) }
            children[0]?.let { quads.add(Frame(it, x0, y0, xm, ym)) }
        }
    }

    /** Post-order: the reverse of the order in which a stack walk meets the nodes. */
    inline fun visitAfter(callback: (quad: Quad, x0: Double, y0: Double, x1: Double, y1: Double) -> Unit) {
        val quads = ArrayList<Frame>()
        val next = ArrayList<Frame>()
        root?.let { quads.add(Frame(it, x0, y0, x1, y1)) }
        while (quads.size > 0) {
            val q = quads.removeAt(quads.size - 1)
            val children = q.node.children
            if (children != null) {
                val x0 = q.x0
                val y0 = q.y0
                val x1 = q.x1
                val y1 = q.y1
                val xm = (x0 + x1) / 2.0
                val ym = (y0 + y1) / 2.0
                children[0]?.let { quads.add(Frame(it, x0, y0, xm, ym)) }
                children[1]?.let { quads.add(Frame(it, xm, y0, x1, ym)) }
                children[2]?.let { quads.add(Frame(it, x0, ym, xm, y1)) }
                children[3]?.let { quads.add(Frame(it, xm, ym, x1, y1)) }
            }
            next.add(q)
        }
        while (next.size > 0) {
            val q = next.removeAt(next.size - 1)
            callback(q.node, q.x0, q.y0, q.x1, q.y1)
        }
    }
}
