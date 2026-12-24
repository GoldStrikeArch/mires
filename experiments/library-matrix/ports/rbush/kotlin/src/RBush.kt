// rbush 4.0.1. Items and nodes share the base class Box, so a node's children are boxes: items in
// a leaf, nodes elsewhere.

package rbush

import kotlin.math.ceil
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt

open class Box(
    var minX: Double = Double.POSITIVE_INFINITY,
    var minY: Double = Double.POSITIVE_INFINITY,
    var maxX: Double = Double.NEGATIVE_INFINITY,
    var maxY: Double = Double.NEGATIVE_INFINITY,
)

class Item(minX: Double, minY: Double, maxX: Double, maxY: Double, val id: Int) : Box(minX, minY, maxX, maxY)

class Node(val children: ArrayList<Box>, val height: Int = 1, val leaf: Boolean = true) : Box()

private fun Box.extend(b: Box) {
    minX = minOf(minX, b.minX)
    minY = minOf(minY, b.minY)
    maxX = maxOf(maxX, b.maxX)
    maxY = maxOf(maxY, b.maxY)
}

private fun Box.area() = (maxX - minX) * (maxY - minY)

private fun Box.margin() = (maxX - minX) + (maxY - minY)

private fun enlargedArea(a: Box, b: Box) =
    (maxOf(b.maxX, a.maxX) - minOf(b.minX, a.minX)) * (maxOf(b.maxY, a.maxY) - minOf(b.minY, a.minY))

private fun intersectionArea(a: Box, b: Box): Double {
    val minX = maxOf(a.minX, b.minX)
    val minY = maxOf(a.minY, b.minY)
    val maxX = minOf(a.maxX, b.maxX)
    val maxY = minOf(a.maxY, b.maxY)

    return maxOf(0.0, maxX - minX) * maxOf(0.0, maxY - minY)
}

private fun contains(a: Box, b: Box) = a.minX <= b.minX && a.minY <= b.minY && b.maxX <= a.maxX && b.maxY <= a.maxY

private fun intersects(a: Box, b: Box) = b.minX <= a.maxX && b.minY <= a.maxY && b.maxX >= a.minX && b.maxY >= a.minY

/** Extends [dest] with the boxes of node children from k to p-1. */
private fun extendRange(dest: Box, node: Node, k: Int, p: Int) {
    val children = node.children
    for (i in k until p) dest.extend(children[i])
}

/** Min bounding rectangle of node children from k to p-1. */
private fun distBBox(node: Node, k: Int, p: Int): Box {
    val dest = Box()
    extendRange(dest, node, k, p)
    return dest
}

/** Calculates the node's bbox from bboxes of its children. */
private fun calcBBox(node: Node) {
    node.minX = Double.POSITIVE_INFINITY
    node.minY = Double.POSITIVE_INFINITY
    node.maxX = Double.NEGATIVE_INFINITY
    node.maxY = Double.NEGATIVE_INFINITY
    extendRange(node, node, 0, node.children.size)
}

/** indexOf by identity; [ArrayList.indexOf] goes through equals. */
private fun indexOf(boxes: ArrayList<Box>, box: Box): Int {
    for (i in 0 until boxes.size) if (boxes[i] === box) return i
    return -1
}

/** The stable sort of Array.prototype.sort, with its comparator. */
private fun sort(boxes: ArrayList<Box>, compare: Compare<Box>) = boxes.sortWith { a, b ->
    val order = compare(a, b)
    if (order < 0) -1 else if (order > 0) 1 else 0
}

private fun <T> ArrayList<T>.pop(): T = removeAt(size - 1)

class RBush(maxEntries: Int = 9) {
    // max entries in a node is 9 by default; min node fill is 40% for best performance
    private val maxEntries = maxOf(4, maxEntries)
    private val minEntries = maxOf(2, ceil(this.maxEntries * 0.4).toInt())

    var data = Node(ArrayList())
        private set

    fun all(): ArrayList<Item> {
        val result = ArrayList<Item>()
        collect(data, result)
        return result
    }

    fun search(bbox: Box): ArrayList<Item> {
        var node = data
        val result = ArrayList<Item>()

        if (!intersects(bbox, node)) return result

        val nodesToSearch = ArrayList<Node>()

        while (true) {
            val children = node.children
            val leaf = node.leaf
            for (i in 0 until children.size) {
                val child = children[i]

                if (intersects(bbox, child)) {
                    if (leaf) result.add(child as Item)
                    else if (contains(bbox, child)) collect(child as Node, result)
                    else nodesToSearch.add(child as Node)
                }
            }
            if (nodesToSearch.size == 0) return result
            node = nodesToSearch.pop()
        }
    }

    fun collides(bbox: Box): Boolean {
        var node = data

        if (!intersects(bbox, node)) return false

        val nodesToSearch = ArrayList<Node>()
        while (true) {
            val children = node.children
            val leaf = node.leaf
            for (i in 0 until children.size) {
                val child = children[i]

                if (intersects(bbox, child)) {
                    if (leaf || contains(bbox, child)) return true
                    nodesToSearch.add(child as Node)
                }
            }
            if (nodesToSearch.size == 0) return false
            node = nodesToSearch.pop()
        }
    }

    fun load(items: ArrayList<Item>) {
        if (items.size == 0) return

        if (items.size < minEntries) {
            for (i in 0 until items.size) insert(items[i])
            return
        }

        // recursively build the tree with the given data from scratch using OMT algorithm
        var node = build(items.toTypedArray<Box>(), 0, items.size - 1, 0)

        if (data.children.size == 0) {
            // save as is if tree is empty
            data = node
        } else if (data.height == node.height) {
            // split root if trees have the same height
            splitRoot(data, node)
        } else {
            if (data.height < node.height) {
                // swap trees if inserted one is bigger
                val tmpNode = data
                data = node
                node = tmpNode
            }

            // insert the small tree into the large tree at appropriate level
            insert(node, data.height - node.height - 1)
        }
    }

    fun insert(item: Item) = insert(item, data.height - 1)

    fun clear() {
        data = Node(ArrayList())
    }

    fun remove(item: Item) {
        var node: Node? = data
        val path = ArrayList<Node>()
        val indexes = ArrayList<Int>()
        var i = 0
        var parent: Node? = null
        var goingUp = false

        // depth-first iterative tree traversal
        while (node != null || path.size > 0) {
            if (node == null) { // go up
                node = path.pop()
                parent = if (path.size > 0) path[path.size - 1] else null
                i = indexes.pop()
                goingUp = true
            }

            if (node.leaf) { // check current node
                val index = indexOf(node.children, item)

                if (index != -1) {
                    // item found, remove the item and condense tree upwards
                    node.children.removeAt(index)
                    path.add(node)
                    condense(path)
                    return
                }
            }

            if (!goingUp && !node.leaf && contains(node, item)) { // go down
                path.add(node)
                indexes.add(i)
                i = 0
                parent = node
                node = node.children[0] as Node
            } else if (parent != null) { // go right
                i++
                node = if (i < parent.children.size) parent.children[i] as Node else null
                goingUp = false
            } else {
                node = null // nothing found
            }
        }
    }

    private fun collect(root: Node, result: ArrayList<Item>) {
        var node = root
        val nodesToSearch = ArrayList<Box>()
        while (true) {
            val children = node.children
            if (node.leaf) {
                for (i in 0 until children.size) result.add(children[i] as Item)
            } else {
                nodesToSearch.addAll(children)
            }

            if (nodesToSearch.size == 0) return
            node = nodesToSearch.pop() as Node
        }
    }

    private fun build(items: Array<Box>, left: Int, right: Int, targetHeight: Int): Node {
        val n = right - left + 1
        var m = maxEntries.toDouble()
        var height = targetHeight

        if (n <= maxEntries) {
            // reached leaf level; return leaf
            val node = Node(arrayListOf(*items.copyOfRange(left, right + 1)))
            calcBBox(node)
            return node
        }

        if (height == 0) {
            // target height of the bulk-loaded tree
            height = ceil(ln(n.toDouble()) / ln(m)).toInt()

            // target number of root entries to maximize storage utilization
            m = ceil(n / m.pow(height - 1))
        }

        val node = Node(ArrayList(), height, false)

        // split the items into M mostly square tiles

        val n2 = ceil(n / m).toInt()
        val n1 = n2 * ceil(sqrt(m)).toInt()

        multiSelect(items, left, right, n1, ::compareMinX)

        var i = left
        while (i <= right) {
            val right2 = minOf(i + n1 - 1, right)

            multiSelect(items, i, right2, n2, ::compareMinY)

            var j = i
            while (j <= right2) {
                val right3 = minOf(j + n2 - 1, right2)

                // pack each entry recursively
                node.children.add(build(items, j, right3, height - 1))
                j += n2
            }
            i += n1
        }

        calcBBox(node)

        return node
    }

    private fun chooseSubtree(bbox: Box, root: Node, level: Int, path: ArrayList<Node>): Node {
        var node = root
        while (true) {
            path.add(node)

            if (node.leaf || path.size - 1 == level) break

            var minArea = Double.POSITIVE_INFINITY
            var minEnlargement = Double.POSITIVE_INFINITY
            val children = node.children
            var targetNode = children[0]

            for (i in 0 until children.size) {
                val child = children[i]
                val area = child.area()
                val enlargement = enlargedArea(bbox, child) - area

                // choose entry with the least area enlargement
                if (enlargement < minEnlargement) {
                    minEnlargement = enlargement
                    minArea = if (area < minArea) area else minArea
                    targetNode = child
                } else if (enlargement == minEnlargement) {
                    // otherwise choose one with the smallest area
                    if (area < minArea) {
                        minArea = area
                        targetNode = child
                    }
                }
            }

            node = targetNode as Node
        }

        return node
    }

    /** Inserts an item, or a whole node when a smaller tree is loaded into a larger one. */
    private fun insert(item: Box, itemLevel: Int) {
        var level = itemLevel
        val insertPath = ArrayList<Node>()

        // find the best node for accommodating the item, saving all nodes along the path too
        val node = chooseSubtree(item, data, level, insertPath)

        // put the item into the node
        node.children.add(item)
        node.extend(item)

        // split on node overflow; propagate upwards if necessary
        while (level >= 0 && insertPath[level].children.size > maxEntries) {
            split(insertPath, level)
            level--
        }

        // adjust bboxes along the insertion path
        for (i in level downTo 0) insertPath[i].extend(item)
    }

    /** Splits an overflowed node into two. */
    private fun split(insertPath: ArrayList<Node>, level: Int) {
        val node = insertPath[level]
        val count = node.children.size
        val m = minEntries

        chooseSplitAxis(node, m, count)

        val splitIndex = chooseSplitIndex(node, m, count)

        val tail = node.children.subList(splitIndex, count)
        val newNode = Node(ArrayList(tail), node.height, node.leaf)
        tail.clear()

        calcBBox(node)
        calcBBox(newNode)

        if (level > 0) insertPath[level - 1].children.add(newNode) else splitRoot(node, newNode)
    }

    private fun splitRoot(node: Node, newNode: Node) {
        // split root node
        data = Node(arrayListOf(node, newNode), node.height + 1, false)
        calcBBox(data)
    }

    private fun chooseSplitIndex(node: Node, m: Int, count: Int): Int {
        var index = 0
        var minOverlap = Double.POSITIVE_INFINITY
        var minArea = Double.POSITIVE_INFINITY

        for (i in m..count - m) {
            val bbox1 = distBBox(node, 0, i)
            val bbox2 = distBBox(node, i, count)

            val overlap = intersectionArea(bbox1, bbox2)
            val area = bbox1.area() + bbox2.area()

            // choose distribution with minimum overlap
            if (overlap < minOverlap) {
                minOverlap = overlap
                index = i

                minArea = if (area < minArea) area else minArea
            } else if (overlap == minOverlap) {
                // otherwise choose distribution with minimum area
                if (area < minArea) {
                    minArea = area
                    index = i
                }
            }
        }

        return if (index != 0) index else count - m
    }

    /** Sorts node children by the best axis for split. */
    private fun chooseSplitAxis(node: Node, m: Int, count: Int) {
        val xMargin = allDistMargin(node, m, count, ::compareMinX)
        val yMargin = allDistMargin(node, m, count, ::compareMinY)

        // if total distributions margin value is minimal for x, sort by minX,
        // otherwise it's already sorted by minY
        if (xMargin < yMargin) sort(node.children, ::compareMinX)
    }

    /** Total margin of all possible split distributions where each node is at least m full. */
    private fun allDistMargin(node: Node, m: Int, count: Int, compare: Compare<Box>): Double {
        val children = node.children
        sort(children, compare)

        val leftBBox = distBBox(node, 0, m)
        val rightBBox = distBBox(node, count - m, count)
        var margin = leftBBox.margin() + rightBBox.margin()

        for (i in m until count - m) {
            leftBBox.extend(children[i])
            margin += leftBBox.margin()
        }

        for (i in count - m - 1 downTo m) {
            rightBBox.extend(children[i])
            margin += rightBBox.margin()
        }

        return margin
    }

    private fun condense(path: ArrayList<Node>) {
        // go through the path, removing empty nodes and updating bboxes
        for (i in path.size - 1 downTo 0) {
            if (path[i].children.size == 0) {
                if (i > 0) {
                    val siblings = path[i - 1].children
                    siblings.removeAt(indexOf(siblings, path[i]))
                } else {
                    clear()
                }
            } else {
                calcBBox(path[i])
            }
        }
    }
}

private fun compareMinX(a: Box, b: Box) = a.minX - b.minX

private fun compareMinY(a: Box, b: Box) = a.minY - b.minY
