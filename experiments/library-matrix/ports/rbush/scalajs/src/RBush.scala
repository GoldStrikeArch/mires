package rbush

import scala.annotation.tailrec
import scala.scalajs.js

import Quickselect.multiSelect

/** Items and nodes share the base class Box, so a node's children are boxes: items in a leaf, nodes
  * elsewhere.
  */
class Box(var minX: Double, var minY: Double, var maxX: Double, var maxY: Double):
  def this() = this(Double.PositiveInfinity, Double.PositiveInfinity, Double.NegativeInfinity, Double.NegativeInfinity)

  final def extend(b: Box): Unit =
    minX = math.min(minX, b.minX)
    minY = math.min(minY, b.minY)
    maxX = math.max(maxX, b.maxX)
    maxY = math.max(maxY, b.maxY)

  final def area: Double = (maxX - minX) * (maxY - minY)
  final def margin: Double = (maxX - minX) + (maxY - minY)

  final def enlargedArea(b: Box): Double =
    (math.max(b.maxX, maxX) - math.min(b.minX, minX)) * (math.max(b.maxY, maxY) - math.min(b.minY, minY))

  final def intersectionArea(b: Box): Double =
    val left = math.max(minX, b.minX)
    val top = math.max(minY, b.minY)
    val right = math.min(maxX, b.maxX)
    val bottom = math.min(maxY, b.maxY)
    math.max(0.0, right - left) * math.max(0.0, bottom - top)

  final def contains(b: Box): Boolean =
    minX <= b.minX && minY <= b.minY && b.maxX <= maxX && b.maxY <= maxY

  final def intersects(b: Box): Boolean =
    b.minX <= maxX && b.minY <= maxY && b.maxX >= minX && b.maxY >= minY

final class Item(minX: Double, minY: Double, maxX: Double, maxY: Double, val id: Int) extends Box(minX, minY, maxX, maxY)

final class Node(val children: js.Array[Box], val height: Int, val leaf: Boolean) extends Box():
  /** Extends `dest` with the boxes of the children from k to p-1. */
  private def extendRange(dest: Box, k: Int, p: Int): Unit =
    var i = k
    while i < p do
      dest.extend(children(i))
      i += 1

  /** Min bounding rectangle of node children from k to p-1. */
  def distBBox(k: Int, p: Int): Box =
    val dest = Box()
    extendRange(dest, k, p)
    dest

  /** Calculates the node's bbox from bboxes of its children. */
  def calcBBox(): Unit =
    minX = Double.PositiveInfinity
    minY = Double.PositiveInfinity
    maxX = Double.NegativeInfinity
    maxY = Double.NegativeInfinity
    extendRange(this, 0, children.length)

object RBush:
  private type Compare = js.Function2[Box, Box, Double]

  private val compareMinX: Compare = (a, b) => a.minX - b.minX
  private val compareMinY: Compare = (a, b) => a.minY - b.minY

  /** Array.prototype.sort, which is stable. The js.Array binding types the comparator's result as
    * Int, but JS reads any number, so the Double comparators are passed as they are.
    */
  private def sort(children: js.Array[Box], compare: Compare): Unit =
    children.sort(compare.asInstanceOf[js.Function2[Box, Box, Int]])

  /** indexOf by identity; js.Array's own goes through `==`. */
  private def indexOf(boxes: js.Array[Box], box: Box): Int =
    var i = 0
    while i < boxes.length && (boxes(i) ne box) do i += 1
    if i < boxes.length then i else -1

  private def emptyLeaf() = Node(js.Array(), 1, true)

/** rbush 4.0.1. */
final class RBush(requestedMaxEntries: Int = 9):
  import RBush.*

  // max entries in a node is 9 by default; min node fill is 40% for best performance
  private val maxEntries = math.max(4, requestedMaxEntries)
  private val minEntries = math.max(2, math.ceil(maxEntries * 0.4).toInt)

  private var data = emptyLeaf()

  def root: Node = data

  def all(): js.Array[Item] =
    val result = js.Array[Item]()
    collect(data, result)
    result

  def search(bbox: Box): js.Array[Item] =
    val result = js.Array[Item]()

    if bbox.intersects(data) then
      val nodesToSearch = js.Array(data)

      while nodesToSearch.length > 0 do
        val node = nodesToSearch.pop()
        val children = node.children
        var i = 0
        while i < children.length do
          val child = children(i)

          if bbox.intersects(child) then
            if node.leaf then result.push(child.asInstanceOf[Item])
            else if bbox.contains(child) then collect(child.asInstanceOf[Node], result)
            else nodesToSearch.push(child.asInstanceOf[Node])
          i += 1

    result

  def collides(bbox: Box): Boolean =
    var found = false

    if bbox.intersects(data) then
      val nodesToSearch = js.Array(data)

      while !found && nodesToSearch.length > 0 do
        val node = nodesToSearch.pop()
        val children = node.children
        var i = 0
        while !found && i < children.length do
          val child = children(i)

          if bbox.intersects(child) then
            if node.leaf || bbox.contains(child) then found = true
            else nodesToSearch.push(child.asInstanceOf[Node])
          i += 1

    found

  def load(items: js.Array[Item]): Unit =
    if items.length < minEntries then
      var i = 0
      while i < items.length do
        insert(items(i))
        i += 1
    else
      // recursively build the tree with the given data from scratch using OMT algorithm
      val node = build(items.jsSlice().asInstanceOf[js.Array[Box]], 0, items.length - 1, 0)

      if data.children.length == 0 then
        // save as is if tree is empty
        data = node
      else if data.height == node.height then
        // split root if trees have the same height
        splitRoot(data, node)
      else if data.height < node.height then
        // swap trees if inserted one is bigger
        val small = data
        data = node
        insert(small, data.height - small.height - 1)
      else
        // insert the small tree into the large tree at appropriate level
        insert(node, data.height - node.height - 1)

  def insert(item: Item): Unit = insert(item, data.height - 1)

  def clear(): Unit = data = emptyLeaf()

  /** Removes an item, found by identity. */
  def remove(item: Item): Unit =
    val path = js.Array[Node]()
    val indexes = js.Array[Int]()
    var node = data
    var i = 0
    var goingUp = false
    var searching = true

    // depth-first iterative tree traversal; the last node of the path is the current one's parent
    while searching do
      if node.leaf then // check current node
        val index = indexOf(node.children, item)

        if index != -1 then
          // item found, remove the item and condense tree upwards
          node.children.remove(index)
          path.push(node)
          condense(path)
          searching = false

      if searching then
        if !goingUp && !node.leaf && node.contains(item) then // go down
          path.push(node)
          indexes.push(i)
          i = 0
          node = node.children(0).asInstanceOf[Node]
        else if path.length > 0 then
          val siblings = path(path.length - 1).children
          i += 1
          if i < siblings.length then // go right
            node = siblings(i).asInstanceOf[Node]
            goingUp = false
          else // go up
            node = path.pop()
            i = indexes.pop()
            goingUp = true
        else searching = false // nothing found

  private def collect(start: Node, result: js.Array[Item]): Unit =
    val nodesToSearch = js.Array[Box](start)
    while nodesToSearch.length > 0 do
      val node = nodesToSearch.pop().asInstanceOf[Node]
      val children = node.children
      var i = 0
      if node.leaf then
        while i < children.length do
          result.push(children(i).asInstanceOf[Item])
          i += 1
      else
        while i < children.length do
          nodesToSearch.push(children(i))
          i += 1

  private def build(items: js.Array[Box], left: Int, right: Int, targetHeight: Int): Node =
    val n = right - left + 1

    if n <= maxEntries then
      // reached leaf level; return leaf
      val node = Node(items.jsSlice(left, right + 1), 1, true)
      node.calcBBox()
      node
    else
      var height = targetHeight
      var m = maxEntries.toDouble

      if height == 0 then
        // target height of the bulk-loaded tree
        height = math.ceil(math.log(n) / math.log(m)).toInt

        // target number of root entries to maximize storage utilization
        m = math.ceil(n / math.pow(m, height - 1))

      val node = Node(js.Array(), height, false)

      // split the items into M mostly square tiles

      val n2 = math.ceil(n / m).toInt
      val n1 = n2 * math.ceil(math.sqrt(m)).toInt

      multiSelect(items, left, right, n1, compareMinX)

      var i = left
      while i <= right do
        val right2 = math.min(i + n1 - 1, right)

        multiSelect(items, i, right2, n2, compareMinY)

        var j = i
        while j <= right2 do
          val right3 = math.min(j + n2 - 1, right2)

          // pack each entry recursively
          node.children.push(build(items, j, right3, height - 1))
          j += n2
        i += n1

      node.calcBBox()
      node

  /** Descends to `level` (or a leaf), saving all nodes along the way in `path`. */
  @tailrec
  private def chooseSubtree(bbox: Box, node: Node, level: Int, path: js.Array[Node]): Node =
    path.push(node)

    if node.leaf || path.length - 1 == level then node
    else
      var minArea = Double.PositiveInfinity
      var minEnlargement = Double.PositiveInfinity
      val children = node.children
      var targetNode = children(0)

      var i = 0
      while i < children.length do
        val child = children(i)
        val area = child.area
        val enlargement = bbox.enlargedArea(child) - area

        // choose entry with the least area enlargement
        if enlargement < minEnlargement then
          minEnlargement = enlargement
          minArea = if area < minArea then area else minArea
          targetNode = child
        else if enlargement == minEnlargement then
          // otherwise choose one with the smallest area
          if area < minArea then
            minArea = area
            targetNode = child
        i += 1

      chooseSubtree(bbox, targetNode.asInstanceOf[Node], level, path)

  /** Inserts an item, or a whole node when a smaller tree is loaded into a larger one. */
  private def insert(item: Box, itemLevel: Int): Unit =
    var level = itemLevel
    val insertPath = js.Array[Node]()

    // find the best node for accommodating the item, saving all nodes along the path too
    val node = chooseSubtree(item, data, level, insertPath)

    // put the item into the node
    node.children.push(item)
    node.extend(item)

    // split on node overflow; propagate upwards if necessary
    while level >= 0 && insertPath(level).children.length > maxEntries do
      split(insertPath, level)
      level -= 1

    // adjust bboxes along the insertion path
    while level >= 0 do
      insertPath(level).extend(item)
      level -= 1

  /** Splits an overflowed node into two. */
  private def split(insertPath: js.Array[Node], level: Int): Unit =
    val node = insertPath(level)
    val count = node.children.length
    val m = minEntries

    chooseSplitAxis(node, m, count)

    val splitIndex = chooseSplitIndex(node, m, count)

    val newNode = Node(node.children.splice(splitIndex, count - splitIndex), node.height, node.leaf)

    node.calcBBox()
    newNode.calcBBox()

    if level > 0 then insertPath(level - 1).children.push(newNode)
    else splitRoot(node, newNode)

  private def splitRoot(node: Node, newNode: Node): Unit =
    data = Node(js.Array(node, newNode), node.height + 1, false)
    data.calcBBox()

  private def chooseSplitIndex(node: Node, m: Int, count: Int): Int =
    var index = 0
    var minOverlap = Double.PositiveInfinity
    var minArea = Double.PositiveInfinity

    var i = m
    while i <= count - m do
      val bbox1 = node.distBBox(0, i)
      val bbox2 = node.distBBox(i, count)

      val overlap = bbox1.intersectionArea(bbox2)
      val area = bbox1.area + bbox2.area

      // choose distribution with minimum overlap
      if overlap < minOverlap then
        minOverlap = overlap
        index = i
        minArea = if area < minArea then area else minArea
      else if overlap == minOverlap then
        // otherwise choose distribution with minimum area
        if area < minArea then
          minArea = area
          index = i
      i += 1

    if index != 0 then index else count - m

  /** Sorts node children by the best axis for split. */
  private def chooseSplitAxis(node: Node, m: Int, count: Int): Unit =
    val xMargin = allDistMargin(node, m, count, compareMinX)
    val yMargin = allDistMargin(node, m, count, compareMinY)

    // if total distributions margin value is minimal for x, sort by minX,
    // otherwise it's already sorted by minY
    if xMargin < yMargin then sort(node.children, compareMinX)

  /** Total margin of all possible split distributions where each node is at least m full. */
  private def allDistMargin(node: Node, m: Int, count: Int, compare: Compare): Double =
    val children = node.children
    sort(children, compare)

    val leftBBox = node.distBBox(0, m)
    val rightBBox = node.distBBox(count - m, count)
    var margin = leftBBox.margin + rightBBox.margin

    var i = m
    while i < count - m do
      leftBBox.extend(children(i))
      margin += leftBBox.margin
      i += 1

    i = count - m - 1
    while i >= m do
      rightBBox.extend(children(i))
      margin += rightBBox.margin
      i -= 1

    margin

  /** Goes through the path, removing empty nodes and updating bboxes. */
  private def condense(path: js.Array[Node]): Unit =
    var i = path.length - 1
    while i >= 0 do
      val node = path(i)
      if node.children.length == 0 then
        if i > 0 then
          val siblings = path(i - 1).children
          siblings.remove(indexOf(siblings, node))
        else clear()
      else node.calcBBox()
      i -= 1
