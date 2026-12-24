// Coordinate assignment: y by rank, x after Brandes and Koepf, "Fast and Simple Horizontal
// Coordinate Assignment".
package dagre

import scala.scalajs.js

final class Alignment:
  val root = StringMap[String]()
  val align = StringMap[String]()

object Position:
  private type Layering = js.Array[js.Array[String]]
  private type Positions = StringMap[Double]
  private type Conflicts = StringMap[StringSet]

  /** The core path is null without one. */
  def run(layoutGraph: LayoutGraph, corePath: js.Array[String]): Unit =
    val g = Util.asNonCompoundGraph(layoutGraph)
    positionY(g)
    positionX(g, corePath).forEach((x, v) => g.node(v).x = x)

  private def positionY(g: LayoutGraph): Unit =
    val layering = Util.buildLayerMatrix(g)
    val rankSep = g.label.ranksep
    val rankAlign = g.label.rankalign
    var prevY = 0.0
    for layer <- layering do
      var maxHeight = 0.0
      for v <- layer do
        val height = g.node(v).height
        if !(maxHeight > height) then maxHeight = height
      for v <- layer do
        val node = g.node(v)
        node.y =
          if rankAlign == RankAlign.Top then prevY + node.height / 2
          else if rankAlign == RankAlign.Bottom then prevY + maxHeight - node.height / 2
          else prevY + maxHeight / 2
      prevY += maxHeight + rankSep

  private def positionX(g: LayoutGraph, corePath: js.Array[String]): Positions =
    val layering = Util.buildLayerMatrix(g)
    val conflicts = findType1Conflicts(g, layering)
    findType2Conflicts(g, layering).forEach((ws, v) => conflicts.set(v, ws))

    // The four alignments in the order ul, ur, dl, dr.
    val xss = js.Array[Positions]()
    for vert <- 0 to 1 do
      val up = vert == 0
      var adjustedLayering = if up then layering else layering.jsSlice().reverseInPlace()
      for horiz <- 0 to 1 do
        val right = horiz == 1
        if right then adjustedLayering = adjustedLayering.map(inner => inner.jsSlice().reverseInPlace())
        val alignment = verticalAlignment(g, adjustedLayering, conflicts, up, corePath)
        val xs = horizontalCompaction(g, adjustedLayering, alignment, right)
        xss.push(if right then mapPositions(xs, x => -x) else xs)

    val smallestWidth = findSmallestWidthAlignment(g, xss)
    alignCoordinates(xss, smallestWidth)
    balance(xss, g.label.align)

  @inline private def mapPositions(xs: Positions, transform: Double => Double): Positions =
    val result = StringMap[Double]()
    xs.forEach((x, v) => result.set(v, transform(x)))
    result

  // --- conflicts

  /** Marks the edges where a non-inner segment crosses an inner segment, one between two dummy
    * nodes.
    */
  private def findType1Conflicts(g: LayoutGraph, layering: Layering): Conflicts =
    val conflicts = StringMap[StringSet]()
    for l <- 1 until layering.length do
      val layer = layering(l)
      // The last visited node in the previous layer that is incident on an inner segment.
      var k0 = 0
      // The last node in this layer scanned for crossings with a type-1 segment.
      var scanPos = 0
      val prevLayerLength = layering(l - 1).length
      val lastNode = layer(layer.length - 1)
      var i = 0
      while i < layer.length do
        val v = layer(i)
        val w = findOtherInnerSegmentNode(g, v)
        val k1 = if w != null then g.node(w).order else prevLayerLength
        if w != null || v == lastNode then
          for scanNode <- layer.jsSlice(scanPos, i + 1) do
            for u <- g.predecessors(scanNode) do
              val uLabel = g.node(u)
              val uPos = uLabel.order
              if (uPos < k0 || k1 < uPos) && !(uLabel.dummy != null && g.node(scanNode).dummy != null) then
                addConflict(conflicts, u, scanNode)
          scanPos = i + 1
          k0 = k1
        i += 1
    conflicts

  /** Marks the edges where a segment between dummy nodes crosses the border of a cluster. */
  private def findType2Conflicts(g: LayoutGraph, layering: Layering): Conflicts =
    val conflicts = StringMap[StringSet]()
    def isBorderDummy(v: String): Boolean = g.node(v).dummy == Dummy.Border

    def scan(
        south: js.Array[String],
        southPos: Int,
        southEnd: Int,
        prevNorthBorder: Int,
        nextNorthBorder: Int
    ): Unit =
      for i <- southPos until southEnd do
        val v = south(i)
        if g.node(v).dummy != null then
          for u <- g.predecessors(v) do
            val uNode = g.node(u)
            if uNode.dummy != null && (uNode.order < prevNorthBorder || uNode.order > nextNorthBorder) then
              addConflict(conflicts, u, v)

    if g.nodes().exists(isBorderDummy) then
      for l <- 1 until layering.length do
        val north = layering(l - 1)
        val south = layering(l)
        var prevNorthPos = -1
        var nextNorthPos = -1
        var southPos = 0
        for southLookahead <- 0 until south.length do
          val v = south(southLookahead)
          if isBorderDummy(v) then
            val predecessors = g.predecessors(v)
            if predecessors.length > 0 then
              nextNorthPos = g.node(predecessors(0)).order
              scan(south, southPos, southLookahead, prevNorthPos, nextNorthPos)
              southPos = southLookahead
              prevNorthPos = nextNorthPos
          scan(south, southPos, south.length, nextNorthPos, north.length)
    conflicts

  /** The dummy predecessor of a dummy node, or null. */
  private def findOtherInnerSegmentNode(g: LayoutGraph, v: String): String =
    if g.node(v).dummy == null then null
    else
      val preds = g.predecessors(v)
      var i = 0
      while i < preds.length && g.node(preds(i)).dummy == null do i += 1
      if i < preds.length then preds(i) else null

  private def addConflict(conflicts: Conflicts, v: String, w: String): Unit =
    val swap = v > w
    val first = if swap then w else v
    val second = if swap then v else w
    val conflictsV = conflicts.get(first)
    if conflictsV.isDefined then conflictsV.get.add(second)
    else conflicts.set(first, StringSet().add(second))

  private def hasConflict(conflicts: Conflicts, v: String, w: String): Boolean =
    val swap = v > w
    val conflictsV = conflicts.get(if swap then w else v)
    conflictsV.isDefined && conflictsV.get.has(if swap then v else w)

  // --- alignment

  /** Aligns nodes into vertical blocks with one of their median neighbours where possible. */
  private def verticalAlignment(
      g: LayoutGraph,
      layering: Layering,
      conflicts: Conflicts,
      up: Boolean,
      corePath: js.Array[String]
  ): Alignment =
    val alignment = Alignment()
    val root = alignment.root
    val align = alignment.align
    val pos = StringMap[Int]()

    // The position is cached here, because the graph and the layering may be out of sync: the
    // layering is manipulated to generate the extreme alignments.
    for layer <- layering do
      var order = 0
      while order < layer.length do
        val v = layer(order)
        root.set(v, v)
        align.set(v, v)
        pos.set(v, order)
        order += 1

    for layer <- layering do
      var prevIdx = -1
      var alreadyAlignedIndex = -1
      var hasShifted = false
      var modifiedLayer = layer
      var coreNodeIndex = 0
      while coreNodeIndex < layer.length && !(includes(corePath, layer(coreNodeIndex)) ||
          isInCorePath(layer(coreNodeIndex), g, corePath))
      do coreNodeIndex += 1
      if coreNodeIndex > 0 && coreNodeIndex < layer.length then
        modifiedLayer = layer.jsSlice()
        modifiedLayer.splice(coreNodeIndex, 1)
        modifiedLayer.unshift(layer(coreNodeIndex))
        hasShifted = true
      for v <- modifiedLayer do
        var ws = if up then g.predecessors(v) else g.successors(v)
        if ws.length > 0 then
          if includes(corePath, v) then ws = ws.filter(w => isInCorePath(w, g, corePath))
          ws.sort((a, b) => pos.get(a).get - pos.get(b).get)
          // floor and ceil of (length - 1) / 2
          var i = (ws.length - 1) / 2
          val last = ws.length / 2
          while i <= last && i < ws.length do
            val w = ws(i)
            val posW = pos.get(w).get
            if align.get(v).get == v && prevIdx < posW && posW != alreadyAlignedIndex &&
              !hasConflict(conflicts, v, w)
            then
              val rootW = root.get(w).get
              align.set(w, v)
              root.set(v, rootW)
              align.set(v, rootW)
              prevIdx = posW
              if hasShifted then
                prevIdx = -1
                alreadyAlignedIndex = posW
                hasShifted = false
            i += 1
    alignment

  private def includes(corePath: js.Array[String], v: String): Boolean =
    corePath != null && corePath.indexOf(v) != -1

  /** True for a dummy node of an edge between neighbours in the core path. */
  private def isInCorePath(v: String, g: LayoutGraph, corePath: js.Array[String]): Boolean =
    if corePath == null then false
    else
      val node = g.node(v)
      val edge = node.edgeObj
      if edge == null || node.edgeLabel.reversed then false
      else
        val source = corePath.indexOf(edge.v)
        val target = corePath.indexOf(edge.w)
        source != -1 && target != -1 && source == (target + 1) % corePath.length ||
        source == (target - 1) % corePath.length

  private type BlockGraph = Graph[Unit, Unit, Double]

  /** Places the blocks with two sweeps over the graph of blocks: the first assigns the smallest
    * possible coordinates, the second moves blocks to the greatest ones to remove unused space.
    */
  private def horizontalCompaction(
      g: LayoutGraph,
      layering: Layering,
      alignment: Alignment,
      reverseSep: Boolean
  ): Positions =
    val xs = StringMap[Double]()
    val root = alignment.root
    val blockG = buildBlockGraph(g, layering, root, reverseSep)
    val borderType = if reverseSep then BorderType.Left else BorderType.Right

    // First pass, assign smallest coordinates
    def pass1(elem: String): Unit =
      var x = 0.0
      for e <- blockG.inEdges(elem) do x = math.max(x, xs.get(e.v).getOrElse(0.0) + blockG.edge(e))
      xs.set(elem, x)

    // Second pass, assign greatest coordinates
    def pass2(elem: String): Unit =
      var min = Double.PositiveInfinity
      for e <- blockG.outEdges(elem) do min = math.min(min, xs.get(e.w).getOrElse(0.0) - blockG.edge(e))
      if min != Double.PositiveInfinity && g.node(elem).borderType != borderType then
        xs.set(elem, math.max(xs.get(elem).getOrElse(0.0), min))

    iterate(blockG, blockG.predecessors(_), pass1(_))
    iterate(blockG, blockG.successors(_), pass2(_))

    // Assign x coordinates to all nodes
    for v <- Collections.keys(alignment.align) do xs.set(v, xs.get(root.get(v).get).getOrElse(0.0))
    xs

  /** Calls setXs for every block after the blocks that nextNodes gives for it. */
  @inline private def iterate(
      blockG: BlockGraph,
      nextNodes: String => js.Array[String],
      setXs: String => Unit
  ): Unit =
    val stack = blockG.nodes()
    val visited = StringSet()
    while stack.length > 0 do
      val elem = stack.pop()
      if visited.has(elem) then setXs(elem)
      else
        visited.add(elem)
        // The element goes back on the stack, to be processed again after its next nodes.
        stack.push(elem)
        for next <- nextNodes(elem) do stack.push(next)

  private def buildBlockGraph(
      g: LayoutGraph,
      layering: Layering,
      root: StringMap[String],
      reverseSep: Boolean
  ): BlockGraph =
    val blockGraph = new BlockGraph(())
    val nodeSep = g.label.nodesep
    val edgeSep = g.label.edgesep
    for layer <- layering do
      var u: String = null
      for v <- layer do
        val vRoot = root.get(v).get
        blockGraph.ensureNode(vRoot)
        if u != null then
          val uRoot = root.get(u).get
          val prevMax = blockGraph.edge(uRoot, vRoot).getOrElse(0.0)
          blockGraph.setEdge(uRoot, vRoot, math.max(sep(g, nodeSep, edgeSep, reverseSep, v, u), prevMax))
        u = v
    blockGraph

  /** The distance between the centers of the neighbours v and w. */
  private def sep(
      g: LayoutGraph,
      nodeSep: Double,
      edgeSep: Double,
      reverseSep: Boolean,
      v: String,
      w: String
  ): Double =
    val vLabel = g.node(v)
    val wLabel = g.node(w)
    var sum = 0.0
    var delta = 0.0

    sum += vLabel.width / 2
    if vLabel.labelpos == LabelPos.L then delta = -vLabel.width / 2
    else if vLabel.labelpos == LabelPos.R then delta = vLabel.width / 2
    if delta != 0 then sum += (if reverseSep then delta else -delta)
    delta = 0

    sum += (if vLabel.dummy != null then edgeSep else nodeSep) / 2
    sum += (if wLabel.dummy != null then edgeSep else nodeSep) / 2

    sum += wLabel.width / 2
    if wLabel.labelpos == LabelPos.L then delta = wLabel.width / 2
    else if wLabel.labelpos == LabelPos.R then delta = -wLabel.width / 2
    if delta != 0 then sum += (if reverseSep then delta else -delta)
    sum

  // --- choice of the coordinates

  /** Returns the alignment that has the smallest width of the given alignments. */
  private def findSmallestWidthAlignment(g: LayoutGraph, xss: js.Array[Positions]): Positions =
    var minWidth = Double.PositiveInfinity
    var result = xss(0)
    for xs <- xss do
      var max = Double.NegativeInfinity
      var min = Double.PositiveInfinity
      xs.forEach { (x, v) =>
        val halfWidth = g.node(v).width / 2
        max = math.max(x + halfWidth, max)
        min = math.min(x - halfWidth, min)
      }
      val width = max - min
      if width < minWidth then
        minWidth = width
        result = xs
    result

  private def minValue(xs: Positions): Double =
    var min = Double.PositiveInfinity
    for x <- Collections.values(xs) do min = math.min(min, x)
    min

  private def maxValue(xs: Positions): Double =
    var max = Double.NegativeInfinity
    for x <- Collections.values(xs) do max = math.max(max, x)
    max

  /** Moves the left-biased alignments to the minimum coordinate of alignTo and the right-biased ones
    * to its maximum.
    */
  private def alignCoordinates(xss: js.Array[Positions], alignTo: Positions): Unit =
    val alignToMin = minValue(alignTo)
    val alignToMax = maxValue(alignTo)
    for i <- 0 until xss.length do
      val xs = xss(i)
      if xs ne alignTo then
        var delta = alignToMin - minValue(xs)
        if i % 2 != 0 then delta = alignToMax - maxValue(xs)
        if delta != 0 then xss(i) = mapPositions(xs, x => x + delta)

  /** The mean of the two median coordinates of each node. */
  private def balance(xss: js.Array[Positions], align: Int): Positions =
    val result = StringMap[Double]()
    for v <- Collections.keys(xss(0)) do
      if align != Align.None then result.set(v, xss(align).get(v).get)
      else
        val xs = xss.map(alignment => alignment.get(v).getOrElse(0.0))
        xs.sort((a, b) => if a < b then -1 else if a > b then 1 else 0)
        result.set(v, (xs(1) + xs(2)) / 2)
    result
