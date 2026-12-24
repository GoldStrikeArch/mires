// The network simplex ranker of Gansner, et al., "A Technique for Drawing Directed Graphs".
package dagre

import scala.scalajs.js

/** The label of an edge that stands for all edges between its nodes. */
final class RankEdge(val weight: Double, val minlen: Int)

final class TreeNode:
  var low = 0
  var lim = 0
  var parent: String = null

final class TreeEdge:
  var cutvalue = 0.0

object Rank:
  private type RankGraph = Graph[GraphLabel, NodeLabel, RankEdge]
  private type Tree = Graph[Unit, TreeNode, TreeEdge]

  def networkSimplex(graph: LayoutGraph): Unit =
    val g = simplify(graph)
    longestPath(g)
    val t = feasibleTree(g)
    initLowLimValues(t)
    initCutValues(t, g)
    var e = leaveEdge(t)
    while e != null do
      exchangeEdges(t, g, e, enterEdge(t, g, e))
      e = leaveEdge(t)

  private def simplify(g: LayoutGraph): RankGraph =
    val simplified = new RankGraph(g.label)
    for v <- g.nodes() do simplified.setNode(v, g.node(v))
    for e <- g.edges() do
      val simple = simplified.edge(e.v, e.w).getOrElse(RankEdge(0, 1))
      val label = g.edge(e)
      simplified.setEdge(e.v, e.w, RankEdge(simple.weight + label.weight, math.max(simple.minlen, label.minlen)))
    simplified

  /** Pushes every node to the lowest rank that its out-edges allow. */
  private def longestPath(g: RankGraph): Unit =
    val visited = StringSet()
    def dfs(v: String): Int =
      val label = g.node(v)
      if visited.has(v) then label.rank.get
      else
        visited.add(v)
        val ranks = js.Array[Int]()
        for e <- g.outEdges(v) do ranks.push(dfs(e.w) - g.edge(e).minlen)
        val rank = if ranks.length == 0 then 0 else Util.minOf(ranks)
        label.rank = rank
        rank
    for v <- g.sources() do dfs(v)

  private def slack(g: RankGraph, e: Edge): Int =
    g.node(e.w).rank.get - g.node(e.v).rank.get - g.edge(e).minlen

  // --- feasible tree

  private def feasibleTree(g: RankGraph): Tree =
    val tree = new Tree((), directed = false)
    val start = g.nodes()(0)
    val size = g.nodeCount
    tree.setNode(start, TreeNode())
    var connected = true
    while connected && tightTree(tree, g) < size do
      val edge = findMinSlackEdge(tree, g)
      if edge == null then connected = false
      else
        val delta = if tree.hasNode(edge.v) then slack(g, edge) else -slack(g, edge)
        shiftRanks(tree, g, delta)
    tree

  /** Adds the nodes that tight edges connect to the tree; returns its size. */
  private def tightTree(tree: Tree, g: RankGraph): Int =
    def dfs(v: String): Unit =
      for e <- g.nodeEdges(v) do
        val edgeV = e.v
        val w = if v == edgeV then e.w else edgeV
        if !tree.hasNode(w) && slack(g, e) == 0 then
          tree.setNode(w, TreeNode())
          tree.setEdge(v, w, TreeEdge())
          dfs(w)
    for v <- tree.nodes() do dfs(v)
    tree.nodeCount

  /** The edge with the smallest slack that is incident on the tree, or null. */
  private def findMinSlackEdge(tree: Tree, g: RankGraph): Edge =
    var min = 0
    var result: Edge = null
    for e <- g.edges() do
      if tree.hasNode(e.v) != tree.hasNode(e.w) then
        val edgeSlack = slack(g, e)
        if result == null || edgeSlack < min then
          min = edgeSlack
          result = e
    result

  private def shiftRanks(tree: Tree, g: RankGraph, delta: Int): Unit =
    for v <- tree.nodes() do
      val node = g.node(v)
      node.rank = node.rank.get + delta

  // --- network simplex

  /** Initializes cut values for all edges in the tree. */
  private def initCutValues(tree: Tree, g: RankGraph): Unit =
    val visited = Traversal.postorder(tree, tree.nodes())
    for v <- visited.jsSlice(0, visited.length - 1) do assignCutValue(tree, g, v)

  private def assignCutValue(tree: Tree, g: RankGraph, child: String): Unit =
    val parent = tree.node(child).parent
    tree.edge(child, parent).get.cutvalue = calcCutValue(tree, g, child)

  /** The cut value of the edge between child and its parent, from those of the child's edges. */
  private def calcCutValue(tree: Tree, g: RankGraph, child: String): Double =
    val parent = tree.node(child).parent
    // True if the child is on the tail end of the edge in the directed graph.
    var childIsTail = true
    var graphEdge = g.edge(child, parent)
    if graphEdge.isEmpty then
      childIsTail = false
      graphEdge = g.edge(parent, child)
    var cutValue = graphEdge.get.weight

    val inEdges = g.inEdges(child)
    val outEdges = g.outEdges(child)
    val inCount = inEdges.length
    val total = inCount + outEdges.length
    var i = 0
    while i < total do
      val edge = if i < inCount then inEdges(i) else outEdges(i - inCount)
      val isOutEdge = edge.v == child
      // A self loop is in both lists.
      if !(i >= inCount && edge.w == child) then
        val other = if isOutEdge then edge.w else edge.v
        if other != parent then
          val pointsToHead = isOutEdge == childIsTail
          val otherWeight = g.edge(edge).weight
          cutValue += (if pointsToHead then otherWeight else -otherWeight)
          val treeEdge = tree.edge(child, other)
          if treeEdge.isDefined then
            val otherCutValue = treeEdge.get.cutvalue
            cutValue += (if pointsToHead then -otherCutValue else otherCutValue)
      i += 1
    cutValue

  private def initLowLimValues(tree: Tree): Unit =
    dfsAssignLowLim(tree, StringSet(), 1, tree.nodes()(0), null)

  private def dfsAssignLowLim(tree: Tree, visited: StringSet, low: Int, v: String, parent: String): Int =
    var nextLim = low
    val label = tree.node(v)
    visited.add(v)
    for w <- tree.neighbors(v) do if !visited.has(w) then nextLim = dfsAssignLowLim(tree, visited, nextLim, w, v)
    label.low = low
    label.lim = nextLim
    label.parent = parent
    nextLim + 1

  /** A tree edge with a negative cut value, or null. */
  private def leaveEdge(tree: Tree): Edge =
    val edges = tree.edges()
    var i = 0
    while i < edges.length && !(tree.edge(edges(i)).cutvalue < 0) do i += 1
    if i < edges.length then edges(i) else null

  private def enterEdge(tree: Tree, g: RankGraph, edge: Edge): Edge =
    // Orient the tree edge as in the directed graph: v is the tail, w the head.
    val forward = g.hasEdge(edge.v, edge.w)
    val v = if forward then edge.v else edge.w
    val w = if forward then edge.w else edge.v
    val vLabel = tree.node(v)
    val wLabel = tree.node(w)
    // If the root is in the tail of the edge then flip the logic that checks for the head and tail
    // nodes in the candidates below.
    val flip = vLabel.lim > wLabel.lim
    val tailLabel = if flip then wLabel else vLabel

    val candidates = js.Array[Edge]()
    for e <- g.edges() do
      if flip == isDescendant(tree.node(e.v), tailLabel) && flip != isDescendant(tree.node(e.w), tailLabel) then
        candidates.push(e)
    var min = candidates(0)
    var i = 1
    while i < candidates.length do
      if slack(g, candidates(i)) < slack(g, min) then min = candidates(i)
      i += 1
    min

  private def exchangeEdges(t: Tree, g: RankGraph, e: Edge, f: Edge): Unit =
    t.removeEdge(e)
    t.setEdge(f.v, f.w, TreeEdge())
    initLowLimValues(t)
    initCutValues(t, g)
    updateRanks(t, g)

  private def updateRanks(t: Tree, g: RankGraph): Unit =
    val nodes = t.nodes()
    var i = 0
    while i < nodes.length && t.node(nodes(i)).parent != null do i += 1
    if i < nodes.length then
      for v <- Traversal.preorder(t, js.Array(nodes(i))).jsSlice(1) do
        val parent = t.node(v).parent
        var edge = g.edge(v, parent)
        var flipped = false
        if edge.isEmpty then
          edge = g.edge(parent, v)
          flipped = true
        val minlen = edge.get.minlen
        g.node(v).rank = g.node(parent).rank.get + (if flipped then minlen else -minlen)

  /** True if the node with this label is in the subtree of the node with the root label. */
  private def isDescendant(label: TreeNode, root: TreeNode): Boolean =
    root.low <= label.lim && label.lim <= root.lim
