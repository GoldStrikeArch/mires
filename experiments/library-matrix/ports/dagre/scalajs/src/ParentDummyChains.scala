package dagre

import scala.scalajs.js

object ParentDummyChains:
  private final class LowLim(val low: Int, val lim: Int)

  /** Gives each dummy node the cluster that its edge crosses at that rank. In a flat graph the path
    * between the end points is the root alone, and the walk along the chains finds no parent.
    */
  def run(g: LayoutGraph): Unit =
    val postorderNums = postorder(g)
    for chain <- g.label.dummyChains do
      var v = chain
      val edgeObj = g.node(v).edgeObj
      val path = findPath(g, postorderNums, edgeObj.v, edgeObj.w)
      while v != edgeObj.w do
        val node = g.node(v)
        for parent <- path do if parent != null && node.rank.isDefined then Util.clustersUnsupported()
        v = g.successors(v)(0)

  /** The path from v to w through their lowest common ancestor; null is the root. */
  private def findPath(g: LayoutGraph, postorderNums: StringMap[LowLim], v: String, w: String): js.Array[String] =
    val vPath = js.Array[String]()
    val wPath = js.Array[String]()
    val vRange = postorderNums.get(v).get
    val wRange = postorderNums.get(w).get
    val low = math.min(vRange.low, wRange.low)
    val lim = math.max(vRange.lim, wRange.lim)

    def covers(node: String): Boolean =
      val range = postorderNums.get(node).get
      range.low <= low && lim <= range.lim

    // Traverse up from v to find the lowest common ancestor.
    var parent = g.parent(v)
    vPath.push(parent)
    while parent != null && !covers(parent) do
      parent = g.parent(parent)
      vPath.push(parent)
    val lca = parent

    // Traverse from w to the lowest common ancestor.
    var wParent = g.parent(w)
    while wParent != lca do
      wPath.push(wParent)
      wParent = g.parent(wParent)
    vPath.concat(wPath.reverseInPlace())

  private def postorder(g: LayoutGraph): StringMap[LowLim] =
    val result = StringMap[LowLim]()
    var lim = 0
    def dfs(v: String): Unit =
      val low = lim
      for child <- g.children(v) do dfs(child)
      result.set(v, LowLim(low, lim))
      lim += 1
    for v <- g.children(Graph.Root) do dfs(v)
    result
