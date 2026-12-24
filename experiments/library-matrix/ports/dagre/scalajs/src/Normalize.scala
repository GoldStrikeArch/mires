package dagre

import scala.scalajs.js

object Normalize:
  /** Breaks every long edge into segments of one rank, joined by dummy nodes. */
  def run(g: LayoutGraph, ids: Ids): Unit =
    g.label.dummyChains = js.Array()
    for e <- g.edges() do normalizeEdge(g, ids, e)

  private def normalizeEdge(g: LayoutGraph, ids: Ids, e: Edge): Unit =
    var v = e.v
    var vRank = g.node(v).rank.get
    val w = e.w
    val wRank = g.node(w).rank.get
    val name = e.name
    val edgeLabel = g.edge(e)
    val labelRank = edgeLabel.labelRank

    if wRank != vRank + 1 then
      g.removeEdge(e)
      var i = 0
      vRank += 1
      while vRank < wRank do
        edgeLabel.points = js.Array()
        val attrs = NodeLabel(rank = vRank, edgeObj = e, edgeLabel = edgeLabel)
        val dummy = Util.addDummyNode(g, ids, Dummy.Edge, attrs, "_d")
        if labelRank.isDefined && vRank == labelRank.get then
          attrs.width = edgeLabel.width
          attrs.height = edgeLabel.height
          attrs.dummy = Dummy.EdgeLabel
          attrs.labelpos = edgeLabel.labelpos
        g.setEdge(v, dummy, EdgeLabel(weight = edgeLabel.weight), name)
        if i == 0 then g.label.dummyChains.push(dummy)
        v = dummy
        i += 1
        vRank += 1
      g.setEdge(v, w, EdgeLabel(weight = edgeLabel.weight), name)

  def undo(g: LayoutGraph): Unit =
    for chain <- g.label.dummyChains do
      var v = chain
      var node = g.node(v)
      val origLabel = node.edgeLabel
      val edgeObj = node.edgeObj
      g.setEdge(edgeObj.v, edgeObj.w, origLabel, edgeObj.name)
      while node.dummy != null do
        val w = g.successors(v)(0)
        g.removeNode(v)
        origLabel.points.push(Point(node.x.get, node.y.get))
        if node.dummy == Dummy.EdgeLabel then
          origLabel.x = node.x
          origLabel.y = node.y
          origLabel.width = node.width
          origLabel.height = node.height
        v = w
        node = g.node(v)
