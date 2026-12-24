package dagre

import scala.scalajs.js

object Acyclic:
  /** Reverses the back edges of a depth-first walk. */
  def run(g: LayoutGraph, ids: Ids): Unit =
    for e <- dfsFas(g) do
      val label = g.edge(e)
      g.removeEdge(e)
      label.forwardName = e.name
      label.reversed = true
      g.setEdge(e.w, e.v, label, ids.unique("rev"))

  private def dfsFas(g: LayoutGraph): js.Array[Edge] =
    val fas = js.Array[Edge]()
    val stack = StringSet()
    val visited = StringSet()

    def dfs(v: String): Unit =
      if !visited.has(v) then
        visited.add(v)
        stack.add(v)
        for e <- g.outEdges(v) do if stack.has(e.w) then fas.push(e) else dfs(e.w)
        stack.delete(v)

    for v <- g.sources() do dfs(v)
    for v <- g.nodes() do dfs(v)
    fas

  def undo(g: LayoutGraph): Unit =
    for e <- g.edges() do
      val label = g.edge(e)
      if label.reversed then
        g.removeEdge(e)
        val forwardName = label.forwardName
        label.reversed = false
        label.forwardName = null
        g.setEdge(e.w, e.v, label, forwardName)
