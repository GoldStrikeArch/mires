// Graph of @dagrejs/graphlib 4: a directed or undirected (multi)graph keyed by string ids.
package dagre

import scala.scalajs.js

/** An edge; `name` is null for an edge without one. */
final class Edge(val v: String, val w: String, val name: String)

object Graph:
  /** The name under which `children` lists the nodes without a parent. */
  final val Root = "\u0000"
  private final val Delimiter = "\u0001"
  private final val DefaultEdgeName = "\u0000"

  private def edgeId(directed: Boolean, v: String, w: String, name: String): String =
    val swap = !directed && v > w
    val first = if swap then w else v
    val second = if swap then v else w
    first + Delimiter + second + Delimiter + (if name == null then DefaultEdgeName else name)

  private def increment(counts: StringMap[Int], key: String): Unit =
    val count = counts.get(key)
    counts.set(key, if count.isEmpty then 1 else count.get + 1)

  private def decrement(counts: StringMap[Int], key: String): Unit =
    val count = counts.get(key).get
    if count == 1 then counts.delete(key) else counts.set(key, count - 1)

/** A graph with a label of type G, node labels N and edge labels E. */
final class Graph[G, N, E](
    val label: G,
    directed: Boolean = true,
    val multigraph: Boolean = false,
    compound: Boolean = false,
    /** Gives the label of a node that is created without one. */
    defaultNodeLabel: js.Function1[String, js.UndefOr[N]] = null
):
  import Collections.{items, keys, values}
  import Graph.{Root, decrement, edgeId, increment}

  private val nodeLabels = StringMap[js.UndefOr[N]]()
  private val in = StringMap[StringMap[Edge]]()
  private val out = StringMap[StringMap[Edge]]()
  private val preds = StringMap[StringMap[Int]]()
  private val sucs = StringMap[StringMap[Int]]()
  private val edgeObjs = StringMap[Edge]()
  private val edgeLabels = StringMap[E]()
  private val parents = StringMap[String]()
  private val childSets = StringMap[StringSet]()
  private var nodeTotal = 0
  private var edgeTotal = 0

  if compound then childSets.set(Root, StringSet())

  def nodeCount: Int = nodeTotal
  def edgeCount: Int = edgeTotal

  // --- nodes

  def nodes(): js.Array[String] = keys(nodeLabels)

  def sources(): js.Array[String] = nodes().filter(v => inEdges(v).length == 0)

  def setNode(v: String, label: N): Unit =
    if nodeLabels.has(v) then nodeLabels.set(v, label) else addNode(v, label)

  /** `setNode(v)`: adds the node with the default label unless it exists. */
  def ensureNode(v: String): Unit =
    if !nodeLabels.has(v) then addNode(v, if defaultNodeLabel == null then js.undefined else defaultNodeLabel(v))

  private def addNode(v: String, label: js.UndefOr[N]): Unit =
    nodeLabels.set(v, label)
    if compound then
      parents.set(v, Root)
      childSets.set(v, StringSet())
      childSets.get(Root).get.add(v)
    in.set(v, StringMap())
    preds.set(v, StringMap())
    out.set(v, StringMap())
    sucs.set(v, StringMap())
    nodeTotal += 1

  def node(v: String): N = nodeOption(v).get

  def nodeOption(v: String): js.UndefOr[N] = nodeLabels.get(v).asInstanceOf[js.UndefOr[N]]

  def hasNode(v: String): Boolean = nodeLabels.has(v)

  def removeNode(v: String): Unit =
    if nodeLabels.has(v) then
      nodeLabels.delete(v)
      if compound then
        removeFromParentsChildList(v)
        parents.delete(v)
        for child <- children(v) do setParent(child, Root)
        childSets.delete(v)
      for id <- keys(in.get(v).get) do removeEdge(edgeObjs.get(id).get)
      in.delete(v)
      preds.delete(v)
      for id <- keys(out.get(v).get) do removeEdge(edgeObjs.get(id).get)
      out.delete(v)
      sucs.delete(v)
      nodeTotal -= 1

  // --- hierarchy

  def setParent(v: String, parent: String): Unit =
    if !compound then throw IllegalStateException("Cannot set parent in a non-compound graph")
    if parent != Root then
      var p = parent
      while p != null do
        if p == v then throw IllegalStateException(s"Setting $parent as parent of $v would create a cycle")
        p = this.parent(p)
      ensureNode(parent)
    ensureNode(v)
    removeFromParentsChildList(v)
    parents.set(v, parent)
    childSets.get(parent).get.add(v)

  private def removeFromParentsChildList(v: String): Unit =
    childSets.get(parents.get(v).get).get.delete(v)

  /** The parent of a node, or null at the top level. */
  def parent(v: String): String =
    if !compound then null
    else
      val parent = parents.get(v)
      if parent.isEmpty || parent.get == Root then null else parent.get

  def children(v: String): js.Array[String] =
    if compound then
      val children = childSets.get(v)
      if children.isDefined then items(children.get) else js.Array()
    else if v == Root then nodes()
    else js.Array()

  // --- neighbours

  def predecessors(v: String): js.Array[String] = keys(preds.get(v).get)

  def successors(v: String): js.Array[String] = keys(sucs.get(v).get)

  def neighbors(v: String): js.Array[String] =
    val all = StringSet()
    for u <- predecessors(v) do all.add(u)
    for w <- successors(v) do all.add(w)
    items(all)

  /** The nodes that a traversal goes to from v. */
  def next(v: String): js.Array[String] = if directed then successors(v) else neighbors(v)

  // --- edges

  def edges(): js.Array[Edge] = values(edgeObjs)

  def setEdge(v: String, w: String, label: E, name: String = null): Unit =
    val id = edgeId(directed, v, w, name)
    if edgeLabels.has(id) then edgeLabels.set(id, label)
    else
      if name != null && !multigraph then
        throw IllegalStateException("Cannot set a named edge when isMultigraph = false")
      ensureNode(v)
      ensureNode(w)
      edgeLabels.set(id, label)
      val edge = if !directed && v > w then Edge(w, v, name) else Edge(v, w, name)
      edgeObjs.set(id, edge)
      increment(preds.get(edge.w).get, edge.v)
      increment(sucs.get(edge.v).get, edge.w)
      in.get(edge.w).get.set(id, edge)
      out.get(edge.v).get.set(id, edge)
      edgeTotal += 1

  def edge(e: Edge): E = edgeLabels.get(edgeId(directed, e.v, e.w, e.name)).get

  def edge(v: String, w: String): js.UndefOr[E] = edgeLabels.get(edgeId(directed, v, w, null))

  def hasEdge(v: String, w: String): Boolean = edgeLabels.has(edgeId(directed, v, w, null))

  def removeEdge(e: Edge): Unit =
    val id = edgeId(directed, e.v, e.w, e.name)
    val found = edgeObjs.get(id)
    if found.isDefined then
      val edge = found.get
      val v = edge.v
      val w = edge.w
      edgeLabels.delete(id)
      edgeObjs.delete(id)
      decrement(preds.get(w).get, v)
      decrement(sucs.get(v).get, w)
      in.get(w).get.delete(id)
      out.get(v).get.delete(id)
      edgeTotal -= 1

  def inEdges(v: String): js.Array[Edge] = if directed then values(in.get(v).get) else nodeEdges(v)

  def outEdges(v: String): js.Array[Edge] = if directed then values(out.get(v).get) else nodeEdges(v)

  def nodeEdges(v: String): js.Array[Edge] =
    val all = StringMap[Edge]()
    in.get(v).get.forEach((edge, id) => all.set(id, edge))
    out.get(v).get.forEach((edge, id) => all.set(id, edge))
    values(all)

/** Depth-first traversals with an explicit stack. */
object Traversal:
  /** Nodes of the graph in pre-order from the starts. */
  def preorder[G, N, E](graph: Graph[G, N, E], starts: js.Array[String]): js.Array[String] =
    traverse(graph, starts, false)

  /** Nodes of the graph in post-order from the starts. */
  def postorder[G, N, E](graph: Graph[G, N, E], starts: js.Array[String]): js.Array[String] =
    traverse(graph, starts, true)

  private final class Frame(val node: String, val neighbors: js.Array[String]):
    var next = 0

  private def traverse[G, N, E](graph: Graph[G, N, E], starts: js.Array[String], post: Boolean): js.Array[String] =
    val visited = StringSet()
    val result = js.Array[String]()

    def enter(stack: js.Array[Frame], v: String): Unit =
      visited.add(v)
      if !post then result.push(v)
      stack.push(Frame(v, graph.next(v)))

    for start <- starts do
      if !graph.hasNode(start) then throw IllegalStateException(s"Graph does not have node: $start")
      if !visited.has(start) then
        val stack = js.Array[Frame]()
        enter(stack, start)
        while stack.length > 0 do
          val frame = stack(stack.length - 1)
          if frame.next < frame.neighbors.length then
            val w = frame.neighbors(frame.next)
            frame.next += 1
            if !visited.has(w) then enter(stack, w)
          else
            stack.pop()
            if post then result.push(frame.node)
    result
