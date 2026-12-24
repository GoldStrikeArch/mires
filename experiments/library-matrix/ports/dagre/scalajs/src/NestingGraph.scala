package dagre

object NestingGraph:
  /** Connects all nodes to one root, so that the graph is connected for the ranker. */
  def run(g: LayoutGraph, ids: Ids): Unit =
    val root = Util.addDummyNode(g, ids, Dummy.Root, NodeLabel(), "_root")
    val depths = treeDepths(g)
    val height = Util.maxOf(Collections.values(depths)) - 1
    val nodeSep = 2 * height + 1
    g.label.nestingRoot = root

    // Multiply minlen by nodeSep to align nodes on non-border ranks.
    for e <- g.edges() do g.edge(e).minlen *= nodeSep
    val weight = sumWeights(g) + 1
    for child <- g.children(Graph.Root) do connect(g, root, nodeSep, weight, child)
    g.label.nodeRankFactor = nodeSep

  /** The weight is for the edges that keep a cluster together. */
  private def connect(g: LayoutGraph, root: String, nodeSep: Int, weight: Double, v: String): Unit =
    if g.children(v).length > 0 then Util.clustersUnsupported()
    if v != root then g.setEdge(root, v, EdgeLabel(weight = 0, minlen = nodeSep))

  private def sumWeights(g: LayoutGraph): Double =
    var sum = 0.0
    for e <- g.edges() do sum += g.edge(e).weight
    sum

  private def treeDepths(g: LayoutGraph): StringMap[Int] =
    val depths = StringMap[Int]()
    def dfs(v: String, depth: Int): Unit =
      for child <- g.children(v) do dfs(child, depth + 1)
      depths.set(v, depth)
    for v <- g.children(Graph.Root) do dfs(v, 1)
    depths

  def cleanup(g: LayoutGraph): Unit =
    g.removeNode(g.label.nestingRoot)
    g.label.nestingRoot = null
    for e <- g.edges() do if g.edge(e).nestingEdge then g.removeEdge(e)
