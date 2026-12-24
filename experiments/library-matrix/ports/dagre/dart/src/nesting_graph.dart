import 'graph.dart';
import 'labels.dart';
import 'util.dart';

/// Connects all nodes to one root, so that the graph is connected for the ranker.
void run(LayoutGraph g, Ids ids) {
  final root = addDummyNode(g, ids, Dummy.root, NodeLabel(), '_root');
  final depths = _treeDepths(g);
  final height = maxOf(depths.values.toList()) - 1;
  final nodeSep = 2 * height + 1;
  g.label.nestingRoot = root;

  // Multiply minlen by nodeSep to align nodes on non-border ranks.
  for (final e in g.edges()) {
    g.edge(e).minlen *= nodeSep;
  }
  final weight = _sumWeights(g) + 1;
  for (final child in g.children(rootId)) {
    _connect(g, root, nodeSep, weight, child);
  }
  g.label.nodeRankFactor = nodeSep;
}

/// The weight is for the edges that keep a cluster together.
void _connect(LayoutGraph g, String root, int nodeSep, double weight, String v) {
  if (g.children(v).isNotEmpty) throw UnsupportedError('clusters');
  if (v != root) g.setEdge(root, v, EdgeLabel(weight: 0, minlen: nodeSep));
}

double _sumWeights(LayoutGraph g) {
  var sum = 0.0;
  for (final e in g.edges()) {
    sum += g.edge(e).weight;
  }
  return sum;
}

Map<String, int> _treeDepths(LayoutGraph g) {
  final depths = <String, int>{};
  void dfs(String v, int depth) {
    for (final child in g.children(v)) {
      dfs(child, depth + 1);
    }
    depths[v] = depth;
  }

  for (final v in g.children(rootId)) {
    dfs(v, 1);
  }
  return depths;
}

void cleanup(LayoutGraph g) {
  g.removeNode(g.label.nestingRoot!);
  g.label.nestingRoot = null;
  for (final e in g.edges()) {
    if (g.edge(e).nestingEdge) g.removeEdge(e);
  }
}
