// The network simplex ranker of Gansner, et al., "A Technique for Drawing Directed Graphs".

import 'graph.dart';
import 'labels.dart';
import 'util.dart';

/// The label of an edge that stands for all edges between its nodes.
final class RankEdge {
  final double weight;
  final int minlen;

  RankEdge(this.weight, this.minlen);
}

typedef RankGraph = Graph<GraphLabel, NodeLabel, RankEdge>;

final class TreeNode {
  int low = 0, lim = 0;
  String? parent;
}

final class TreeEdge {
  double cutvalue = 0;
}

typedef Tree = Graph<void, TreeNode, TreeEdge>;

void networkSimplex(LayoutGraph graph) {
  final g = _simplify(graph);
  _longestPath(g);
  final t = _feasibleTree(g);
  _initLowLimValues(t);
  _initCutValues(t, g);
  while (true) {
    final e = _leaveEdge(t);
    if (e == null) break;
    _exchangeEdges(t, g, e, _enterEdge(t, g, e));
  }
}

RankGraph _simplify(LayoutGraph g) {
  final simplified = RankGraph(g.label);
  for (final v in g.nodes()) {
    simplified.setNode(v, g.node(v));
  }
  for (final e in g.edges()) {
    final simple = simplified.edgeBetween(e.v, e.w) ?? RankEdge(0, 1);
    final label = g.edge(e);
    simplified.setEdge(
      e.v,
      e.w,
      RankEdge(simple.weight + label.weight, simple.minlen > label.minlen ? simple.minlen : label.minlen),
    );
  }
  return simplified;
}

/// Pushes every node to the lowest rank that its out-edges allow.
void _longestPath(RankGraph g) {
  final visited = <String>{};
  int dfs(String v) {
    final label = g.node(v);
    if (!visited.add(v)) return label.rank!;
    final ranks = [for (final e in g.outEdges(v)) dfs(e.w) - g.edge(e).minlen];
    return label.rank = ranks.isEmpty ? 0 : minOf(ranks);
  }

  g.sources().forEach(dfs);
}

int _slack(RankGraph g, Edge e) => g.node(e.w).rank! - g.node(e.v).rank! - g.edge(e).minlen;

// --- feasible tree

Tree _feasibleTree(RankGraph g) {
  final tree = Tree(null, directed: false);
  final start = g.nodes()[0];
  final size = g.nodeCount;
  tree.setNode(start, TreeNode());
  while (_tightTree(tree, g) < size) {
    final edge = _findMinSlackEdge(tree, g);
    if (edge == null) break;
    final delta = tree.hasNode(edge.v) ? _slack(g, edge) : -_slack(g, edge);
    _shiftRanks(tree, g, delta);
  }
  return tree;
}

/// Adds the nodes that tight edges connect to the tree; returns its size.
int _tightTree(Tree tree, RankGraph g) {
  void dfs(String v) {
    for (final e in g.nodeEdges(v)) {
      final edgeV = e.v;
      final w = v == edgeV ? e.w : edgeV;
      if (!tree.hasNode(w) && _slack(g, e) == 0) {
        tree.setNode(w, TreeNode());
        tree.setEdge(v, w, TreeEdge());
        dfs(w);
      }
    }
  }

  tree.nodes().forEach(dfs);
  return tree.nodeCount;
}

/// The edge with the smallest slack that is incident on the tree.
Edge? _findMinSlackEdge(Tree tree, RankGraph g) {
  var min = 0;
  Edge? result;
  for (final e in g.edges()) {
    if (tree.hasNode(e.v) != tree.hasNode(e.w)) {
      final slack = _slack(g, e);
      if (result == null || slack < min) {
        min = slack;
        result = e;
      }
    }
  }
  return result;
}

void _shiftRanks(Tree tree, RankGraph g, int delta) {
  for (final v in tree.nodes()) {
    final node = g.node(v);
    node.rank = node.rank! + delta;
  }
}

// --- network simplex

/// Initializes cut values for all edges in the tree.
void _initCutValues(Tree tree, RankGraph g) {
  final visited = postorder(tree, tree.nodes());
  for (final v in visited.sublist(0, visited.length - 1)) {
    _assignCutValue(tree, g, v);
  }
}

void _assignCutValue(Tree tree, RankGraph g, String child) {
  final parent = tree.node(child).parent!;
  tree.edgeBetween(child, parent)!.cutvalue = _calcCutValue(tree, g, child);
}

/// The cut value of the edge between [child] and its parent, from those of the child's edges.
double _calcCutValue(Tree tree, RankGraph g, String child) {
  final parent = tree.node(child).parent!;
  // True if the child is on the tail end of the edge in the directed graph.
  var childIsTail = true;
  var graphEdge = g.edgeBetween(child, parent);
  if (graphEdge == null) {
    childIsTail = false;
    graphEdge = g.edgeBetween(parent, child)!;
  }
  var cutValue = graphEdge.weight;

  final inEdges = g.inEdges(child), outEdges = g.outEdges(child);
  final inCount = inEdges.length;
  final total = inCount + outEdges.length;
  for (var i = 0; i < total; i++) {
    final edge = i < inCount ? inEdges[i] : outEdges[i - inCount];
    final isOutEdge = edge.v == child;
    // A self loop is in both lists.
    if (i >= inCount && edge.w == child) continue;
    final other = isOutEdge ? edge.w : edge.v;
    if (other != parent) {
      final pointsToHead = isOutEdge == childIsTail;
      final otherWeight = g.edge(edge).weight;
      cutValue += pointsToHead ? otherWeight : -otherWeight;
      final treeEdge = tree.edgeBetween(child, other);
      if (treeEdge != null) {
        final otherCutValue = treeEdge.cutvalue;
        cutValue += pointsToHead ? -otherCutValue : otherCutValue;
      }
    }
  }
  return cutValue;
}

void _initLowLimValues(Tree tree) {
  _dfsAssignLowLim(tree, <String>{}, 1, tree.nodes()[0], null);
}

int _dfsAssignLowLim(Tree tree, Set<String> visited, int nextLim, String v, String? parent) {
  final low = nextLim;
  final label = tree.node(v);
  visited.add(v);
  for (final w in tree.neighbors(v)) {
    if (!visited.contains(w)) nextLim = _dfsAssignLowLim(tree, visited, nextLim, w, v);
  }
  label.low = low;
  label.lim = nextLim++;
  label.parent = parent;
  return nextLim;
}

Edge? _leaveEdge(Tree tree) {
  for (final e in tree.edges()) {
    if (tree.edge(e).cutvalue < 0) return e;
  }
  return null;
}

Edge _enterEdge(Tree tree, RankGraph g, Edge edge) {
  var v = edge.v, w = edge.w;
  // Orient the tree edge as in the directed graph: v is the tail, w the head.
  if (!g.hasEdge(v, w)) {
    v = edge.w;
    w = edge.v;
  }
  final vLabel = tree.node(v), wLabel = tree.node(w);
  var tailLabel = vLabel;
  var flip = false;
  // If the root is in the tail of the edge then flip the logic that checks for the head and tail
  // nodes in the candidates below.
  if (vLabel.lim > wLabel.lim) {
    tailLabel = wLabel;
    flip = true;
  }
  final candidates = <Edge>[];
  for (final e in g.edges()) {
    if (flip == _isDescendant(tree.node(e.v), tailLabel) && flip != _isDescendant(tree.node(e.w), tailLabel)) {
      candidates.add(e);
    }
  }
  var min = candidates[0];
  for (var i = 1; i < candidates.length; i++) {
    if (_slack(g, candidates[i]) < _slack(g, min)) min = candidates[i];
  }
  return min;
}

void _exchangeEdges(Tree t, RankGraph g, Edge e, Edge f) {
  t.removeEdge(e);
  t.setEdge(f.v, f.w, TreeEdge());
  _initLowLimValues(t);
  _initCutValues(t, g);
  _updateRanks(t, g);
}

void _updateRanks(Tree t, RankGraph g) {
  String? root;
  for (final v in t.nodes()) {
    if (t.node(v).parent == null) {
      root = v;
      break;
    }
  }
  if (root == null) return;
  for (final v in preorder(t, [root]).sublist(1)) {
    final parent = t.node(v).parent!;
    var edge = g.edgeBetween(v, parent);
    var flipped = false;
    if (edge == null) {
      edge = g.edgeBetween(parent, v)!;
      flipped = true;
    }
    g.node(v).rank = g.node(parent).rank! + (flipped ? edge.minlen : -edge.minlen);
  }
}

/// True if the node with [label] is in the subtree of the node with [root].
bool _isDescendant(TreeNode label, TreeNode root) => root.low <= label.lim && label.lim <= root.lim;
