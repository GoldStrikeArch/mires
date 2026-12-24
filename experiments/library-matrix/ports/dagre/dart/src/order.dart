// Orders the nodes of each rank to reduce edge crossings: sweeps over the layers by barycenter.

import 'graph.dart';
import 'labels.dart';
import 'util.dart';

final class LayerEdge {
  final double weight;

  LayerEdge(this.weight);
}

/// One rank with its neighbours in the adjacent rank, below a root whose name is the label. The
/// node labels are those of the layout graph; the root has none.
typedef LayerGraph = Graph<String, NodeLabel, LayerEdge>;

/// Constraints between clusters; it stays empty in a flat graph.
typedef ConstraintGraph = Graph<void, Object, Object>;

/// Keeps the node [left] to the left of the node [right].
final class Constraint {
  final String left, right;

  const Constraint(this.left, this.right);
}

void order(LayoutGraph g, Ids ids, List<Constraint> constraints, [Map<String, NodeLabel>? oldNodes]) {
  final max = maxRank(g);
  final downLayerGraphs = _buildLayerGraphs(g, ids, [for (var r = 1; r <= max; r++) r], true);
  final upLayerGraphs = _buildLayerGraphs(g, ids, [for (var r = max; r >= 0; r--) r], false);

  var layering = _initOrder(g, oldNodes);
  _assignOrder(g, layering);

  var bestCC = double.infinity;
  var best = layering;
  for (var i = 0, lastBest = 0; lastBest < 4; i++, lastBest++) {
    _sweepLayerGraphs(i.isOdd ? downLayerGraphs : upLayerGraphs, i % 4 >= 2, constraints, oldNodes);
    layering = buildLayerMatrix(g);
    final cc = _crossCount(g, layering);
    if (cc < bestCC) {
      lastBest = 0;
      best = List.of(layering);
      bestCC = cc;
    } else if (cc == bestCC) {
      best = [for (final layer in layering) List.of(layer)];
    }
  }
  _assignOrder(g, best);
}

void _assignOrder(LayoutGraph g, List<List<String>> layering) {
  for (final layer in layering) {
    for (var i = 0; i < layer.length; i++) {
      g.node(layer[i]).order = i;
    }
  }
}

// --- layer graphs

List<LayerGraph> _buildLayerGraphs(LayoutGraph g, Ids ids, List<int> ranks, bool inEdges) {
  final nodesByRank = <int, List<String>>{};
  for (final v in g.nodes()) {
    final node = g.node(v);
    final rank = node.rank;
    if (rank != null) (nodesByRank[rank] ??= []).add(v);
    if (node.minRank != null) throw UnsupportedError('clusters');
  }
  return [for (final rank in ranks) _buildLayerGraph(g, ids, rank, inEdges, nodesByRank[rank] ?? [])];
}

LayerGraph _buildLayerGraph(LayoutGraph g, Ids ids, int rank, bool inEdges, List<String> nodesWithRank) {
  final root = _createRootNode(g, ids);
  final result = LayerGraph(root, compound: true, defaultNodeLabel: g.nodeOrNull);
  for (final v in nodesWithRank) {
    final node = g.node(v);
    final parent = g.parent(v);
    if (node.rank == rank) {
      result.ensureNode(v);
      result.setParent(v, parent ?? root);
      // This assumes we have only short edges!
      for (final e in inEdges ? g.inEdges(v) : g.outEdges(v)) {
        final u = e.v == v ? e.w : e.v;
        final edge = result.edgeBetween(u, v);
        final weight = edge != null ? edge.weight : 0.0;
        result.setEdge(u, v, LayerEdge(g.edge(e).weight + weight));
      }
      if (node.minRank != null) throw UnsupportedError('clusters');
    }
  }
  return result;
}

String _createRootNode(LayoutGraph g, Ids ids) {
  String v;
  do {
    v = ids.unique('_root');
  } while (g.hasNode(v));
  return v;
}

// --- initial order

/// Assigns an initial order by a depth-first walk from the nodes with the smallest rank.
List<List<String>> _initOrder(LayoutGraph g, Map<String, NodeLabel>? oldNodes) {
  final visited = <String>{};
  final simpleNodes = [
    for (final v in g.nodes())
      if (g.children(v).isEmpty) v,
  ];
  final max = maxOf([for (final v in simpleNodes) g.node(v).rank!]);
  final layers = List.generate(max + 1, (_) => <String>[]);

  void dfs(String v) {
    if (!visited.add(v)) return;
    layers[g.node(v).rank!].add(v);
    final successors = List.of(g.successors(v));
    stableSort(successors, (a, b) => compareByOldOrder(oldNodes, g.node(a), g.node(b)));
    successors.forEach(dfs);
  }

  stableSort(simpleNodes, (a, b) => g.node(a).rank! - g.node(b).rank!);
  simpleNodes.forEach(dfs);
  return layers;
}

// --- crossings

/// The weighted number of edge crossings between adjacent layers.
double _crossCount(LayoutGraph g, List<List<String>> layering) {
  var cc = 0.0;
  for (var i = 1; i < layering.length; i++) {
    cc += _twoLayerCrossCount(g, layering[i - 1], layering[i]);
  }
  return cc;
}

final class _SouthEntry {
  final int pos;
  final double weight;

  _SouthEntry(this.pos, this.weight);
}

double _twoLayerCrossCount(LayoutGraph g, List<String> northLayer, List<String> southLayer) {
  // Sort all of the edges between the north and south layers by their position in the north layer
  // and then the south. Map these edges to the position of their head in the south layer.
  final southPos = <String, int>{};
  for (var i = 0; i < southLayer.length; i++) {
    southPos[southLayer[i]] = i;
  }
  final southEntries = <_SouthEntry>[];
  for (final v in northLayer) {
    final entries = [for (final e in g.outEdges(v)) _SouthEntry(southPos[e.w]!, g.edge(e).weight)];
    stableSort(entries, (a, b) => a.pos - b.pos);
    southEntries.addAll(entries);
  }

  // Build the accumulator tree
  var firstIndex = 1;
  while (firstIndex < southLayer.length) {
    firstIndex <<= 1;
  }
  final treeSize = 2 * firstIndex - 1;
  firstIndex -= 1;
  final tree = List<double>.filled(treeSize, 0);

  // Calculate the weighted crossings
  var cc = 0.0;
  for (final entry in southEntries) {
    var index = entry.pos + firstIndex;
    tree[index] += entry.weight;
    var weightSum = 0.0;
    while (index > 0) {
      if (index.isOdd) weightSum += tree[index + 1];
      index = (index - 1) >> 1;
      tree[index] += entry.weight;
    }
    cc += entry.weight * weightSum;
  }
  return cc;
}

// --- sweeps

void _sweepLayerGraphs(
  List<LayerGraph> layerGraphs,
  bool biasRight,
  List<Constraint> constraints,
  Map<String, NodeLabel>? oldNodes,
) {
  final cg = ConstraintGraph(null);
  for (final lg in layerGraphs) {
    for (final constraint in constraints) {
      cg.setEdge(constraint.left, constraint.right, cg);
    }
    final sorted = _sortSubgraph(lg, lg.label, cg, oldNodes, biasRight);
    for (var i = 0; i < sorted.vs.length; i++) {
      lg.node(sorted.vs[i]).order = i;
    }
    _addSubgraphConstraints(lg, cg, sorted.vs);
  }
}

void _addSubgraphConstraints(LayerGraph g, ConstraintGraph cg, List<String> vs) {
  final prev = <String, String>{};
  String? rootPrev;
  for (final v in vs) {
    var child = g.parent(v);
    while (child != null) {
      final parent = g.parent(child);
      final String? prevChild;
      if (parent != null) {
        prevChild = prev[parent];
        prev[parent] = child;
      } else {
        prevChild = rootPrev;
        rootPrev = child;
      }
      if (prevChild != null && prevChild != child) {
        cg.setEdge(prevChild, child, cg);
        break;
      }
      child = parent;
    }
  }
}

/// A node and the weighted mean position of its neighbours; the mean is null without neighbours.
final class _Barycenter {
  final String v;
  double? barycenter;
  double weight;

  _Barycenter(this.v, this.barycenter, this.weight);
}

List<_Barycenter> _barycenter(LayerGraph g, List<String> movable) => [
  for (final v in movable) _barycenterOf(g, v, g.inEdges(v)),
];

_Barycenter _barycenterOf(LayerGraph g, String v, List<Edge> inV) {
  if (inV.isEmpty) return _Barycenter(v, null, 0);
  var sum = 0.0, weight = 0.0;
  for (final e in inV) {
    final edgeWeight = g.edge(e).weight;
    sum += edgeWeight * g.node(e.v).order;
    weight += edgeWeight;
  }
  return _Barycenter(v, sum / weight, weight);
}

/// Nodes that move as one, with their common barycenter.
final class _Entry {
  List<String> vs;
  final int i;
  final double? barycenter;
  final double weight;

  _Entry(this.vs, this.i, this.barycenter, this.weight);
}

final class _Sorted {
  final List<String> vs;
  final double? barycenter;
  final double weight;

  _Sorted(this.vs, this.barycenter, this.weight);
}

_Sorted _sortSubgraph(LayerGraph g, String v, ConstraintGraph cg, Map<String, NodeLabel>? oldNodes, bool biasRight) {
  final movable = g.children(v);
  if (g.nodeOrNull(v)?.minRank != null) throw UnsupportedError('clusters');
  final subgraphs = <String, _Sorted>{};
  final barycenters = _barycenter(g, movable);
  for (final entry in barycenters) {
    if (g.children(entry.v).isNotEmpty) {
      final result = _sortSubgraph(g, entry.v, cg, oldNodes, biasRight);
      subgraphs[entry.v] = result;
      _mergeBarycenters(entry, result);
    }
  }
  final entries = _resolveConflicts(barycenters, cg);
  _expandSubgraphs(entries, subgraphs);

  // Dummy nodes of parallel edges with the same barycenter stay next to each other.
  final reversedPairs = <String, _Entry>{};
  for (var i = 0; i < entries.length; i++) {
    for (var j = i + 1; j < entries.length; j++) {
      final barycenterI = entries[i].barycenter, barycenterJ = entries[j].barycenter;
      if (barycenterI == null || barycenterI == 0 || barycenterJ == null || barycenterJ == 0) continue;
      if (barycenterI == barycenterJ) {
        final nameI = entries[i].vs[0], nameJ = entries[j].vs[0];
        final nodeI = g.node(nameI), nodeJ = g.node(nameJ);
        if (nodeI.dummy == Dummy.edge &&
            nodeJ.dummy == Dummy.edge &&
            nodeI.edgeObj!.v == nodeJ.edgeObj!.v &&
            nodeI.edgeObj!.w == nodeJ.edgeObj!.w) {
          if (nodeI.edgeLabel!.reversed) {
            reversedPairs[nameJ] = entries[i];
            entries.removeAt(i);
            i--;
            break;
          } else if (!reversedPairs.containsKey(nameI)) {
            reversedPairs[nameI] = entries[j];
            entries.removeAt(j);
            j--;
          }
        }
      }
    }
  }
  return _sort(entries, reversedPairs, oldNodes, g, biasRight);
}

void _mergeBarycenters(_Barycenter target, _Sorted other) {
  final barycenter = target.barycenter, otherBarycenter = other.barycenter;
  if (otherBarycenter == null) return;
  if (barycenter != null) {
    target.barycenter = (barycenter * target.weight + otherBarycenter * other.weight) / (target.weight + other.weight);
    target.weight += other.weight;
  } else {
    target.barycenter = otherBarycenter;
    target.weight = other.weight;
  }
}

/// Replaces each cluster in the entries by its sorted nodes.
void _expandSubgraphs(List<_Entry> entries, Map<String, _Sorted> subgraphs) {
  for (final entry in entries) {
    final vs = <String>[];
    for (final v in entry.vs) {
      final subgraph = subgraphs[v];
      if (subgraph != null) {
        vs.addAll(subgraph.vs);
      } else {
        vs.add(v);
      }
    }
    entry.vs = vs;
  }
}

final class _ConflictEntry {
  int indegree = 0;
  final List<_ConflictEntry> incoming = [], out = [];
  List<String> vs;
  int i;
  double? barycenter;
  double weight;
  bool merged = false;

  _ConflictEntry(this.vs, this.i, this.barycenter, this.weight);
}

/// Merges entries whose barycenters contradict the constraints.
List<_Entry> _resolveConflicts(List<_Barycenter> entries, ConstraintGraph cg) {
  final mappedEntries = <String, _ConflictEntry>{};
  for (var i = 0; i < entries.length; i++) {
    final entry = entries[i];
    mappedEntries[entry.v] = _ConflictEntry([entry.v], i, entry.barycenter, entry.weight);
  }
  for (final e in cg.edges()) {
    final entryV = mappedEntries[e.v], entryW = mappedEntries[e.w];
    if (entryV != null && entryW != null) {
      entryW.indegree++;
      entryV.out.add(entryW);
    }
  }
  final sourceSet = [
    for (final entry in mappedEntries.values)
      if (entry.indegree == 0) entry,
  ];
  return _doResolveConflicts(sourceSet);
}

List<_Entry> _doResolveConflicts(List<_ConflictEntry> sourceSet) {
  final entries = <_ConflictEntry>[];
  while (sourceSet.isNotEmpty) {
    final entry = sourceSet.removeLast();
    entries.add(entry);
    for (final u in entry.incoming.reversed) {
      if (u.merged) continue;
      final uBarycenter = u.barycenter, barycenter = entry.barycenter;
      if (uBarycenter == null || barycenter == null || uBarycenter >= barycenter) _mergeEntries(entry, u);
    }
    for (final w in entry.out) {
      w.incoming.add(entry);
      if (--w.indegree == 0) sourceSet.add(w);
    }
  }
  return [
    for (final entry in entries)
      if (!entry.merged) _Entry(entry.vs, entry.i, entry.barycenter, entry.weight),
  ];
}

void _mergeEntries(_ConflictEntry target, _ConflictEntry source) {
  var sum = 0.0, weight = 0.0;
  if (target.weight != 0) {
    sum += target.barycenter! * target.weight;
    weight += target.weight;
  }
  if (source.weight != 0) {
    sum += source.barycenter! * source.weight;
    weight += source.weight;
  }
  target.vs = [...source.vs, ...target.vs];
  target.barycenter = sum / weight;
  target.weight = weight;
  if (source.i < target.i) target.i = source.i;
  source.merged = true;
}

_Sorted _sort(
  List<_Entry> entries,
  Map<String, _Entry> reversedPairs,
  Map<String, NodeLabel>? oldNodes,
  LayerGraph g,
  bool biasRight,
) {
  final sortable = <_Entry>[], unsortable = <_Entry>[];
  for (final entry in entries) {
    (entry.barycenter != null ? sortable : unsortable).add(entry);
  }
  stableSort(unsortable, (a, b) => b.i - a.i);
  stableSort(sortable, (a, b) {
    final barycenterA = a.barycenter!, barycenterB = b.barycenter!;
    if (barycenterA < barycenterB) return -1;
    if (barycenterA > barycenterB) return 1;
    final byOldOrder = compareByOldOrder(oldNodes, g.node(a.vs[0]), g.node(b.vs[0]));
    if (byOldOrder != 0) return byOldOrder;
    return !biasRight ? a.i - b.i : b.i - a.i;
  });
  reversedPairs.forEach((key, value) {
    sortable.insert(sortable.indexWhere((entry) => entry.vs[0] == key) + 1, value);
  });

  final vs = <List<String>>[];
  var sum = 0.0, weight = 0.0;
  var vsIndex = _consumeUnsortable(vs, unsortable, 0);
  for (final entry in sortable) {
    vsIndex += entry.vs.length;
    vs.add(entry.vs);
    sum += entry.barycenter! * entry.weight;
    weight += entry.weight;
    vsIndex = _consumeUnsortable(vs, unsortable, vsIndex);
  }
  final flat = <String>[];
  for (final part in vs) {
    flat.addAll(part);
  }
  return weight != 0 ? _Sorted(flat, sum / weight, weight) : _Sorted(flat, null, 0);
}

int _consumeUnsortable(List<List<String>> vs, List<_Entry> unsortable, int index) {
  while (unsortable.isNotEmpty && unsortable.last.i <= index) {
    vs.add(unsortable.removeLast().vs);
    index++;
  }
  return index;
}
