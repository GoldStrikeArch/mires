// The pipeline of dagre's layout() for flat graphs.

import 'acyclic.dart' as acyclic;
import 'graph.dart';
import 'labels.dart';
import 'nesting_graph.dart' as nesting_graph;
import 'normalize.dart' as normalize;
import 'order.dart';
import 'parent_dummy_chains.dart';
import 'position.dart';
import 'rank.dart';
import 'util.dart';

final class LayoutOptions {
  final List<String>? corePath;
  final List<Constraint> constraints;

  LayoutOptions({this.corePath, this.constraints = const []});
}

/// Lays out [g]: sets the coordinates of its nodes and edges and its size. Returns what a later
/// dynamic layout would start from.
PreviousLayout layout(LayoutGraph g, Ids ids, LayoutOptions options) {
  for (final v in g.nodes()) {
    if (g.children(v).isNotEmpty) throw UnsupportedError('clusters');
  }
  // The children of the clusters that are laid out on their own; their edges are set aside.
  final isolated = <String>{};
  for (final e in g.edges()) {
    if (isolated.contains(e.v) || isolated.contains(e.w)) throw UnsupportedError('clusters');
  }
  final layoutGraph = _buildLayoutGraph(g);
  final result = _runLayout(layoutGraph, ids, options);
  _updateInputGraph(g, layoutGraph);
  return result;
}

PreviousLayout _runLayout(LayoutGraph g, Ids ids, LayoutOptions options) {
  _makeSpaceForEdgeLabels(g);
  _removeSelfEdges(g);
  acyclic.run(g, ids);
  nesting_graph.run(g, ids);
  networkSimplex(asNonCompoundGraph(g));
  _injectEdgeLabelProxies(g, ids);
  removeEmptyRanks(g);
  nesting_graph.cleanup(g);
  normalizeRanks(g);
  _assignRankMinMax(g);
  _removeEdgeLabelProxies(g);
  normalize.run(g, ids);
  parentDummyChains(g);
  _addBorderSegments(g);
  order(g, ids, options.constraints);
  _insertSelfEdges(g, ids);
  _adjustCoordinateSystem(g);
  position(g, options.corePath);
  _positionSelfEdges(g);
  final rawNodes = copyNodes(g);
  _removeBorderNodes(g);
  normalize.undo(g);
  _fixupEdgeLabelCoords(g);
  _undoCoordinateSystem(g);
  _translateGraph(g);
  _assignNodeIntersects(g);
  _reversePointsForReversedEdges(g);
  acyclic.undo(g);
  return PreviousLayout(g, rawNodes);
}

/// A copy of the input graph with only the attributes that the layout uses.
LayoutGraph _buildLayoutGraph(LayoutGraph input) {
  final label = input.label;
  final g = LayoutGraph(
    GraphLabel(
      rankdir: label.rankdir,
      nodesep: label.nodesep,
      edgesep: label.edgesep,
      ranksep: label.ranksep,
      marginx: label.marginx,
      marginy: label.marginy,
      rankalign: label.rankalign,
      align: label.align,
    ),
    multigraph: true,
    compound: true,
  );
  for (final v in input.nodes()) {
    final node = input.node(v);
    g.setNode(v, NodeLabel(width: node.width, height: node.height, rank: node.rank));
    final parent = input.parent(v);
    if (parent != null) g.setParent(v, parent);
  }
  for (final e in input.edges()) {
    final edge = input.edge(e);
    g.setEdge(
      e.v,
      e.w,
      EdgeLabel(
        minlen: edge.minlen,
        weight: edge.weight,
        width: edge.width,
        height: edge.height,
        labeloffset: edge.labeloffset,
        labelpos: edge.labelpos,
      ),
      e.name,
    );
  }
  return g;
}

/// Copies the final layout information from the layout graph back to the input graph.
void _updateInputGraph(LayoutGraph input, LayoutGraph g) {
  for (final v in input.nodes()) {
    final inputLabel = input.node(v), layoutLabel = g.node(v);
    inputLabel.x = layoutLabel.x;
    inputLabel.y = layoutLabel.y;
    inputLabel.order = layoutLabel.order;
    inputLabel.rank = layoutLabel.rank;
    if (g.children(v).isNotEmpty) throw UnsupportedError('clusters');
  }
  for (final e in input.edges()) {
    final inputLabel = input.edge(e), layoutLabel = g.edge(e);
    inputLabel.points = layoutLabel.points;
    if (layoutLabel.x != null) {
      inputLabel.x = layoutLabel.x;
      inputLabel.y = layoutLabel.y;
    }
  }
  input.label.width = g.label.width;
  input.label.height = g.label.height;
}

// --- before ranking

/// Halves the rank separation and doubles minlen, which leaves a rank for each edge label, and adds
/// the label's offset to its size.
void _makeSpaceForEdgeLabels(LayoutGraph g) {
  final graph = g.label;
  graph.ranksep /= 2;
  for (final e in g.edges()) {
    final edge = g.edge(e);
    edge.minlen *= 2;
    if (edge.labelpos != LabelPos.c) {
      if (graph.rankdir == RankDir.tb || graph.rankdir == RankDir.bt) {
        edge.width += edge.labeloffset;
      } else {
        edge.height += edge.labeloffset;
      }
    }
  }
}

void _removeSelfEdges(LayoutGraph g) {
  for (final e in g.edges()) {
    if (e.v == e.w) {
      (g.node(e.v).selfEdges ??= []).add(SelfEdge(e, g.edge(e)));
      g.removeEdge(e);
    }
  }
}

// --- edge label ranks

/// Adds a node in the middle of each edge that has a label, so that removeEmptyRanks keeps its rank.
void _injectEdgeLabelProxies(LayoutGraph g, Ids ids) {
  for (final e in g.edges()) {
    final edge = g.edge(e);
    if (edge.width != 0 && edge.height != 0) {
      final vRank = g.node(e.v).rank!, wRank = g.node(e.w).rank!;
      // The difference is even: every minlen was doubled.
      addDummyNode(g, ids, Dummy.edgeProxy, NodeLabel(rank: (wRank - vRank) ~/ 2 + vRank, edgeObj: e), '_ep');
    }
  }
}

/// Gives each cluster the ranks of its borders.
void _assignRankMinMax(LayoutGraph g) {
  for (final v in g.nodes()) {
    if (g.node(v).borderTop != null) throw UnsupportedError('clusters');
  }
  g.label.maxRank = 0;
}

void _removeEdgeLabelProxies(LayoutGraph g) {
  for (final v in g.nodes()) {
    final node = g.node(v);
    if (node.dummy == Dummy.edgeProxy) {
      g.edge(node.edgeObj!).labelRank = node.rank;
      g.removeNode(v);
    }
  }
}

/// Adds the border nodes of each cluster at each of its ranks.
void _addBorderSegments(LayoutGraph g) {
  void dfs(String v) {
    final children = g.children(v);
    final node = g.node(v);
    children.forEach(dfs);
    if (node.minRank != null) throw UnsupportedError('clusters');
  }

  g.children(rootId).forEach(dfs);
}

// --- self edges

bool _hasSelfEdgePoints(EdgeLabel label) => label.points?.length == 7;

List<Point> _selfEdgePoints(double x, double y, double dx, double dy) => [
  Point(x + dx, y - dy),
  Point(x + dx, y - dy),
  Point(x, y),
  Point(x - dx, y + dy),
  Point(x - dx, y + dy),
  Point(x, y),
  Point(x, y),
];

void _insertSelfEdges(LayoutGraph g, Ids ids) {
  for (final layer in buildLayerMatrix(g)) {
    var orderShift = 0;
    for (var i = 0; i < layer.length; i++) {
      final node = g.node(layer[i]);
      node.rank ??= 0;
      node.order = i + orderShift;
      final selfEdges = node.selfEdges;
      if (selfEdges != null) {
        for (final selfEdge in selfEdges) {
          final label = selfEdge.label;
          addDummyNode(
            g,
            ids,
            Dummy.selfEdge,
            NodeLabel(
              width: label.width,
              height: label.height,
              rank: node.rank,
              order: i + ++orderShift,
              edgeObj: selfEdge.e,
              edgeLabel: label,
            ),
            '_se',
          );
          if (!_hasSelfEdgePoints(label)) label.points = _selfEdgePoints(0, 0, 0, 10);
        }
        node.selfEdges = null;
      }
    }
  }
}

double _finiteOr(double? value, double other) => value != null && value.isFinite ? value : other;

void _positionSelfEdges(LayoutGraph g) {
  for (final v in g.nodes()) {
    final node = g.node(v);
    if (node.dummy == Dummy.selfEdge) {
      final e = node.edgeObj!, label = node.edgeLabel!;
      final selfNode = g.node(e.v);
      final x = _finiteOr(node.x, _finiteOr(selfNode.x, 0));
      final y = _finiteOr(node.y, _finiteOr(selfNode.y, 0));
      final dx = _finiteOr(selfNode.width, 0) / 2;
      final dy = _finiteOr(selfNode.height, 0) / 2;
      label.points = _selfEdgePoints(x, y, dx, dy);
      label.x = x;
      label.y = y;
      g.setEdge(e.v, e.w, label, e.name);
      g.removeNode(v);
    } else if (node.selfEdges case final selfEdges?) {
      for (final SelfEdge(:label) in selfEdges) {
        if (_hasSelfEdgePoints(label)) continue;
        final dx = _finiteOr(node.width, 0) / 2, dy = _finiteOr(node.height, 0) / 2;
        label.points = _selfEdgePoints(_finiteOr(node.x, 0), _finiteOr(node.y, 0), dx, dy);
      }
    }
  }
}

void _removeBorderNodes(LayoutGraph g) {
  for (final v in g.nodes()) {
    if (g.children(v).isNotEmpty) throw UnsupportedError('clusters');
  }
  for (final v in g.nodes()) {
    if (g.node(v).dummy == Dummy.border) g.removeNode(v);
  }
}

// --- coordinate system

void _adjustCoordinateSystem(LayoutGraph g) {
  final rankdir = g.label.rankdir;
  if (rankdir == RankDir.lr || rankdir == RankDir.rl) _swapWidthHeight(g);
}

void _undoCoordinateSystem(LayoutGraph g) {
  final rankdir = g.label.rankdir;
  if (rankdir == RankDir.bt || rankdir == RankDir.rl) _reverseY(g);
  if (rankdir == RankDir.lr || rankdir == RankDir.rl) {
    _swapXY(g);
    _swapWidthHeight(g);
  }
}

void _swapWidthHeight(LayoutGraph g) {
  for (final v in g.nodes()) {
    final node = g.node(v);
    final width = node.width;
    node.width = node.height;
    node.height = width;
  }
  for (final e in g.edges()) {
    final edge = g.edge(e);
    final width = edge.width;
    edge.width = edge.height;
    edge.height = width;
  }
}

void _reverseY(LayoutGraph g) {
  for (final v in g.nodes()) {
    final node = g.node(v);
    node.y = -node.y!;
  }
  for (final e in g.edges()) {
    final edge = g.edge(e);
    final points = edge.points;
    if (points != null) {
      for (final p in points) {
        p.y = -p.y;
      }
    }
    final y = edge.y;
    if (y != null) edge.y = -y;
  }
}

void _swapXY(LayoutGraph g) {
  for (final v in g.nodes()) {
    final node = g.node(v);
    final x = node.x;
    node.x = node.y;
    node.y = x;
  }
  for (final e in g.edges()) {
    final edge = g.edge(e);
    final points = edge.points;
    if (points != null) {
      for (final p in points) {
        final x = p.x;
        p.x = p.y;
        p.y = x;
      }
    }
    final x = edge.x;
    if (x != null) {
      edge.x = edge.y;
      edge.y = x;
    }
  }
}

// --- final coordinates

/// Moves the center of each edge label away from the line by its offset.
void _fixupEdgeLabelCoords(LayoutGraph g) {
  for (final e in g.edges()) {
    final edge = g.edge(e);
    final x = edge.x;
    if (x != null) {
      if (edge.labelpos == LabelPos.l || edge.labelpos == LabelPos.r) edge.width -= edge.labeloffset;
      switch (edge.labelpos) {
        case LabelPos.l:
          edge.x = x - (edge.width / 2 + edge.labeloffset);
        case LabelPos.r:
          edge.x = x + (edge.width / 2 + edge.labeloffset);
        case LabelPos.c:
      }
    }
  }
}

void _translateGraph(LayoutGraph g) {
  var minX = double.infinity, maxX = 0.0;
  var minY = double.infinity, maxY = 0.0;
  final label = g.label;
  final marginX = label.marginx, marginY = label.marginy;

  void getExtremes(double x, double y, double w, double h) {
    minX = minDouble(minX, x - w / 2);
    maxX = maxDouble(maxX, x + w / 2);
    minY = minDouble(minY, y - h / 2);
    maxY = maxDouble(maxY, y + h / 2);
  }

  for (final v in g.nodes()) {
    final node = g.node(v);
    getExtremes(node.x!, node.y!, node.width, node.height);
  }
  for (final e in g.edges()) {
    final edge = g.edge(e);
    final x = edge.x;
    if (x != null) getExtremes(x, edge.y!, edge.width, edge.height);
  }

  minX -= marginX;
  minY -= marginY;

  for (final v in g.nodes()) {
    final node = g.node(v);
    node.x = node.x! - minX;
    node.y = node.y! - minY;
  }
  for (final e in g.edges()) {
    final edge = g.edge(e);
    for (final p in edge.points!) {
      p.x -= minX;
      p.y -= minY;
    }
    final x = edge.x, y = edge.y;
    if (x != null) edge.x = x - minX;
    if (y != null) edge.y = y - minY;
  }

  label.width = maxX - minX + marginX;
  label.height = maxY - minY + marginY;
}

/// Adds the points where each edge meets the borders of its nodes.
void _assignNodeIntersects(LayoutGraph g) {
  for (final e in g.edges()) {
    // Self edges have their points already.
    if (e.v == e.w) continue;
    final edge = g.edge(e);
    final nodeV = g.node(e.v), nodeW = g.node(e.w);
    final points = edge.points;
    if (points == null) {
      edge.points = [intersectRect(nodeV, nodeW.x!, nodeW.y!), intersectRect(nodeW, nodeV.x!, nodeV.y!)];
    } else {
      final p1 = points[0], p2 = points[points.length - 1];
      points.insert(0, intersectRect(nodeV, p1.x, p1.y));
      points.add(intersectRect(nodeW, p2.x, p2.y));
    }
  }
}

void _reversePointsForReversedEdges(LayoutGraph g) {
  for (final e in g.edges()) {
    final edge = g.edge(e);
    if (edge.reversed) edge.points = edge.points!.reversed.toList();
  }
}
