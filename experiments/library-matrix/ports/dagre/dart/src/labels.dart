// The records that the layout reads and writes. They are mutable and shared by reference between
// the layout graph and the graphs derived from it. A nullable field is one whose absence matters.

import 'graph.dart';

enum RankDir { tb, bt, lr, rl }

enum LabelPos { l, c, r }

enum Dummy { edge, border, edgeLabel, edgeProxy, selfEdge, root }

enum BorderType { left, right }

enum RankAlign { top, center, bottom }

/// The four alignments of the coordinate assignment, in the order in which it makes them.
enum Align { ul, ur, dl, dr }

final class Point {
  double x, y;

  Point(this.x, this.y);
}

final class SelfEdge {
  final Edge e;
  final EdgeLabel label;

  SelfEdge(this.e, this.label);
}

final class NodeLabel {
  double width, height;
  double? x, y;
  int? rank;
  int order;
  Dummy? dummy;
  BorderType? borderType;
  LabelPos? labelpos;

  /// The edge that a dummy node stands for, and its label.
  Edge? edgeObj;
  EdgeLabel? edgeLabel;
  List<SelfEdge>? selfEdges;

  /// The first border node and rank of a cluster; a flat graph has none.
  String? borderTop;
  int? minRank;

  NodeLabel({this.width = 0, this.height = 0, this.rank, this.order = 0, this.edgeObj, this.edgeLabel});
}

final class EdgeLabel {
  int minlen;
  double weight;
  double width, height;
  double labeloffset;
  LabelPos labelpos;
  int? labelRank;
  List<Point>? points;
  double? x, y;
  bool reversed = false;
  String? forwardName;

  /// Set on the edges between the borders of a cluster and its nodes.
  bool nestingEdge = false;

  EdgeLabel({
    this.minlen = 1,
    this.weight = 1,
    this.width = 0,
    this.height = 0,
    this.labeloffset = 10,
    this.labelpos = LabelPos.r,
  });
}

final class GraphLabel {
  final RankDir rankdir;
  final double nodesep, edgesep;
  double ranksep;
  final double marginx, marginy;
  final RankAlign rankalign;
  final Align? align;
  double width = 0, height = 0;
  String? nestingRoot;
  int nodeRankFactor = 1;
  int maxRank = 0;
  List<String> dummyChains = [];

  /// The original keeps this in a WeakMap keyed by the input graph.
  PreviousLayout? previous;

  GraphLabel({
    this.rankdir = RankDir.tb,
    this.nodesep = 50,
    this.edgesep = 20,
    this.ranksep = 50,
    this.marginx = 0,
    this.marginy = 0,
    this.rankalign = RankAlign.center,
    this.align,
  });
}

typedef LayoutGraph = Graph<GraphLabel, NodeLabel, EdgeLabel>;

/// What a layout leaves for a later dynamic layout: the layout graph and a deep copy of its node
/// labels as they were after `position`.
final class PreviousLayout {
  final LayoutGraph graph;
  final Map<String, NodeLabel> rawNodes;

  PreviousLayout(this.graph, this.rawNodes);
}

EdgeLabel _copyEdgeLabel(EdgeLabel label) =>
    EdgeLabel(
        minlen: label.minlen,
        weight: label.weight,
        width: label.width,
        height: label.height,
        labeloffset: label.labeloffset,
        labelpos: label.labelpos,
      )
      ..labelRank = label.labelRank
      ..points = label.points?.map((p) => Point(p.x, p.y)).toList()
      ..x = label.x
      ..y = label.y
      ..reversed = label.reversed
      ..forwardName = label.forwardName
      ..nestingEdge = label.nestingEdge;

Edge _copyEdge(Edge e) => Edge(e.v, e.w, e.name);

NodeLabel _copyNodeLabel(NodeLabel label) {
  final edgeObj = label.edgeObj, edgeLabel = label.edgeLabel;
  return NodeLabel(
      width: label.width,
      height: label.height,
      rank: label.rank,
      order: label.order,
      edgeObj: edgeObj == null ? null : _copyEdge(edgeObj),
      edgeLabel: edgeLabel == null ? null : _copyEdgeLabel(edgeLabel),
    )
    ..x = label.x
    ..y = label.y
    ..dummy = label.dummy
    ..borderType = label.borderType
    ..labelpos = label.labelpos
    ..selfEdges = label.selfEdges?.map((s) => SelfEdge(_copyEdge(s.e), _copyEdgeLabel(s.label))).toList()
    ..borderTop = label.borderTop
    ..minRank = label.minRank;
}

/// `JSON.parse(JSON.stringify(g._nodes))`: every label is copied with all it refers to.
Map<String, NodeLabel> copyNodes(LayoutGraph g) => {for (final v in g.nodes()) v: _copyNodeLabel(g.node(v))};
