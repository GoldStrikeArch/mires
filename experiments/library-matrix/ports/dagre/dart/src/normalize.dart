import 'graph.dart';
import 'labels.dart';
import 'util.dart';

/// Breaks every long edge into segments of one rank, joined by dummy nodes.
void run(LayoutGraph g, Ids ids) {
  g.label.dummyChains = [];
  for (final e in g.edges()) {
    _normalizeEdge(g, ids, e);
  }
}

void _normalizeEdge(LayoutGraph g, Ids ids, Edge e) {
  var v = e.v;
  var vRank = g.node(v).rank!;
  final w = e.w;
  final wRank = g.node(w).rank!;
  final name = e.name;
  final edgeLabel = g.edge(e);
  final labelRank = edgeLabel.labelRank;

  if (wRank == vRank + 1) return;
  g.removeEdge(e);

  vRank++;
  for (var i = 0; vRank < wRank; i++, vRank++) {
    edgeLabel.points = [];
    final attrs = NodeLabel(edgeLabel: edgeLabel, edgeObj: e, rank: vRank);
    final dummy = addDummyNode(g, ids, Dummy.edge, attrs, '_d');
    if (vRank == labelRank) {
      attrs.width = edgeLabel.width;
      attrs.height = edgeLabel.height;
      attrs.dummy = Dummy.edgeLabel;
      attrs.labelpos = edgeLabel.labelpos;
    }
    g.setEdge(v, dummy, EdgeLabel(weight: edgeLabel.weight), name);
    if (i == 0) g.label.dummyChains.add(dummy);
    v = dummy;
  }
  g.setEdge(v, w, EdgeLabel(weight: edgeLabel.weight), name);
}

void undo(LayoutGraph g) {
  for (var v in g.label.dummyChains) {
    var node = g.node(v);
    final origLabel = node.edgeLabel!;
    final edgeObj = node.edgeObj!;
    g.setEdge(edgeObj.v, edgeObj.w, origLabel, edgeObj.name);
    while (node.dummy != null) {
      final w = g.successors(v)[0];
      g.removeNode(v);
      origLabel.points!.add(Point(node.x!, node.y!));
      if (node.dummy == Dummy.edgeLabel) {
        origLabel.x = node.x;
        origLabel.y = node.y;
        origLabel.width = node.width;
        origLabel.height = node.height;
      }
      v = w;
      node = g.node(v);
    }
  }
}
