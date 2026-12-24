import 'graph.dart';
import 'labels.dart';
import 'util.dart';

/// Reverses the back edges of a depth-first walk.
void run(LayoutGraph g, Ids ids) {
  for (final e in _dfsFas(g)) {
    final label = g.edge(e);
    g.removeEdge(e);
    label.forwardName = e.name;
    label.reversed = true;
    g.setEdge(e.w, e.v, label, ids.unique('rev'));
  }
}

List<Edge> _dfsFas(LayoutGraph g) {
  final fas = <Edge>[];
  final stack = <String>{};
  final visited = <String>{};

  void dfs(String v) {
    if (!visited.add(v)) return;
    stack.add(v);
    for (final e in g.outEdges(v)) {
      if (stack.contains(e.w)) {
        fas.add(e);
      } else {
        dfs(e.w);
      }
    }
    stack.remove(v);
  }

  g.sources().forEach(dfs);
  g.nodes().forEach(dfs);
  return fas;
}

void undo(LayoutGraph g) {
  for (final e in g.edges()) {
    final label = g.edge(e);
    if (label.reversed) {
      g.removeEdge(e);
      final forwardName = label.forwardName;
      label.reversed = false;
      label.forwardName = null;
      g.setEdge(e.w, e.v, label, forwardName);
    }
  }
}
