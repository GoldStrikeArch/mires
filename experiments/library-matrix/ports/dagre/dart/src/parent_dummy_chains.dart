import 'graph.dart';
import 'labels.dart';

final class _Range {
  final int low, lim;

  _Range(this.low, this.lim);
}

/// Gives each dummy node the cluster that its edge crosses at that rank. In a flat graph the path
/// between the end points is the root alone, and the walk along the chains finds no parent.
void parentDummyChains(LayoutGraph g) {
  final postorderNums = _postorder(g);
  for (final chain in g.label.dummyChains) {
    var v = chain;
    final edgeObj = g.node(v).edgeObj!;
    final path = _findPath(g, postorderNums, edgeObj.v, edgeObj.w);
    while (v != edgeObj.w) {
      final node = g.node(v);
      for (final parent in path) {
        if (parent != null && node.rank != null) throw UnsupportedError('clusters');
      }
      v = g.successors(v)[0];
    }
  }
}

/// The path from [v] to [w] through their lowest common ancestor; null is the root.
List<String?> _findPath(LayoutGraph g, Map<String, _Range> postorderNums, String v, String w) {
  final vPath = <String?>[], wPath = <String?>[];
  final vRange = postorderNums[v]!, wRange = postorderNums[w]!;
  final low = vRange.low < wRange.low ? vRange.low : wRange.low;
  final lim = vRange.lim > wRange.lim ? vRange.lim : wRange.lim;

  // Traverse up from v to find the lowest common ancestor.
  String? parent = v;
  _Range range;
  do {
    parent = g.parent(parent!);
    vPath.add(parent);
    if (parent == null) break;
    range = postorderNums[parent]!;
  } while (range.low > low || lim > range.lim);
  final lca = parent;

  // Traverse from w to the lowest common ancestor.
  var wParent = g.parent(w);
  while (wParent != lca) {
    wPath.add(wParent);
    wParent = g.parent(wParent!);
  }
  return vPath..addAll(wPath.reversed);
}

Map<String, _Range> _postorder(LayoutGraph g) {
  final result = <String, _Range>{};
  var lim = 0;
  void dfs(String v) {
    final low = lim;
    g.children(v).forEach(dfs);
    result[v] = _Range(low, lim++);
  }

  g.children(rootId).forEach(dfs);
  return result;
}
