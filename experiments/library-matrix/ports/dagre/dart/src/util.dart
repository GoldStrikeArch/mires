import 'labels.dart';

/// The generator of `uniqueId`: one counter for all layouts of a run.
final class Ids {
  int _counter = 0;

  String unique(String prefix) => '$prefix${++_counter}';
}

String addDummyNode(LayoutGraph g, Ids ids, Dummy type, NodeLabel attrs, String name) {
  var v = name;
  while (g.hasNode(v)) {
    v = ids.unique(name);
  }
  attrs.dummy = type;
  g.setNode(v, attrs);
  return v;
}

/// The graph without its hierarchy, over the same labels.
LayoutGraph asNonCompoundGraph(LayoutGraph g) {
  final simplified = LayoutGraph(g.label, multigraph: g.multigraph);
  for (final v in g.nodes()) {
    if (g.children(v).isEmpty) simplified.setNode(v, g.node(v));
  }
  for (final e in g.edges()) {
    simplified.setEdge(e.v, e.w, g.edge(e), e.name);
  }
  return simplified;
}

/// The point where the line from ([px], [py]) to the center of [rect] crosses its border.
Point intersectRect(NodeLabel rect, double px, double py) {
  final x = rect.x!, y = rect.y!;
  final dx = px - x, dy = py - y;
  var w = rect.width / 2, h = rect.height / 2;
  if (dx == 0 && dy == 0) {
    throw StateError('Not possible to find intersection inside of the rectangle');
  }
  if (dx == 0 || dy.abs() * w > dx.abs() * h) {
    if (dy < 0) h = -h;
    return Point(x + h * dx / dy, y + h);
  }
  if (dx < 0) w = -w;
  return Point(x + w, y + w * dy / dx);
}

/// The node ids by rank and order.
List<List<String>> buildLayerMatrix(LayoutGraph g) {
  final layering = List.generate(maxRank(g) + 1, (_) => <String>[]);
  for (final v in g.nodes()) {
    final node = g.node(v);
    final rank = node.rank;
    if (rank != null) {
      final layer = layering[rank];
      final order = node.order;
      // The nodes of a layer come in any order; the gaps are filled by the end.
      while (layer.length <= order) {
        layer.add('');
      }
      layer[order] = v;
    }
  }
  return layering;
}

int maxRank(LayoutGraph g) => maxOf([for (final v in g.nodes()) g.node(v).rank ?? 0]);

void normalizeRanks(LayoutGraph g) {
  final min = minOf([for (final v in g.nodes()) g.node(v).rank ?? 0x7fffffff]);
  for (final v in g.nodes()) {
    final node = g.node(v);
    final rank = node.rank;
    if (rank != null) node.rank = rank - min;
  }
}

void removeEmptyRanks(LayoutGraph g) {
  // Ranks may not start at 0, so we need to offset them.
  final offset = minOf([
    for (final v in g.nodes())
      if (g.node(v).rank case final rank?) rank,
  ]);
  final layers = <List<String>?>[];
  for (final v in g.nodes()) {
    final rank = g.node(v).rank! - offset;
    while (layers.length <= rank) {
      layers.add(null);
    }
    (layers[rank] ??= []).add(v);
  }

  var delta = 0;
  final nodeRankFactor = g.label.nodeRankFactor;
  for (var i = 0; i < layers.length; i++) {
    final vs = layers[i];
    if (vs == null) {
      if (i % nodeRankFactor != 0) delta--;
    } else if (delta != 0) {
      for (final v in vs) {
        final node = g.node(v);
        node.rank = node.rank! + delta;
      }
    }
  }
}

int minOf(List<int> values) {
  var min = values[0];
  for (var i = 1; i < values.length; i++) {
    if (values[i] < min) min = values[i];
  }
  return min;
}

int maxOf(List<int> values) {
  var max = values[0];
  for (var i = 1; i < values.length; i++) {
    if (values[i] > max) max = values[i];
  }
  return max;
}

// Coordinates are never NaN, and the sign of a zero cannot reach a result, so these agree with
// Math.min and Math.max; the generic min and max of dart:math are much slower.
double minDouble(double a, double b) => a < b ? a : b;
double maxDouble(double a, double b) => a > b ? a : b;

/// The comparison that orders dummy nodes as the previous layout did. A layout without a previous
/// one passes no old nodes; dynamic layout is not part of the port.
int compareByOldOrder(Map<String, NodeLabel>? oldNodes, NodeLabel a, NodeLabel b) {
  if (oldNodes == null) return 0;
  throw UnsupportedError('dynamic layout');
}

/// Sorts [list] in place. List.sort is not stable and Array.prototype.sort is: insertion sort for
/// short lists, else a merge sort of the halves.
void stableSort<T>(List<T> list, int Function(T a, T b) compare) {
  if (list.length > _insertionLimit) {
    _mergeSort(list, List.of(list), 0, list.length, compare);
  } else {
    _insertionSort(list, 0, list.length, compare);
  }
}

const _insertionLimit = 16;

void _insertionSort<T>(List<T> list, int start, int end, int Function(T a, T b) compare) {
  for (var i = start + 1; i < end; i++) {
    final item = list[i];
    var j = i - 1;
    while (j >= start && compare(list[j], item) > 0) {
      list[j + 1] = list[j];
      j--;
    }
    list[j + 1] = item;
  }
}

/// Sorts `target[start, end)`; [source] holds the same items in that range and is overwritten.
void _mergeSort<T>(List<T> target, List<T> source, int start, int end, int Function(T a, T b) compare) {
  if (end - start <= _insertionLimit) {
    _insertionSort(target, start, end, compare);
    return;
  }
  final middle = (start + end) >> 1;
  _mergeSort(source, target, start, middle, compare);
  _mergeSort(source, target, middle, end, compare);
  var i = start, j = middle;
  for (var k = start; k < end; k++) {
    if (j >= end || i < middle && compare(source[i], source[j]) <= 0) {
      target[k] = source[i++];
    } else {
      target[k] = source[j++];
    }
  }
}
