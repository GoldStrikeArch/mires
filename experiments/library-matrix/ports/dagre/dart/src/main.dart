// Entry of the Dart port: the seeded program of libraries/dagre/reference.mjs. The input is read in
// place through a dart:js_interop extension type; the rows are JS arrays. dart2js emits a classic
// script, so main() publishes `run` on globalThis.__matrixExports for the builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'labels.dart';
import 'layout.dart';
import 'util.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get graphs;
  external int get nodes;
  external int get window;
  external int get dense;
  external int get labels;
  external String get rankdir;
  external double get nodesep;
  external double get ranksep;
  external bool get detail;
}

/// The only 32-bit wrapping multiplication: `*` on web ints is a double multiplication.
@JS('Math.imul')
external int _imul(int a, int b);

/// mulberry32: a seeded generator of [0, 1). Web bitwise operators give unsigned 32-bit results.
class Mulberry32 {
  int _state;

  Mulberry32(this._state);

  double next() {
    final s = _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }
}

/// `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
int _mix(int hash, double value) => (_imul(hash, 31) + value).truncate().toSigned(32);

LayoutGraph _build(Input input, int seed) {
  final shape = Mulberry32(seed);
  int integer(int n) => (shape.next() * n).floor();
  final size = Mulberry32(seed + input.salt);
  final nodes = input.nodes, window = input.window, dense = input.dense, labels = input.labels;
  final graph = LayoutGraph(
    GraphLabel(
      rankdir: RankDir.values.byName(input.rankdir.toLowerCase()),
      nodesep: input.nodesep,
      ranksep: input.ranksep,
      marginx: 8,
      marginy: 8,
    ),
    multigraph: true,
  );
  for (var i = 0; i < nodes; i++) {
    final width = 40 + (size.next() * 160).floorToDouble();
    final height = 24 + (size.next() * 40).floorToDouble();
    graph.setNode('n$i', NodeLabel(width: width, height: height));
  }
  EdgeLabel label() {
    if (integer(100) < labels) {
      final width = 20 + (size.next() * 60).floorToDouble();
      final minlen = 1 + integer(2);
      final weight = 1.0 + integer(3);
      return EdgeLabel(width: width, height: 14, minlen: minlen, weight: weight, labelpos: LabelPos.values[integer(3)]);
    }
    return EdgeLabel(weight: 1.0 + integer(2));
  }

  for (var i = 1; i < nodes; i++) {
    final parents = integer(100) < dense ? 2 : 1;
    for (var k = 0; k < parents; k++) {
      final parent = i - 1 - integer(window);
      graph.setEdge('n${parent > 0 ? parent : 0}', 'n$i', label(), 'e$k');
    }
    final odd = integer(100);
    if (odd < 3) {
      final target = integer(i);
      graph.setEdge('n$i', 'n$target', label(), 'back');
    } else if (odd < 5) {
      graph.setEdge('n$i', 'n$i', label(), 'self');
    }
  }
  return graph;
}

JSArray<JSArray<JSAny>> run(Input input) {
  final ids = Ids();
  final out = JSArray<JSArray<JSAny>>();
  final graphs = input.graphs, detail = input.detail;
  for (var i = 0; i < graphs; i++) {
    final graph = _build(input, input.seed + i);
    graph.label.previous = layout(graph, ids, LayoutOptions());
    var hash = 0;
    var points = 0;
    var sumX = 0.0, sumY = 0.0;
    final nodes = <JSAny>[], edges = <JSAny>[];
    for (final v in graph.nodes()) {
      final node = graph.node(v);
      final x = node.x!, y = node.y!, rank = node.rank!, order = node.order;
      hash = _mix(_mix(_mix(_mix(hash, x * 64), y * 64), rank.toDouble()), order.toDouble());
      if (detail) nodes.add([v.toJS, x.toJS, y.toJS, rank.toJS, order.toJS].toJS);
    }
    for (final e in graph.edges()) {
      final edge = graph.edge(e);
      final edgePoints = edge.points!;
      points += edgePoints.length;
      for (final p in edgePoints) {
        sumX += p.x;
        sumY += p.y;
        hash = _mix(_mix(hash, p.x * 64), p.y * 64);
      }
      if (detail) {
        final x = edge.x;
        edges.add(
          <JSAny>[
            e.v.toJS,
            e.w.toJS,
            e.name!.toJS,
            (x != null ? [x.toJS, edge.y!.toJS] : <JSNumber>[]).toJS,
            [
              for (final p in edgePoints) [p.x.toJS, p.y.toJS].toJS,
            ].toJS,
          ].toJS,
        );
      }
    }
    final result = <JSAny>[
      graph.nodeCount.toJS,
      graph.edgeCount.toJS,
      points.toJS,
      graph.label.width.toJS,
      graph.label.height.toJS,
      sumX.toJS,
      sumY.toJS,
      hash.toJS,
    ];
    if (detail) {
      result.add(nodes.toJS);
      result.add(edges.toJS);
    }
    out.add(result.toJS);
  }
  return out;
}

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
