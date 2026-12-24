// Entry of the Dart port: the seeded program of libraries/d3-force/reference.mjs. The input is
// read in place through a dart:js_interop extension type. dart2js emits a classic script, so
// main() publishes `run` on globalThis.__matrixExports for the builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'forces.dart';
import 'quadtree.dart';
import 'random.dart';
import 'simulation.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external double get salt;
  external int get nodes;
  external int get links;
  external double get world;
  external int get coincident;
  external int get ticks;
  external double get alphaDecay;
  external double get velocityDecay;
  external double get charge;
  external double get theta;
  external double get distanceMax;
  external double get distance;
  external int get linkIterations;
  external double get radius;
  external int get collideIterations;
  external double get gravity;
  external bool get center;
}

JSArray<JSNumber> run(Input input) {
  final next = mulberry32(input.seed);
  int int_(int n) => (next() * n).floor();
  final count = input.nodes, world = input.world, salt = input.salt;
  final coincident = input.coincident;
  final nodes = <Node>[];
  for (var i = 0; i < count; ++i) {
    final x = next() * world + salt;
    final y = next() * world + salt;
    nodes.add(
      coincident > 0 && i % coincident == 1
          ? Node(nodes[i - 1].x, nodes[i - 1].y)
          : Node(x, y),
    );
  }
  final links = <LinkIds>[
    if (count > 0)
      for (var i = 0; i < input.links; ++i)
        (source: int_(count), target: int_(count)),
  ];

  final simulation = Simulation(
    nodes,
    alphaDecay: input.alphaDecay,
    velocityDecay: input.velocityDecay,
  );
  simulation.force(
    'charge',
    input.distanceMax > 0
        ? ManyBody(
            strength: input.charge,
            theta: input.theta,
            distanceMax: input.distanceMax,
          )
        : ManyBody(strength: input.charge, theta: input.theta),
  );
  if (input.links > 0) {
    simulation.force(
      'link',
      Link(links, distance: input.distance, iterations: input.linkIterations),
    );
  }
  if (input.radius > 0) {
    simulation.force(
      'collide',
      Collide(input.radius, iterations: input.collideIterations),
    );
  }
  if (input.gravity > 0) {
    simulation.force('x', PositionX(salt, strength: input.gravity));
    simulation.force('y', PositionY(salt, strength: input.gravity));
  }
  if (input.center) simulation.force('center', Center(salt, salt));
  simulation.tick(input.ticks);

  final out = <JSNumber>[simulation.alpha.toJS];
  for (final node in nodes) {
    out
      ..add(node.x.toJS)
      ..add(node.y.toJS)
      ..add(node.vx.toJS)
      ..add(node.vy.toJS);
  }
  return out.toJS;
}

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
