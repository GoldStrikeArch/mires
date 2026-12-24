// simulation.js of d3-force 3.0.1, without its timer and events: `alpha`, the named forces in
// insertion order, and `tick`.

import 'forces.dart';
import 'quadtree.dart';
import 'random.dart';

final class Simulation {
  final List<Node> nodes;
  final double alphaDecay, velocityDecay;
  final double alphaTarget = 0;
  final Map<String, Force> _forces = {};
  final Random _random = lcg();
  double alpha = 1;

  /// `forceSimulation(nodes).alphaDecay(alphaDecay).velocityDecay(velocityDecay)`
  Simulation(
    this.nodes, {
    required this.alphaDecay,
    required double velocityDecay,
  }) : velocityDecay = 1 - velocityDecay {
    for (var i = 0; i < nodes.length; ++i) {
      final node = nodes[i];
      node.index = i;
      if (node.vx.isNaN || node.vy.isNaN) node.vx = node.vy = 0;
    }
  }

  void force(String name, Force force) {
    force.initialize(nodes, _random);
    _forces[name] = force;
  }

  void tick(int iterations) {
    final nodes = this.nodes, velocityDecay = this.velocityDecay;
    for (var k = 0; k < iterations; ++k) {
      alpha += (alphaTarget - alpha) * alphaDecay;
      _forces.forEach((_, force) => force.apply(alpha));
      for (var i = 0; i < nodes.length; ++i) {
        final node = nodes[i];
        node.x += node.vx *= velocityDecay;
        node.y += node.vy *= velocityDecay;
      }
    }
  }
}
