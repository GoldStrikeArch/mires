// The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.

import 'dart:math';
import 'dart:typed_data';

import 'quadtree.dart';
import 'random.dart' hide Random;
import 'random.dart' as source show Random;

/// d3's force function and its `initialize` method.
abstract interface class Force {
  void initialize(List<Node> nodes, source.Random random);
  void apply(double alpha);
}

final class ManyBody implements Force {
  final double strength;
  final double _distanceMin2 = 1, _distanceMax2, _theta2;
  late List<Node> _nodes;
  late source.Random _random;
  late Float64List _strengths;

  ManyBody({
    required this.strength,
    required double theta,
    double distanceMax = double.infinity,
  }) : _theta2 = theta * theta,
       _distanceMax2 = distanceMax * distanceMax;

  @override
  void initialize(List<Node> nodes, source.Random random) {
    _nodes = nodes;
    _random = random;
    _strengths = Float64List(nodes.length);
    for (final node in nodes) {
      _strengths[node.index] = strength;
    }
  }

  void _accumulate(Quad quad, double x0, double y0, double x1, double y1) {
    var strength = 0.0;
    final children = quad.children;
    if (children != null) {
      // For internal nodes, accumulate forces from child quadrants.
      var weight = 0.0, x = 0.0, y = 0.0;
      for (var i = 0; i < 4; ++i) {
        final q = children[i];
        if (q == null) continue;
        final c = q.value.abs();
        if (c != 0) {
          strength += q.value;
          weight += c;
          x += c * q.x;
          y += c * q.y;
        }
      }
      quad.x = x / weight;
      quad.y = y / weight;
    } else {
      // For leaf nodes, accumulate forces from coincident quadrants.
      final data = quad.data!;
      quad.x = data.x;
      quad.y = data.y;
      final strengths = _strengths;
      for (Quad? q = quad; q != null; q = q.next) {
        strength += strengths[q.data!.index];
      }
    }
    quad.value = strength;
  }

  @override
  void apply(double alpha) {
    final nodes = _nodes, strengths = _strengths;
    if (nodes.isEmpty) return;
    var node = nodes[0];

    bool apply(Quad quad, double x1, double _, double x2, double _) {
      final value = quad.value;
      if (value == 0) return true;

      var x = quad.x - node.x, y = quad.y - node.y, l = x * x + y * y;
      final w = x2 - x1;

      // Apply the Barnes-Hut approximation if possible.
      // Limit forces for very close nodes; randomize direction if coincident.
      if (w * w / _theta2 < l) {
        if (l < _distanceMax2) {
          if (x == 0) {
            x = jiggle(_random);
            l += x * x;
          }
          if (y == 0) {
            y = jiggle(_random);
            l += y * y;
          }
          if (l < _distanceMin2) l = sqrt(_distanceMin2 * l);
          node.vx += x * value * alpha / l;
          node.vy += y * value * alpha / l;
        }
        return true;
      }

      // Otherwise, process points directly.
      if (quad.children != null || l >= _distanceMax2) return false;

      // Limit forces for very close nodes; randomize direction if coincident.
      if (!identical(quad.data, node) || quad.next != null) {
        if (x == 0) {
          x = jiggle(_random);
          l += x * x;
        }
        if (y == 0) {
          y = jiggle(_random);
          l += y * y;
        }
        if (l < _distanceMin2) l = sqrt(_distanceMin2 * l);
      }

      for (Quad? q = quad; q != null; q = q.next) {
        final data = q.data!;
        if (!identical(data, node)) {
          final w = strengths[data.index] * alpha / l;
          node.vx += x * w;
          node.vy += y * w;
        }
      }
      return false;
    }

    final tree = Quadtree(nodes, (d) => d.x, (d) => d.y)
      ..visitAfter(_accumulate);
    for (var i = 0; i < nodes.length; ++i) {
      node = nodes[i];
      tree.visit(apply);
    }
  }
}

/// A link by node ids, as the caller gives it.
typedef LinkIds = ({int source, int target});

/// A link whose ends are resolved: d3 replaces the ids in the link by the nodes.
final class ResolvedLink {
  final int index;
  final Node source, target;

  ResolvedLink(this.index, this.source, this.target);
}

final class Link implements Force {
  final List<LinkIds> links;
  final double distance;
  final int iterations;
  late source.Random _random;
  late List<ResolvedLink> _links;
  late Float64List _strengths, _distances, _bias;

  Link(this.links, {required this.distance, required this.iterations});

  @override
  void initialize(List<Node> nodes, source.Random random) {
    _random = random;
    final m = links.length;
    final nodeById = {for (final node in nodes) node.index: node};
    Node find(int id) =>
        nodeById[id] ?? (throw StateError('node not found: $id'));
    final count = Int32List(nodes.length);
    _links = [
      for (var i = 0; i < m; ++i)
        ResolvedLink(i, find(links[i].source), find(links[i].target)),
    ];
    for (final link in _links) {
      ++count[link.source.index];
      ++count[link.target.index];
    }
    _bias = Float64List(m);
    _strengths = Float64List(m);
    _distances = Float64List(m);
    for (var i = 0; i < m; ++i) {
      final source = count[_links[i].source.index],
          target = count[_links[i].target.index];
      _bias[i] = source / (source + target);
    }
    for (var i = 0; i < m; ++i) {
      _strengths[i] =
          1 / min(count[_links[i].source.index], count[_links[i].target.index]);
    }
    for (var i = 0; i < m; ++i) {
      _distances[i] = distance;
    }
  }

  @override
  void apply(double alpha) {
    final links = _links,
        strengths = _strengths,
        distances = _distances,
        bias = _bias;
    for (var k = 0; k < iterations; ++k) {
      for (var i = 0; i < links.length; ++i) {
        final link = links[i], source = link.source, target = link.target;
        var x = target.x + target.vx - source.x - source.vx;
        if (x == 0 || x.isNaN) x = jiggle(_random);
        var y = target.y + target.vy - source.y - source.vy;
        if (y == 0 || y.isNaN) y = jiggle(_random);
        var l = sqrt(x * x + y * y);
        l = (l - distances[i]) / l * alpha * strengths[i];
        x *= l;
        y *= l;
        var b = bias[i];
        target.vx -= x * b;
        target.vy -= y * b;
        b = 1 - b;
        source.vx += x * b;
        source.vy += y * b;
      }
    }
  }
}

final class Collide implements Force {
  final double radius;
  final double strength = 1;
  final int iterations;
  late List<Node> _nodes;
  late source.Random _random;
  late Float64List _radii;

  Collide(this.radius, {required this.iterations});

  @override
  void initialize(List<Node> nodes, source.Random random) {
    _nodes = nodes;
    _random = random;
    _radii = Float64List(nodes.length);
    for (final node in nodes) {
      _radii[node.index] = radius;
    }
  }

  void _prepare(Quad quad, double x0, double y0, double x1, double y1) {
    final data = quad.data;
    if (data != null) {
      quad.r = _radii[data.index];
      return;
    }
    quad.r = 0;
    final children = quad.children!;
    for (var i = 0; i < 4; ++i) {
      final q = children[i];
      if (q != null && q.r > quad.r) quad.r = q.r;
    }
  }

  @override
  void apply(double alpha) {
    final nodes = _nodes;
    if (nodes.isEmpty) return;
    var node = nodes[0];
    double xi = 0, yi = 0, ri = 0, ri2 = 0;

    bool apply(Quad quad, double x0, double y0, double x1, double y1) {
      final data = quad.data;
      var rj = quad.r, r = ri + rj;
      if (data == null)
        return x0 > xi + r || x1 < xi - r || y0 > yi + r || y1 < yi - r;
      if (data.index > node.index) {
        var x = xi - data.x - data.vx,
            y = yi - data.y - data.vy,
            l = x * x + y * y;
        if (l < r * r) {
          if (x == 0) {
            x = jiggle(_random);
            l += x * x;
          }
          if (y == 0) {
            y = jiggle(_random);
            l += y * y;
          }
          l = sqrt(l);
          l = (r - l) / l * strength;
          x *= l;
          y *= l;
          rj *= rj;
          r = rj / (ri2 + rj);
          node.vx += x * r;
          node.vy += y * r;
          r = 1 - r;
          data.vx -= x * r;
          data.vy -= y * r;
        }
      }
      return false;
    }

    for (var k = 0; k < iterations; ++k) {
      final tree = Quadtree(nodes, (d) => d.x + d.vx, (d) => d.y + d.vy)
        ..visitAfter(_prepare);
      for (var i = 0; i < nodes.length; ++i) {
        node = nodes[i];
        ri = _radii[node.index];
        ri2 = ri * ri;
        xi = node.x + node.vx;
        yi = node.y + node.vy;
        tree.visit(apply);
      }
    }
  }
}

final class PositionX implements Force {
  final double x, strength;
  late List<Node> _nodes;
  late Float64List _strengths, _xz;

  PositionX(this.x, {required this.strength});

  @override
  void initialize(List<Node> nodes, source.Random random) {
    _nodes = nodes;
    _strengths = Float64List(nodes.length);
    _xz = Float64List(nodes.length);
    for (var i = 0; i < nodes.length; ++i) {
      _strengths[i] = (_xz[i] = x).isNaN ? 0 : strength;
    }
  }

  @override
  void apply(double alpha) {
    final nodes = _nodes, xz = _xz, strengths = _strengths;
    for (var i = 0; i < nodes.length; ++i) {
      final node = nodes[i];
      node.vx += (xz[i] - node.x) * strengths[i] * alpha;
    }
  }
}

final class PositionY implements Force {
  final double y, strength;
  late List<Node> _nodes;
  late Float64List _strengths, _yz;

  PositionY(this.y, {required this.strength});

  @override
  void initialize(List<Node> nodes, source.Random random) {
    _nodes = nodes;
    _strengths = Float64List(nodes.length);
    _yz = Float64List(nodes.length);
    for (var i = 0; i < nodes.length; ++i) {
      _strengths[i] = (_yz[i] = y).isNaN ? 0 : strength;
    }
  }

  @override
  void apply(double alpha) {
    final nodes = _nodes, yz = _yz, strengths = _strengths;
    for (var i = 0; i < nodes.length; ++i) {
      final node = nodes[i];
      node.vy += (yz[i] - node.y) * strengths[i] * alpha;
    }
  }
}

final class Center implements Force {
  final double x, y;
  final double strength = 1;
  late List<Node> _nodes;

  Center(this.x, this.y);

  @override
  void initialize(List<Node> nodes, source.Random random) => _nodes = nodes;

  @override
  void apply(double alpha) {
    final nodes = _nodes, n = nodes.length;
    var sx = 0.0, sy = 0.0;
    for (var i = 0; i < n; ++i) {
      final node = nodes[i];
      sx += node.x;
      sy += node.y;
    }
    sx = (sx / n - x) * strength;
    sy = (sy / n - y) * strength;
    for (var i = 0; i < n; ++i) {
      final node = nodes[i];
      node.x -= sx;
      node.y -= sy;
    }
  }
}
