// The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (`addAll`, `add`),
// cover.js, quad.js, visit.js and visitAfter.js.

import 'dart:typed_data';

/// A simulation node. The simulation sets [index], [vx] and [vy] when it takes the node.
final class Node {
  int index = 0;
  double x, y;
  double vx = double.nan, vy = double.nan;

  Node(this.x, this.y);
}

/// A node of the tree: internal if it has [children], a leaf otherwise. The forces annotate both:
/// many-body writes [x], [y] and [value], collide writes [r].
final class Quad {
  final List<Quad?>? children;
  final Node? data;
  Quad? next;
  double x = 0, y = 0, value = 0, r = 0;

  Quad.leaf(Node this.data) : children = null;
  Quad.internal(List<Quad?> this.children) : data = null;
}

/// quad.js: a tree node and its bounds, on the stack of a traversal.
final class Frame {
  final Quad node;
  final double x0, y0, x1, y1;

  Frame(this.node, this.x0, this.y0, this.x1, this.y1);
}

typedef Accessor = double Function(Node node);

/// `bottom << 1 | right`
int _quadrant(bool right, bool bottom) => (bottom ? 2 : 0) + (right ? 1 : 0);

final class Quadtree {
  final Accessor _x, _y;
  double _x0 = double.nan, _y0 = double.nan, _x1 = double.nan, _y1 = double.nan;
  Quad? _root;

  Quadtree(List<Node> nodes, this._x, this._y) {
    _addAll(nodes);
  }

  void _cover(double x, double y) {
    if (x.isNaN || y.isNaN) return;
    var x0 = _x0, y0 = _y0, x1 = _x1, y1 = _y1;
    if (x0.isNaN) {
      // Integer extents, so that doubling them later is exact.
      x1 = (x0 = x.floorToDouble()) + 1;
      y1 = (y0 = y.floorToDouble()) + 1;
    } else {
      var z = x1 - x0;
      if (z == 0) z = 1;
      var node = _root;
      while (x0 > x || x >= x1 || y0 > y || y >= y1) {
        final i = _quadrant(x < x0, y < y0);
        final children = List<Quad?>.filled(4, null);
        children[i] = node;
        node = Quad.internal(children);
        z *= 2;
        switch (i) {
          case 0:
            x1 = x0 + z;
            y1 = y0 + z;
          case 1:
            x0 = x1 - z;
            y1 = y0 + z;
          case 2:
            x1 = x0 + z;
            y0 = y1 - z;
          default:
            x0 = x1 - z;
            y0 = y1 - z;
        }
      }
      if (_root?.children != null) _root = node;
    }
    _x0 = x0;
    _y0 = y0;
    _x1 = x1;
    _y1 = y1;
  }

  void _add(double x, double y, Node d) {
    if (x.isNaN || y.isNaN) return;
    var x0 = _x0, y0 = _y0, x1 = _x1, y1 = _y1;
    final leaf = Quad.leaf(d);
    var node = _root;
    if (node == null) {
      _root = leaf;
      return;
    }

    // Find the existing leaf for the new point, or add it.
    List<Quad?>? parent;
    var i = 0;
    for (
      var children = node.children;
      children != null;
      children = node.children
    ) {
      final xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
      final right = x >= xm, bottom = y >= ym;
      if (right) {
        x0 = xm;
      } else {
        x1 = xm;
      }
      if (bottom) {
        y0 = ym;
      } else {
        y1 = ym;
      }
      parent = children;
      node = children[i = _quadrant(right, bottom)];
      if (node == null) {
        parent[i] = leaf;
        return;
      }
    }

    // Is the new point exactly coincident with the existing point?
    final data = node!.data!;
    final xp = _x(data), yp = _y(data);
    if (x == xp && y == yp) {
      leaf.next = node;
      if (parent != null) {
        parent[i] = leaf;
      } else {
        _root = leaf;
      }
      return;
    }

    // Otherwise, split the leaf node until the old and new point are separated.
    while (true) {
      final children = List<Quad?>.filled(4, null);
      final split = Quad.internal(children);
      if (parent != null) {
        parent[i] = split;
      } else {
        _root = split;
      }
      parent = children;
      final xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
      final right = x >= xm, bottom = y >= ym;
      if (right) {
        x0 = xm;
      } else {
        x1 = xm;
      }
      if (bottom) {
        y0 = ym;
      } else {
        y1 = ym;
      }
      i = _quadrant(right, bottom);
      final j = _quadrant(xp >= xm, yp >= ym);
      if (i != j) {
        children[j] = node;
        children[i] = leaf;
        return;
      }
    }
  }

  void _addAll(List<Node> data) {
    final n = data.length;
    final xz = Float64List(n), yz = Float64List(n);
    var x0 = double.infinity, y0 = x0, x1 = -x0, y1 = x1;

    // Compute the points and their extent.
    for (var i = 0; i < n; ++i) {
      final d = data[i];
      final x = _x(d), y = _y(d);
      if (x.isNaN || y.isNaN) {
        xz[i] = double.nan;
        continue;
      }
      xz[i] = x;
      yz[i] = y;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }

    // If there were no (valid) points, abort.
    if (x0 > x1 || y0 > y1) return;

    // Expand the tree to cover the new points, then add them.
    _cover(x0, y0);
    _cover(x1, y1);
    for (var i = 0; i < n; ++i) {
      _add(xz[i], yz[i], data[i]);
    }
  }

  /// Pre-order on an explicit stack; [callback] returns true to skip the children.
  void visit(
    bool Function(Quad quad, double x0, double y0, double x1, double y1)
    callback,
  ) {
    final quads = <Frame>[];
    final root = _root;
    if (root != null) quads.add(Frame(root, _x0, _y0, _x1, _y1));
    while (quads.isNotEmpty) {
      final q = quads.removeLast();
      final node = q.node, x0 = q.x0, y0 = q.y0, x1 = q.x1, y1 = q.y1;
      if (callback(node, x0, y0, x1, y1)) continue;
      final children = node.children;
      if (children == null) continue;
      final xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
      Quad? child;
      if ((child = children[3]) != null)
        quads.add(Frame(child!, xm, ym, x1, y1));
      if ((child = children[2]) != null)
        quads.add(Frame(child!, x0, ym, xm, y1));
      if ((child = children[1]) != null)
        quads.add(Frame(child!, xm, y0, x1, ym));
      if ((child = children[0]) != null)
        quads.add(Frame(child!, x0, y0, xm, ym));
    }
  }

  /// Post-order: the reverse of the order in which a stack walk meets the nodes.
  void visitAfter(
    void Function(Quad quad, double x0, double y0, double x1, double y1)
    callback,
  ) {
    final quads = <Frame>[], next = <Frame>[];
    final root = _root;
    if (root != null) quads.add(Frame(root, _x0, _y0, _x1, _y1));
    while (quads.isNotEmpty) {
      final q = quads.removeLast();
      final children = q.node.children;
      if (children != null) {
        final x0 = q.x0, y0 = q.y0, x1 = q.x1, y1 = q.y1;
        final xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
        Quad? child;
        if ((child = children[0]) != null)
          quads.add(Frame(child!, x0, y0, xm, ym));
        if ((child = children[1]) != null)
          quads.add(Frame(child!, xm, y0, x1, ym));
        if ((child = children[2]) != null)
          quads.add(Frame(child!, x0, ym, xm, y1));
        if ((child = children[3]) != null)
          quads.add(Frame(child!, xm, ym, x1, y1));
      }
      next.add(q);
    }
    while (next.isNotEmpty) {
      final q = next.removeLast();
      callback(q.node, q.x0, q.y0, q.x1, q.y1);
    }
  }
}
