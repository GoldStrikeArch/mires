// rbush 4.0.1. Items and nodes share the base class Box, so a node's children are boxes: items in
// a leaf, nodes elsewhere.

import 'dart:math' as math;

import 'quickselect.dart';

class Box {
  double minX, minY, maxX, maxY;

  Box(this.minX, this.minY, this.maxX, this.maxY);

  Box.empty()
    : minX = double.infinity,
      minY = double.infinity,
      maxX = double.negativeInfinity,
      maxY = double.negativeInfinity;

  double get area => (maxX - minX) * (maxY - minY);
  double get margin => (maxX - minX) + (maxY - minY);

  void extend(Box b) {
    minX = _min(minX, b.minX);
    minY = _min(minY, b.minY);
    maxX = _max(maxX, b.maxX);
    maxY = _max(maxY, b.maxY);
  }

  bool contains(Box b) => minX <= b.minX && minY <= b.minY && b.maxX <= maxX && b.maxY <= maxY;

  bool intersects(Box b) => b.minX <= maxX && b.minY <= maxY && b.maxX >= minX && b.maxY >= minY;
}

final class Item extends Box {
  final int id;

  Item(super.minX, super.minY, super.maxX, super.maxY, this.id);
}

final class Node extends Box {
  final List<Box> children;
  final int height;
  final bool leaf;

  Node(this.children, {this.height = 1, this.leaf = true}) : super.empty();

  /// Extends [dest] with the boxes of the children from k to p-1.
  void _extendRange(Box dest, int k, int p) {
    final children = this.children;
    for (var i = k; i < p; i++) {
      dest.extend(children[i]);
    }
  }

  /// Min bounding rectangle of node children from k to p-1.
  Box distBBox(int k, int p) {
    final dest = Box.empty();
    _extendRange(dest, k, p);
    return dest;
  }

  /// Calculates the node's bbox from bboxes of its children.
  void calcBBox() {
    minX = double.infinity;
    minY = double.infinity;
    maxX = double.negativeInfinity;
    maxY = double.negativeInfinity;
    _extendRange(this, 0, children.length);
  }
}

// Coordinates are never NaN or -0, so these agree with Math.min and Math.max; dart:math's
// generic min and max are much slower.
double _min(double a, double b) => a < b ? a : b;
double _max(double a, double b) => a > b ? a : b;

double _compareMinX(Box a, Box b) => a.minX - b.minX;
double _compareMinY(Box a, Box b) => a.minY - b.minY;

double _enlargedArea(Box a, Box b) =>
    (_max(b.maxX, a.maxX) - _min(b.minX, a.minX)) * (_max(b.maxY, a.maxY) - _min(b.minY, a.minY));

double _intersectionArea(Box a, Box b) {
  final minX = _max(a.minX, b.minX);
  final minY = _max(a.minY, b.minY);
  final maxX = _min(a.maxX, b.maxX);
  final maxY = _min(a.maxY, b.maxY);
  return _max(0, maxX - minX) * _max(0, maxY - minY);
}

/// List.indexOf by identity.
int _indexOf(List<Box> boxes, Box box) {
  for (var i = 0; i < boxes.length; i++) {
    if (identical(boxes[i], box)) return i;
  }
  return -1;
}

/// A stable sort, as Array.prototype.sort is. List.sort is not specified to be stable; it is this
/// insertion sort too for lists as short as a node's.
void _sort(List<Box> boxes, Compare<Box> compare) {
  for (var i = 1; i < boxes.length; i++) {
    final box = boxes[i];
    var j = i;
    while (j > 0 && compare(boxes[j - 1], box) > 0) {
      boxes[j] = boxes[j - 1];
      j--;
    }
    boxes[j] = box;
  }
}

class RBush {
  final int _maxEntries;
  final int _minEntries;
  Node data = Node([]);

  // max entries in a node is 9 by default; min node fill is 40% for best performance
  RBush([int maxEntries = 9]) : this._(math.max(4, maxEntries));
  RBush._(this._maxEntries) : _minEntries = math.max(2, (_maxEntries * 0.4).ceil());

  List<Item> all() {
    final result = <Item>[];
    _all(data, result);
    return result;
  }

  List<Item> search(Box bbox) {
    var node = data;
    final result = <Item>[];

    if (!bbox.intersects(node)) return result;

    final nodesToSearch = <Node>[];

    while (true) {
      final children = node.children;
      final leaf = node.leaf;
      for (var i = 0; i < children.length; i++) {
        final child = children[i];

        if (bbox.intersects(child)) {
          if (leaf) {
            result.add(child as Item);
          } else if (bbox.contains(child)) {
            _all(child as Node, result);
          } else {
            nodesToSearch.add(child as Node);
          }
        }
      }
      if (nodesToSearch.isEmpty) return result;
      node = nodesToSearch.removeLast();
    }
  }

  bool collides(Box bbox) {
    var node = data;

    if (!bbox.intersects(node)) return false;

    final nodesToSearch = <Node>[];
    while (true) {
      final children = node.children;
      final leaf = node.leaf;
      for (var i = 0; i < children.length; i++) {
        final child = children[i];

        if (bbox.intersects(child)) {
          if (leaf || bbox.contains(child)) return true;
          nodesToSearch.add(child as Node);
        }
      }
      if (nodesToSearch.isEmpty) return false;
      node = nodesToSearch.removeLast();
    }
  }

  void load(List<Item> items) {
    if (items.isEmpty) return;

    if (items.length < _minEntries) {
      for (var i = 0; i < items.length; i++) {
        insert(items[i]);
      }
      return;
    }

    // recursively build the tree with the given data from scratch using OMT algorithm
    var node = _build(items.sublist(0), 0, items.length - 1, 0);

    if (data.children.isEmpty) {
      // save as is if tree is empty
      data = node;
    } else if (data.height == node.height) {
      // split root if trees have the same height
      _splitRoot(data, node);
    } else {
      if (data.height < node.height) {
        // swap trees if inserted one is bigger
        final tmpNode = data;
        data = node;
        node = tmpNode;
      }

      // insert the small tree into the large tree at appropriate level
      _insert(node, data.height - node.height - 1);
    }
  }

  void insert(Item item) => _insert(item, data.height - 1);

  void clear() => data = Node([]);

  void remove(Item item) {
    Node? node = data;
    final path = <Node>[];
    final indexes = <int>[];
    var i = 0;
    Node? parent;
    var goingUp = false;

    // depth-first iterative tree traversal
    while (node != null || path.isNotEmpty) {
      if (node == null) {
        // go up
        node = path.removeLast();
        parent = path.isEmpty ? null : path.last;
        i = indexes.removeLast();
        goingUp = true;
      }

      if (node.leaf) {
        // check current node
        final index = _indexOf(node.children, item);

        if (index != -1) {
          // item found, remove the item and condense tree upwards
          node.children.removeAt(index);
          path.add(node);
          _condense(path);
          return;
        }
      }

      if (!goingUp && !node.leaf && node.contains(item)) {
        // go down
        path.add(node);
        indexes.add(i);
        i = 0;
        parent = node;
        node = node.children[0] as Node;
      } else if (parent != null) {
        // go right
        i++;
        node = i < parent.children.length ? parent.children[i] as Node : null;
        goingUp = false;
      } else {
        node = null; // nothing found
      }
    }
  }

  void _all(Node node, List<Item> result) {
    final nodesToSearch = <Box>[];
    while (true) {
      final children = node.children;
      if (node.leaf) {
        for (var i = 0; i < children.length; i++) {
          result.add(children[i] as Item);
        }
      } else {
        nodesToSearch.addAll(children);
      }
      if (nodesToSearch.isEmpty) return;
      node = nodesToSearch.removeLast() as Node;
    }
  }

  Node _build(List<Box> items, int left, int right, int height) {
    final n = right - left + 1;
    var m = _maxEntries;

    if (n <= m) {
      // reached leaf level; return leaf
      return Node(items.sublist(left, right + 1))..calcBBox();
    }

    if (height == 0) {
      // target height of the bulk-loaded tree
      height = (math.log(n) / math.log(m)).ceil();

      // target number of root entries to maximize storage utilization
      m = (n / math.pow(m, height - 1)).ceil();
    }

    final node = Node([], height: height, leaf: false);

    // split the items into M mostly square tiles

    final n2 = (n / m).ceil();
    final n1 = n2 * math.sqrt(m).ceil();

    multiSelect(items, left, right, n1, _compareMinX);

    for (var i = left; i <= right; i += n1) {
      final right2 = math.min(i + n1 - 1, right);

      multiSelect(items, i, right2, n2, _compareMinY);

      for (var j = i; j <= right2; j += n2) {
        final right3 = math.min(j + n2 - 1, right2);

        // pack each entry recursively
        node.children.add(_build(items, j, right3, height - 1));
      }
    }

    return node..calcBBox();
  }

  Node _chooseSubtree(Box bbox, Node node, int level, List<Node> path) {
    while (true) {
      path.add(node);

      if (node.leaf || path.length - 1 == level) break;

      var minArea = double.infinity;
      var minEnlargement = double.infinity;
      final children = node.children;
      var targetNode = children[0];

      for (var i = 0; i < children.length; i++) {
        final child = children[i];
        final area = child.area;
        final enlargement = _enlargedArea(bbox, child) - area;

        // choose entry with the least area enlargement
        if (enlargement < minEnlargement) {
          minEnlargement = enlargement;
          minArea = area < minArea ? area : minArea;
          targetNode = child;
        } else if (enlargement == minEnlargement) {
          // otherwise choose one with the smallest area
          if (area < minArea) {
            minArea = area;
            targetNode = child;
          }
        }
      }

      node = targetNode as Node;
    }

    return node;
  }

  /// Inserts an item, or a whole node when a smaller tree is loaded into a larger one.
  void _insert(Box item, int level) {
    final insertPath = <Node>[];

    // find the best node for accommodating the item, saving all nodes along the path too
    final node = _chooseSubtree(item, data, level, insertPath);

    // put the item into the node
    node.children.add(item);
    node.extend(item);

    // split on node overflow; propagate upwards if necessary
    while (level >= 0 && insertPath[level].children.length > _maxEntries) {
      _split(insertPath, level);
      level--;
    }

    // adjust bboxes along the insertion path
    for (var i = level; i >= 0; i--) {
      insertPath[i].extend(item);
    }
  }

  /// Splits an overflowed node into two.
  void _split(List<Node> insertPath, int level) {
    final node = insertPath[level];
    final count = node.children.length;
    final m = _minEntries;

    _chooseSplitAxis(node, m, count);

    final splitIndex = _chooseSplitIndex(node, m, count);

    final newNode = Node(node.children.sublist(splitIndex), height: node.height, leaf: node.leaf);
    node.children.length = splitIndex;

    node.calcBBox();
    newNode.calcBBox();

    if (level > 0) {
      insertPath[level - 1].children.add(newNode);
    } else {
      _splitRoot(node, newNode);
    }
  }

  void _splitRoot(Node node, Node newNode) {
    // split root node
    data = Node([node, newNode], height: node.height + 1, leaf: false)..calcBBox();
  }

  int _chooseSplitIndex(Node node, int m, int count) {
    var index = 0;
    var minOverlap = double.infinity;
    var minArea = double.infinity;

    for (var i = m; i <= count - m; i++) {
      final bbox1 = node.distBBox(0, i);
      final bbox2 = node.distBBox(i, count);

      final overlap = _intersectionArea(bbox1, bbox2);
      final area = bbox1.area + bbox2.area;

      // choose distribution with minimum overlap
      if (overlap < minOverlap) {
        minOverlap = overlap;
        index = i;

        minArea = area < minArea ? area : minArea;
      } else if (overlap == minOverlap) {
        // otherwise choose distribution with minimum area
        if (area < minArea) {
          minArea = area;
          index = i;
        }
      }
    }

    return index != 0 ? index : count - m;
  }

  /// Sorts node children by the best axis for split.
  void _chooseSplitAxis(Node node, int m, int count) {
    final xMargin = _allDistMargin(node, m, count, _compareMinX);
    final yMargin = _allDistMargin(node, m, count, _compareMinY);

    // if total distributions margin value is minimal for x, sort by minX,
    // otherwise it's already sorted by minY
    if (xMargin < yMargin) _sort(node.children, _compareMinX);
  }

  /// Total margin of all possible split distributions where each node is at least m full.
  double _allDistMargin(Node node, int m, int count, Compare<Box> compare) {
    final children = node.children;
    _sort(children, compare);

    final leftBBox = node.distBBox(0, m);
    final rightBBox = node.distBBox(count - m, count);
    var margin = leftBBox.margin + rightBBox.margin;

    for (var i = m; i < count - m; i++) {
      leftBBox.extend(children[i]);
      margin += leftBBox.margin;
    }

    for (var i = count - m - 1; i >= m; i--) {
      rightBBox.extend(children[i]);
      margin += rightBBox.margin;
    }

    return margin;
  }

  void _condense(List<Node> path) {
    // go through the path, removing empty nodes and updating bboxes
    for (var i = path.length - 1; i >= 0; i--) {
      if (path[i].children.isEmpty) {
        if (i > 0) {
          final siblings = path[i - 1].children;
          siblings.removeAt(_indexOf(siblings, path[i]));
        } else {
          clear();
        }
      } else {
        path[i].calcBBox();
      }
    }
  }
}
