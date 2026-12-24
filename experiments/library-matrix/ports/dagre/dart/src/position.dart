// Coordinate assignment: y by rank, x after Brandes and Koepf, "Fast and Simple Horizontal
// Coordinate Assignment".

import 'graph.dart';
import 'labels.dart';
import 'util.dart';

typedef _Positions = Map<String, double>;
typedef _Conflicts = Map<String, Set<String>>;

void position(LayoutGraph layoutGraph, List<String>? corePath) {
  final g = asNonCompoundGraph(layoutGraph);
  _positionY(g);
  _positionX(g, corePath).forEach((v, x) => g.node(v).x = x);
}

void _positionY(LayoutGraph g) {
  final layering = buildLayerMatrix(g);
  final rankSep = g.label.ranksep;
  final rankAlign = g.label.rankalign;
  var prevY = 0.0;
  for (final layer in layering) {
    var maxHeight = 0.0;
    for (final v in layer) {
      final height = g.node(v).height;
      if (!(maxHeight > height)) maxHeight = height;
    }
    for (final v in layer) {
      final node = g.node(v);
      node.y = switch (rankAlign) {
        RankAlign.top => prevY + node.height / 2,
        RankAlign.bottom => prevY + maxHeight - node.height / 2,
        RankAlign.center => prevY + maxHeight / 2,
      };
    }
    prevY += maxHeight + rankSep;
  }
}

_Positions _positionX(LayoutGraph g, List<String>? corePath) {
  final layering = buildLayerMatrix(g);
  final conflicts = _findType1Conflicts(g, layering)..addAll(_findType2Conflicts(g, layering));

  // The four alignments in the order ul, ur, dl, dr.
  final xss = <_Positions>[];
  for (final up in const [true, false]) {
    var adjustedLayering = up ? layering : layering.reversed.toList();
    for (final right in const [false, true]) {
      if (right) adjustedLayering = [for (final inner in adjustedLayering) inner.reversed.toList()];
      final neighborFn = up ? g.predecessors : g.successors;
      final (:root, :align) = _verticalAlignment(g, adjustedLayering, conflicts, neighborFn, corePath);
      var xs = _horizontalCompaction(g, adjustedLayering, root, align, right);
      if (right) xs = xs.map((v, x) => MapEntry(v, -x));
      xss.add(xs);
    }
  }

  final smallestWidth = _findSmallestWidthAlignment(g, xss);
  _alignCoordinates(xss, smallestWidth);
  return _balance(xss, g.label.align);
}

// --- conflicts

/// Marks the edges where a non-inner segment crosses an inner segment, one between two dummy nodes.
_Conflicts _findType1Conflicts(LayoutGraph g, List<List<String>> layering) {
  final conflicts = _Conflicts();

  void visitLayer(List<String> prevLayer, List<String> layer) {
    // The last visited node in the previous layer that is incident on an inner segment.
    var k0 = 0;
    // The last node in this layer scanned for crossings with a type-1 segment.
    var scanPos = 0;
    final prevLayerLength = prevLayer.length, lastNode = layer[layer.length - 1];
    for (var i = 0; i < layer.length; i++) {
      final v = layer[i];
      final w = _findOtherInnerSegmentNode(g, v);
      final k1 = w != null ? g.node(w).order : prevLayerLength;
      if (w != null || v == lastNode) {
        for (final scanNode in layer.sublist(scanPos, i + 1)) {
          for (final u in g.predecessors(scanNode)) {
            final uLabel = g.node(u);
            final uPos = uLabel.order;
            if ((uPos < k0 || k1 < uPos) && !(uLabel.dummy != null && g.node(scanNode).dummy != null)) {
              _addConflict(conflicts, u, scanNode);
            }
          }
        }
        scanPos = i + 1;
        k0 = k1;
      }
    }
  }

  for (var i = 1; i < layering.length; i++) {
    visitLayer(layering[i - 1], layering[i]);
  }
  return conflicts;
}

/// Marks the edges where a segment between dummy nodes crosses the border of a cluster.
_Conflicts _findType2Conflicts(LayoutGraph g, List<List<String>> layering) {
  final conflicts = _Conflicts();
  bool isBorderDummy(String v) => g.node(v).dummy == Dummy.border;
  if (!g.nodes().any(isBorderDummy)) return conflicts;

  void scan(List<String> south, int southPos, int southEnd, int prevNorthBorder, int nextNorthBorder) {
    for (var i = southPos; i < southEnd; i++) {
      final v = south[i];
      if (g.node(v).dummy != null) {
        for (final u in g.predecessors(v)) {
          final uNode = g.node(u);
          if (uNode.dummy != null && (uNode.order < prevNorthBorder || uNode.order > nextNorthBorder)) {
            _addConflict(conflicts, u, v);
          }
        }
      }
    }
  }

  void visitLayer(List<String> north, List<String> south) {
    var prevNorthPos = -1, nextNorthPos = -1, southPos = 0;
    for (var southLookahead = 0; southLookahead < south.length; southLookahead++) {
      final v = south[southLookahead];
      if (isBorderDummy(v)) {
        final predecessors = g.predecessors(v);
        if (predecessors.isNotEmpty) {
          nextNorthPos = g.node(predecessors[0]).order;
          scan(south, southPos, southLookahead, prevNorthPos, nextNorthPos);
          southPos = southLookahead;
          prevNorthPos = nextNorthPos;
        }
      }
      scan(south, southPos, south.length, nextNorthPos, north.length);
    }
  }

  for (var i = 1; i < layering.length; i++) {
    visitLayer(layering[i - 1], layering[i]);
  }
  return conflicts;
}

String? _findOtherInnerSegmentNode(LayoutGraph g, String v) {
  if (g.node(v).dummy != null) {
    for (final u in g.predecessors(v)) {
      if (g.node(u).dummy != null) return u;
    }
  }
  return null;
}

void _addConflict(_Conflicts conflicts, String v, String w) {
  if (v.compareTo(w) > 0) {
    final t = v;
    v = w;
    w = t;
  }
  (conflicts[v] ??= {}).add(w);
}

bool _hasConflict(_Conflicts conflicts, String v, String w) {
  if (v.compareTo(w) > 0) {
    final t = v;
    v = w;
    w = t;
  }
  final conflictsV = conflicts[v];
  return conflictsV != null && conflictsV.contains(w);
}

// --- alignment

/// Aligns nodes into vertical blocks with one of their median neighbours where possible.
({Map<String, String> root, Map<String, String> align}) _verticalAlignment(
  LayoutGraph g,
  List<List<String>> layering,
  _Conflicts conflicts,
  List<String> Function(String v) neighborFn,
  List<String>? corePath,
) {
  final root = <String, String>{}, align = <String, String>{};
  final pos = <String, int>{};

  // The position is cached here, because the graph and the layering may be out of sync: the
  // layering is manipulated to generate the extreme alignments.
  for (final layer in layering) {
    for (var order = 0; order < layer.length; order++) {
      final v = layer[order];
      root[v] = v;
      align[v] = v;
      pos[v] = order;
    }
  }

  for (final layer in layering) {
    var prevIdx = -1, alreadyAlignedIndex = -1;
    var hasShifted = false;
    var modifiedLayer = layer;
    final coreNodeIndex = layer.indexWhere((v) => _includes(corePath, v) || _isInCorePath(v, g, corePath));
    if (coreNodeIndex > 0) {
      modifiedLayer = List.of(layer);
      modifiedLayer.insert(0, modifiedLayer.removeAt(coreNodeIndex));
      hasShifted = true;
    }
    for (final v in modifiedLayer) {
      var ws = neighborFn(v);
      if (ws.isEmpty) continue;
      if (_includes(corePath, v)) ws = ws.where((w) => _isInCorePath(w, g, corePath)).toList();
      stableSort(ws, (a, b) => pos[a]! - pos[b]!);
      final mp = (ws.length - 1) / 2;
      final last = mp.ceil();
      for (var i = mp.floor(); i <= last; i++) {
        if (i < 0 || i >= ws.length) continue;
        final w = ws[i];
        final posW = pos[w]!;
        if (align[v] == v && prevIdx < posW && posW != alreadyAlignedIndex && !_hasConflict(conflicts, v, w)) {
          final rootW = root[w]!;
          align[w] = v;
          align[v] = root[v] = rootW;
          prevIdx = posW;
          if (hasShifted) {
            prevIdx = -1;
            alreadyAlignedIndex = posW;
            hasShifted = false;
          }
        }
      }
    }
  }
  return (root: root, align: align);
}

bool _includes(List<String>? corePath, String v) => corePath != null && corePath.contains(v);

/// True for a dummy node of an edge between neighbours in the core path.
bool _isInCorePath(String v, LayoutGraph g, List<String>? corePath) {
  if (corePath == null) return false;
  final node = g.node(v);
  final edge = node.edgeObj;
  if (edge == null || node.edgeLabel!.reversed) return false;
  final source = corePath.indexOf(edge.v), target = corePath.indexOf(edge.w);
  return source != -1 && target != -1 && source == (target + 1) % corePath.length ||
      source == (target - 1).remainder(corePath.length);
}

typedef _BlockGraph = Graph<void, Object, double>;

/// Places the blocks with two sweeps over the graph of blocks: the first assigns the smallest
/// possible coordinates, the second moves blocks to the greatest ones to remove unused space.
_Positions _horizontalCompaction(
  LayoutGraph g,
  List<List<String>> layering,
  Map<String, String> root,
  Map<String, String> align,
  bool reverseSep,
) {
  final _Positions xs = {};
  final blockG = _buildBlockGraph(g, layering, root, reverseSep);
  final borderType = reverseSep ? BorderType.left : BorderType.right;

  void iterate(void Function(String v) setXs, List<String> Function(String v) nextNodes) {
    final stack = blockG.nodes();
    final visited = <String>{};
    while (stack.isNotEmpty) {
      final elem = stack.removeLast();
      if (visited.contains(elem)) {
        setXs(elem);
      } else {
        visited.add(elem);
        // The element goes back on the stack, to be processed again after its next nodes.
        stack.add(elem);
        for (final next in nextNodes(elem)) {
          stack.add(next);
        }
      }
    }
  }

  // First pass, assign smallest coordinates
  void pass1(String elem) {
    var x = 0.0;
    for (final e in blockG.inEdges(elem)) {
      x = maxDouble(x, (xs[e.v] ?? 0) + blockG.edge(e));
    }
    xs[elem] = x;
  }

  // Second pass, assign greatest coordinates
  void pass2(String elem) {
    var min = double.infinity;
    for (final e in blockG.outEdges(elem)) {
      min = minDouble(min, (xs[e.w] ?? 0) - blockG.edge(e));
    }
    if (min != double.infinity && g.node(elem).borderType != borderType) {
      xs[elem] = maxDouble(xs[elem] ?? 0, min);
    }
  }

  iterate(pass1, blockG.predecessors);
  iterate(pass2, blockG.successors);

  // Assign x coordinates to all nodes
  for (final v in align.keys.toList()) {
    xs[v] = xs[root[v]!] ?? 0;
  }
  return xs;
}

_BlockGraph _buildBlockGraph(LayoutGraph g, List<List<String>> layering, Map<String, String> root, bool reverseSep) {
  final blockGraph = _BlockGraph(null);
  final nodeSep = g.label.nodesep, edgeSep = g.label.edgesep;
  for (final layer in layering) {
    String? u;
    for (final v in layer) {
      final vRoot = root[v]!;
      blockGraph.ensureNode(vRoot);
      if (u != null) {
        final uRoot = root[u]!;
        final prevMax = blockGraph.edgeBetween(uRoot, vRoot);
        blockGraph.setEdge(uRoot, vRoot, maxDouble(_sep(g, nodeSep, edgeSep, reverseSep, v, u), prevMax ?? 0));
      }
      u = v;
    }
  }
  return blockGraph;
}

/// The distance between the centers of the neighbours [v] and [w].
double _sep(LayoutGraph g, double nodeSep, double edgeSep, bool reverseSep, String v, String w) {
  final vLabel = g.node(v), wLabel = g.node(w);
  var sum = 0.0;
  var delta = 0.0;

  sum += vLabel.width / 2;
  switch (vLabel.labelpos) {
    case LabelPos.l:
      delta = -vLabel.width / 2;
    case LabelPos.r:
      delta = vLabel.width / 2;
    case _:
  }
  if (delta != 0) sum += reverseSep ? delta : -delta;
  delta = 0;

  sum += (vLabel.dummy != null ? edgeSep : nodeSep) / 2;
  sum += (wLabel.dummy != null ? edgeSep : nodeSep) / 2;

  sum += wLabel.width / 2;
  switch (wLabel.labelpos) {
    case LabelPos.l:
      delta = wLabel.width / 2;
    case LabelPos.r:
      delta = -wLabel.width / 2;
    case _:
  }
  if (delta != 0) sum += reverseSep ? delta : -delta;
  return sum;
}

// --- choice of the coordinates

/// Returns the alignment that has the smallest width of the given alignments.
_Positions _findSmallestWidthAlignment(LayoutGraph g, List<_Positions> xss) {
  var minWidth = double.infinity;
  var result = xss[0];
  for (final xs in xss) {
    var max = double.negativeInfinity, min = double.infinity;
    xs.forEach((v, x) {
      final halfWidth = g.node(v).width / 2;
      max = maxDouble(x + halfWidth, max);
      min = minDouble(x - halfWidth, min);
    });
    final width = max - min;
    if (width < minWidth) {
      minWidth = width;
      result = xs;
    }
  }
  return result;
}

double _minValue(_Positions xs) => xs.values.toList().reduce(minDouble);
double _maxValue(_Positions xs) => xs.values.toList().reduce(maxDouble);

/// Moves the left-biased alignments to the minimum coordinate of [alignTo] and the right-biased
/// ones to its maximum.
void _alignCoordinates(List<_Positions> xss, _Positions alignTo) {
  final alignToMin = _minValue(alignTo), alignToMax = _maxValue(alignTo);
  for (var i = 0; i < xss.length; i++) {
    final xs = xss[i];
    if (identical(xs, alignTo)) continue;
    var delta = alignToMin - _minValue(xs);
    if (i.isOdd) delta = alignToMax - _maxValue(xs);
    if (delta != 0) xss[i] = xs.map((v, x) => MapEntry(v, x + delta));
  }
}

/// The mean of the two median coordinates of each node.
_Positions _balance(List<_Positions> xss, Align? align) => {
  for (final v in xss[0].keys)
    v: align != null ? xss[align.index][v]! : _medianMean([for (final xs in xss) xs[v] ?? 0]),
};

double _medianMean(List<double> xs) {
  stableSort(
    xs,
    (a, b) => a < b
        ? -1
        : a > b
        ? 1
        : 0,
  );
  return (xs[1] + xs[2]) / 2;
}
