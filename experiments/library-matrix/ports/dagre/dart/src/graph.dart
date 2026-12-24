// Graph of @dagrejs/graphlib 4: a directed or undirected (multi)graph keyed by string ids. Dart's
// maps iterate in insertion order, and a key that is removed and added again moves to the end.

/// The name under which [Graph.children] lists the nodes without a parent.
const rootId = '\x00';

const _delimiter = '\x01';
const _defaultEdgeName = '\x00';

final class Edge {
  final String v, w;
  final String? name;

  Edge(this.v, this.w, this.name);
}

String _edgeId(bool directed, String v, String w, String? name) {
  if (!directed && v.compareTo(w) > 0) {
    final t = v;
    v = w;
    w = t;
  }
  return '$v$_delimiter$w$_delimiter${name ?? _defaultEdgeName}';
}

/// A graph with a label of type [G], node labels [N] and edge labels [E].
final class Graph<G, N extends Object, E extends Object> {
  final G label;
  final bool directed, multigraph, compound;

  /// Gives the label of a node that is created without one.
  final N? Function(String v)? _defaultNodeLabel;

  final Map<String, N?> _nodes = {};
  final Map<String, Map<String, Edge>> _in = {}, _out = {};
  final Map<String, Map<String, int>> _preds = {}, _sucs = {};
  final Map<String, Edge> _edgeObjs = {};
  final Map<String, E> _edgeLabels = {};
  final Map<String, String> _parent = {};
  final Map<String, Set<String>> _children = {};
  int _nodeCount = 0;
  int _edgeCount = 0;

  Graph(
    this.label, {
    this.directed = true,
    this.multigraph = false,
    this.compound = false,
    N? Function(String v)? defaultNodeLabel,
  }) : _defaultNodeLabel = defaultNodeLabel {
    if (compound) _children[rootId] = {};
  }

  int get nodeCount => _nodeCount;
  int get edgeCount => _edgeCount;

  // --- nodes

  List<String> nodes() => _nodes.keys.toList();

  List<String> sources() => nodes().where((v) => inEdges(v).isEmpty).toList();

  void setNode(String v, N label) {
    if (_nodes.containsKey(v)) {
      _nodes[v] = label;
    } else {
      _addNode(v, label);
    }
  }

  /// `setNode(v)`: adds the node with the default label unless it exists.
  void ensureNode(String v) {
    if (!_nodes.containsKey(v)) _addNode(v, _defaultNodeLabel?.call(v));
  }

  void _addNode(String v, N? label) {
    _nodes[v] = label;
    if (compound) {
      _parent[v] = rootId;
      _children[v] = {};
      _children[rootId]!.add(v);
    }
    _in[v] = {};
    _preds[v] = {};
    _out[v] = {};
    _sucs[v] = {};
    _nodeCount++;
  }

  N node(String v) => _nodes[v]!;

  N? nodeOrNull(String v) => _nodes[v];

  bool hasNode(String v) => _nodes.containsKey(v);

  void removeNode(String v) {
    if (!_nodes.containsKey(v)) return;
    _nodes.remove(v);
    if (compound) {
      _removeFromParentsChildList(v);
      _parent.remove(v);
      for (final child in children(v)) {
        setParent(child, rootId);
      }
      _children.remove(v);
    }
    for (final id in _in[v]!.keys.toList()) {
      removeEdge(_edgeObjs[id]!);
    }
    _in.remove(v);
    _preds.remove(v);
    for (final id in _out[v]!.keys.toList()) {
      removeEdge(_edgeObjs[id]!);
    }
    _out.remove(v);
    _sucs.remove(v);
    _nodeCount--;
  }

  // --- hierarchy

  void setParent(String v, String parent) {
    if (!compound) throw StateError('Cannot set parent in a non-compound graph');
    if (parent != rootId) {
      for (String? p = parent; p != null; p = this.parent(p)) {
        if (p == v) throw StateError('Setting $parent as parent of $v would create a cycle');
      }
      ensureNode(parent);
    }
    ensureNode(v);
    _removeFromParentsChildList(v);
    _parent[v] = parent;
    _children[parent]!.add(v);
  }

  void _removeFromParentsChildList(String v) {
    _children[_parent[v]]!.remove(v);
  }

  String? parent(String v) {
    if (!compound) return null;
    final parent = _parent[v];
    return parent == rootId ? null : parent;
  }

  List<String> children(String v) {
    if (compound) return _children[v]?.toList() ?? [];
    return v == rootId ? nodes() : [];
  }

  // --- neighbours

  List<String> predecessors(String v) => _preds[v]!.keys.toList();

  List<String> successors(String v) => _sucs[v]!.keys.toList();

  List<String> neighbors(String v) {
    final all = predecessors(v).toSet();
    for (final w in successors(v)) {
      all.add(w);
    }
    return all.toList();
  }

  // --- edges

  List<Edge> edges() => _edgeObjs.values.toList();

  void setEdge(String v, String w, E label, [String? name]) {
    final id = _edgeId(directed, v, w, name);
    if (_edgeLabels.containsKey(id)) {
      _edgeLabels[id] = label;
      return;
    }
    if (name != null && !multigraph) {
      throw StateError('Cannot set a named edge when isMultigraph = false');
    }
    ensureNode(v);
    ensureNode(w);
    _edgeLabels[id] = label;
    if (!directed && v.compareTo(w) > 0) {
      final t = v;
      v = w;
      w = t;
    }
    final edge = Edge(v, w, name);
    _edgeObjs[id] = edge;
    _increment(_preds[w]!, v);
    _increment(_sucs[v]!, w);
    _in[w]![id] = edge;
    _out[v]![id] = edge;
    _edgeCount++;
  }

  E edge(Edge e) => _edgeLabels[_edgeId(directed, e.v, e.w, e.name)]!;

  E? edgeBetween(String v, String w) => _edgeLabels[_edgeId(directed, v, w, null)];

  bool hasEdge(String v, String w) => _edgeLabels.containsKey(_edgeId(directed, v, w, null));

  void removeEdge(Edge e) {
    final id = _edgeId(directed, e.v, e.w, e.name);
    final edge = _edgeObjs[id];
    if (edge == null) return;
    final v = edge.v, w = edge.w;
    _edgeLabels.remove(id);
    _edgeObjs.remove(id);
    _decrement(_preds[w]!, v);
    _decrement(_sucs[v]!, w);
    _in[w]!.remove(id);
    _out[v]!.remove(id);
    _edgeCount--;
  }

  List<Edge> inEdges(String v) => directed ? _in[v]!.values.toList() : nodeEdges(v);

  List<Edge> outEdges(String v) => directed ? _out[v]!.values.toList() : nodeEdges(v);

  List<Edge> nodeEdges(String v) => ({..._in[v]!, ..._out[v]!}).values.toList();
}

void _increment(Map<String, int> counts, String key) {
  final count = counts[key];
  counts[key] = count == null ? 1 : count + 1;
}

void _decrement(Map<String, int> counts, String key) {
  final count = counts[key]!;
  if (count == 1) {
    counts.remove(key);
  } else {
    counts[key] = count - 1;
  }
}

// --- traversals

/// Nodes of [graph] in depth-first pre-order from [starts].
List<String> preorder(Graph graph, List<String> starts) => _traverse(graph, starts, false);

/// Nodes of [graph] in depth-first post-order from [starts].
List<String> postorder(Graph graph, List<String> starts) => _traverse(graph, starts, true);

final class _Frame {
  final String node;
  final List<String> neighbors;
  int next = 0;

  _Frame(this.node, this.neighbors);
}

List<String> _traverse(Graph graph, List<String> starts, bool post) {
  final visited = <String>{};
  final result = <String>[];
  for (final start in starts) {
    if (!graph.hasNode(start)) throw StateError('Graph does not have node: $start');
    if (visited.contains(start)) continue;
    final stack = <_Frame>[];
    void enter(String v) {
      visited.add(v);
      if (!post) result.add(v);
      stack.add(_Frame(v, graph.directed ? graph.successors(v) : graph.neighbors(v)));
    }

    enter(start);
    while (stack.isNotEmpty) {
      final frame = stack.last;
      if (frame.next < frame.neighbors.length) {
        final w = frame.neighbors[frame.next++];
        if (!visited.contains(w)) enter(w);
      } else {
        stack.removeLast();
        if (post) result.add(frame.node);
      }
    }
  }
  return result;
}
