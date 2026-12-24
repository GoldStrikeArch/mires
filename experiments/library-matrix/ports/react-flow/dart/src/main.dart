// The driver of libraries/react-flow/reference.mjs: it builds a graph, mounts the application and
// clicks, drags, pans and edits.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math' show max, sqrt;

import 'changes.dart';
import 'components.dart';
import 'model.dart';
import 'react.dart';
import 'stores.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get nodes;
  external int get extraEdges;
  external double get width;
  external double get height;
  external bool get visibleOnly;
  external int get steps;
  external int get ticks;
  external JSArray<JSString> get script;
  external bool get detail;
}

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

  /// A whole number below [n].
  int below(num n) => (next() * n).floor();
}

int _hashString(int start, String s) {
  var hash = start;
  for (var i = 0; i < s.length; i++) {
    hash = (_imul(hash, 31) + s.codeUnitAt(i)).toSigned(32);
  }
  return hash;
}

class Run {
  final Input input;
  final Mulberry32 random, content;
  final int columns;
  final Nodes initialNodes = [];
  final Edges initialEdges = [];
  final Stores stores;
  final handle = AppHandle();
  int nodeCount = 0, edgeCount = 0;

  Run(this.input)
      : random = Mulberry32(input.seed),
        content = Mulberry32(input.seed + input.salt),
        columns = sqrt(input.nodes).ceil(),
        stores = Stores(const Transform(0, 0, 1), input.width, input.height) {
    for (var i = 0; i < input.nodes; i++) {
      initialNodes.add(makeNode(i));
    }
    for (var i = 1; i < input.nodes; i++) {
      initialEdges.add(makeEdge(initialEdges.length, 'n${max(0, i - 1 - random.below(columns + 1))}', 'n$i'));
      if (random.below(100) < input.extraEdges) {
        initialEdges.add(makeEdge(initialEdges.length, 'n${random.below(i)}', 'n$i'));
      }
    }
    nodeCount = initialNodes.length;
    edgeCount = initialEdges.length;
  }

  FlowNode makeNode(int i) {
    final width = 100.0 + content.below(80);
    final height = 36.0 + content.below(20);
    return FlowNode(
      id: 'n$i',
      position: XYPosition((i % columns) * 220.0 + content.below(40), (i ~/ columns) * 130.0 + content.below(40)),
      data: NodeData('Node $i'),
      width: width,
      height: height,
      handles: [
        NodeHandle(type: HandleType.target, position: Position.top, x: width / 2 - 3, y: -3, width: 6, height: 6),
        NodeHandle(
            type: HandleType.source, position: Position.bottom, x: width / 2 - 3, y: height - 3, width: 6, height: 6),
      ],
    );
  }

  FlowEdge makeEdge(int i, String source, String target) => FlowEdge(id: 'e$i', source: source, target: target);

  void click(Node element) =>
      reactDom.flushSync(() => element.dispatchEvent(MouseEvent('click', MouseEventInit(bubbles: true))));

  JSArray<JSAny?> run() {
    final host = document.createElement('div');
    document.body.appendChild(host);
    final root = client.createRoot(host);
    try {
      final props = AppProps(
        initialNodes: initialNodes.toExternalReference,
        initialEdges: initialEdges.toExternalReference,
        handle: handle.toExternalReference,
        stores: stores.toExternalReference,
        onlyRenderVisibleElements: input.visibleOnly,
      );
      reactDom.flushSync(() => root.render(jsx(app, props)));
      return _steps(host);
    } finally {
      reactDom.flushSync(() => root.unmount());
      host.remove();
    }
  }

  JSArray<JSAny?> _steps(Node host) {
    final out = <JSAny?>[];
    final viewport = host.querySelector('.react-flow__viewport');
    final edgeLayer = viewport.children.item(0), nodeLayer = viewport.children.item(1);
    Node randomChild(Node layer) => layer.children.item(random.below(layer.childElementCount));
    var hash = 0;

    void look(String op) {
      final nodeTotal = nodeLayer.childElementCount, edgeTotal = edgeLayer.childElementCount;
      if (nodeTotal > 0) hash = _hashString(hash, randomChild(nodeLayer).style.transform);
      if (edgeTotal > 0) hash = _hashString(hash, randomChild(edgeLayer).querySelector('path').getAttribute('d'));
      final NodesState(:nodes, :nodeLookup) = stores.nodesStore.state;
      final EdgesState(:edges, :connectionLookup) = stores.edgesStore.state;
      out.add(<JSAny?>[
        op.toJS,
        nodes.length.toJS,
        nodeLookup.length.toJS,
        edges.length.toJS,
        connectionLookup.length.toJS,
        nodeTotal.toJS,
        edgeTotal.toJS,
        viewport.style.transform.toJS,
        hash.toJS,
      ].toJS);
      if (input.detail) out.add(host.innerHTML.toJS);
    }

    look('mount');
    final script = input.script.toDart;
    for (var step = 0; step < input.steps; step++) {
      final op = script[step % script.length].toDart;
      switch (op) {
        case 'drag':
          _drag(nodeLayer);
        case 'select':
          if (nodeLayer.childElementCount > 0) click(randomChild(nodeLayer));
        case 'edge':
          if (edgeLayer.childElementCount > 0) {
            click(randomChild(edgeLayer).querySelector('.react-flow__edge-interaction'));
          }
        case 'pan':
          _pan();
        case 'zoom':
          _zoom();
        case 'label':
          _label();
        case 'add':
          _add();
        case 'remove':
          _remove();
      }
      look(op);
    }
    return out.toJS;
  }

  /// The selected nodes, or a random visible one, follow the pointer.
  void _drag(Node nodeLayer) {
    final nodeLookup = stores.nodesStore.state.nodeLookup;
    final items = {
      for (final node in nodeLookup.values)
        if (node.selected ?? false) node.id: DragItem(node.position),
    };
    if (items.isEmpty && nodeLayer.childElementCount > 0) {
      final id = nodeLayer.children.item(random.below(nodeLayer.childElementCount)).getAttribute('data-id');
      items[id] = DragItem(nodeLookup[id]!.position);
    }
    for (var tick = input.ticks; tick >= 0; tick--) {
      final dx = random.below(21) - 8;
      final dy = random.below(17) - 6;
      items.updateAll((_, item) => DragItem(XYPosition(item.position.x + dx, item.position.y + dy)));
      reactDom.flushSync(() => stores.updateNodePositions(items, dragging: tick > 0));
    }
  }

  void _pan() {
    final viewportStore = stores.viewportStore;
    for (var tick = 0; tick < input.ticks; tick++) {
      final Transform(:x, :y, :zoom) = viewportStore.state.transform;
      final next = Transform(x - random.below(60) + 20, y - random.below(40) + 12, zoom);
      reactDom.flushSync(() => viewportStore.setState(viewportStore.state.copyWith(transform: next)));
    }
  }

  void _zoom() {
    final viewportStore = stores.viewportStore;
    final zoom = const [0.5, 0.75, 1.0, 1.25][random.below(4)];
    final span = columns * 130 * zoom;
    reactDom.flushSync(() {
      final next = Transform(-random.below(span).toDouble(), -random.below(span).toDouble(), zoom);
      viewportStore.setState(viewportStore.state.copyWith(transform: next));
    });
  }

  void _label() {
    final changes = <DataChange>[];
    final nodes = handle.current.nodes;
    for (var i = 0; i < 5 && nodes.isNotEmpty; i++) {
      final id = nodes[random.below(nodes.length)].id;
      changes.add(DataChange(id, NodeData('Renamed $id ${content.below(1000)}')));
    }
    reactDom.flushSync(() => handle.current.setNodes((current) => NodeChangeset(changes).applyTo(current)));
  }

  void _add() {
    final nodes = handle.current.nodes;
    final added = <AddChange<FlowNode>>[];
    final edges = <FlowEdge>[];
    for (var i = 0; i < 5; i++) {
      final node = makeNode(nodeCount++);
      final source = nodes.isNotEmpty ? nodes[random.below(nodes.length)].id : node.id;
      added.add(AddChange(node.id, node));
      edges.add(makeEdge(edgeCount++, source, node.id));
    }
    reactDom.flushSync(() {
      handle.current.setNodes((current) => NodeChangeset(added).applyTo(current));
      handle.current.setEdges((current) => current + edges);
    });
  }

  void _remove() {
    final nodes = handle.current.nodes;
    if (nodes.length <= 1) return;
    final id = nodes[random.below(nodes.length)].id;
    reactDom.flushSync(() {
      handle.current.setNodes((current) => NodeChangeset([RemoveChange(id)]).applyTo(current));
      handle.current.setEdges((current) => [
            for (final edge in current)
              if (edge.source != id && edge.target != id) edge
          ]);
    });
  }
}

JSArray<JSAny?> run(Input input) => Run(input).run();

void main() {
  loadReact();
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
