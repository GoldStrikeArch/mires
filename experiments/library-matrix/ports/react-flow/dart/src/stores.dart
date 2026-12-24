// store/index.ts and store/pubsub.ts of @xyflow/react, and zustand's vanilla store.
import 'dart:js_interop';

import 'changes.dart';
import 'lookups.dart';
import 'model.dart';

final class _Listener {
  final JSFunction? function;
  _Listener? previous, next;
  bool removed = false;
  _Listener(this.function, this.previous);
}

/// The listeners of a store, in the order in which they were added. As with a JavaScript Set, a walk
/// visits a listener that is added meanwhile and skips one that is removed. Hence the links: Dart's
/// sets do not allow a change during iteration.
final class Listeners {
  final _Listener _head = _Listener(null, null);
  late _Listener _last = _head;
  int length = 0;

  void Function() add(JSFunction function) {
    final entry = _Listener(function, _last);
    _last.next = entry;
    _last = entry;
    length++;
    return () => _remove(entry);
  }

  void _remove(_Listener entry) {
    if (entry.removed) return;
    entry.removed = true;
    final previous = entry.previous!, next = entry.next;
    previous.next = next;
    if (next != null) {
      next.previous = previous;
    } else {
      _last = previous;
    }
    length--;
  }

  void notifyAll() {
    var entry = _head.next;
    while (entry != null) {
      entry.function!.callAsFunction();
      // A removed entry leads back to the last one before it that is still there.
      var place = entry;
      while (place.removed) {
        place = place.previous!;
      }
      entry = place.next;
    }
  }
}

/// The state is replaced on every `setState`.
final class Store<S> {
  S _state;
  final Listeners _listeners = Listeners();

  /// One JS function per store, so that React subscribes once.
  late final JSFunction subscribe = listen.toJS;

  Store(this._state);

  S get state => _state;

  /// Adds a listener and returns the function that removes it.
  JSFunction listen(JSFunction listener) => _listeners.add(listener).toJS;

  void setState(S next) {
    _state = next;
    _listeners.notifyAll();
  }
}

/// Listeners per element id.
final class PubSub {
  final Map<String, Listeners> _listeners = {};

  JSFunction subscribe(String id, JSFunction listener) {
    final set = _listeners[id] ??= Listeners();
    final remove = set.add(listener);
    return (() {
      remove();
      if (set.length == 0) _listeners.remove(id);
    }).toJS;
  }

  void publish(Set<String> ids) {
    for (final id in ids) {
      _listeners[id]?.notifyAll();
    }
  }
}

final class ViewportState {
  final Transform transform;
  final double width, height;
  const ViewportState(this.transform, this.width, this.height);
  ViewportState copyWith({required Transform transform}) => ViewportState(transform, width, height);
}

final class NodesState {
  final List<FlowNode> nodes;
  final NodeLookup nodeLookup;
  final ParentLookup parentLookup;
  final bool nodesInitialized;
  const NodesState(this.nodes, this.nodeLookup, this.parentLookup, this.nodesInitialized);
  NodesState copyWith({required List<FlowNode> nodes, required bool nodesInitialized}) =>
      NodesState(nodes, nodeLookup, parentLookup, nodesInitialized);
}

final class EdgesState {
  final List<FlowEdge> edges;
  final EdgeLookup edgeLookup;
  final ConnectionLookup connectionLookup;
  const EdgesState(this.edges, this.edgeLookup, this.connectionLookup);
  EdgesState copyWith({required List<FlowEdge> edges}) => EdgesState(edges, edgeLookup, connectionLookup);
}

/// One end of a connection that is being dragged.
final class ConnectionHandle {
  final String nodeId;
  final HandleType type;
  const ConnectionHandle(this.nodeId, this.type);
}

final class ConnectionState {
  final ConnectionHandle? fromHandle, toHandle;
  final bool inProgress;
  const ConnectionState({this.fromHandle, this.toHandle, this.inProgress = false});
}

typedef OnNodesChange = void Function(NodeChangeset changes);
typedef OnEdgesChange = void Function(EdgeChangeset changes);

final class OptionsState {
  final String rfId, noPanClassName;
  final bool nodesDraggable, nodesConnectable, elementsSelectable, nodesFocusable, edgesFocusable;
  final ConnectionMode connectionMode;
  final OnNodesChange? onNodesChange;
  final OnEdgesChange? onEdgesChange;

  const OptionsState({
    this.rfId = '1',
    this.noPanClassName = 'nopan',
    this.nodesDraggable = true,
    this.nodesConnectable = true,
    this.elementsSelectable = true,
    this.nodesFocusable = true,
    this.edgesFocusable = true,
    this.connectionMode = ConnectionMode.strict,
    this.onNodesChange,
    this.onEdgesChange,
  });

  OptionsState copyWith({OnNodesChange? onNodesChange, OnEdgesChange? onEdgesChange}) => OptionsState(
        rfId: rfId,
        noPanClassName: noPanClassName,
        nodesDraggable: nodesDraggable,
        nodesConnectable: nodesConnectable,
        elementsSelectable: elementsSelectable,
        nodesFocusable: nodesFocusable,
        edgesFocusable: edgesFocusable,
        connectionMode: connectionMode,
        onNodesChange: onNodesChange ?? this.onNodesChange,
        onEdgesChange: onEdgesChange ?? this.onEdgesChange,
      );
}

final class DragItem {
  final XYPosition position;
  const DragItem(this.position);
}

/// The five stores, the subscriptions per id and the actions.
final class Stores {
  final Store<ViewportState> viewportStore;
  final nodesStore = Store(NodesState([], {}, {}, false));
  final edgesStore = Store(EdgesState([], {}, {}));
  final connectionStore = Store(const ConnectionState());
  final optionsStore = Store(const OptionsState());
  final nodeListeners = PubSub(), edgeListeners = PubSub(), handleListeners = PubSub();

  Stores(Transform transform, double width, double height)
      : viewportStore = Store(ViewportState(transform, width, height));

  void _emitNodeChanges(List<Change<FlowNode>> changes) {
    if (changes.isNotEmpty) optionsStore.state.onNodesChange?.call(NodeChangeset(changes));
  }

  void _emitEdgeChanges(List<Change<FlowEdge>> changes) {
    if (changes.isNotEmpty) optionsStore.state.onEdgesChange?.call(EdgeChangeset(changes));
  }

  void setNodes(List<FlowNode> nodes) {
    final NodesState(:nodeLookup, :parentLookup) = nodesStore.state;
    final options = AdoptOptions(
        nodeOrigin: const XYPosition(0, 0),
        nodeExtent: infiniteExtent,
        elevateNodesOnSelect: true,
        checkEquality: true,
        zIndexMode: ZIndexMode.basic);
    final adoption = adoptUserNodes(nodes, nodeLookup, parentLookup, options);
    nodesStore.setState(nodesStore.state.copyWith(nodes: nodes, nodesInitialized: adoption.nodesInitialized));
    nodeListeners.publish(adoption.updatedNodes);
  }

  void setEdges(List<FlowEdge> edges) {
    final EdgesState(:connectionLookup, :edgeLookup) = edgesStore.state;
    final updatedEdges = updateConnectionLookup(connectionLookup, edgeLookup, edges);
    edgesStore.setState(edgesStore.state.copyWith(edges: edges));
    edgeListeners.publish(updatedEdges);
  }

  void updateNodePositions(Map<String, DragItem> dragItems, {required bool dragging}) {
    _emitNodeChanges([
      for (final MapEntry(key: id, value: item) in dragItems.entries) PositionChange(id, item.position, dragging),
    ]);
  }

  void addSelectedNodes(List<String> ids) {
    _emitNodeChanges(getSelectionChanges(nodesStore.state.nodeLookup, Set.of(ids)));
    _emitEdgeChanges(getSelectionChanges(edgesStore.state.edgeLookup, {}));
  }

  void addSelectedEdges(List<String> ids) {
    _emitEdgeChanges(getSelectionChanges(edgesStore.state.edgeLookup, Set.of(ids)));
    _emitNodeChanges(getSelectionChanges(nodesStore.state.nodeLookup, {}));
  }
}
