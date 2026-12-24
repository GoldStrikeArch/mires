// The contexts and hooks of @xyflow/react. The subscribe closures of useInternalNode and useEdge and
// the selectors given to useStore are new on every render, as in the original.
import 'dart:js_interop';

import 'edges.dart';
import 'geometry.dart';
import 'model.dart';
import 'react.dart';
import 'stores.dart';

final class HandleConfig {
  final String rfId, noPanClassName;
  const HandleConfig(this.rfId, this.noPanClassName);
}

final storeContext = react.createContext<Stores>(null);
final handleConfigContext = react.createContext<HandleConfig>(null);
final nodeIdContext = react.createContext<String>(null);

Stores useStores() => react.useContext(storeContext).toDartObject;

T useStore<S, T>(Store<S> store, T Function(S state) selector) {
  final getSnapshot =
      react.useJSCallback((() => selector(store.state).toExternalReference).toJS, [store, selector].toExternalReference);
  return react.useSyncExternalStore<T>(store.subscribe, getSnapshot, getSnapshot).toDartObject;
}

typedef Ids = List<String>;

bool _sameIds(Ids? a, Ids b) {
  if (a == null || a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

Ids Function(S) _useShallowIds<S>(Ids Function(S state) selector) {
  final previous = react.useRef<Ids?>(null.toExternalReference);
  return (state) {
    final next = selector(state);
    final current = previous.current.toDartObject;
    if (_sameIds(current, next)) return current!;
    previous.current = next.toExternalReference;
    return next;
  };
}

InternalNode? useInternalNode(String id) {
  final Stores(:nodesStore, :nodeListeners) = useStores();
  final getSnapshot = (() => nodesStore.state.nodeLookup[id].toExternalReference).toJS;
  final subscribe = ((JSFunction listener) => nodeListeners.subscribe(id, listener)).toJS;
  return react.useSyncExternalStore<InternalNode?>(subscribe, getSnapshot, getSnapshot).toDartObject;
}

FlowEdge? useEdge(String id) {
  final Stores(:edgesStore, :edgeListeners) = useStores();
  final getSnapshot = (() => edgesStore.state.edgeLookup[id].toExternalReference).toJS;
  final subscribe = ((JSFunction listener) => edgeListeners.subscribe(id, listener)).toJS;
  return react.useSyncExternalStore<FlowEdge?>(subscribe, getSnapshot, getSnapshot).toDartObject;
}

Ids useVisibleNodeIds({required bool onlyVisible}) {
  final Stores(:viewportStore, :nodesStore) = useStores();
  final viewport = useStore(viewportStore, (s) => onlyVisible ? s : null);
  return useStore(
      nodesStore,
      _useShallowIds((NodesState s) => onlyVisible
          ? [
              for (final node in getNodesInside(
                  s.nodeLookup, Rect(0, 0, viewport!.width, viewport.height), viewport.transform,
                  partially: true))
                node.id
            ]
          : s.nodeLookup.keys.toList()));
}

Ids useVisibleEdgeIds({required bool onlyVisible}) {
  final Stores(:viewportStore, :nodesStore, :edgesStore) = useStores();
  final viewport = useStore(viewportStore, (s) => onlyVisible ? s : null);
  final nodes = useStore(nodesStore, (s) => onlyVisible ? s : null);
  return useStore(edgesStore, _useShallowIds((EdgesState s) {
    if (!onlyVisible) return [for (final edge in s.edges) edge.id];
    final ViewportState(:width, :height, :transform) = viewport!;
    final nodeLookup = nodes!.nodeLookup;
    final ids = <String>[];
    for (final edge in s.edges) {
      final sourceNode = nodeLookup[edge.source], targetNode = nodeLookup[edge.target];
      if (sourceNode != null &&
          targetNode != null &&
          isEdgeVisible(sourceNode, targetNode, width, height, transform)) {
        ids.add(edge.id);
      }
    }
    return ids;
  }));
}
