// The components of @xyflow/react and the controlled application of libraries/react-flow/reference.mjs.
import 'dart:js_interop';

import 'changes.dart';
import 'edges.dart';
import 'geometry.dart';
import 'hooks.dart';
import 'model.dart';
import 'react.dart';
import 'stores.dart';

/// Props of an HTML or SVG element. A call with some of the arguments compiles to an object literal
/// with these properties, in the order of the declaration; hence a constructor per order.
extension type Html._(JSObject _) implements JSObject {
  external factory Html({
    String className,
    NodeRef ref,
    Style style,
    @JS('data-id') String dataId,
    @JS('data-testid') String dataTestId,
    JSFunction onClick,
    int? tabIndex,
    String? role,
    @JS('aria-roledescription') String ariaRoleDescription,
    @JS('aria-describedby') String? ariaDescribedBy,
    JSAny? children,
  });
  external factory Html.edge({
    String className,
    JSFunction onClick,
    int? tabIndex,
    String? role,
    @JS('aria-roledescription') String ariaRoleDescription,
    @JS('data-id') String dataId,
    @JS('data-testid') String dataTestId,
    @JS('aria-label') String ariaLabel,
    @JS('aria-describedby') String? ariaDescribedBy,
    NodeRef ref,
    JSAny? children,
  });
  external factory Html.handle({
    @JS('data-handleid') JSAny? dataHandleId,
    @JS('data-nodeid') String dataNodeId,
    @JS('data-handlepos') String dataHandlePos,
    @JS('data-id') String dataId,
    String className,
  });
  external factory Html.path({String d, String fill, int strokeOpacity, double strokeWidth, String className});
  external JSAny? get children;
}

extension type Style._(JSObject _) implements JSObject {
  external factory Style({double zIndex, String transform, String pointerEvents, String visibility, double? width, double? height});
  external factory Style.box({String position, String width, String height, int top, int left});
}

extension type ProviderProps<T extends Object?>._(JSObject _) implements JSObject {
  external factory ProviderProps({Ref<T> value, JSAny children});
}

final _div = 'div'.toJS;

/// A number as JavaScript writes it: Dart prints negative zero as -0.0.
String _number(double value) => '${value + 0.0}';

// components/Handle, components/Nodes/DefaultNode

extension type HandleProps._(JSObject _) implements JSObject {
  external factory HandleProps({Ref<HandleType> type, Ref<Position> position, bool isConnectable});
  external Ref<HandleType> get type;
  external Ref<Position> get position;
  external bool get isConnectable;
}

bool _isHandle(ConnectionHandle? handle, String nodeId, HandleType type) =>
    handle != null && handle.nodeId == nodeId && handle.type == type;

final _handle = react.memo(((HandleProps props) {
  final type = props.type.toDartObject, position = props.position.toDartObject, isConnectable = props.isConnectable;
  final Stores(:connectionStore, :handleListeners) = useStores();
  final HandleConfig(:rfId, :noPanClassName) = react.useContext(handleConfigContext).toDartObject;
  final nodeId = react.useContext(nodeIdContext).toDartObject;
  final getSnapshot = (() => connectionStore.state.toExternalReference).toJS;
  final subscribe =
      ((JSFunction listener) => handleListeners.subscribe('$nodeId-null-${type.name}', listener)).toJS;
  final ConnectionState(:fromHandle, :toHandle, :inProgress) =
      react.useSyncExternalStore<ConnectionState>(subscribe, getSnapshot, getSnapshot).toDartObject;
  final isTarget = type == HandleType.target;
  final isEnd = fromHandle == null || fromHandle.type != type;
  return jsx(
      _div,
      Html.handle(
        dataHandleId: null,
        dataNodeId: nodeId,
        dataHandlePos: position.name,
        dataId: '$rfId-$nodeId-null-${type.name}',
        className: [
          'react-flow__handle',
          'react-flow__handle-${position.name}',
          'nodrag',
          noPanClassName,
          isTarget ? 'target' : 'source',
          if (isConnectable) 'connectable',
          'connectablestart',
          'connectableend',
          if (_isHandle(fromHandle, nodeId, type)) 'connectingfrom',
          if (_isHandle(toHandle, nodeId, type)) 'connectingto',
          if (isConnectable && (!inProgress || isEnd)) 'connectionindicator',
        ].join(' '),
      ));
}).toJS);

extension type DefaultNodeProps._(JSObject _) implements JSObject {
  external factory DefaultNodeProps({
    String id,
    Ref<NodeData> data,
    String type,
    double positionAbsoluteX,
    double positionAbsoluteY,
    bool selected,
    bool selectable,
    bool draggable,
    bool isConnectable,
    bool dragging,
    double zIndex,
    double width,
    double height,
  });
  external Ref<NodeData> get data;
  external bool get isConnectable;
}

JSObject _handleElement(HandleType type, Position position, bool isConnectable) => jsx(
    _handle,
    HandleProps(
        type: type.toExternalReference, position: position.toExternalReference, isConnectable: isConnectable));

final _defaultNode = ((DefaultNodeProps props) => jsxs(
    runtime.fragment,
    Html(
      children: <JSAny?>[
        _handleElement(HandleType.target, Position.top, props.isConnectable),
        props.data.toDartObject.label.toJS,
        _handleElement(HandleType.source, Position.bottom, props.isConnectable),
      ].toJS,
    ))).toJS;

// components/NodeWrapper, container/NodeRenderer

extension type NodeWrapperProps._(JSObject _) implements JSObject {
  external factory NodeWrapperProps({
    String id,
    String noPanClassName,
    String rfId,
    bool nodesDraggable,
    bool nodesConnectable,
    bool nodesFocusable,
    bool elementsSelectable,
  });
  external String get id;
  external String get noPanClassName;
  external String get rfId;
  external bool get nodesDraggable;
  external bool get nodesConnectable;
  external bool get nodesFocusable;
  external bool get elementsSelectable;
}

final _nodeWrapper = react.memo(((NodeWrapperProps props) {
  final id = props.id;
  final node = useInternalNode(id)!;
  final Internals(:positionAbsolute, :z) = node.internals;
  final stores = useStores();
  final nodeRef = react.useNodeRef(null);
  final isDraggable = node.draggable ?? props.nodesDraggable;
  final isSelectable = node.selectable ?? props.elementsSelectable;
  final isConnectable = node.connectable ?? props.nodesConnectable;
  final isFocusable = node.focusable ?? props.nodesFocusable;
  final Dimensions(:width, :height) = getNodeDimensions(node);
  void onClick() {
    if (isSelectable && !(stores.nodesStore.state.nodeLookup[id]!.selected ?? false)) stores.addSelectedNodes([id]);
  }

  return jsx(
      _div,
      Html(
        className: [
          'react-flow__node',
          'react-flow__node-default',
          if (isDraggable) props.noPanClassName,
          if (node.selected ?? false) 'selected',
          if (isSelectable) 'selectable',
          if (isDraggable) 'draggable',
          if (node.dragging ?? false) 'dragging',
        ].join(' '),
        ref: nodeRef,
        style: Style(
          zIndex: z,
          transform: 'translate(${_number(positionAbsolute.x)}px,${_number(positionAbsolute.y)}px)',
          pointerEvents: isSelectable || isDraggable ? 'all' : 'none',
          visibility: nodeHasDimensions(node) ? 'visible' : 'hidden',
          width: node.width,
          height: node.height,
        ),
        dataId: id,
        dataTestId: 'rf__node-$id',
        onClick: onClick.toJS,
        tabIndex: isFocusable ? 0 : null,
        role: isFocusable ? 'group' : null,
        ariaRoleDescription: 'node',
        ariaDescribedBy: 'react-flow__node-desc-${props.rfId}',
        children: jsx(
            nodeIdContext.provider,
            ProviderProps(
              value: id.toExternalReference,
              children: jsx(
                  _defaultNode,
                  DefaultNodeProps(
                    id: id,
                    data: node.data.toExternalReference,
                    type: 'default',
                    positionAbsoluteX: positionAbsolute.x,
                    positionAbsoluteY: positionAbsolute.y,
                    selected: node.selected ?? false,
                    selectable: isSelectable,
                    draggable: isDraggable,
                    isConnectable: isConnectable,
                    dragging: node.dragging ?? false,
                    zIndex: z,
                    width: width,
                    height: height,
                  )),
            )),
      ));
}).toJS);

extension type RendererProps._(JSObject _) implements JSObject {
  external factory RendererProps({bool onlyRenderVisibleElements});
  external bool get onlyRenderVisibleElements;
}

final _nodeRenderer = react.memo(((RendererProps props) {
  final optionsStore = useStores().optionsStore;
  final rfId = useStore(optionsStore, (s) => s.rfId);
  final noPanClassName = useStore(optionsStore, (s) => s.noPanClassName);
  final nodesDraggable = useStore(optionsStore, (s) => s.nodesDraggable);
  final nodesConnectable = useStore(optionsStore, (s) => s.nodesConnectable);
  final nodesFocusable = useStore(optionsStore, (s) => s.nodesFocusable);
  final elementsSelectable = useStore(optionsStore, (s) => s.elementsSelectable);
  final nodeIds = useVisibleNodeIds(onlyVisible: props.onlyRenderVisibleElements);
  return jsx(
      _div,
      Html(
        className: 'react-flow__nodes',
        style: Style.box(position: 'absolute', width: '100%', height: '100%', top: 0, left: 0),
        children: [
          for (final id in nodeIds)
            jsxKeyed(
                _nodeWrapper,
                NodeWrapperProps(
                  id: id,
                  noPanClassName: noPanClassName,
                  rfId: rfId,
                  nodesDraggable: nodesDraggable,
                  nodesConnectable: nodesConnectable,
                  nodesFocusable: nodesFocusable,
                  elementsSelectable: elementsSelectable,
                ),
                id),
        ].toJS,
      ));
}).toJS);

// components/Edges, components/EdgeWrapper, container/EdgeRenderer

extension type BezierEdgeProps._(JSObject _) implements JSObject {
  external factory BezierEdgeProps({
    String id,
    String source,
    String target,
    bool? selected,
    bool selectable,
    double sourceX,
    double sourceY,
    double targetX,
    double targetY,
    Ref<Position> sourcePosition,
    Ref<Position> targetPosition,
    double? interactionWidth,
  });
  external double get sourceX;
  external double get sourceY;
  external double get targetX;
  external double get targetY;
  external Ref<Position> get sourcePosition;
  external Ref<Position> get targetPosition;
  external double? get interactionWidth;
}

final _bezierEdge = react.memo(((BezierEdgeProps props) {
  final BezierPath(:path) = getBezierPath(props.sourceX, props.sourceY, props.sourcePosition.toDartObject,
      props.targetX, props.targetY, props.targetPosition.toDartObject);
  return jsxs(
      runtime.fragment,
      Html(
        children: [
          jsx('path'.toJS, Html.path(d: path, fill: 'none', className: 'react-flow__edge-path')),
          jsx(
              'path'.toJS,
              Html.path(
                d: path,
                fill: 'none',
                strokeOpacity: 0,
                strokeWidth: props.interactionWidth ?? 20,
                className: 'react-flow__edge-interaction',
              )),
        ].toJS,
      ));
}).toJS);

extension type EdgeWrapperProps._(JSObject _) implements JSObject {
  external factory EdgeWrapperProps({
    String id,
    bool edgesFocusable,
    bool elementsSelectable,
    String noPanClassName,
    String rfId,
    Ref<ConnectionMode> connectionMode,
  });
  external String get id;
  external bool get edgesFocusable;
  external bool get elementsSelectable;
  external String get noPanClassName;
  external String get rfId;
  external Ref<ConnectionMode> get connectionMode;
}

final class _EdgeGeometry {
  final EdgePosition position;
  final double zIndex;
  const _EdgeGeometry(this.position, this.zIndex);
}

final _edgeWrapper = react.memo(((EdgeWrapperProps props) {
  final id = props.id, connectionMode = props.connectionMode.toDartObject;
  final edge = useEdge(id)!;
  final isFocusable = edge.focusable ?? props.edgesFocusable;
  final isSelectable = edge.selectable ?? props.elementsSelectable;
  final edgeRef = react.useNodeRef(null);
  final stores = useStores();
  final sourceNode = useInternalNode(edge.source);
  final targetNode = useInternalNode(edge.target);
  _EdgeGeometry? computeGeometry() {
    if (sourceNode == null || targetNode == null) return null;
    final position = getEdgePosition(sourceNode, targetNode, null, null, connectionMode);
    final zIndex = getElevatedEdgeZIndex(sourceNode, targetNode,
        selected: edge.selected ?? false, zIndex: edge.zIndex ?? 0, elevateOnSelect: true, zIndexMode: ZIndexMode.basic);
    return position == null ? null : _EdgeGeometry(position, zIndex);
  }

  final geometry = react.useMemo<_EdgeGeometry?>((() => computeGeometry().toExternalReference).toJS,
      [sourceNode, targetNode, edge, id, connectionMode].toExternalReference).toDartObject;
  if (geometry == null) return null;
  final _EdgeGeometry(:position, :zIndex) = geometry;
  void onClick() {
    if (isSelectable) stores.addSelectedEdges([id]);
  }

  return jsx(
      'svg'.toJS,
      Html(
        style: Style(zIndex: zIndex),
        children: jsx(
            'g'.toJS,
            Html.edge(
              className: [
                'react-flow__edge',
                'react-flow__edge-default',
                props.noPanClassName,
                if (edge.selected ?? false) 'selected',
                if (isSelectable) 'selectable',
              ].join(' '),
              onClick: onClick.toJS,
              tabIndex: isFocusable ? 0 : null,
              role: isFocusable ? 'group' : 'img',
              ariaRoleDescription: 'edge',
              dataId: id,
              dataTestId: 'rf__edge-$id',
              ariaLabel: 'Edge from ${edge.source} to ${edge.target}',
              ariaDescribedBy: isFocusable ? 'react-flow__edge-desc-${props.rfId}' : null,
              ref: edgeRef,
              children: jsx(
                  _bezierEdge,
                  BezierEdgeProps(
                    id: id,
                    source: edge.source,
                    target: edge.target,
                    selected: edge.selected,
                    selectable: isSelectable,
                    sourceX: position.sourceX,
                    sourceY: position.sourceY,
                    targetX: position.targetX,
                    targetY: position.targetY,
                    sourcePosition: position.sourcePosition.toExternalReference,
                    targetPosition: position.targetPosition.toExternalReference,
                    interactionWidth: edge.interactionWidth,
                  )),
            )),
      ));
}).toJS);

final _edgeRenderer = react.memo(((RendererProps props) {
  final optionsStore = useStores().optionsStore;
  final rfId = useStore(optionsStore, (s) => s.rfId);
  final noPanClassName = useStore(optionsStore, (s) => s.noPanClassName);
  final edgesFocusable = useStore(optionsStore, (s) => s.edgesFocusable);
  final elementsSelectable = useStore(optionsStore, (s) => s.elementsSelectable);
  final connectionMode = useStore(optionsStore, (s) => s.connectionMode);
  final edgeIds = useVisibleEdgeIds(onlyVisible: props.onlyRenderVisibleElements);
  return jsx(
      _div,
      Html(
        className: 'react-flow__edges',
        children: [
          for (final id in edgeIds)
            jsxKeyed(
                _edgeWrapper,
                EdgeWrapperProps(
                  id: id,
                  edgesFocusable: edgesFocusable,
                  elementsSelectable: elementsSelectable,
                  noPanClassName: noPanClassName,
                  rfId: rfId,
                  connectionMode: connectionMode.toExternalReference,
                ),
                id),
        ].toJS,
      ));
}).toJS);

// container/Viewport: writes the transform to the DOM, so panning alone does not render

String _toTransformString(Transform transform) =>
    'translate(${_number(transform.x)}px,${_number(transform.y)}px) scale(${_number(transform.zoom)})';

final _viewport = ((Html props) {
  final viewportStore = useStores().viewportStore;
  final viewportRef = react.useNodeRef(null);
  final initialTransform =
      react.useLazyState<Transform>((() => viewportStore.state.transform.toExternalReference).toJS).state.toDartObject;
  JSFunction followStore() {
    Transform? previous;
    void apply() {
      final transform = viewportStore.state.transform, before = previous;
      if (before != null &&
          transform.x == before.x &&
          transform.y == before.y &&
          transform.zoom == before.zoom) {
        return;
      }
      previous = transform;
      viewportRef.current?.style.transform = _toTransformString(transform);
    }

    apply();
    return viewportStore.listen(apply.toJS);
  }

  react.useLayoutEffect(followStore.toJS, [viewportStore].toExternalReference);
  return jsx(
      _div,
      Html(
        ref: viewportRef,
        className: 'react-flow__viewport',
        style: Style(transform: _toTransformString(initialTransform)),
        children: props.children,
      ));
}).toJS;

// components/StoreUpdater, components/ReactFlowProvider, container/ReactFlow

typedef Nodes = List<FlowNode>;
typedef Edges = List<FlowEdge>;

extension type StoreUpdaterProps._(JSObject _) implements JSObject {
  external factory StoreUpdaterProps(
      {Ref<Nodes> nodes, Ref<Edges> edges, Ref<OnNodesChange> onNodesChange, Ref<OnEdgesChange> onEdgesChange});
  external Ref<Nodes> get nodes;
  external Ref<Edges> get edges;
  external Ref<OnNodesChange> get onNodesChange;
  external Ref<OnEdgesChange> get onEdgesChange;
}

final class _Previous {
  final Nodes? nodes;
  final Edges? edges;
  final OnNodesChange? onNodesChange;
  final OnEdgesChange? onEdgesChange;
  const _Previous([this.nodes, this.edges, this.onNodesChange, this.onEdgesChange]);
}

final _storeUpdater = ((StoreUpdaterProps props) {
  final nodes = props.nodes.toDartObject, edges = props.edges.toDartObject;
  final onNodesChange = props.onNodesChange.toDartObject, onEdgesChange = props.onEdgesChange.toDartObject;
  final stores = useStores();
  final previous = react.useRef(const _Previous().toExternalReference);
  void update() {
    final optionsStore = stores.optionsStore;
    if (!identical(nodes, previous.current.toDartObject.nodes)) stores.setNodes(nodes);
    if (!identical(edges, previous.current.toDartObject.edges)) stores.setEdges(edges);
    if (!identical(onNodesChange, previous.current.toDartObject.onNodesChange)) {
      optionsStore.setState(optionsStore.state.copyWith(onNodesChange: onNodesChange));
    }
    if (!identical(onEdgesChange, previous.current.toDartObject.onEdgesChange)) {
      optionsStore.setState(optionsStore.state.copyWith(onEdgesChange: onEdgesChange));
    }
    previous.current = _Previous(nodes, edges, onNodesChange, onEdgesChange).toExternalReference;
  }

  react.useEffect(update.toJS, [nodes, edges, onNodesChange, onEdgesChange].toExternalReference);
  return null;
}).toJS;

final _graphView = react.memo(((RendererProps props) {
  final onlyRenderVisibleElements = props.onlyRenderVisibleElements;
  final optionsStore = useStores().optionsStore;
  final rfId = useStore(optionsStore, (s) => s.rfId);
  final noPanClassName = useStore(optionsStore, (s) => s.noPanClassName);
  final config = react.useMemo<HandleConfig>(
      (() => HandleConfig(rfId, noPanClassName).toExternalReference).toJS, [rfId, noPanClassName].toExternalReference);
  return jsx(
      handleConfigContext.provider,
      ProviderProps(
        value: config,
        children: jsxs(
            _viewport,
            Html(
              children: [
                jsx(_edgeRenderer, RendererProps(onlyRenderVisibleElements: onlyRenderVisibleElements)),
                jsx(_nodeRenderer, RendererProps(onlyRenderVisibleElements: onlyRenderVisibleElements)),
              ].toJS,
            )),
      ));
}).toJS);

extension type ReactFlowProps._(JSObject _) implements StoreUpdaterProps {
  external factory ReactFlowProps({
    Ref<Stores> stores,
    Ref<Nodes> nodes,
    Ref<Edges> edges,
    Ref<OnNodesChange> onNodesChange,
    Ref<OnEdgesChange> onEdgesChange,
    bool onlyRenderVisibleElements,
  });
  external Ref<Stores> get stores;
  external bool get onlyRenderVisibleElements;
}

final _reactFlow = ((ReactFlowProps props) => jsxs(
    storeContext.provider,
    ProviderProps(
      value: props.stores,
      children: [
        jsx(
            _storeUpdater,
            StoreUpdaterProps(
              nodes: props.nodes,
              edges: props.edges,
              onNodesChange: props.onNodesChange,
              onEdgesChange: props.onEdgesChange,
            )),
        jsx(
            _div,
            Html(
              className: 'react-flow',
              children: jsx(
                  _graphView, RendererProps(onlyRenderVisibleElements: props.onlyRenderVisibleElements)),
            )),
      ].toJS,
    ))).toJS;

/// What the application shows to the driver, as an instance ref would.
typedef AppState = ({Nodes nodes, Edges edges, SetState<Nodes> setNodes, SetState<Edges> setEdges});

final class AppHandle {
  late AppState current;
}

extension type AppProps._(JSObject _) implements JSObject {
  external factory AppProps({
    Ref<Nodes> initialNodes,
    Ref<Edges> initialEdges,
    Ref<AppHandle> handle,
    Ref<Stores> stores,
    bool onlyRenderVisibleElements,
  });
  external Ref<Nodes> get initialNodes;
  external Ref<Edges> get initialEdges;
  external Ref<AppHandle> get handle;
  external Ref<Stores> get stores;
  external bool get onlyRenderVisibleElements;
}

/// The application: controlled nodes and edges.
final app = ((AppProps props) {
  final nodesState = react.useState<Nodes>(props.initialNodes);
  final edgesState = react.useState<Edges>(props.initialEdges);
  final setNodes = nodesState.setState, setEdges = edgesState.setState;
  void changeNodes(NodeChangeset changes) => setNodes(changes.applyTo);
  void changeEdges(EdgeChangeset changes) => setEdges(changes.applyTo);
  final onNodesChange =
      react.useCallback<OnNodesChange>(changeNodes.toExternalReference, const <Object?>[].toExternalReference);
  final onEdgesChange =
      react.useCallback<OnEdgesChange>(changeEdges.toExternalReference, const <Object?>[].toExternalReference);
  props.handle.toDartObject.current = (
    nodes: nodesState.state.toDartObject,
    edges: edgesState.state.toDartObject,
    setNodes: setNodes,
    setEdges: setEdges,
  );
  return jsx(
      _reactFlow,
      ReactFlowProps(
        stores: props.stores,
        nodes: nodesState.state,
        edges: edgesState.state,
        onNodesChange: onNodesChange,
        onEdgesChange: onEdgesChange,
        onlyRenderVisibleElements: props.onlyRenderVisibleElements,
      ));
}).toJS;
