// The components of @xyflow/react's rendering core, with the reference's memo boundaries.
open Model
open Hooks
open Elements

module Handle = {
  @react.component
  let make = React.memo((~type_: handleType, ~position: position, ~isConnectable: bool) => {
    let {connectionStore, pubSub} = useStores()
    let {rfId, noPanClassName} = React.useContext(HandleConfigContext.context)->Option.getOrThrow
    let nodeId = React.useContext(NodeIdContext.context)->Option.getOrThrow
    let {fromHandle, toHandle, inProgress} = useSnapshot(
      listener => Store.subscribeTo(pubSub.handles, `${nodeId}-null-${(type_ :> string)}`, listener),
      () => connectionStore.getState(),
    )
    let isThis = (handle: option<Stores.connectionHandle>) =>
      switch handle {
      | Some(handle) => handle.nodeId === nodeId && handle.type_ === type_
      | None => false
      }
    let isEnd = switch fromHandle {
    | Some(handle) => handle.type_ !== type_
    | None => true
    }
    handle({
      handleId: Null.null,
      nodeId,
      handlePosition: position,
      id: `${rfId}-${nodeId}-null-${(type_ :> string)}`,
      className: classes([
        "react-flow__handle",
        `react-flow__handle-${(position :> string)}`,
        "nodrag",
        noPanClassName,
        type_ === Target ? "target" : "source",
        isConnectable ? "connectable" : "",
        "connectablestart",
        "connectableend",
        isThis(fromHandle) ? "connectingfrom" : "",
        isThis(toHandle) ? "connectingto" : "",
        isConnectable && (!inProgress || isEnd) ? "connectionindicator" : "",
      ]),
    })
  })
}

module DefaultNode = {
  type props = {
    id: string,
    data: data,
    @as("type") type_: string,
    positionAbsoluteX: float,
    positionAbsoluteY: float,
    selected: bool,
    selectable: bool,
    draggable: bool,
    isConnectable: bool,
    dragging: bool,
    zIndex: float,
    width: float,
    height: float,
  }
  let make = ({data, isConnectable}: props) => <>
    <Handle type_=Target position=Top isConnectable />
    {React.string(data.label)}
    <Handle type_=Source position=Bottom isConnectable />
  </>
}

module NodeWrapper = {
  @react.component
  let make = React.memo((
    ~id: string,
    ~noPanClassName: string,
    ~rfId: string,
    ~nodesDraggable: bool,
    ~nodesConnectable: bool,
    ~nodesFocusable: bool,
    ~elementsSelectable: bool,
  ) => {
    let internalNode = useInternalNode(id)->Option.getOrThrow
    let {internals} = internalNode
    let {optionsStore, nodesStore} = useStores()
    let nodeRef = React.useRef(Nullable.null)
    let isDraggable = internalNode.draggable->Option.getOr(nodesDraggable)
    let isSelectable = internalNode.selectable->Option.getOr(elementsSelectable)
    let isConnectable = internalNode.connectable->Option.getOr(nodesConnectable)
    let isFocusable = internalNode.focusable->Option.getOr(nodesFocusable)
    let selected = internalNode.selected->Option.getOr(false)
    let dragging = internalNode.dragging->Option.getOr(false)
    let {x, y} = internals.positionAbsolute
    let dimensions = Geometry.getNodeDimensions((internalNode :> Geometry.sized))
    let onClick = () =>
      if isSelectable {
        switch nodesStore.getState().nodeLookup->Map.get(id) {
        | Some({selected: true}) => ()
        | _ => optionsStore.getState().addSelectedNodes([id])
        }
      }
    node({
      className: classes([
        "react-flow__node",
        "react-flow__node-default",
        isDraggable ? noPanClassName : "",
        selected ? "selected" : "",
        isSelectable ? "selectable" : "",
        isDraggable ? "draggable" : "",
        dragging ? "dragging" : "",
      ]),
      ref: nodeRef,
      style: {
        zIndex: internals.z,
        transform: `translate(${Float.toString(x)}px,${Float.toString(y)}px)`,
        pointerEvents: isSelectable || isDraggable ? "all" : "none",
        visibility: Geometry.nodeHasDimensions((internalNode :> Geometry.sized)) ? "visible" : "hidden",
        width: ?internalNode.width,
        height: ?internalNode.height,
      },
      id,
      testId: `rf__node-${id}`,
      onClick,
      tabIndex: isFocusable ? Some(0) : None,
      role: isFocusable ? Some("group") : None,
      roleDescription: "node",
      describedBy: `react-flow__node-desc-${rfId}`,
      children: <NodeIdContext.Provider value=Some(id)>
        <DefaultNode
          id
          data=internalNode.data
          type_="default"
          positionAbsoluteX=x
          positionAbsoluteY=y
          selected
          selectable=isSelectable
          draggable=isDraggable
          isConnectable
          dragging
          zIndex=internals.z
          width=dimensions.width
          height=dimensions.height
        />
      </NodeIdContext.Provider>,
    })
  })
}

module NodeRenderer = {
  @react.component
  let make = React.memo((~onlyRenderVisibleElements: bool) => {
    let {optionsStore} = useStores()
    let rfId = useStore(optionsStore, s => s.rfId)
    let noPanClassName = useStore(optionsStore, s => s.noPanClassName)
    let nodesDraggable = useStore(optionsStore, s => s.nodesDraggable)
    let nodesConnectable = useStore(optionsStore, s => s.nodesConnectable)
    let nodesFocusable = useStore(optionsStore, s => s.nodesFocusable)
    let elementsSelectable = useStore(optionsStore, s => s.elementsSelectable)
    let nodeIds = useVisibleNodeIds(onlyRenderVisibleElements)
    layer({
      className: "react-flow__nodes",
      style: {position: "absolute", width: "100%", height: "100%", top: 0, left: 0},
      children: nodeIds
      ->Array.map(id =>
        <NodeWrapper
          key=id id noPanClassName rfId nodesDraggable nodesConnectable nodesFocusable elementsSelectable
        />
      )
      ->React.array,
    })
  })
}

module BezierEdge = {
  type props = {
    id: string,
    source: string,
    target: string,
    selected: option<bool>,
    selectable: bool,
    sourceX: float,
    sourceY: float,
    targetX: float,
    targetY: float,
    sourcePosition: position,
    targetPosition: position,
    interactionWidth: option<float>,
  }
  let make = React.memo((
    {sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, interactionWidth}: props,
  ) => {
    let (d, _, _, _, _) = Geometry.getBezierPath(
      ~sourceX,
      ~sourceY,
      ~sourcePosition,
      ~targetX,
      ~targetY,
      ~targetPosition,
    )
    <>
      {path({d, fill: "none", className: "react-flow__edge-path"})}
      {path({
        d,
        fill: "none",
        strokeOpacity: 0,
        strokeWidth: interactionWidth->Option.getOr(20.),
        className: "react-flow__edge-interaction",
      })}
    </>
  })
}

type geometry = {
  sourceX: float,
  sourceY: float,
  targetX: float,
  targetY: float,
  sourcePosition: position,
  targetPosition: position,
  zIndex: float,
}

module EdgeWrapper = {
  @react.component
  let make = React.memo((
    ~id: string,
    ~edgesFocusable: bool,
    ~elementsSelectable: bool,
    ~noPanClassName: string,
    ~rfId: string,
    ~connectionMode: connectionMode,
  ) => {
    let graphEdge = useEdge(id)->Option.getOrThrow
    let isFocusable = graphEdge.focusable->Option.getOr(edgesFocusable)
    let isSelectable = graphEdge.selectable->Option.getOr(elementsSelectable)
    let edgeRef = React.useRef(Nullable.null)
    let {optionsStore} = useStores()
    let sourceNode = useInternalNode(graphEdge.source)
    let targetNode = useInternalNode(graphEdge.target)
    let geometry = React.useMemo(() =>
      switch (sourceNode, targetNode) {
      | (Some(sourceNode), Some(targetNode)) =>
        let position = Geometry.getEdgePosition(
          ~sourceNode,
          ~targetNode,
          ~sourceHandle=None,
          ~targetHandle=None,
          ~connectionMode,
        )
        let zIndex = Geometry.getElevatedEdgeZIndex(
          ~selected=?graphEdge.selected,
          ~zIndex=?graphEdge.zIndex,
          ~sourceNode,
          ~targetNode,
          ~elevateOnSelect=true,
          ~zIndexMode=Basic,
        )
        switch position {
        | Some({sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition}) =>
          Some({sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, zIndex})
        | None => None
        }
      | _ => None
      }
    , (sourceNode, targetNode, graphEdge, id, connectionMode))
    switch geometry {
    | None => React.null
    | Some({zIndex, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition}) =>
      svg({
        style: {zIndex: zIndex},
        children: edge({
          className: classes([
            "react-flow__edge",
            "react-flow__edge-default",
            noPanClassName,
            graphEdge.selected->Option.getOr(false) ? "selected" : "",
            isSelectable ? "selectable" : "",
          ]),
          onClick: () =>
            if isSelectable {
              optionsStore.getState().addSelectedEdges([id])
            },
          tabIndex: isFocusable ? Some(0) : None,
          role: isFocusable ? "group" : "img",
          roleDescription: "edge",
          id,
          testId: `rf__edge-${id}`,
          label: `Edge from ${graphEdge.source} to ${graphEdge.target}`,
          describedBy: isFocusable ? Some(`react-flow__edge-desc-${rfId}`) : None,
          ref: edgeRef,
          children: <BezierEdge
            id
            source=graphEdge.source
            target=graphEdge.target
            selected=graphEdge.selected
            selectable=isSelectable
            sourceX
            sourceY
            targetX
            targetY
            sourcePosition
            targetPosition
            interactionWidth=graphEdge.interactionWidth
          />,
        }),
      })
    }
  })
}

module EdgeRenderer = {
  @react.component
  let make = React.memo((~onlyRenderVisibleElements: bool) => {
    let {optionsStore} = useStores()
    let rfId = useStore(optionsStore, s => s.rfId)
    let noPanClassName = useStore(optionsStore, s => s.noPanClassName)
    let edgesFocusable = useStore(optionsStore, s => s.edgesFocusable)
    let elementsSelectable = useStore(optionsStore, s => s.elementsSelectable)
    let connectionMode = useStore(optionsStore, s => s.connectionMode)
    let edgeIds = useVisibleEdgeIds(onlyRenderVisibleElements)
    layer({
      className: "react-flow__edges",
      children: edgeIds
      ->Array.map(id =>
        <EdgeWrapper key=id id edgesFocusable elementsSelectable noPanClassName rfId connectionMode />
      )
      ->React.array,
    })
  })
}

// Writes the transform to the DOM, so panning alone does not render.
module Viewport = {
  @set external setTransform: (Dom.element, string) => unit = "transform"
  @get external style: Dom.element => Dom.element = "style"

  let toTransformString = ((x, y, zoom): transform) =>
    `translate(${Float.toString(x)}px,${Float.toString(y)}px) scale(${Float.toString(zoom)})`

  @react.component
  let make = (~children) => {
    let {viewportStore} = useStores()
    let viewportRef = React.useRef(Nullable.null)
    let (initialTransform, _) = React.useState(() => viewportStore.getState().transform)
    React.useLayoutEffect(() => {
      let previous = ref(None)
      let apply = () => {
        let {transform} = viewportStore.getState()
        let (x, y, zoom) = transform
        switch previous.contents {
        | Some((px, py, pzoom)) if x === px && y === py && zoom === pzoom => ()
        | _ =>
          previous := Some(transform)
          switch viewportRef.current->Nullable.toOption {
          | Some(element) => setTransform(style(element), toTransformString(transform))
          | None => ()
          }
        }
      }
      apply()
      Some(viewportStore.subscribe(apply))
    }, [viewportStore])
    viewport({
      ref: viewportRef,
      className: "react-flow__viewport",
      style: {transform: toTransformString(initialTransform)},
      children,
    })
  }
}

type controlled = {
  nodes?: array<node>,
  edges?: array<edge>,
  onNodesChange?: Changeset.t<node> => unit,
  onEdgesChange?: Changeset.t<edge> => unit,
}

module StoreUpdater = {
  @react.component
  let make = (~nodes, ~edges, ~onNodesChange, ~onEdgesChange) => {
    let {optionsStore} = useStores()
    let previous = React.useRef(({}: controlled))
    React.useEffect(() => {
      let {setNodes, setEdges} = optionsStore.getState()
      if previous.current.nodes !== Some(nodes) {
        setNodes(nodes)
      }
      if previous.current.edges !== Some(edges) {
        setEdges(edges)
      }
      if previous.current.onNodesChange !== Some(onNodesChange) {
        optionsStore.setState({...optionsStore.getState(), onNodesChange: Some(onNodesChange)})
      }
      if previous.current.onEdgesChange !== Some(onEdgesChange) {
        optionsStore.setState({...optionsStore.getState(), onEdgesChange: Some(onEdgesChange)})
      }
      previous.current = {nodes, edges, onNodesChange, onEdgesChange}
      None
    }, (nodes, edges, onNodesChange, onEdgesChange))
    React.null
  }
}

module GraphView = {
  @react.component
  let make = React.memo((~onlyRenderVisibleElements: bool) => {
    let {optionsStore} = useStores()
    let rfId = useStore(optionsStore, s => s.rfId)
    let noPanClassName = useStore(optionsStore, s => s.noPanClassName)
    let config = React.useMemo(() => {rfId, noPanClassName}, (rfId, noPanClassName))
    <HandleConfigContext.Provider value=Some(config)>
      <Viewport>
        <EdgeRenderer onlyRenderVisibleElements />
        <NodeRenderer onlyRenderVisibleElements />
      </Viewport>
    </HandleConfigContext.Provider>
  })
}

module ReactFlow = {
  @react.component
  let make = (~stores, ~nodes, ~edges, ~onNodesChange, ~onEdgesChange, ~onlyRenderVisibleElements) =>
    <StoreContext.Provider value=Some(stores)>
      <StoreUpdater nodes edges onNodesChange onEdgesChange />
      <div className="react-flow">
        <GraphView onlyRenderVisibleElements />
      </div>
    </StoreContext.Provider>
}

// The application's controlled state, for the driver.
type appState = {
  nodes: array<node>,
  edges: array<edge>,
  setNodes: (array<node> => array<node>) => unit,
  setEdges: (array<edge> => array<edge>) => unit,
}
type appHandle = {mutable current: option<appState>}

module App = {
  @react.component
  let make = (~initialNodes, ~initialEdges, ~handle: appHandle, ~stores, ~onlyRenderVisibleElements) => {
    let (nodes, setNodes) = React.useState(() => initialNodes)
    let (edges, setEdges) = React.useState(() => initialEdges)
    let onNodesChange = React.useCallback(changes => setNodes(Changeset.applyToNodes(changes, _)), [])
    let onEdgesChange = React.useCallback(changes => setEdges(Changeset.applyToEdges(changes, _)), [])
    handle.current = Some({nodes, edges, setNodes, setEdges})
    <ReactFlow stores nodes edges onNodesChange onEdgesChange onlyRenderVisibleElements />
  }
}
