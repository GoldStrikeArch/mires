// store/index.ts of @xyflow/react: the five stores and their actions.
open Model

type viewport = {transform: transform, width: float, height: float}
type nodesState = {
  nodes: array<node>,
  nodeLookup: nodeLookup,
  parentLookup: Map.t<string, nodeLookup>,
  nodesInitialized: bool,
}
type edgesState = {edges: array<edge>, edgeLookup: edgeLookup, connectionLookup: connectionLookup}
type connectionHandle = {nodeId: string, @as("type") type_: handleType}
type connectionState = {
  fromHandle: option<connectionHandle>,
  toHandle: option<connectionHandle>,
  inProgress: bool,
}
type dragItem = {position: xy}
type options = {
  rfId: string,
  noPanClassName: string,
  nodesDraggable: bool,
  nodesConnectable: bool,
  elementsSelectable: bool,
  nodesFocusable: bool,
  edgesFocusable: bool,
  connectionMode: connectionMode,
  onNodesChange: option<Changeset.t<node> => unit>,
  onEdgesChange: option<Changeset.t<edge> => unit>,
  setNodes: array<node> => unit,
  setEdges: array<edge> => unit,
  updateNodePositions: (Map.t<string, dragItem>, bool) => unit,
  addSelectedNodes: array<string> => unit,
  addSelectedEdges: array<string> => unit,
}
type pubSub = {nodes: Store.subscribers, edges: Store.subscribers, handles: Store.subscribers}
type t = {
  optionsStore: Store.t<options>,
  viewportStore: Store.t<viewport>,
  nodesStore: Store.t<nodesState>,
  edgesStore: Store.t<edgesState>,
  connectionStore: Store.t<connectionState>,
  pubSub: pubSub,
}

let make = (viewport: viewport): t => {
  let viewportStore = Store.make(viewport)
  let nodesStore = Store.make({
    nodes: [],
    nodeLookup: Map.make(),
    parentLookup: Map.make(),
    nodesInitialized: false,
  })
  let edgesStore = Store.make({edges: [], edgeLookup: Map.make(), connectionLookup: Map.make()})
  let connectionStore = Store.make({fromHandle: None, toHandle: None, inProgress: false})
  let pubSub = {nodes: Map.make(), edges: Map.make(), handles: Map.make()}

  // The actions below are part of the options store's own state.
  let self: ref<option<Store.t<options>>> = ref(None)
  let options = () => Option.getUnsafe(self.contents).getState()

  let emitNodeChanges = changes =>
    if Array.length(changes) > 0 {
      switch options().onNodesChange {
      | Some(onNodesChange) => onNodesChange(Changeset.make(changes))
      | None => ()
      }
    }
  let emitEdgeChanges = changes =>
    if Array.length(changes) > 0 {
      switch options().onEdgesChange {
      | Some(onEdgesChange) => onEdgesChange(Changeset.make(changes))
      | None => ()
      }
    }

  let optionsStore = Store.make({
    rfId: "1",
    noPanClassName: "nopan",
    nodesDraggable: true,
    nodesConnectable: true,
    elementsSelectable: true,
    nodesFocusable: true,
    edgesFocusable: true,
    connectionMode: Strict,
    onNodesChange: None,
    onEdgesChange: None,
    setNodes: nodes => {
      let {nodeLookup, parentLookup} = nodesStore.getState()
      let {nodesInitialized, updatedNodes} = Adopt.adoptUserNodes(
        nodes,
        nodeLookup,
        parentLookup,
        {
          nodeOrigin: (0., 0.),
          nodeExtent: Geometry.infiniteExtent,
          elevateNodesOnSelect: true,
          checkEquality: true,
          zIndexMode: Basic,
        },
      )
      nodesStore.setState({...nodesStore.getState(), nodes, nodesInitialized})
      Store.publish(pubSub.nodes, updatedNodes)
    },
    setEdges: edges => {
      let {connectionLookup, edgeLookup} = edgesStore.getState()
      let updatedEdges = Connections.updateConnectionLookup(connectionLookup, edgeLookup, edges)
      edgesStore.setState({...edgesStore.getState(), edges})
      Store.publish(pubSub.edges, updatedEdges)
    },
    updateNodePositions: (dragItems, dragging) => {
      let changes = []
      dragItems->Map.forEachWithKey(({position}, id) =>
        changes->Array.push(Changeset.Position({id, position, dragging}))
      )
      emitNodeChanges(changes)
    },
    addSelectedNodes: ids => {
      emitNodeChanges(Changeset.getNodeSelectionChanges(nodesStore.getState().nodeLookup, Set.fromArray(ids)))
      emitEdgeChanges(Changeset.getEdgeSelectionChanges(edgesStore.getState().edgeLookup, Set.make()))
    },
    addSelectedEdges: ids => {
      emitEdgeChanges(Changeset.getEdgeSelectionChanges(edgesStore.getState().edgeLookup, Set.fromArray(ids)))
      emitNodeChanges(Changeset.getNodeSelectionChanges(nodesStore.getState().nodeLookup, Set.make()))
    },
  })
  self := Some(optionsStore)
  {optionsStore, viewportStore, nodesStore, edgesStore, connectionStore, pubSub}
}
