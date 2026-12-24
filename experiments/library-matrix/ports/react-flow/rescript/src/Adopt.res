// utils/store.ts of @xyflow/system: user nodes become internal nodes. Flat graphs only.
open Model

let selectedNodeZ = 1000.

type options = {
  nodeOrigin?: (float, float),
  nodeExtent?: coordinateExtent,
  elevateNodesOnSelect?: bool,
  zIndexMode?: zIndexMode,
  checkEquality?: bool,
}
type allOptions = {
  nodeOrigin: (float, float),
  nodeExtent: coordinateExtent,
  elevateNodesOnSelect: bool,
  zIndexMode: zIndexMode,
  checkEquality: bool,
}
let defaultOptions: allOptions = {
  nodeOrigin: (0., 0.),
  nodeExtent: Geometry.infiniteExtent,
  elevateNodesOnSelect: true,
  zIndexMode: Basic,
  checkEquality: true,
}

let mergeOptions = (base: allOptions, incoming: options): allOptions => {
  nodeOrigin: incoming.nodeOrigin->Option.getOr(base.nodeOrigin),
  nodeExtent: incoming.nodeExtent->Option.getOr(base.nodeExtent),
  elevateNodesOnSelect: incoming.elevateNodesOnSelect->Option.getOr(base.elevateNodesOnSelect),
  zIndexMode: incoming.zIndexMode->Option.getOr(base.zIndexMode),
  checkEquality: incoming.checkEquality->Option.getOr(base.checkEquality),
}

let getPositionAbsolute = (node: node, nodeOrigin, nodeExtent) => {
  let position = Geometry.getNodePositionWithOrigin(node, nodeOrigin)
  let extent = switch node.extent {
  | Some(Bounds(extent)) => extent
  | Some(Parent) | None => nodeExtent
  }
  Geometry.clampPosition(position, extent, Geometry.getNodeDimensions((node :> Geometry.sized)))
}

let parseHandles = (userNode: node, internalNode: option<internalNode>): option<nodeHandleBounds> =>
  switch userNode.handles {
  | None =>
    switch (userNode.measured, internalNode) {
    | (Some(_), Some(node)) => node.internals.handleBounds
    | _ => None
    }
  | Some(handles) =>
    let source = []
    let target = []
    handles->Array.forEach(handle => {
      let bounds: handleBounds = {
        id: handle.id,
        width: handle.width->Option.getOr(1.),
        height: handle.height->Option.getOr(1.),
        nodeId: userNode.id,
        x: handle.x,
        y: handle.y,
        position: handle.position,
        type_: handle.type_,
      }
      switch handle.type_ {
      | Source => source->Array.push(bounds)
      | Target => target->Array.push(bounds)
      }
    })
    Some({source, target})
  }

let calculateZ = (node: node, selectedNodeZ, zIndexMode) => {
  let zIndex = switch node.zIndex {
  | Some(z) if Float.isFinite(z) => z
  | _ => 0.
  }
  zIndexMode === Manual ? zIndex : zIndex +. (node.selected->Option.getOr(false) ? selectedNodeZ : 0.)
}

// Only for the spread below: it copies the user's fields and then sets the two that an internal
// node adds.
external userFields: node => internalNode = "%identity"

type adopted = {nodesInitialized: bool, hasSelectedNodes: bool, updatedNodes: Set.t<string>}

let adoptUserNodes = (
  nodes: array<node>,
  nodeLookup: nodeLookup,
  parentLookup: Map.t<string, nodeLookup>,
  options: options,
): adopted => {
  let options = mergeOptions(defaultOptions, options)
  let previous = copyMap(nodeLookup)
  if nodes->Array.some(node => node.parentId->Option.isSome) {
    throw(Invalid_argument("sub-flows are outside this port"))
  }
  let selectedNodeZ = options.elevateNodesOnSelect && options.zIndexMode !== Manual ? selectedNodeZ : 0.
  let nodesInitialized = ref(Array.length(nodes) > 0)
  let hasSelectedNodes = ref(false)
  let updatedNodes = Set.make()
  let updateNode = (node: internalNode) =>
    if !(updatedNodes->Set.has(node.id)) {
      updatedNodes->Set.add(node.id)
      nodeLookup->Map.set(node.id, node)
    }

  nodeLookup->Map.clear
  parentLookup->Map.clear

  for i in 0 to Array.length(nodes) - 1 {
    let userNode = nodes->Array.getUnsafe(i)
    let existing = previous->Map.get(userNode.id)
    let internalNode = switch existing {
    | Some(node) if options.checkEquality && node.internals.userNode === userNode =>
      nodeLookup->Map.set(userNode.id, node)
      node
    | _ =>
      let measured: measured = {
        width: ?userNode.measured->Option.flatMap(m => m.width),
        height: ?userNode.measured->Option.flatMap(m => m.height),
      }
      let node = {
        ...userFields(userNode),
        measured,
        internals: {
          positionAbsolute: getPositionAbsolute(userNode, options.nodeOrigin, options.nodeExtent),
          handleBounds: parseHandles(userNode, existing),
          z: calculateZ(userNode, selectedNodeZ, options.zIndexMode),
          userNode,
          isParent: false,
        },
      }
      updateNode(node)
      node
    }
    switch internalNode {
    | {measured: {width: _, height: _}} | {hidden: true} => ()
    | _ => nodesInitialized := false
    }
    if !hasSelectedNodes.contents {
      hasSelectedNodes := userNode.selected->Option.getOr(false)
    }
  }

  previous->Map.forEachWithKey((_, id) =>
    switch nodeLookup->Map.get(id) {
    | None => updatedNodes->Set.add(id)
    | Some(node) =>
      if node.internals.isParent && !(parentLookup->Map.has(id)) {
        updateNode({...node, internals: {...node.internals, isParent: false}})
      }
    }
  )

  {nodesInitialized: nodesInitialized.contents, hasSelectedNodes: hasSelectedNodes.contents, updatedNodes}
}
