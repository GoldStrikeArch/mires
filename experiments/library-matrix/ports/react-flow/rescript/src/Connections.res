// updateConnectionLookup of utils/store.ts: edges by node, by node and side, and by handle.
open Model

// The map at `key`, cloned once per update so that earlier snapshots keep theirs.
let ownMap = (lookup: connectionLookup, key, updatedKeys) =>
  switch lookup->Map.get(key) {
  | Some(map) if updatedKeys->Set.has(key) => map
  | existing =>
    let map = switch existing {
    | Some(map) => copyMap(map)
    | None => Map.make()
    }
    updatedKeys->Set.add(key)
    lookup->Map.set(key, map)
    map
  }

let addConnection = (side: handleType, connection, connectionKey, lookup, nodeId, handleId, updatedKeys) => {
  ownMap(lookup, nodeId, updatedKeys)->Map.set(connectionKey, connection)
  let sideKey = `${nodeId}-${(side :> string)}`
  ownMap(lookup, sideKey, updatedKeys)->Map.set(connectionKey, connection)
  switch handleId {
  | None | Some("") => ()
  | Some(handleId) =>
    ownMap(lookup, `${nodeId}-${(side :> string)}-${handleId}`, updatedKeys)->Map.set(connectionKey, connection)
  }
}

let removeConnection = (side: handleType, connectionKey, lookup: connectionLookup, nodeId, handleId, updatedKeys) => {
  let keys = [nodeId, `${nodeId}-${(side :> string)}`]
  switch handleId {
  | None | Some("") => ()
  | Some(handleId) => keys->Array.push(`${nodeId}-${(side :> string)}-${handleId}`)
  }
  keys->Array.forEach(key =>
    if lookup->Map.has(key) {
      let map = ownMap(lookup, key, updatedKeys)
      map->Map.delete(connectionKey)->ignore
      if map->Map.size === 0 {
        lookup->Map.delete(key)->ignore
      }
    }
  )
}

type action = Add | Remove

let handleText = handleId =>
  switch handleId {
  | Some(id) => id
  | None => "null"
  }

let syncEdgeConnections = (lookup, {id, source, target, ?sourceHandle, ?targetHandle}: edge, action, updatedKeys) => {
  let connection = {edgeId: id, source, target, sourceHandle, targetHandle}
  let sourceKey = `${source}-${handleText(sourceHandle)}--${target}-${handleText(targetHandle)}`
  let targetKey = `${target}-${handleText(targetHandle)}--${source}-${handleText(sourceHandle)}`
  switch action {
  | Add =>
    addConnection(Source, connection, targetKey, lookup, source, sourceHandle, updatedKeys)
    addConnection(Target, connection, sourceKey, lookup, target, targetHandle, updatedKeys)
  | Remove =>
    removeConnection(Source, targetKey, lookup, source, sourceHandle, updatedKeys)
    removeConnection(Target, sourceKey, lookup, target, targetHandle, updatedKeys)
  }
}

// The ids of the edges that are new, changed or gone.
let updateConnectionLookup = (lookup: connectionLookup, edgeLookup: edgeLookup, edges: array<edge>) => {
  let previous = copyMap(edgeLookup)
  let updatedEdges = Set.make()
  let updatedKeys = Set.make()
  let connectionsToAdd = []

  edgeLookup->Map.clear

  edges->Array.forEach(edge =>
    switch previous->Map.get(edge.id) {
    | Some(existing) if existing === edge => edgeLookup->Map.set(edge.id, edge)
    | existing =>
      switch existing {
      | Some(old)
        if old.source === edge.source &&
        old.target === edge.target &&
        old.sourceHandle === edge.sourceHandle &&
        old.targetHandle === edge.targetHandle => ()
      | Some(old) =>
        syncEdgeConnections(lookup, old, Remove, updatedKeys)
        connectionsToAdd->Array.push(edge)
      | None => connectionsToAdd->Array.push(edge)
      }
      edgeLookup->Map.set(edge.id, edge)
      updatedEdges->Set.add(edge.id)
    }
  )

  previous->Map.forEach(edge =>
    if !(edgeLookup->Map.has(edge.id)) {
      syncEdgeConnections(lookup, edge, Remove, updatedKeys)
      updatedEdges->Set.add(edge.id)
    }
  )

  connectionsToAdd->Array.forEach(edge => syncEdgeConnections(lookup, edge, Add, updatedKeys))
  updatedEdges
}
