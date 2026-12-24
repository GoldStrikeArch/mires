// changes/*.ts of @xyflow/system: batches of changes to nodes or edges.
open Model

type dataUpdate = {label?: string}

type change<'element> =
  | Position({id: string, position?: xy, dragging?: bool})
  | Select({id: string, selected: bool})
  | Data({id: string, data: dataUpdate})
  | Add({id: string, item: 'element})
  | Remove({id: string})

type changeTypes = {
  mutable position: bool,
  mutable select: bool,
  mutable data: bool,
  mutable add: bool,
  mutable remove: bool,
}

type t<'element> = {
  changeTypes: changeTypes,
  changeMap: Map.t<string, array<change<'element>>>,
  addChanges: Map.t<string, 'element>,
}

let queue = (changeMap, id, change) =>
  switch changeMap->Map.get(id) {
  | Some(changes) => changes->Array.push(change)
  | None => changeMap->Map.set(id, [change])
  }

let make = (changes: array<change<'element>>): t<'element> => {
  let changeTypes = {position: false, select: false, data: false, add: false, remove: false}
  let changeMap = Map.make()
  let addChanges = Map.make()
  changes->Array.forEach(change =>
    switch change {
    | Add({id, item}) =>
      changeTypes.add = true
      addChanges->Map.set(id, item)
    | Position({id}) =>
      changeTypes.position = true
      queue(changeMap, id, change)
    | Select({id}) =>
      changeTypes.select = true
      queue(changeMap, id, change)
    | Data({id}) =>
      changeTypes.data = true
      queue(changeMap, id, change)
    | Remove({id}) =>
      changeTypes.remove = true
      queue(changeMap, id, change)
    }
  )
  {changeTypes, changeMap, addChanges}
}

// The element after its changes: one copy per change, or None when one of them removes it.
let rec applyAll = (element, changes, index, applyChange) =>
  if index === Array.length(changes) {
    Some(element)
  } else {
    switch changes->Array.getUnsafe(index) {
    | Remove(_) => None
    | change => applyAll(applyChange(element, change), changes, index + 1, applyChange)
    }
  }

let applyTo = (
  changeset: t<'element>,
  previous: array<'element>,
  ~id: 'element => string,
  ~applyChange: ('element, change<'element>) => 'element,
) => {
  let result = []
  let added = []
  changeset.addChanges->Map.forEach(item => added->Array.push(item))
  let addedIds = Set.fromArray(added->Array.map(id))
  let visit = element => {
    let elementId = id(element)
    switch changeset.changeMap->Map.get(elementId) {
    | None => result->Array.push(element)
    | Some(changes) =>
      switch applyAll(element, changes, 0, applyChange) {
      | Some(updated) => result->Array.push(updated)
      | None => ()
      }
    }
    addedIds->Set.delete(elementId)->ignore
  }
  previous->Array.forEach(visit)
  added->Array.forEach(element =>
    // An element that already existed is not added again.
    if addedIds->Set.has(id(element)) {
      visit(element)
    }
  )
  result
}

let applyNodeChange = (node: node, change: change<node>): node =>
  switch change {
  | Select({selected}) => {...node, selected}
  | Position({?position, ?dragging}) =>
    switch (position, dragging) {
    | (Some(position), Some(dragging)) => {...node, position, dragging}
    | (Some(position), None) => {...node, position}
    | (None, Some(dragging)) => {...node, dragging}
    | (None, None) => node
    }
  | Data({data}) => {...node, data: {label: data.label->Option.getOr(node.data.label)}}
  | Add(_) | Remove(_) => node
  }

let applyEdgeChange = (edge: edge, change: change<edge>): edge =>
  switch change {
  | Select({selected}) => {...edge, selected}
  | Position(_) | Data(_) | Add(_) | Remove(_) => edge
  }

let applyToNodes = (changeset, nodes) =>
  applyTo(changeset, nodes, ~id=(node: node) => node.id, ~applyChange=applyNodeChange)
let applyToEdges = (changeset, edges) =>
  applyTo(changeset, edges, ~id=(edge: edge) => edge.id, ~applyChange=applyEdgeChange)

// getSelectionChanges, for one element of a lookup
let addSelectionChange = (changes, selectedIds, id, selected: option<bool>) => {
  let willBeSelected = selectedIds->Set.has(id)
  if !(selected === None && !willBeSelected) && selected !== Some(willBeSelected) {
    changes->Array.push(Select({id, selected: willBeSelected}))
  }
}

let getNodeSelectionChanges = (nodes: nodeLookup, selectedIds): array<change<node>> => {
  let changes = []
  nodes->Map.forEach(node => addSelectionChange(changes, selectedIds, node.id, node.selected))
  changes
}

let getEdgeSelectionChanges = (edges: edgeLookup, selectedIds): array<change<edge>> => {
  let changes = []
  edges->Map.forEach(edge => addSelectionChange(changes, selectedIds, edge.id, edge.selected))
  changes
}
