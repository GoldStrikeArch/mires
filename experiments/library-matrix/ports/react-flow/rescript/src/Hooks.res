// The contexts and hooks of @xyflow/react.
open Model
open Stores

type handleConfig = {rfId: string, noPanClassName: string}

module StoreContext = {
  let context: React.Context.t<option<Stores.t>> = React.createContext(None)
  module Provider = {
    let make = React.Context.provider(context)
  }
}
module HandleConfigContext = {
  let context: React.Context.t<option<handleConfig>> = React.createContext(None)
  module Provider = {
    let make = React.Context.provider(context)
  }
}
module NodeIdContext = {
  let context: React.Context.t<option<string>> = React.createContext(None)
  module Provider = {
    let make = React.Context.provider(context)
  }
}

let useStores = () => React.useContext(StoreContext.context)->Option.getOrThrow

let useSnapshot = (subscribe, getSnapshot) =>
  React.useSyncExternalStoreWithServerSnapshot(~subscribe, ~getSnapshot, ~getServerSnapshot=getSnapshot)

let useStore = (store: Store.t<'state>, selector: 'state => 'a) => {
  let getSnapshot = React.useCallback(() => selector(store.getState()), (store, selector))
  useSnapshot(store.subscribe, getSnapshot)
}

let sameIds = (a: array<string>, b: array<string>) =>
  Array.length(a) === Array.length(b) && {
    let i = ref(0)
    while i.contents < Array.length(a) && a->Array.getUnsafe(i.contents) === b->Array.getUnsafe(i.contents) {
      i := i.contents + 1
    }
    i.contents === Array.length(a)
  }

let useShallowIds = (selector: 'state => array<string>) => {
  let previous = React.useRef(None)
  state => {
    let next = selector(state)
    switch previous.current {
    | Some(ids) if sameIds(ids, next) => ids
    | _ =>
      previous.current = Some(next)
      next
    }
  }
}

let useInternalNode = id => {
  let {nodesStore, pubSub} = useStores()
  useSnapshot(
    listener => Store.subscribeTo(pubSub.nodes, id, listener),
    () => nodesStore.getState().nodeLookup->Map.get(id),
  )
}

let useEdge = id => {
  let {edgesStore, pubSub} = useStores()
  useSnapshot(
    listener => Store.subscribeTo(pubSub.edges, id, listener),
    () => edgesStore.getState().edgeLookup->Map.get(id),
  )
}

let useVisibleNodeIds = onlyVisible => {
  let {viewportStore, nodesStore} = useStores()
  let viewport = useStore(viewportStore, s => onlyVisible ? Some(s) : None)
  useStore(
    nodesStore,
    useShallowIds((s: nodesState) =>
      switch viewport {
      | Some({transform, width, height}) =>
        Geometry.getNodesInside(s.nodeLookup, {x: 0., y: 0., width, height}, transform, ~partially=true)->Array.map(
          node => node.id,
        )
      | None => s.nodeLookup->Map.keys->Array.fromIterator
      }
    ),
  )
}

let useVisibleEdgeIds = onlyVisible => {
  let {viewportStore, nodesStore, edgesStore} = useStores()
  let viewport = useStore(viewportStore, s => onlyVisible ? Some(s) : None)
  let nodes = useStore(nodesStore, s => onlyVisible ? Some(s) : None)
  useStore(
    edgesStore,
    useShallowIds((s: edgesState) =>
      switch (viewport, nodes) {
      | (Some({transform, width, height}), Some({nodeLookup})) =>
        let ids = []
        s.edges->Array.forEach(edge =>
          switch (nodeLookup->Map.get(edge.source), nodeLookup->Map.get(edge.target)) {
          | (Some(sourceNode), Some(targetNode))
            if Geometry.isEdgeVisible(~sourceNode, ~targetNode, ~width, ~height, ~transform) =>
            ids->Array.push(edge.id)
          | _ => ()
          }
        )
        ids
      | _ => s.edges->Array.map(edge => edge.id)
      }
    ),
  )
}
