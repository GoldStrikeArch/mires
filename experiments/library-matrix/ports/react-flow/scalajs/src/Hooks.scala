// The contexts and hooks of @xyflow/react. The subscribe closures of useInternalNode and useEdge and
// the selectors given to useStore are new on every render, as in the original.
package reactflow

import scala.scalajs.js

trait HandleConfig extends js.Object:
  val rfId: String
  val noPanClassName: String

val StoreContext = React.createContext[Stores](null)
val HandleConfigContext = React.createContext[HandleConfig](null)
val NodeIdContext = React.createContext[String](null)

def useStores(): Stores = React.useContext(StoreContext)

def useStore[S, A](store: Store[S], selector: js.Function1[S, A]): A =
  val getSnapshot = React.useCallback[js.Function0[A]](() => selector(store.getState), js.Array[Any](store, selector))
  React.useSyncExternalStore(store.subscribe, getSnapshot, getSnapshot)

private type Ids = js.Array[String]

private def sameIds(a: js.UndefOr[Ids], b: Ids): Boolean =
  if a.isEmpty || a.get.length != b.length then false
  else
    val ids = a.get
    var i = 0
    // `eq` on strings is JavaScript's ===; `==` would call a runtime function here.
    while i < ids.length && (ids(i) eq b(i)) do i += 1
    i == ids.length

private def useShallowIds[S](selector: js.Function1[S, Ids]): js.Function1[S, Ids] =
  val previous = React.useRef[js.UndefOr[Ids]](js.undefined)
  state =>
    val next = selector(state)
    if sameIds(previous.current, next) then previous.current.get
    else
      previous.current = next
      next

def useInternalNode(id: String): js.UndefOr[InternalNode] =
  val stores = useStores()
  val getSnapshot: js.Function0[js.UndefOr[InternalNode]] = () => stores.nodesStore.getState.nodeLookup.get(id)
  React.useSyncExternalStore(listener => stores.nodeListeners.subscribe(id, listener), getSnapshot, getSnapshot)

def useEdge(id: String): js.UndefOr[Edge] =
  val stores = useStores()
  val getSnapshot: js.Function0[js.UndefOr[Edge]] = () => stores.edgesStore.getState.edgeLookup.get(id)
  React.useSyncExternalStore(listener => stores.edgeListeners.subscribe(id, listener), getSnapshot, getSnapshot)

private def keys(lookup: NodeLookup): Ids =
  val ids = js.Array[String]()
  lookup.forEach((_, id) => ids.push(id))
  ids

def useVisibleNodeIds(onlyVisible: Boolean): Ids =
  val stores = useStores()
  val viewport = useStore(stores.viewportStore, s => if onlyVisible then s else js.undefined)
  useStore(stores.nodesStore, useShallowIds(s =>
    if onlyVisible then
      val view = viewport.get
      Geometry.getNodesInside(s.nodeLookup, Rect(0, 0, view.width, view.height), view.transform, true).map(_.id)
    else keys(s.nodeLookup)
  ))

def useVisibleEdgeIds(onlyVisible: Boolean): Ids =
  val stores = useStores()
  val viewport = useStore(stores.viewportStore, s => if onlyVisible then s else js.undefined)
  val nodes = useStore(stores.nodesStore, s => if onlyVisible then s else js.undefined)
  useStore(stores.edgesStore, useShallowIds(s =>
    if !onlyVisible then s.edges.map(_.id)
    else
      val view = viewport.get
      val nodeLookup = nodes.get.nodeLookup
      val ids = js.Array[String]()
      val edges = s.edges
      var i = 0
      while i < edges.length do
        val edge = edges(i)
        val sourceNode = nodeLookup.get(edge.source)
        val targetNode = nodeLookup.get(edge.target)
        if sourceNode.isDefined && targetNode.isDefined &&
          Edges.isEdgeVisible(sourceNode.get, targetNode.get, view.width, view.height, view.transform)
        then ids.push(edge.id)
        i += 1
      ids
  ))
