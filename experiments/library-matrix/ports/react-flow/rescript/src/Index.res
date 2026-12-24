// The rendering core of React Flow: the driver of libraries/react-flow/reference.mjs. The system
// functions are in Geometry, Adopt, Connections and Changeset, the React layer in Hooks and
// Components.
open Model
open Components

@val @scope("document") external createElement: string => Dom.element = "createElement"
@val @scope("document") external body: Dom.element = "body"
@send external appendChild: (Dom.element, Dom.element) => unit = "appendChild"
@send external remove: Dom.element => unit = "remove"
@send external querySelector: (Dom.element, string) => Dom.element = "querySelector"
@send external getAttribute: (Dom.element, string) => string = "getAttribute"
@get external innerHTML: Dom.element => string = "innerHTML"
@get external childElementCount: Dom.element => int = "childElementCount"
@get external children: Dom.element => array<Dom.element> = "children"
@get @scope("style") external styleTransform: Dom.element => string = "transform"
type mouseEvent
@new external mouseEvent: (string, {"bubbles": bool}) => mouseEvent = "MouseEvent"
@send external dispatchEvent: (Dom.element, mouseEvent) => bool = "dispatchEvent"
@module("react-dom") external flushSync: (unit => unit) => unit = "flushSync"

type input = {
  seed: int,
  salt: int,
  nodes: int,
  extraEdges: int,
  width: float,
  height: float,
  visibleOnly: bool,
  steps: int,
  ticks: int,
  script: array<string>,
  detail: bool,
}
type entry
external row: ((string, int, int, int, int, int, int, string, int)) => entry = "%identity"
external html: string => entry = "%identity"

let zooms = [0.5, 0.75, 1., 1.25]

let run = (input: input) => {
  let random = Random.mulberry32(input.seed)
  let float = n => Math.floor(random() *. n)
  let int = n => Float.toInt(float(Int.toFloat(n)))
  let content = Random.mulberry32(input.seed + input.salt)
  let jitter = n => Math.floor(content() *. n)
  let columns = Float.toInt(Math.ceil(Math.sqrt(Int.toFloat(input.nodes))))

  let makeNode = (i): node => {
    let width = 100. +. jitter(80.)
    let height = 36. +. jitter(20.)
    let x = Int.toFloat(mod(i, columns) * 220) +. jitter(40.)
    let y = Int.toFloat(i / columns * 130) +. jitter(40.)
    {
      id: `n${Int.toString(i)}`,
      position: {x, y},
      data: {label: `Node ${Int.toString(i)}`},
      width,
      height,
      handles: [
        {type_: Target, position: Top, x: width /. 2. -. 3., y: -3., width: 6., height: 6.},
        {type_: Source, position: Bottom, x: width /. 2. -. 3., y: height -. 3., width: 6., height: 6.},
      ],
    }
  }
  let makeEdge = (i, source, target): edge => {id: `e${Int.toString(i)}`, source, target}
  let nodeId = i => `n${Int.toString(i)}`

  let initialNodes = Array.fromInitializer(~length=input.nodes, makeNode)
  let initialEdges = []
  let connect = (source, target) =>
    initialEdges->Array.push(makeEdge(Array.length(initialEdges), nodeId(source), nodeId(target)))
  for i in 1 to input.nodes - 1 {
    connect(Math.Int.max(0, i - 1 - int(columns + 1)), i)
    if int(100) < input.extraEdges {
      connect(int(i), i)
    }
  }
  let nodeCount = ref(Array.length(initialNodes))
  let edgeCount = ref(Array.length(initialEdges))
  let next = count => {
    let i = count.contents
    count := i + 1
    i
  }

  let stores = Stores.make({transform: (0., 0., 1.), width: input.width, height: input.height})
  let {optionsStore, viewportStore, nodesStore, edgesStore} = stores
  let handle: appHandle = {current: None}
  let app = () => Option.getOrThrow(handle.current)
  let host = createElement("div")
  appendChild(body, host)
  let root = ReactDOM.Client.createRoot(host)
  let click = element =>
    flushSync(() => dispatchEvent(element, mouseEvent("click", {"bubbles": true}))->ignore)
  let finish = () => {
    flushSync(() => root->ReactDOM.Client.Root.unmount())
    remove(host)
  }
  let out = []
  try {
    flushSync(() =>
      root->ReactDOM.Client.Root.render(
        <App initialNodes initialEdges handle stores onlyRenderVisibleElements=input.visibleOnly />,
      )
    )
    let viewport = querySelector(host, ".react-flow__viewport")
    let child = (layer, index) => children(layer)->Array.getUnsafe(index)
    let edgeLayer = child(viewport, 0)
    let nodeLayer = child(viewport, 1)
    let hash = ref(0)
    let look = op => {
      let nodeTotal = childElementCount(nodeLayer)
      let edgeTotal = childElementCount(edgeLayer)
      if nodeTotal > 0 {
        hash := Random.hashString(hash.contents, styleTransform(child(nodeLayer, int(nodeTotal))))
      }
      if edgeTotal > 0 {
        hash :=
          Random.hashString(
            hash.contents,
            child(edgeLayer, int(edgeTotal))->querySelector("path")->getAttribute("d"),
          )
      }
      let {nodes, nodeLookup} = nodesStore.getState()
      let {edges, connectionLookup} = edgesStore.getState()
      out->Array.push(
        row((
          op,
          Array.length(nodes),
          Map.size(nodeLookup),
          Array.length(edges),
          Map.size(connectionLookup),
          nodeTotal,
          edgeTotal,
          styleTransform(viewport),
          hash.contents,
        )),
      )
      if input.detail {
        out->Array.push(html(innerHTML(host)))
      }
    }
    let pick = nodes => (nodes->Array.getUnsafe(int(Array.length(nodes))): node).id

    look("mount")
    for step in 0 to input.steps - 1 {
      let op = input.script->Array.getUnsafe(mod(step, Array.length(input.script)))
      switch op {
      | "drag" =>
        // The selected nodes, or a random visible one, follow the pointer.
        let {nodeLookup} = nodesStore.getState()
        let items: Map.t<string, Stores.dragItem> = Map.make()
        nodeLookup->Map.forEach(node =>
          if node.selected->Option.getOr(false) {
            items->Map.set(node.id, {position: node.position})
          }
        )
        if Map.size(items) === 0 && childElementCount(nodeLayer) > 0 {
          let id = child(nodeLayer, int(childElementCount(nodeLayer)))->getAttribute("data-id")
          let {position} = nodeLookup->Map.get(id)->Option.getOrThrow
          items->Map.set(id, {position: position})
        }
        for tick in input.ticks downto 0 {
          let dx = float(21.) -. 8.
          let dy = float(17.) -. 6.
          items->Map.forEachWithKey(({position: {x, y}}, id) =>
            items->Map.set(id, {position: {x: x +. dx, y: y +. dy}})
          )
          flushSync(() => optionsStore.getState().updateNodePositions(items, tick > 0))
        }
      | "select" =>
        if childElementCount(nodeLayer) > 0 {
          click(child(nodeLayer, int(childElementCount(nodeLayer))))
        }
      | "edge" =>
        if childElementCount(edgeLayer) > 0 {
          click(
            child(edgeLayer, int(childElementCount(edgeLayer)))->querySelector(".react-flow__edge-interaction"),
          )
        }
      | "pan" =>
        for _ in 1 to input.ticks {
          let {transform: (x, y, zoom)} = viewportStore.getState()
          let x = x -. float(60.) +. 20.
          let y = y -. float(40.) +. 12.
          flushSync(() => viewportStore.setState({...viewportStore.getState(), transform: (x, y, zoom)}))
        }
      | "zoom" =>
        let zoom = zooms->Array.getUnsafe(int(4))
        let span = Int.toFloat(columns * 130) *. zoom
        let x = -.float(span)
        let y = -.float(span)
        flushSync(() => viewportStore.setState({...viewportStore.getState(), transform: (x, y, zoom)}))
      | "label" =>
        let changes = []
        let {nodes} = app()
        if Array.length(nodes) > 0 {
          for _ in 1 to 5 {
            let id = pick(nodes)
            let label = `Renamed ${id} ${Float.toString(jitter(1000.))}`
            changes->Array.push(Changeset.Data({id, data: {label: label}}))
          }
        }
        flushSync(() => app().setNodes(current => Changeset.make(changes)->Changeset.applyToNodes(current)))
      | "add" =>
        let {nodes} = app()
        let added = []
        let edges = []
        for _ in 1 to 5 {
          let node = makeNode(next(nodeCount))
          let source = Array.length(nodes) > 0 ? pick(nodes) : node.id
          added->Array.push(Changeset.Add({id: node.id, item: node}))
          edges->Array.push(makeEdge(next(edgeCount), source, node.id))
        }
        flushSync(() => {
          app().setNodes(current => Changeset.make(added)->Changeset.applyToNodes(current))
          app().setEdges(current => current->Array.concat(edges))
        })
      | "remove" =>
        let {nodes} = app()
        if Array.length(nodes) > 1 {
          let id = pick(nodes)
          flushSync(() => {
            app().setNodes(current => Changeset.make([Changeset.Remove({id: id})])->Changeset.applyToNodes(current))
            app().setEdges(current => current->Array.filter(edge => edge.source !== id && edge.target !== id))
          })
        }
      | _ => ()
      }
      look(op)
    }
    finish()
    out
  } catch {
  | error =>
    finish()
    throw(error)
  }
}
