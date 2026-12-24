// The driver of libraries/react-flow/reference.mjs: it builds a graph, mounts the application and
// clicks, drags, pans and edits.
package reactflow

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal
import scala.scalajs.js.annotation.JSExportTopLevel

import JsxRuntime.jsx

trait Input extends js.Object:
  val seed: Int
  val salt: Int
  val nodes: Int
  val extraEdges: Int
  val width: Double
  val height: Double
  val visibleOnly: Boolean
  val steps: Int
  val ticks: Int
  val script: js.Array[String]
  val detail: Boolean

final class Mulberry32(seed: Int):
  private var state = seed

  def next(): Double =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = (t ^ (t >>> 14)).toDouble
    (if bits < 0 then bits + 4294967296.0 else bits) / 4294967296.0

  /** A whole number below `n`. */
  def below(n: Double): Int = js.Math.floor(next() * n).toInt

private def hashString(start: Int, s: String): Int =
  var hash = start
  var i = 0
  while i < s.length do
    hash = hash * 31 + s.charAt(i)
    i += 1
  hash

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] = Run(input).run()

private final class Run(input: Input):
  private val random = Mulberry32(input.seed)
  private val content = Mulberry32(input.seed + input.salt)
  private val columns = js.Math.ceil(js.Math.sqrt(input.nodes)).toInt
  private val initialNodes = js.Array[Node]()
  private val initialEdges = js.Array[Edge]()
  private var nodeCount = 0
  private var edgeCount = 0
  private val stores = Stores(Transform(0, 0, 1), input.width, input.height)
  private val handle = AppHandle(null)

  private def makeNode(i: Int): Node =
    val width = 100.0 + content.below(80)
    val height = 36.0 + content.below(20)
    val x = (i % columns) * 220.0 + content.below(40)
    val y = (i / columns) * 130.0 + content.below(40)
    Node(
      nodeId = s"n$i", position = XYPosition(x, y), data = NodeData(s"Node $i"), width = width, height = height,
      handles = js.Array(
        NodeHandle(js.undefined, HandleType.Target, Position.Top, width / 2 - 3, -3, 6, 6),
        NodeHandle(js.undefined, HandleType.Source, Position.Bottom, width / 2 - 3, height - 3, 6, 6)
      )
    )

  private def makeEdge(i: Int, source: String, target: String): Edge = Edge(s"e$i", source, target)

  private def build(): Unit =
    for i <- 0 until input.nodes do initialNodes.push(makeNode(i))
    for i <- 1 until input.nodes do
      initialEdges.push(makeEdge(initialEdges.length, s"n${math.max(0, i - 1 - random.below(columns + 1))}", s"n$i"))
      if random.below(100) < input.extraEdges then
        initialEdges.push(makeEdge(initialEdges.length, s"n${random.below(i)}", s"n$i"))
    nodeCount = initialNodes.length
    edgeCount = initialEdges.length

  def run(): js.Array[js.Any] =
    build()
    val host = Document.createElement("div")
    Document.body.appendChild(host)
    val root = ReactDOMClient.createRoot(host)
    try
      ReactDOM.flushSync(() => root.render(jsx(App, literal(
        initialNodes = initialNodes, initialEdges = initialEdges, handle = handle.asInstanceOf[js.Any],
        stores = stores.asInstanceOf[js.Any], onlyRenderVisibleElements = input.visibleOnly))))
      steps(host)
    finally
      ReactDOM.flushSync(() => root.unmount())
      host.remove()

  private def click(element: DomNode): Unit =
    ReactDOM.flushSync(() => element.dispatchEvent(MouseEvent("click", literal(bubbles = true))))

  private def steps(host: DomNode): js.Array[js.Any] =
    val out = js.Array[js.Any]()
    val viewport = host.querySelector(".react-flow__viewport")
    val edgeLayer = viewport.children.item(0)
    val nodeLayer = viewport.children.item(1)
    var hash = 0

    def look(op: String): Unit =
      val nodeTotal = nodeLayer.childElementCount
      val edgeTotal = edgeLayer.childElementCount
      if nodeTotal > 0 then hash = hashString(hash, nodeLayer.children.item(random.below(nodeTotal)).style.transform)
      if edgeTotal > 0 then
        hash = hashString(hash, edgeLayer.children.item(random.below(edgeTotal)).querySelector("path").getAttribute("d"))
      val nodes = stores.nodesStore.getState
      val edges = stores.edgesStore.getState
      out.push(js.Array[js.Any](op, nodes.nodes.length, nodes.nodeLookup.size, edges.edges.length,
        edges.connectionLookup.size, nodeTotal, edgeTotal, viewport.style.transform, hash))
      if input.detail then out.push(host.innerHTML)

    look("mount")
    for step <- 0 until input.steps do
      val op = input.script(step % input.script.length)
      op match
        case "drag"   => drag(nodeLayer)
        case "select" =>
          if nodeLayer.childElementCount > 0 then
            click(nodeLayer.children.item(random.below(nodeLayer.childElementCount)))
        case "edge" =>
          if edgeLayer.childElementCount > 0 then
            click(edgeLayer.children.item(random.below(edgeLayer.childElementCount)).querySelector(".react-flow__edge-interaction"))
        case "pan"    => pan()
        case "zoom"   => zoom()
        case "label"  => label()
        case "add"    => add()
        case "remove" => remove()
      look(op)
    out

  /** The selected nodes, or a random visible one, follow the pointer. */
  private def drag(nodeLayer: DomNode): Unit =
    val nodeLookup = stores.nodesStore.getState.nodeLookup
    val items = StringMap[DragItem]()
    nodeLookup.forEach((node, _) => if node.selected.getOrElse(false) then items.set(node.id, DragItem(node.position)))
    if items.size == 0 && nodeLayer.childElementCount > 0 then
      val id = nodeLayer.children.item(random.below(nodeLayer.childElementCount)).getAttribute("data-id")
      items.set(id, DragItem(nodeLookup.get(id).get.position))
    for tick <- input.ticks to 0 by -1 do
      val dx = random.below(21) - 8
      val dy = random.below(17) - 6
      items.forEach((item, id) => items.set(id, DragItem(XYPosition(item.position.x + dx, item.position.y + dy))))
      ReactDOM.flushSync(() => stores.updateNodePositions(items, tick > 0))

  private def pan(): Unit =
    val viewportStore = stores.viewportStore
    for _ <- 0 until input.ticks do
      val transform = viewportStore.getState.transform
      val x = transform.x - random.below(60) + 20
      val y = transform.y - random.below(40) + 12
      val next = Transform(x, y, transform.zoom)
      ReactDOM.flushSync(() => viewportStore.setState(viewportStore.getState.copy(transform = next)))

  private def zoom(): Unit =
    val viewportStore = stores.viewportStore
    val zoom = js.Array(0.5, 0.75, 1.0, 1.25)(random.below(4))
    val span = columns * 130 * zoom
    ReactDOM.flushSync { () =>
      val x = -random.below(span).toDouble
      val y = -random.below(span).toDouble
      viewportStore.setState(viewportStore.getState.copy(transform = Transform(x, y, zoom)))
    }

  private def label(): Unit =
    val changes = js.Array[DataChange]()
    val nodes = handle.current.nodes
    if nodes.length > 0 then
      for _ <- 0 until 5 do
        val id = nodes(random.below(nodes.length)).id
        changes.push(DataChange(id, NodeData(s"Renamed $id ${content.below(1000)}")))
    ReactDOM.flushSync(() => handle.current.setNodes(current => NodeChangeset(changes).applyTo(current)))

  private def add(): Unit =
    val nodes = handle.current.nodes
    val added = js.Array[AddChange[Node]]()
    val edges = js.Array[Edge]()
    for _ <- 0 until 5 do
      val node = makeNode(nodeCount)
      nodeCount += 1
      val source = if nodes.length > 0 then nodes(random.below(nodes.length)).id else node.id
      added.push(AddChange(node.id, node))
      edges.push(makeEdge(edgeCount, source, node.id))
      edgeCount += 1
    ReactDOM.flushSync { () =>
      handle.current.setNodes(current => NodeChangeset(added).applyTo(current))
      handle.current.setEdges(current => current.concat(edges))
    }

  private def remove(): Unit =
    val nodes = handle.current.nodes
    if nodes.length > 1 then
      val id = nodes(random.below(nodes.length)).id
      ReactDOM.flushSync { () =>
        handle.current.setNodes(current => NodeChangeset(js.Array(RemoveChange(id))).applyTo(current))
        handle.current.setEdges(current => current.filter(edge => edge.source != id && edge.target != id))
      }
