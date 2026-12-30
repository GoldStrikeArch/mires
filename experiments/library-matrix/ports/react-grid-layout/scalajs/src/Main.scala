// The user of program.mjs: random drags, resizes and edits through DOM events.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal
import scala.scalajs.js.JSConverters.*
import scala.scalajs.js.annotation.JSExportTopLevel

import JsxRuntime.{Fragment, jsx, jsxs}
import ReactDOM.flushSync

trait Input extends js.Object:
  val seed: Int
  val salt: Int
  val tiles: Int
  val columns: js.Array[Int]
  val width: Int
  val rowHeight: Double
  val margin: js.Array[Double]
  val padding: js.Array[Double] | Null
  val height: Int | Null
  val compactors: js.Array[String]
  val constraints: String
  val step: Double
  val strategy: String
  val rtl: Boolean
  val bounded: Boolean
  val scroll: Boolean
  val handles: Int
  val statics: Int
  val variety: Int
  val wild: Boolean
  val fractions: Boolean
  val prefix: String
  val ticks: Int
  val reach: Int
  val steps: Int
  val script: js.Array[String]
  val stride: Int
  val detail: Boolean

private val Keys = Vector("ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp")
private val AllHandles =
  js.Array(Handle.SE, Handle.SW, Handle.NE, Handle.NW, Handle.S, Handle.N, Handle.E, Handle.W)

private def compactorNamed(name: String): Option[Compactor] = name match
  case "default" => None
  case _ =>
    val kind = name.takeWhile(_ != '-') match
      case "vertical"   => CompactType.Vertical
      case "horizontal" => CompactType.Horizontal
      case _            => CompactType.Free
    Some(Compactors.of(kind, name.endsWith("-overlap"), name.endsWith("-fixed")))

private def constraintsNamed(name: String, step: Double): js.Array[Constraint] = name match
  case "snap"      => Constraint.Default.concat(js.Array(SnapToGrid(step, 1)))
  case "aspect"    => js.Array(GridBounds, MinMaxSize, AspectRatio(4.0 / 3))
  case "container" => js.Array(ContainerBounds, MinMaxSize)
  case _           => Constraint.Default

/** Counts how often an item is styled: once per item render and once per painted pointer move. */
private def countingStrategy(name: String, log: Log): PositionStrategy =
  val base = name match
    case "absolute" => PositionStrategy.Absolute
    case "scaled"   => PositionStrategy.scaled(0.5)
    case _          => PositionStrategy.Transform
  def calcStyle(rect: Rect): Style =
    log.styled += 1
    base.calcStyle(rect)
  PositionStrategy(base.kind, calcStyle, base.scale, base.calcDragPosition)

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] =
  try Session(input, constraintsNamed(input.constraints, input.step)).run()
  catch case error: InvalidStep => js.Array(js.Array("error", error.getMessage))

private final class Session(input: Input, constraints: js.Array[Constraint]):
  private val random = Mulberry32(input.seed)
  private val generator = Generator(input)
  private val hash = Hash()
  private val log = Log()
  private var nextTile = input.tiles
  private var cols = input.columns(0)
  private var mode = 0
  private val out = js.Array[js.Any]()
  private val app = Holder[Option[AppState]](None)
  private val pulse = Holder[() => Unit](() => ())
  private val host = Document.createElement("div")

  private def listen(kind: Int): GridGestureHandler = (layout, before, after, placeholder, _) =>
    log.events += 1
    hash.add(kind)
    hash.add(layout.length)
    for item <- js.Array(before, after) do
      if item.isDefined then hash.addCell(item.get.x, item.get.y, item.get.w, item.get.h) else hash.addNothing()
    if placeholder.isDefined then
      val Placeholder(_, x, y, w, h) = placeholder.get
      hash.addCell(x, y, w, h)
    else hash.addNothing()

  private val setup =
    def spacing(values: js.Array[Double]) = Spacing(values(0), values(1))
    val tiles = (0 until input.tiles).map(generator.tile).toJSArray
    val style = js.Dictionary("position" -> "relative")
    Option(input.height).foreach(height => style("height") = s"${height}px")
    Setup(
      tiles = tiles,
      layout = generator.layout(tiles, cols),
      cols = cols,
      width = input.width,
      compactor = compactorNamed(input.compactors(0)),
      constraints = constraints,
      log = log,
      autoSize = input.height == null,
      style = style,
      grid = GridConfig(
        rowHeight = Some(input.rowHeight),
        margin = Some(spacing(input.margin)),
        containerPadding = Option(input.padding).map(values => spacing(values.nn)),
        direction = Some(if input.rtl then Direction.Rtl else Direction.Ltr)
      ),
      drag = DragConfig(bounded = Some(input.bounded)),
      resize = ResizeConfig(handles = Some(AllHandles.jsSlice(0, input.handles))),
      strategy = countingStrategy(input.strategy, log),
      handlers = GridHandlers(listen(1), listen(2), listen(3), listen(4), listen(5), listen(6))
    )

  def run(): js.Array[js.Any] =
    val overflow = if input.scroll then "auto" else "visible"
    val scale = if input.strategy == "scaled" then "; transform: scale(0.5); transform-origin: 0px 0px" else ""
    host.style.cssText = s"position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: $overflow$scale"
    Document.body.appendChild(host)
    val root = ReactDOMClient.createRoot(host)
    try
      flushSync(() =>
        root.render(jsxs(Fragment, literal(children = js.Array(
          jsx(Dashboard, literal(setup = asProp(setup), app = asProp(app))),
          jsx(Pulse, literal(pulse = asProp(pulse)))
        )))))
      settle()
      look("mount")
      for n <- 0 until input.steps do
        val op = input.script(n % input.script.length)
        step(op)
        look(op)
      out
    finally
      flushSync(() => root.unmount())
      host.remove()

  private def grid: DomNode = host.firstElementChild
  private def settle(): Unit = for _ <- 1 to 2 do flushSync(() => pulse.current())

  private def edit(change: => Unit): Unit =
    flushSync(() => change)
    settle()

  private def look(op: String): Unit =
    val state = app.current.get
    hash.add(state.layout)
    val items = grid.children
    for n <- 0 until items.length by input.stride do hash.add(items.item(n).style.cssText)
    out.push(js.Array[js.Any](
      op, state.tiles.length, state.layout.length, items.length, grid.style.height, log.tiles, log.styled, log.changes,
      log.events, hash.value))
    if input.detail then out.push(host.innerHTML)

  private def send(target: DomNode, kind: String, x: Double, y: Double): Unit = flushSync { () =>
    val init = literal(bubbles = true, cancelable = true, button = 0, clientX = x, clientY = y)
    target.dispatchEvent(MouseEvent(kind, init))
  }

  /** Presses at a point of `target`, moves the pointer in one general direction and releases it. */
  private def gesture(tile: DomNode, target: DomNode, across: Double, down: Double): Unit =
    val rect = target.getBoundingClientRect()
    var x = round(rect.left + rect.width * across)
    var y = round(rect.top + rect.height * down)
    val velocityX = random.below(2 * input.reach + 1) - input.reach
    val velocityY = random.below(2 * input.reach + 1) - input.reach
    send(target, "mousedown", x, y)
    for _ <- 0 until input.ticks do
      x += velocityX + random.below(9) - 4
      y += velocityY + random.below(9) - 4
      send(target, "mousemove", x, y)
      hash.add(tile.style.cssText)
      hash.add(grid.lastElementChild.style.cssText)
    send(target, "mouseup", x, y)
    settle()

  private def randomTile(): DomNode =
    val tiles = grid.children
    tiles.item(random.below(tiles.length))

  private def randomHandle(tile: DomNode): Option[DomNode] =
    val handles = tile.querySelectorAll(".react-resizable-handle")
    Option.when(handles.length > 0)(handles.item(random.below(handles.length)))

  private def step(op: String): Unit =
    val state = app.current.get
    import state.{layout, tiles}
    op match
      case "drag" if tiles.nonEmpty =>
        val tile = randomTile()
        gesture(tile, tile.firstElementChild, random.next(), random.next())
      case "resize" if tiles.nonEmpty =>
        val tile = randomTile()
        randomHandle(tile).foreach(gesture(tile, _, 0.5, 0.5))
      case "key" if tiles.nonEmpty =>
        for handle <- randomHandle(randomTile()) do
          val key = Keys(random.below(Keys.length))
          edit(handle.dispatchEvent(KeyboardEvent("keydown", literal(bubbles = true, cancelable = true, key = key))))
      case "add" => add(state)
      case "remove" if tiles.nonEmpty =>
        val id = tiles(random.below(tiles.length)).id
        edit(state.setTiles(_.filter(_.id != id)))
      case "rename" if tiles.nonEmpty =>
        val id = tiles(random.below(tiles.length)).id
        val text = generator.value()
        edit(state.setTiles(_.map(tile => if tile.id == id then tile.copy(text = text) else tile)))
      case "static" if layout.nonEmpty =>
        val i = layout(random.below(layout.length)).i
        edit(state.setLayout(_.map(item => if item.i == i then item.copy(isStatic = !item.isStatic) else item)))
      case "load" =>
        edit {
          val layout = generator.layout(tiles, cols)
          state.setLayout(_ => layout)
        }
      case "cols" =>
        cols = input.columns(random.below(input.columns.length))
        edit(state.setCols(_ => cols))
      case "width" =>
        val width = input.width - 40 * random.below(6)
        edit(state.setWidth(_ => width))
      case "compactor" =>
        mode = (mode + 1) % input.compactors.length
        val compactor = compactorNamed(input.compactors(mode))
        edit(state.setCompactor(_ => compactor))
      case _ =>

  private def add(state: AppState): Unit =
    val plain = generator.tile(nextTile)
    nextTile += 1
    val kind = random.below(3)
    val tile =
      if kind != 1 then plain
      else
        val item = generator.item(plain.id, cols, Generator.rowsFor(state.tiles.length, cols))
        plain.copy(grid = new DataGrid:
          val x = item.x
          val y = item.y
          val w = item.w
          val h = item.h
          override val minW = 1.0
          override val maxW = 6.0
          override val maxH = 4.0
        )
    edit {
      state.setTiles(_.concat(js.Array(tile)))
      if kind == 2 then
        state.setLayout(_.concat(js.Array(generator.item(tile.id, cols, 1).copy(x = 0, y = Infinity))))
    }
