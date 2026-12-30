// The application of program.mjs: random tiles in a controlled GridLayout.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

import JsxRuntime.{Fragment, jsx, jsxs}

final case class TileData(id: String, title: String, text: String, color: String, grid: js.UndefOr[DataGrid] = js.undefined)
type Tiles = js.Array[TileData]

/** What the rows report: tile renders, styled items, layout changes and gesture events. */
final class Log:
  var tiles = 0
  var styled = 0
  var changes = 0
  var events = 0

final class Setup(
    val tiles: Tiles,
    val layout: Layout,
    val cols: Int,
    val width: Double,
    val compactor: Option[Compactor],
    val constraints: js.Array[Constraint],
    val log: Log,
    val autoSize: Boolean,
    val style: Style,
    val grid: GridConfig,
    val drag: DragConfig,
    val resize: ResizeConfig,
    val strategy: PositionStrategy,
    val handlers: GridHandlers)

/** The state of the latest render, for the user that the program plays. */
final class AppState(
    val tiles: Tiles,
    val layout: Layout,
    val setTiles: SetState[Tiles],
    val setLayout: SetState[Layout],
    val setCols: SetState[Int],
    val setWidth: SetState[Double],
    val setCompactor: SetState[Option[Compactor]])

final class Holder[A](var current: A)

private trait TileProps extends js.Object:
  val tile: TileData
  val log: Log

private val Tile: Component[TileProps] = props =>
  props.log.tiles += 1
  jsxs(Fragment, literal(children = js.Array(
    jsx("h3", literal(children = props.tile.title)),
    jsx("p", literal(children = props.tile.text))
  )))

trait DashboardProps extends js.Object:
  val setup: Setup
  val app: Holder[Option[AppState]]

val Dashboard: Component[DashboardProps] = props =>
  import props.setup
  import setup.log
  val js.Tuple2(tiles, setTiles) = React.useState(() => setup.tiles): @unchecked
  val js.Tuple2(layout, setLayout) = React.useState(() => setup.layout): @unchecked
  val js.Tuple2(cols, setCols) = React.useState(() => setup.cols): @unchecked
  val js.Tuple2(width, setWidth) = React.useState(() => setup.width): @unchecked
  val js.Tuple2(compactor, setCompactor) = React.useState(() => setup.compactor): @unchecked
  props.app.current = Some(AppState(tiles, layout, setTiles, setLayout, setCols, setWidth, setCompactor))
  val gridConfig = React.useMemo(() => setup.grid.copy(cols = Some(cols)), js.Array(setup, cols))
  val onLayoutChange = React.useCallback[js.Function1[Layout, Unit]](
    next =>
      log.changes += 1
      setLayout(_ => next)
    ,
    js.Array(log)
  )
  val children = React.useMemo(
    () =>
      tiles.map { tile =>
        val props = literal(
          className = "tile", style = literal(backgroundColor = tile.color), `data-grid` = tile.grid,
          children = jsx(Tile, literal(tile = asProp(tile), log = asProp(log))))
        jsx("div", props, tile.id)
      },
    js.Array(tiles, log)
  )
  jsx(GridLayout, literal(
    width = width,
    layout = asProp(layout),
    gridConfig = asProp(gridConfig),
    dragConfig = asProp(setup.drag),
    resizeConfig = asProp(setup.resize),
    strategy = asProp(setup.strategy),
    constraints = setup.constraints,
    compactor = asProp(compactor),
    autoSize = setup.autoSize,
    className = "dashboard",
    style = setup.style,
    onLayoutChange = onLayoutChange,
    handlers = asProp(setup.handlers),
    children = children
  ))

trait PulseProps extends js.Object:
  val pulse: Holder[() => Unit]

/** An update that takes the ones waiting from passive effects along. */
val Pulse: Component[PulseProps] = props =>
  val setCount = React.useState(() => 0)._2
  props.pulse.current = () => setCount(_ + 1)
  null
