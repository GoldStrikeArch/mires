// The application of program.mjs: random tiles in a controlled GridLayout.

internal data class TileData(
    val id: String, val title: String, val text: String, val color: String, val grid: DataGrid? = null,
)

/** What the rows report: tile renders, styled items, layout changes and gesture events. */
internal class Log {
    var tiles = 0
    var styled = 0
    var changes = 0
    var events = 0
}

internal class Setup(
    val tiles: List<TileData>,
    val layout: Layout,
    val cols: Int,
    val width: Double,
    val compactor: Compactor?,
    val constraints: List<Constraint>,
    val log: Log,
    val autoSize: Boolean,
    val style: Style,
    val grid: GridConfig,
    val drag: DragConfig,
    val resize: ResizeConfig,
    val strategy: PositionStrategy,
    val handlers: GridHandlers,
)

/** The state of the latest render, for the user that the program plays. */
internal class AppState(
    val tiles: State<List<TileData>>,
    val layout: State<Layout>,
    val cols: State<Int>,
    val width: State<Double>,
    val compactor: State<Compactor?>,
)

internal class Holder<T : Any> {
    lateinit var current: T
}

private external interface TileProps {
    var tile: TileData
    var log: Log
}

private val Tile: (TileProps) -> Any? = { p ->
    p.log.tiles++
    jsxs(Fragment, props<Html> {
        children = arrayOf(
            jsx("h3", props<Html> { children = p.tile.title }),
            jsx("p", props<Html> { children = p.tile.text }),
        )
    })
}

internal external interface DashboardProps {
    var setup: Setup
    var app: Holder<AppState>
}

internal val Dashboard: (DashboardProps) -> Any? = { p ->
    val setup = p.setup
    val log = setup.log
    val tiles = useValue { setup.tiles }
    val layout = useValue { setup.layout }
    val cols = useValue { setup.cols }
    val width = useValue { setup.width }
    val compactor = useValue { setup.compactor }
    p.app.current = AppState(tiles, layout, cols, width, compactor)
    val gridConfig = useMemo({ setup.grid.copy(cols = cols.value.toDouble()) }, arrayOf(setup, cols.value))
    val onLayoutChange = useCallback({ next: Layout ->
        log.changes++
        layout.update { next }
    }, arrayOf(log))
    val children = useMemo({
        tiles.value.map { tile ->
            jsx("div", props<Html> {
                className = "tile"
                style = props { backgroundColor = tile.color }
                asDynamic()["data-grid"] = tile.grid?.toProp()
                children = jsx(Tile, props<TileProps> {
                    this.tile = tile
                    this.log = log
                })
            }, tile.id)
        }.toTypedArray()
    }, arrayOf(tiles.value, log))
    jsx(GridLayout, props<GridLayoutProps> {
        className = "dashboard"
        style = setup.style
        this.width = width.value
        autoSize = setup.autoSize
        this.layout = layout.value
        this.gridConfig = gridConfig
        this.compactor = compactor.value
        dragConfig = setup.drag
        resizeConfig = setup.resize
        strategy = setup.strategy
        constraints = setup.constraints
        this.onLayoutChange = onLayoutChange
        handlers = setup.handlers
        this.children = children
    })
}

internal external interface PulseProps {
    var pulse: Holder<() -> Unit>
}

/** An update that takes the ones waiting from passive effects along. */
internal val Pulse: (PulseProps) -> Any? = { p ->
    val (_, setCount) = useValue { 0 }
    p.pulse.current = { setCount { it + 1 } }
    null
}
