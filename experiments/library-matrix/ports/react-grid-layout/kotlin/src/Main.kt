// The user of program.mjs: random drags, resizes and edits through DOM events.
@file:OptIn(ExperimentalJsExport::class)

external interface Input {
    val seed: Int
    val salt: Int
    val tiles: Int
    val columns: Array<Int>
    val width: Int
    val rowHeight: Double
    val margin: Array<Double>
    val padding: Array<Double>?
    val height: Int?
    val compactors: Array<String>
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
    val script: Array<String>
    val stride: Int
    val detail: Boolean
}

private val Keys = arrayOf("ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp")
private val AllHandles = listOf(Handle.SE, Handle.SW, Handle.NE, Handle.NW, Handle.S, Handle.N, Handle.E, Handle.W)

private fun compactorNamed(name: String): Compactor? {
    if (name == "default") return null
    val type = when (name.substringBefore('-')) {
        "vertical" -> CompactType.Vertical
        "horizontal" -> CompactType.Horizontal
        else -> CompactType.Free
    }
    return compactorOf(type, name.endsWith("-overlap"), name.endsWith("-fixed"))
}

private fun constraintsNamed(name: String, step: Double): List<Constraint> = when (name) {
    "snap" -> DefaultConstraints + SnapToGrid(step, 1.0)
    "aspect" -> listOf(GridBounds, MinMaxSize, AspectRatio(4.0 / 3))
    "container" -> listOf(ContainerBounds, MinMaxSize)
    else -> DefaultConstraints
}

/** Counts how often an item is styled: once per item render and once per painted pointer move. */
private fun countingStrategy(name: String, log: Log): PositionStrategy {
    val base = when (name) {
        "absolute" -> AbsoluteStrategy
        "scaled" -> scaledStrategy(0.5)
        else -> TransformStrategy
    }
    return PositionStrategy(base.type, base.scale, base.calcDragPosition) { rect ->
        log.styled++
        base.calcStyle(rect)
    }
}

private fun Array<Double>.toSpacing() = Spacing(this[0], this[1])

private class Session(private val input: Input, constraints: List<Constraint>) {
    private val random = Mulberry32(input.seed)
    private val generator = Generator(input)
    private val hash = Hash()
    private val log = Log()
    private var nextTile = input.tiles
    private var cols = input.columns[0]
    private var mode = 0
    private val out = ArrayList<Any>()
    private val app = Holder<AppState>()
    private val pulse = Holder<() -> Unit>()
    private val host = document.createElement("div")
    private val setup = setupOf(constraints)

    private fun listen(kind: Int): GridGestureHandler = { layout, before, after, placeholder, _ ->
        log.events++
        hash.add(kind)
        hash.add(layout.size)
        hash.add(before)
        hash.add(after)
        hash.add(placeholder)
    }

    private fun setupOf(constraints: List<Constraint>): Setup {
        val tiles = List(input.tiles, generator::tile)
        return Setup(
            tiles = tiles,
            layout = generator.layout(tiles, cols),
            cols = cols,
            width = input.width.toDouble(),
            compactor = compactorNamed(input.compactors[0]),
            constraints = constraints,
            log = log,
            autoSize = input.height == null,
            style = props {
                position = "relative"
                input.height?.let { height = "${it}px" }
            },
            grid = GridConfig(
                rowHeight = input.rowHeight,
                margin = input.margin.toSpacing(),
                containerPadding = input.padding?.toSpacing(),
                direction = if (input.rtl) Direction.Rtl else Direction.Ltr,
            ),
            drag = DragConfig(bounded = input.bounded),
            resize = ResizeConfig(handles = AllHandles.take(input.handles)),
            strategy = countingStrategy(input.strategy, log),
            handlers = GridHandlers(listen(1), listen(2), listen(3), listen(4), listen(5), listen(6)),
        )
    }

    fun run(): Array<Any> {
        val overflow = if (input.scroll) "auto" else "visible"
        val scale = if (input.strategy == "scaled") "; transform: scale(0.5); transform-origin: 0px 0px" else ""
        host.style.cssText = "position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: $overflow$scale"
        document.body.appendChild(host)
        val root = createRoot(host)
        try {
            flushSync {
                root.render(jsxs(Fragment, props<Html> {
                    children = arrayOf(
                        jsx(Dashboard, props<DashboardProps> {
                            this.setup = this@Session.setup
                            this.app = this@Session.app
                        }),
                        jsx(Pulse, props<PulseProps> { this.pulse = this@Session.pulse }),
                    )
                }))
            }
            settle()
            look("mount")
            repeat(input.steps) { n ->
                val op = input.script[n % input.script.size]
                step(op)
                look(op)
            }
        } finally {
            flushSync { root.unmount() }
            host.remove()
        }
        return out.toTypedArray()
    }

    private val grid get() = host.firstElementChild
    private fun settle() = repeat(2) { flushSync { pulse.current() } }

    private fun edit(change: () -> Unit) {
        flushSync(change)
        settle()
    }

    private fun look(op: String) {
        val layout = app.current.layout.value
        hash.add(layout)
        val items = grid.children
        for (n in 0 until items.length step input.stride) hash.add(items.item(n).style.cssText)
        out.add(arrayOf<Any>(
            op, app.current.tiles.value.size, layout.size, items.length, grid.style.height, log.tiles, log.styled,
            log.changes, log.events, hash.value,
        ))
        if (input.detail) out.add(host.innerHTML)
    }

    private fun send(target: Node, type: String, x: Double, y: Double) = flushSync {
        target.dispatchEvent(MouseEvent(type, props {
            bubbles = true
            cancelable = true
            button = 0
            clientX = x
            clientY = y
        }).unsafeCast<DomEvent>())
    }

    /** Presses at a point of `target`, moves the pointer in one general direction and releases it. */
    private fun gesture(tile: Node, target: Node, across: Double, down: Double) {
        val rect = target.getBoundingClientRect()
        var x = JsMath.round(rect.left + rect.width * across)
        var y = JsMath.round(rect.top + rect.height * down)
        val velocityX = random.below(2 * input.reach + 1) - input.reach
        val velocityY = random.below(2 * input.reach + 1) - input.reach
        send(target, "mousedown", x, y)
        repeat(input.ticks) {
            x += velocityX + random.below(9) - 4
            y += velocityY + random.below(9) - 4
            send(target, "mousemove", x, y)
            hash.add(tile.style.cssText)
            hash.add(grid.lastElementChild.style.cssText)
        }
        send(target, "mouseup", x, y)
        settle()
    }

    private fun randomTile(): Node = grid.children.let { it.item(random.below(it.length)) }

    private fun randomHandle(tile: Node): Node? {
        val handles = tile.querySelectorAll(".react-resizable-handle")
        return if (handles.length == 0) null else handles.item(random.below(handles.length))
    }

    private fun step(op: String) {
        val state = app.current
        val hasTiles = state.tiles.value.isNotEmpty()
        when (op) {
            "drag" -> if (hasTiles) {
                val tile = randomTile()
                gesture(tile, tile.firstElementChild, random.next(), random.next())
            }
            "resize" -> if (hasTiles) {
                val tile = randomTile()
                randomHandle(tile)?.let { gesture(tile, it, 0.5, 0.5) }
            }
            "key" -> if (hasTiles) press()
            "add" -> add(state)
            "remove" -> if (hasTiles) {
                val (tiles, setTiles) = state.tiles
                val id = tiles[random.below(tiles.size)].id
                edit { setTiles { current -> current.filter { it.id != id } } }
            }
            "rename" -> if (hasTiles) {
                val (tiles, setTiles) = state.tiles
                val id = tiles[random.below(tiles.size)].id
                val text = generator.value()
                edit { setTiles { current -> current.map { if (it.id == id) it.copy(text = text) else it } } }
            }
            "static" -> {
                val (layout, setLayout) = state.layout
                if (layout.isEmpty()) return
                val i = layout[random.below(layout.size)].i
                edit { setLayout { current -> current.map { if (it.i == i) it.copy(isStatic = !it.isStatic) else it } } }
            }
            "load" -> edit {
                val layout = generator.layout(state.tiles.value, cols)
                state.layout.update { layout }
            }
            "cols" -> {
                cols = input.columns[random.below(input.columns.size)]
                edit { state.cols.update { cols } }
            }
            "width" -> {
                val width = (input.width - 40 * random.below(6)).toDouble()
                edit { state.width.update { width } }
            }
            "compactor" -> {
                mode = (mode + 1) % input.compactors.size
                val compactor = compactorNamed(input.compactors[mode])
                edit { state.compactor.update { compactor } }
            }
        }
    }

    private fun press() {
        val handle = randomHandle(randomTile()) ?: return
        val pressed = Keys[random.below(Keys.size)]
        edit {
            handle.dispatchEvent(KeyboardEvent("keydown", props {
                bubbles = true
                cancelable = true
                key = pressed
            }).unsafeCast<DomEvent>())
        }
    }

    private fun add(state: AppState) {
        var tile = generator.tile(nextTile++)
        val kind = random.below(3)
        if (kind == 1) {
            val item = generator.item(tile.id, cols, rowsFor(state.tiles.value.size, cols))
            val limits = Limits(minW = 1.0, maxW = 6.0, maxH = 4.0)
            tile = tile.copy(grid = DataGrid(item.x, item.y, item.w, item.h, limits))
        }
        val (_, setTiles) = state.tiles
        val (_, setLayout) = state.layout
        edit {
            setTiles { it + tile }
            if (kind == 2) {
                setLayout { it + generator.item(tile.id, cols, 1).copy(x = 0.0, y = Double.POSITIVE_INFINITY) }
            }
        }
    }
}

@JsExport
fun run(input: Input): Array<Any> {
    val constraints = try {
        constraintsNamed(input.constraints, input.step)
    } catch (error: IllegalArgumentException) {
        return arrayOf(arrayOf("error", error.message))
    }
    return Session(input, constraints).run()
}
