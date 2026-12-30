// The random tiles of program.mjs and their geometry.

private val Titles = arrayOf("Revenue", "Größe", "売上", "Traffic 📈", "Обзор", "Errors & <alerts>", "Latency", "Café")

internal class Generator(private val input: Input) {
    private val random = Mulberry32(input.seed + input.salt)
    private fun pick(n: Int): Int = random.below(n)
    fun value(): String = "Value ${pick(1000)}"

    fun tile(n: Int): TileData {
        val title = "${Titles[pick(Titles.size)]} $n"
        val text = value()
        val color = "rgb(${pick(256)}, ${pick(256)}, ${pick(256)})"
        return TileData("${input.prefix}$n", title, text, color)
    }

    fun item(i: String, cols: Int, rows: Int): LayoutItem {
        val w = minOf(cols, 1 + pick(4))
        val x = pick(cols - w + 1).toDouble()
        val y = pick(rows).toDouble()
        val h = 1.0 + pick(3)
        var item = LayoutItem(i, x, y, w.toDouble(), h, isStatic = pick(100) < input.statics)
        if (pick(100) < input.variety) item = varied(item)
        if (input.wild) item = distorted(item, cols)
        if (input.fractions) {
            item.x += pick(4) / 4.0
            item.y += pick(4) / 4.0
            item.h += pick(4) / 4.0
        }
        return item
    }

    private fun varied(item: LayoutItem): LayoutItem = when (pick(8)) {
        0 -> item.copy(limits = Limits(minW = 2.0, maxW = 5.0))
        1 -> item.copy(limits = Limits(minH = 2.0, maxH = 4.0))
        2 -> item.copy(isDraggable = false)
        3 -> item.copy(isResizable = false)
        4 -> item.copy(resizeHandles = listOf(Handle.E, Handle.SW))
        5 -> item.copy(constraints = listOf(SnapToGrid(2.0, 1.0)))
        6 -> item.copy(isBounded = false)
        else -> item.copy(isStatic = true, isDraggable = true)
    }

    private fun distorted(item: LayoutItem, cols: Int): LayoutItem = when (pick(8)) {
        0 -> item.copy(x = -3.0)
        1 -> item.copy(w = cols + 4.0)
        2 -> item.copy(y = Double.POSITIVE_INFINITY)
        3 -> item.copy(h = 0.0)
        4 -> item.copy(x = Double.NaN, w = Double.NEGATIVE_INFINITY)
        5 -> item.copy(limits = item.limits.copy(minW = 6.0, maxW = 3.0))
        6 -> item.copy(y = -2.0, limits = item.limits.copy(maxH = 0.0))
        else -> item
    }

    fun layout(tiles: List<TileData>, cols: Int): Layout = tiles.map { item(it.id, cols, rowsFor(tiles.size, cols)) }
}

/** About as many rows as a full grid of these tiles has. */
internal fun rowsFor(count: Int, cols: Int): Int = 1 + count * 5 / cols
