// react/utils: comparing layouts and keeping one in step with the grid's children.

private fun isSameNumber(a: Double, b: Double) = a == b || a.isNaN() && b.isNaN()

private fun isSameItem(a: LayoutItem, b: LayoutItem, ignoreMoved: Boolean): Boolean = a === b ||
    a.i == b.i && isSameNumber(a.x, b.x) && isSameNumber(a.y, b.y) && isSameNumber(a.w, b.w) && isSameNumber(a.h, b.h) &&
    a.limits == b.limits && (ignoreMoved || a.moved == b.moved) && a.isStatic == b.isStatic &&
    a.isDraggable == b.isDraggable && a.isResizable == b.isResizable && a.resizeHandles == b.resizeHandles &&
    a.constraints === b.constraints && a.isBounded == b.isBounded

private inline fun <T> pairwise(a: List<T>, b: List<T>, isSame: (T, T) -> Boolean): Boolean {
    if (a === b) return true
    if (a.size != b.size) return false
    for (n in a.indices) if (!isSame(a[n], b[n])) return false
    return true
}

internal fun isEqualLayout(a: Layout, b: Layout) = pairwise(a, b) { x, y -> isSameItem(x, y, ignoreMoved = false) }
internal fun isSameLayout(a: Layout, b: Layout) = pairwise(a, b) { x, y -> isSameItem(x, y, ignoreMoved = true) }
internal fun isSamePositions(a: Layout, b: Layout) = pairwise(a, b) { x, y ->
    x.i == y.i && x.x == y.x && x.y == y.y && x.w == y.w && x.h == y.h && x.moved == y.moved && x.isStatic == y.isStatic
}

internal fun isSameChildren(a: Any?, b: Any?): Boolean =
    pairwise(Children.toArray(a).asList(), Children.toArray(b).asList()) { x, y ->
        x.unsafeCast<ReactElement>().key == y.unsafeCast<ReactElement>().key
    }

internal fun indexById(layout: Layout): Map<String, LayoutItem> {
    val map = HashMap<String, LayoutItem>()
    for (item in layout) if (item.i !in map) map[item.i] = item
    return map
}

private inline fun forEachChild(children: Any?, crossinline visit: (key: String, child: ReactElement) -> Unit) {
    Children.forEach(children) { child ->
        if (isValidElement(child)) {
            val element = child.unsafeCast<ReactElement>()
            element.key?.let { visit(it, element) }
        }
    }
}

/**
 * The items of `initial` in the order of the children. A child without one is placed by its
 * `data-grid`, or below the others.
 */
internal fun synchronize(initial: Layout, children: Any?, cols: Double, maxRows: Double, compactor: Compactor): Layout {
    val existing = indexById(initial)
    val layout = ArrayList<LayoutItem>()
    forEachChild(children) { i, child ->
        val found = existing[i]
        val grid = child.dataGrid
        layout.add(
            when {
                found != null -> found.copy()
                grid != null -> boundLayout(listOf(LayoutItem(i, grid.x, grid.y, grid.w, grid.h, grid.limits)), cols, maxRows)[0]
                else -> LayoutItem(i, 0.0, bottom(layout), 1.0, 1.0)
            }
        )
    }
    return compactor.compact(correctBounds(layout, cols), cols)
}

/** The current layout within new bounds, with the size limits its items were authored with. */
internal fun rebound(state: Layout, authored: Layout, children: Any?, cols: Double, maxRows: Double): Layout {
    val fromProps = indexById(authored)
    val fromChildren = HashMap<String, DataGrid>()
    forEachChild(children) { key, child -> child.dataGrid?.let { fromChildren[key] = it } }
    val unbounded = state.map { item ->
        val limits = fromProps[item.i]?.limits ?: fromChildren[item.i]?.limits
        if (limits == null) item else item.copy(limits = limits)
    }
    return boundLayout(unbounded, cols, maxRows)
}
