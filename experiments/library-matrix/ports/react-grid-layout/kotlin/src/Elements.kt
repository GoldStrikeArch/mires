// The props of the host elements and of the grid's children.

internal external interface ChildProps {
    val className: String?
    val style: Style?
    val children: Any?
}

/** The `data-grid` prop is a JS object, as an application would write it. */
internal external interface DataGridProp {
    var x: Double
    var y: Double
    var w: Double
    var h: Double
    var minW: Double?
    var maxW: Double?
    var minH: Double?
    var maxH: Double?
}

internal fun DataGrid.toProp(): DataGridProp {
    val grid = this
    return props {
        x = grid.x
        y = grid.y
        w = grid.w
        h = grid.h
        minW = grid.limits.minW
        maxW = grid.limits.maxW
        minH = grid.limits.minH
        maxH = grid.limits.maxH
    }
}

internal val ReactElement.dataGrid: DataGrid?
    get() = props.asDynamic()["data-grid"].unsafeCast<DataGridProp?>()?.let {
        DataGrid(it.x, it.y, it.w, it.h, Limits(it.minW, it.maxW, it.minH, it.maxH))
    }

internal external interface Html {
    var dir: String?
    var ref: Ref<Node?>
    var className: String
    var style: Style
    var tabIndex: Int
    var role: String
    var onMouseDown: ((DomEvent) -> Unit)?
    var onMouseUp: ((DomEvent) -> Unit)?
    var onKeyDown: (DomEvent) -> Unit
    var children: Any?
}

internal fun classes(vararg names: String?): String = names.filter { !it.isNullOrEmpty() }.joinToString(" ")
