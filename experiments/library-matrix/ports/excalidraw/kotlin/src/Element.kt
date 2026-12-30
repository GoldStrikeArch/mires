// Elements, and the two ways to change one: in place, and as a new version.

package excalidraw

enum class Kind { RECTANGLE, DIAMOND, ELLIPSE, LINE, ARROW, FREEDRAW, SELECTION }

enum class StrokeStyle { SOLID, DASHED, DOTTED }

/** The package's roundness types; [SHARP] is its null. */
enum class Roundness(val code: Int) { SHARP(0), PROPORTIONAL(2), ADAPTIVE(3) }

/** Elements by id, in the order of insertion. */
typealias ElementMap = LinkedHashMap<String, Element>

/**
 * An element that the scene, its maps and a gesture share. A gesture changes geometry in place, and a
 * reordering the index; any other change makes a new element. Elements are compared with `===`.
 */
data class Element(
    val id: String,
    val kind: Kind,
    var x: Double,
    var y: Double,
    var width: Double,
    var height: Double,
    var angle: Double = 0.0,
    val strokeColor: String = "#1e1e1e",
    val backgroundColor: String = "transparent",
    val fillStyle: String = "solid",
    val strokeWidth: Int = 2,
    val strokeStyle: StrokeStyle = StrokeStyle.SOLID,
    val roughness: Int = 1,
    val opacity: Int = 100,
    val roundness: Roundness = Roundness.SHARP,
    val groupIds: List<String> = emptyList(),
    var index: String? = null,
    val seed: Int = Nonces.next(),
    var version: Int = 1,
    var versionNonce: Int = 0,
    val isDeleted: Boolean = false,
    /** Relative to the position; empty for boxes. */
    var points: List<Point> = emptyList(),
) {
    val position get() = Point(x, y)
    val isLinear get() = kind == Kind.LINE || kind == Kind.ARROW
    val hasPoints get() = isLinear || kind == Kind.FREEDRAW

    val isTransparent
        get() = when (backgroundColor.length) {
            5 -> backgroundColor.endsWith("0")
            9 -> backgroundColor.endsWith("00")
            else -> backgroundColor == "transparent"
        }

    /** A copy that shares no list with the element. */
    fun deepCopy() = copy(groupIds = groupIds.toList(), points = points.map { it.copy() })

    /**
     * `mutateElement`: changes the element itself, and its version if anything is different. Only
     * gestures and the order use it, and they change nothing but geometry and the index.
     */
    fun mutate(update: Update) {
        val size = update.points?.let(::sizeOf)
        var isChanged = false
        fun set(value: Double?, current: Double, assign: (Double) -> Unit) {
            if (value != null && value != current) {
                assign(value)
                isChanged = true
            }
        }
        set(update.x, x) { x = it }
        set(update.y, y) { y = it }
        set(update.width ?: size?.first, width) { width = it }
        set(update.height ?: size?.second, height) { height = it }
        set(update.angle, angle) { angle = it }
        if (update.points != null && !samePoints(points, update.points)) {
            points = update.points
            isChanged = true
        }
        if (update.index != null && update.index != index) {
            index = update.index
            isChanged = true
        }
        if (isChanged) {
            version++
            versionNonce = Nonces.next()
        }
    }

    /** `newElementWith`: a new version of the element, or the element itself without a change. */
    fun with(update: Update): Element =
        if (!update.changes(this)) this
        else copy(
            x = update.x ?: x,
            y = update.y ?: y,
            width = update.width ?: width,
            height = update.height ?: height,
            angle = update.angle ?: angle,
            points = update.points ?: points,
            backgroundColor = update.backgroundColor ?: backgroundColor,
            strokeWidth = update.strokeWidth ?: strokeWidth,
            roundness = update.roundness ?: roundness,
            groupIds = update.groupIds ?: groupIds,
            index = update.index ?: index,
            isDeleted = update.isDeleted ?: isDeleted,
            version = update.version ?: (version + 1),
            versionNonce = update.versionNonce ?: Nonces.next(),
        )
}

/** Some properties of an element: a change to it, or one side of a delta. `null` leaves one out. */
data class Update(
    val x: Double? = null,
    val y: Double? = null,
    val width: Double? = null,
    val height: Double? = null,
    val angle: Double? = null,
    val points: List<Point>? = null,
    val backgroundColor: String? = null,
    val strokeWidth: Int? = null,
    val roundness: Roundness? = null,
    val groupIds: List<String>? = null,
    val index: String? = null,
    val isDeleted: Boolean? = null,
    val version: Int? = null,
    val versionNonce: Int? = null,
) {
    /** Lists and a roundness count as a change even when they are equal, as objects do in the package. */
    fun changes(element: Element): Boolean =
        (x != null && x != element.x) ||
            (y != null && y != element.y) ||
            (width != null && width != element.width) ||
            (height != null && height != element.height) ||
            (angle != null && angle != element.angle) ||
            points != null ||
            (backgroundColor != null && backgroundColor != element.backgroundColor) ||
            (strokeWidth != null && strokeWidth != element.strokeWidth) ||
            (roundness != null && (roundness != Roundness.SHARP || element.roundness != Roundness.SHARP)) ||
            groupIds != null ||
            (index != null && index != element.index) ||
            (isDeleted != null && isDeleted != element.isDeleted) ||
            (version != null && version != element.version) ||
            (versionNonce != null && versionNonce != element.versionNonce)
}

/** Like the package, never looks at the first point. */
private fun samePoints(a: List<Point>, b: List<Point>): Boolean =
    a.size == b.size && (a.lastIndex downTo 1).all { i -> a[i].isSame(b[i]) }

/** The width and the height of the box around the points. */
fun sizeOf(points: List<Point>): Pair<Double, Double> {
    val bounds = Bounds.of(points)
    return Pair(bounds.width, bounds.height)
}

fun toMap(elements: Iterable<Element>): ElementMap = elements.associateByTo(LinkedHashMap()) { it.id }
