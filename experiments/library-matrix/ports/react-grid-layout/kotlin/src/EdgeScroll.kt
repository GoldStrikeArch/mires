// react/components/edgeScroll: scrolls the ancestors while the pointer stays near their edges.

private const val THRESHOLD = 50
private const val STEP = 12.0

private fun scrolls(overflow: String) = overflow == "auto" || overflow == "scroll"

private fun axisStep(pointer: Double, start: Double, end: Double, scroll: Double, min: Double, max: Double): Double = when {
    pointer < start + THRESHOLD && scroll > min -> -STEP
    pointer > end - THRESHOLD && scroll < max -> STEP
    else -> 0.0
}

internal class EdgeScroll(node: Node) {
    private class Sideways(val element: Node, val isRtl: Boolean)

    private val sideways = ArrayList<Sideways>()
    private val upright = ArrayList<Node>()
    private var frame: Int? = null
    private var lastX = 0.0
    private var lastY = 0.0
    private var isRunning = false
    private val step: () -> Unit = ::scrollOnce

    init {
        for (element in generateSequence(node) { it.parentElement }) {
            val style = getComputedStyle(element)
            if (scrolls(style.overflowX)) sideways.add(Sideways(element, style.direction == "rtl"))
            if (scrolls(style.overflowY)) upright.add(element)
        }
    }

    private fun scrollOnce() {
        val x = sideways.find { it.element.scrollWidth > it.element.clientWidth }
        val y = upright.find { it.scrollHeight > it.clientHeight }
        if (y != null) {
            val rect = y.getBoundingClientRect()
            val dy = axisStep(lastY, rect.top, rect.bottom, y.scrollTop, 0.0, y.scrollHeight - y.clientHeight)
            if (dy != 0.0) y.scrollTop += dy
        }
        if (x != null) {
            val element = x.element
            val rect = element.getBoundingClientRect()
            val range = element.scrollWidth - element.clientWidth
            val low = if (x.isRtl) -range else 0.0
            val high = if (x.isRtl) 0.0 else range
            val dx = axisStep(lastX, rect.left, rect.right, element.scrollLeft, low, high)
            if (dx != 0.0) element.scrollLeft += dx
        }
        if (isRunning) frame = requestAnimationFrame(step)
    }

    fun feed(x: Double, y: Double) {
        lastX = x
        lastY = y
        if (isRunning || sideways.isEmpty() && upright.isEmpty()) return
        isRunning = true
        frame = requestAnimationFrame(step)
    }

    fun stop() {
        isRunning = false
        frame?.let(::cancelAnimationFrame)
        frame = null
    }
}
