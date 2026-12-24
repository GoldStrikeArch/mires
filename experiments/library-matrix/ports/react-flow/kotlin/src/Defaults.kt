// In a file of their own: a top-level property adds an initialisation check to every function of its file.

internal class AdoptOptions(
    val nodeOrigin: XYPosition? = null,
    val nodeExtent: CoordinateExtent? = null,
    val elevateNodesOnSelect: Boolean? = null,
    val checkEquality: Boolean? = null,
    val zIndexMode: ZIndexMode? = null,
)

internal class MergedOptions(
    val nodeOrigin: XYPosition, val nodeExtent: CoordinateExtent, val elevateNodesOnSelect: Boolean,
    val checkEquality: Boolean, val zIndexMode: ZIndexMode,
)

internal val infiniteExtent = CoordinateExtent(
    XYPosition(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY),
    XYPosition(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY),
)

internal val defaultOptions = MergedOptions(XYPosition(0.0, 0.0), infiniteExtent, true, true, ZIndexMode.Basic)
