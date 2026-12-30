// One side of a delta: some properties of an element. The package loops over the keys of an object.

package excalidraw

/** All properties of an element. */
fun everythingOf(element: Element) = Update(
    x = element.x,
    y = element.y,
    width = element.width,
    height = element.height,
    angle = element.angle,
    points = element.points,
    backgroundColor = element.backgroundColor,
    strokeWidth = element.strokeWidth,
    roundness = element.roundness,
    groupIds = element.groupIds,
    index = element.index,
    isDeleted = element.isDeleted,
    version = element.version,
    versionNonce = element.versionNonce,
)

/** The properties of [element] that are different in [other]. */
fun differences(element: Element, other: Element) = Update(
    x = element.x.takeIf { it != other.x },
    y = element.y.takeIf { it != other.y },
    width = element.width.takeIf { it != other.width },
    height = element.height.takeIf { it != other.height },
    angle = element.angle.takeIf { it != other.angle },
    points = element.points.takeIf { !equalPoints(it, other.points) },
    backgroundColor = element.backgroundColor.takeIf { it != other.backgroundColor },
    strokeWidth = element.strokeWidth.takeIf { it != other.strokeWidth },
    roundness = element.roundness.takeIf { it != other.roundness },
    groupIds = element.groupIds.takeIf { it != other.groupIds },
    index = element.index.takeIf { it != other.index },
    isDeleted = element.isDeleted.takeIf { it != other.isDeleted },
    version = element.version.takeIf { it != other.version },
    versionNonce = element.versionNonce.takeIf { it != other.versionNonce },
)

/** The same properties as this side has, with the values of [element]. */
fun Update.refresh(element: Element) = Update(
    x = x?.let { element.x },
    y = y?.let { element.y },
    width = width?.let { element.width },
    height = height?.let { element.height },
    angle = angle?.let { element.angle },
    points = points?.let { element.points },
    backgroundColor = backgroundColor?.let { element.backgroundColor },
    strokeWidth = strokeWidth?.let { element.strokeWidth },
    roundness = roundness?.let { element.roundness },
    groupIds = groupIds?.let { element.groupIds },
    index = index?.let { element.index },
    isDeleted = isDeleted?.let { element.isDeleted },
    version = version?.let { element.version },
    versionNonce = versionNonce?.let { element.versionNonce },
)

/** Does any property that both sides have differ? */
fun isInnerDifferent(a: Update, b: Update): Boolean =
    differs(a.x, b.x) ||
        differs(a.y, b.y) ||
        differs(a.width, b.width) ||
        differs(a.height, b.height) ||
        differs(a.angle, b.angle) ||
        (a.points != null && b.points != null && !equalPoints(a.points, b.points)) ||
        differs(a.backgroundColor, b.backgroundColor) ||
        differs(a.strokeWidth, b.strokeWidth) ||
        differs(a.roundness, b.roundness) ||
        differs(a.groupIds, b.groupIds) ||
        differs(a.index, b.index) ||
        differs(a.isDeleted, b.isDeleted) ||
        differs(a.version, b.version) ||
        differs(a.versionNonce, b.versionNonce)

private fun <T : Any> differs(a: T?, b: T?) = a != null && b != null && a != b

// The generic `!=` would tell 0 from -0.
private fun differs(a: Double?, b: Double?) = a != null && b != null && a != b

private fun equalPoints(a: List<Point>, b: List<Point>) = a.size == b.size && a.indices.all { a[it].isSame(b[it]) }
