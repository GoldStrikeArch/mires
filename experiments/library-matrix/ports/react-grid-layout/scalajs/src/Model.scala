// The types of react-grid-layout. Grid units are doubles: `y` may be infinite and authored geometry
// may be fractional.
package gridlayout

import scala.scalajs.js

enum Handle(val code: String, val label: String):
  case N extends Handle("n", "Resize north")
  case S extends Handle("s", "Resize south")
  case E extends Handle("e", "Resize east")
  case W extends Handle("w", "Resize west")
  case NE extends Handle("ne", "Resize northeast")
  case NW extends Handle("nw", "Resize northwest")
  case SE extends Handle("se", "Resize southeast")
  case SW extends Handle("sw", "Resize southwest")

  def isNorth: Boolean = this == N || this == NE || this == NW
  def isSouth: Boolean = this == S || this == SE || this == SW
  def isEast: Boolean = this == E || this == NE || this == SE
  def isWest: Boolean = this == W || this == NW || this == SW

  def mirrored: Handle = this match
    case N  => N
    case S  => S
    case E  => W
    case W  => E
    case NE => NW
    case NW => NE
    case SE => SW
    case SW => SE

final case class Cell(x: Double, y: Double)
final case class GridSize(w: Double, h: Double)

type Limit = js.UndefOr[Double]

/** The size limits of an item, in grid units. */
final case class Limits(
    minW: Limit = js.undefined, maxW: Limit = js.undefined, minH: Limit = js.undefined, maxH: Limit = js.undefined)

/** An item of a layout. Shared and mutable, as in the original: compaction moves the items of its
  * input. Not a case class, because maps tell items apart by identity.
  */
final class LayoutItem(
    val i: String,
    var x: Double,
    var y: Double,
    var w: Double,
    var h: Double,
    val limits: Limits = Limits(),
    var moved: Boolean = false,
    val isStatic: Boolean = false,
    val isDraggable: js.UndefOr[Boolean] = js.undefined,
    val isResizable: js.UndefOr[Boolean] = js.undefined,
    val resizeHandles: js.UndefOr[js.Array[Handle]] = js.undefined,
    val constraints: js.UndefOr[js.Array[Constraint]] = js.undefined,
    val isBounded: js.UndefOr[Boolean] = js.undefined
):
  def copy(
      x: Double = x, y: Double = y, w: Double = w, h: Double = h, limits: Limits = limits, isStatic: Boolean = isStatic,
      isDraggable: js.UndefOr[Boolean] = isDraggable, isResizable: js.UndefOr[Boolean] = isResizable,
      resizeHandles: js.UndefOr[js.Array[Handle]] = resizeHandles,
      constraints: js.UndefOr[js.Array[Constraint]] = constraints, isBounded: js.UndefOr[Boolean] = isBounded
  ): LayoutItem =
    LayoutItem(i, x, y, w, h, limits, moved, isStatic, isDraggable, isResizable, resizeHandles, constraints, isBounded)

  /** Whether nothing can move it: a static item may be draggable all the same. */
  def isFixed: Boolean = isStatic && !isDraggable.contains(true)

/** Layouts are compared by identity, too. */
type Layout = js.Array[LayoutItem]

/** The `data-grid` prop of a child: a plain object, as an application would write it. */
trait DataGrid extends js.Object:
  val x: Double
  val y: Double
  val w: Double
  val h: Double
  val minW: Limit = js.undefined
  val maxW: Limit = js.undefined
  val minH: Limit = js.undefined
  val maxH: Limit = js.undefined

extension (grid: DataGrid) def limits: Limits = Limits(grid.minW, grid.maxW, grid.minH, grid.maxH)

enum CompactType:
  case Vertical, Horizontal, Free

final class Compactor(
    val kind: CompactType,
    val allowOverlap: Boolean,
    val preventCollision: Boolean,
    val compact: (Layout, Double) => Layout
):
  def isSame(other: Compactor): Boolean =
    (this eq other) ||
      kind == other.kind && allowOverlap == other.allowOverlap && preventCollision == other.preventCollision &&
      (compact eq other.compact)

enum Direction:
  case Ltr, Rtl

/** Horizontal and vertical pixels. */
final class Spacing(val x: Double, val y: Double)

final class Geometry(
    val cols: Double,
    val margin: Spacing,
    val maxRows: Double,
    val rowHeight: Double,
    val containerWidth: Double,
    val containerPadding: Spacing,
    val direction: Direction
):
  def isSame(other: Geometry): Boolean =
    cols == other.cols && rowHeight == other.rowHeight && containerWidth == other.containerWidth &&
      maxRows == other.maxRows && (margin eq other.margin) && (containerPadding eq other.containerPadding) &&
      direction == other.direction

// Pixels.
final class Point(val left: Double, val top: Double)
final class Extent(val width: Double, val height: Double)
final class Rect(val left: Double, val top: Double, val width: Double, val height: Double)

final case class Placeholder(i: String, x: Double, y: Double, w: Double, h: Double)
