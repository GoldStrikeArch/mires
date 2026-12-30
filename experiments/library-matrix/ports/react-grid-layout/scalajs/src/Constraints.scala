// core/constraints and core/validation.
package gridlayout

import scala.scalajs.js

final class ConstraintContext(val geometry: Geometry, val containerHeight: () => Double)

/** Limits where an item can be or how large it can become; by default it changes nothing. */
trait Constraint:
  def constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext): Cell = cell
  def constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize = size

/** Keeps items within a number of columns and rows. */
sealed abstract class Bounds extends Constraint:
  protected def rows(context: ConstraintContext): Double

  override def constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext): Cell =
    Cell(
      clamp(cell.x, 0, math.max(0, context.geometry.cols - item.w)),
      clamp(cell.y, 0, math.max(0, rows(context) - item.h))
    )

  override def constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize =
    val maxW = if handle.isWest then item.x + item.w else context.geometry.cols - item.x
    val maxH = if handle.isNorth then item.y + item.h else rows(context) - item.y
    GridSize(clamp(size.w, 1, math.max(1, maxW)), clamp(size.h, 1, math.max(1, maxH)))

object GridBounds extends Bounds:
  protected def rows(context: ConstraintContext): Double = context.geometry.maxRows

object ContainerBounds extends Bounds:
  protected def rows(context: ConstraintContext): Double =
    val geometry = context.geometry
    val height = context.containerHeight()
    if height > 0 then math.floor((height + geometry.margin.y) / (geometry.rowHeight + geometry.margin.y))
    else geometry.maxRows

object MinMaxSize extends Constraint:
  override def constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize =
    import item.limits
    GridSize(
      clamp(size.w, limits.minW.getOrElse(1), limits.maxW.getOrElse(Infinity)),
      clamp(size.h, limits.minH.getOrElse(1), limits.maxH.getOrElse(Infinity))
    )

final class AspectRatio(ratio: Double) extends Constraint:
  override def constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize =
    import context.geometry.{cols, containerWidth, margin, rowHeight}
    val colWidth = columnWidth(cols, containerWidth, margin.x, 0)
    val pixelHeight = (colWidth * size.w + margin.x * math.max(0, size.w - 1)) / ratio
    GridSize(size.w, math.max(1, round((pixelHeight + margin.y) / (rowHeight + margin.y))))

final class InvalidStep(message: String) extends IllegalArgumentException(message)

final class SnapToGrid(stepX: Double, stepY: Double) extends Constraint:
  if stepX <= 0 || stepY <= 0 then
    throw InvalidStep(s"snapToGrid: step values must be positive (got stepX=$stepX, stepY=$stepY)")

  override def constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext): Cell =
    Cell(round(cell.x / stepX) * stepX, round(cell.y / stepY) * stepY)

object Constraint:
  val Default: js.Array[Constraint] = js.Array(GridBounds, MinMaxSize)

/** Applies the constraints of the grid, then those of the item. */
extension (constraints: js.Array[Constraint])
  private def constrain[A](item: LayoutItem, value: A)(apply: (A, Constraint) => A): A =
    val constrained = constraints.foldLeft(value)(apply)
    item.constraints.fold(constrained)(_.foldLeft(constrained)(apply))

  def applyPosition(item: LayoutItem, cell: Cell, context: ConstraintContext): Cell =
    constraints.constrain(item, cell)((cell, constraint) => constraint.constrainPosition(item, cell, context))

  def applySize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize =
    constraints.constrain(item, size)((size, constraint) => constraint.constrainSize(item, size, handle, context))

private val MaxGridRows = 10000

private def bounded(value: Double, lower: Double, upper: Double): Double =
  if value == Infinity then upper
  else if !value.isFinite then lower
  else math.max(lower, math.min(value, upper))

private def length(value: Double, upper: Double): Double =
  if value == Infinity then upper
  else if !value.isFinite || value <= 0 then 1
  else math.min(value, upper)

private def minimum(value: Double, upper: Double): Double =
  if value == Infinity then upper else if value.isFinite then math.min(value, upper) else 1

private def maximum(value: Double, min: Limit): Double =
  val lower = min.getOrElse(0.0)
  val raised = if value.isNaN || value < lower then lower else value
  if raised > 0 then raised else math.max(1, min.getOrElse(1.0))

private def boundLimits(limits: Limits, widthLimit: Double, rowLimit: Double): Limits =
  val minW = limits.minW.map(minimum(_, widthLimit))
  val minH = limits.minH.map(minimum(_, rowLimit))
  val bounded = Limits(minW, limits.maxW.map(maximum(_, minW)), minH, limits.maxH.map(maximum(_, minH)))
  if bounded == limits then limits else bounded

/** The layout within the bounds of the grid, or the layout itself when it is already. */
def boundLayout(layout: Layout, cols: Double, maxRows: Double): Layout =
  val widthLimit = if cols.isFinite then math.max(1, cols) else 1.0
  val rowLimit = if maxRows.isFinite then math.max(1, math.min(MaxGridRows, maxRows)) else MaxGridRows.toDouble
  var output = layout
  for index <- layout.indices do
    val item = layout(index)
    val w = length(item.w, widthLimit)
    val h = length(item.h, rowLimit)
    val x = bounded(item.x, 0, widthLimit - w)
    val y = if item.y == Infinity then item.y else bounded(item.y, 0, rowLimit)
    val limits = boundLimits(item.limits, widthLimit, rowLimit)
    val isWithin = x == item.x && y == item.y && w == item.w && h == item.h && (limits eq item.limits)
    if !isWithin then
      if output eq layout then output = layout.jsSlice()
      output(index) = item.copy(x, y, w, h, limits)
  output
