// The random tiles of program.mjs and their geometry.
package gridlayout

import scala.scalajs.js

final class Generator(input: Input):
  private val random = Mulberry32(input.seed + input.salt)
  private def pick(n: Int): Int = random.below(n)

  def value(): String = s"Value ${pick(1000)}"

  def tile(n: Int): TileData =
    val title = s"${Generator.Titles(pick(Generator.Titles.length))} $n"
    val text = value()
    val color = s"rgb(${pick(256)}, ${pick(256)}, ${pick(256)})"
    TileData(s"${input.prefix}$n", title, text, color)

  def item(i: String, cols: Int, rows: Int): LayoutItem =
    val w = math.min(cols, 1 + pick(4))
    val x = pick(cols - w + 1)
    val y = pick(rows)
    val h = 1 + pick(3)
    val plain = LayoutItem(i, x, y, w, h, isStatic = pick(100) < input.statics)
    val varied = if pick(100) < input.variety then vary(plain) else plain
    val item = if input.wild then distort(varied, cols) else varied
    if input.fractions then
      item.x += pick(4) / 4.0
      item.y += pick(4) / 4.0
      item.h += pick(4) / 4.0
    item

  private def vary(item: LayoutItem): LayoutItem = pick(8) match
    case 0 => item.copy(limits = Limits(minW = 2.0, maxW = 5.0))
    case 1 => item.copy(limits = Limits(minH = 2.0, maxH = 4.0))
    case 2 => item.copy(isDraggable = false)
    case 3 => item.copy(isResizable = false)
    case 4 => item.copy(resizeHandles = js.Array(Handle.E, Handle.SW))
    case 5 => item.copy(constraints = js.Array[Constraint](SnapToGrid(2, 1)))
    case 6 => item.copy(isBounded = false)
    case _ => item.copy(isStatic = true, isDraggable = true)

  private def distort(item: LayoutItem, cols: Int): LayoutItem = pick(8) match
    case 0 => item.copy(x = -3)
    case 1 => item.copy(w = cols + 4)
    case 2 => item.copy(y = Infinity)
    case 3 => item.copy(h = 0)
    case 4 => item.copy(x = Double.NaN, w = Double.NegativeInfinity)
    case 5 => item.copy(limits = item.limits.copy(minW = 6.0, maxW = 3.0))
    case 6 => item.copy(y = -2, limits = item.limits.copy(maxH = 0.0))
    case _ => item

  def layout(tiles: Tiles, cols: Int): Layout =
    tiles.map(tile => item(tile.id, cols, Generator.rowsFor(tiles.length, cols)))

object Generator:
  private val Titles =
    Vector("Revenue", "Größe", "売上", "Traffic 📈", "Обзор", "Errors & <alerts>", "Latency", "Café")

  /** About as many rows as a full grid of these tiles has. */
  def rowsFor(count: Int, cols: Int): Int = 1 + count * 5 / cols
