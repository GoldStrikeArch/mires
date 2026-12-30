package xterm.buffer

/** The normal screen with scrollback and the alternate screen without. */
final class BufferSet(options: BufferOptions, links: LinkService, cols: Int, rows: Int):
  val normal: Buffer = Buffer(hasScrollback = true, options, links, cols, rows)
  val alternate: Buffer = Buffer(hasScrollback = false, options, links, cols, rows)
  private var current = normal

  normal.fillViewportRows()

  def active: Buffer = current

  def isAlternate: Boolean = current eq alternate

  /** Returns whether the screen changed. */
  def activateNormal(): Boolean =
    val changes = isAlternate
    if changes then
      normal.x = alternate.x
      normal.y = alternate.y
      alternate.markers.clear()
      alternate.clear()
      current = normal
    changes

  def activateAlternate(fill: Attributes): Boolean =
    val changes = !isAlternate
    if changes then
      alternate.fillViewportRows(fill)
      alternate.x = normal.x
      alternate.y = normal.y
      current = alternate
    changes

  def resize(cols: Int, rows: Int): Unit =
    normal.resize(cols, rows)
    alternate.resize(cols, rows)
    normal.extendTabStops(cols)
    alternate.extendTabStops(cols)

/** The size of the terminal, its screens, and scrolling. */
final class BufferService(options: BufferOptions, links: LinkService, initialCols: Int, initialRows: Int):
  private var currentCols = initialCols
  private var currentRows = initialRows
  private var currentBuffers = BufferSet(options, links, cols, rows)

  /** Copied for every scrolled line while the erase colour stays the same. */
  private var cachedBlankLine = Option.empty[BufferLine]

  def cols: Int = currentCols
  def rows: Int = currentRows
  def buffers: BufferSet = currentBuffers
  def buffer: Buffer = currentBuffers.active

  def resize(cols: Int, rows: Int): Unit =
    currentCols = cols
    currentRows = rows
    buffers.resize(cols, rows)

  def reset(): Unit = currentBuffers = BufferSet(options, links, cols, rows)

  /** Scrolls the scroll region up by one line. The top line goes to the scrollback if the region
    * starts at the top of the screen.
    */
  def scroll(erase: Attributes, isWrapped: Boolean): Unit =
    val buffer = this.buffer
    val lines = buffer.lines
    val blank = cachedBlankLine
      .filter(line => line.length == cols && line.fg(0) == erase.fg && line.bg(0) == erase.bg)
      .getOrElse(buffer.blankLine(erase, isWrapped))
    cachedBlankLine = Some(blank)
    blank.isWrapped = isWrapped

    val top = buffer.ybase + buffer.scrollTop
    val bottom = buffer.ybase + buffer.scrollBottom
    if buffer.scrollTop == 0 then
      val willTrim = lines.isFull
      if bottom != lines.length - 1 then lines.insert(bottom + 1, blank.copy())
      else if willTrim then lines.recycle().copyFrom(blank)
      else lines.push(blank.copy())
      if !willTrim then buffer.ybase += 1
    else
      lines.shiftDown(top + 1, bottom - top)
      lines(bottom) = blank.copy()
    buffer.ydisp = buffer.ybase
