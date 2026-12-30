package xterm.input

import xterm.buffer.Cell
import xterm.parser.Params

trait Printing:
  this: TerminalState =>

  def print(data: Array[Int], start: Int, end: Int): Unit =
    val buffer = this.buffer
    val attributes = this.attributes
    val charset = charsets.charset
    val cols = service.cols
    var line = buffer.cursorLine
    markCursorRow()

    // Printing over the second half of a wide character clears the first.
    if buffer.x > 0 && end > start && line.width(buffer.x - 1) == 2 then
      line.setCodepoint(buffer.x - 1, 0, 1, attributes)

    def put(codepoint: Int, width: Int) =
      line.setCodepoint(buffer.x, codepoint, width, attributes)
      buffer.x += 1

    var preceding = parser.preceding
    for i <- start until end do
      val code = if data(i) < 127 then charset.fold(data(i))(_.translate(data(i))) else data(i)
      val properties = CharProperties.of(code, preceding)
      val width = properties.width
      val shouldJoin = properties.shouldJoin
      val oldWidth = if shouldJoin then preceding.width else 0
      preceding = properties

      val linkId = attributes.extended.urlId
      if linkId != 0 then links.addLine(buffer.markers, linkId, buffer.row)

      val overflows = buffer.x + width - oldWidth > cols
      if overflows then
        if modes.wraparound then
          // The last cells move along when the character that is being extended no longer fits.
          val oldLine = line
          val oldCol = buffer.x - oldWidth
          wrapCursor(oldWidth)
          line = buffer.cursorLine
          if oldWidth > 0 then line.copyCellsFrom(oldLine, oldCol, 0, oldWidth)
          for col <- oldCol until cols do oldLine.setCodepoint(col, 0, 1, attributes)
        else buffer.x = cols - 1

      // A wide character is dropped where it can neither fit nor wrap.
      if !overflows || modes.wraparound || width != 2 then
        if shouldJoin && buffer.x > 0 then
          val offset = if line.width(buffer.x - 1) > 0 then 1 else 2
          line.addCodepoint(buffer.x - offset, code, width)
          for _ <- oldWidth until width do put(0, 0)
        else
          if modes.insert then
            line.insertCells(buffer.x, width - oldWidth, Cell.empty(attributes))
            if line.width(cols - 1) == 2 then line.setCodepoint(cols - 1, 0, 1, attributes)
          put(code, width)
          for _ <- 1 until width do put(0, 0)
    parser.preceding = preceding

    // What is left of a wide character whose first half was overwritten.
    if buffer.x < cols && end > start && line.width(buffer.x) == 0 && !line.hasContent(buffer.x) then
      line.setCodepoint(buffer.x, 0, 1, attributes)
    markCursorRow()

  /** Continues in column `col` of the next row. */
  private def wrapCursor(col: Int): Unit =
    val buffer = this.buffer
    buffer.x = col
    buffer.y += 1
    if buffer.y == buffer.scrollBottom + 1 then
      buffer.y -= 1
      scroll(isWrapped = true)
    else
      buffer.y = buffer.y.min(service.rows - 1)
      buffer.cursorLine.isWrapped = true

  /** REP. */
  def repeatPrecedingCharacter(params: Params): Unit =
    val preceding = parser.preceding
    if preceding != CharProperties.None then
      val codepoints = codePoints(buffer.cursorLine.text(buffer.x - preceding.width))
      val data = Array.tabulate(codepoints.length * params.count)(i => codepoints(i % codepoints.length))
      print(data, 0, data.length)

  private def codePoints(text: String): Array[Int] =
    Iterator.unfold(0) { i =>
      Option.when(i < text.length) {
        val codepoint = text.codePointAt(i)
        (codepoint, i + Character.charCount(codepoint))
      }
    }.toArray
