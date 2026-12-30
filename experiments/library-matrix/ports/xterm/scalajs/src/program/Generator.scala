package xterm.program

import Vocabulary.*

/** Realistic terminal output, one operation at a time. */
final class Generator(seed: Int):
  val random: Random = Random(seed)
  val out: Output = Output()
  private var fullScreen = false

  def words(count: Int): Unit =
    for i <- 0 until count do
      if i > 0 then out.byte(' ')
      out.word(random.pick(phrases))

  /** Leaves the alternate screen before anything that belongs to the shell. */
  private def shell(): Unit =
    if fullScreen then
      fullScreen = false
      out.ascii("\u001b[?25h\u001b[?1049l\u001b[23;0;0t\u001b[?1002l\u001b[?1006l\u001b[?2004l\u001b[?1l\u001b>")

  /** Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line. */
  def log(): Unit =
    shell()
    for _ <- 0 until 8 do logLine()

  private def logLine(): Unit =
    out.ascii("\u001b[90m2026-01-")
    out.number(10 + random.below(20))
    out.byte('T')
    out.number(10 + random.below(14))
    out.byte(':')
    out.number(10 + random.below(50))
    out.ascii("Z\u001b[39m ")
    val level = random.pick(levels)
    out.ascii("\u001b[1;")
    out.number(level.color)
    out.byte('m')
    out.word(level.name)
    out.ascii("\u001b[0m ")
    out.csi(38, 5, ";")
    out.number(random.below(256))
    out.byte('m')
    out.word(random.pick(phrases))
    out.ascii("\u001b[m ")
    words(1 + random.below(4))
    random.below(8) match
      case 0 =>
        out.ascii(" \u001b]8;id=")
        out.number(random.below(20))
        out.ascii(";https://example.test/")
        out.word(random.pick(phrases))
        out.ascii("\u001b\\\u001b[4mopen\u001b[24m\u001b]8;;\u001b\\")
      case 1 =>
        for _ <- 0 until 3 do
          out.ascii("\r\u001b[K\u001b[32m[")
          out.csi(1 + random.below(20), "C")
          out.ascii("] ")
          out.number(random.below(100))
          out.ascii("%\u001b[0m")
      case _ =>
        for _ <- 0 until random.below(3) do
          out.ascii(" \u001b[3;38;2;")
          out.number(random.below(256))
          out.byte(';')
          out.number(random.below(256))
          out.byte(';')
          out.number(random.below(256))
          out.byte('m')
          out.word(random.pick(keys))
          out.ascii("\u001b[23;39m=")
          out.number(random.below(100000))
    out.ascii("\r\n")

  /** One frame of a full-screen program: borders in the line-drawing charset, cursor addressing,
    * repeated characters, a scroll region, inserted and deleted lines and characters.
    */
  def frame(cols: Int, rows: Int): Unit =
    if !fullScreen then
      fullScreen = true
      out.ascii("\u001b[?1049h\u001b[22;0;0t\u001b[?1h\u001b=\u001b[?2004h\u001b[?1002h\u001b[?1006h\u001b]2;")
      out.word(random.pick(phrases))
      out.ascii(" - monitor\u0007")
    out.ascii("\u001b[?2026h\u001b[?25l\u001b[H\u001b[7m ")
    words(2)
    out.ascii("\u001b[K\u001b[0m\u001b[2;1H\u001b(0lq")
    out.csi((cols - 3).max(1), "bk\u001b(B")
    for row <- 3 until rows - 1 do tableRow(row, cols)
    if rows > 6 then
      out.csi(4, rows - 2, "r")
      out.csi(rows - 2, 2, "H\n")
      words(1)
      out.csi(5, 3, "H")
      out.csi(1 + random.below(2), "M")
      out.csi(1 + random.below(2), "L")
      words(1)
      out.ascii("\u001b[4;1H\u001bM\u001b[r")
    out.csi((rows - 1).max(1), 1, "H\u001b7")
    words(1)
    out.ascii("\u001b8\u001b[4h> \u001b[4l")
    out.csi(1 + random.below(4), "@")
    out.csi(1 + random.below(4), "P")
    out.csi(rows, 1, "H\u001b[48;2;")
    out.number(random.below(256))
    out.ascii(";40;80;97m\t")
    words(1)
    out.ascii("\u001b[K\u001b[m\u001b[?2026l")

  private def tableRow(row: Int, cols: Int): Unit =
    out.csi(row, 1, "H\u001b(0x\u001b(B")
    out.csi(38, 5, ";")
    out.number(random.below(256))
    out.byte('m')
    out.number(1000 + random.below(60000))
    out.ascii("\u001b[39m")
    out.csi(12, "G")
    out.word(random.pick(phrases))
    out.csi(4, "X")
    out.csi(2 + random.below(6), "C")
    out.csi(48, 5, ";")
    out.number(16 + random.below(216))
    out.ascii("m ")
    out.csi(1 + random.below(12), "b\u001b[49m ")
    words(1 + random.below(2))
    out.ascii("\u001b[K")
    out.csi(row, cols, "H\u001b(0x\u001b(B")

  /** Three lines of mixed scripts with extended underline attributes. */
  def unicode(): Unit =
    shell()
    for _ <- 0 until 3 do
      random.below(4) match
        case 0 =>
          out.csi(4, ":3;58:5:")
          out.number(random.below(256))
          out.byte('m')
        case 1 =>
          out.ascii("\u001b[9;53;58:2::")
          out.number(random.below(256))
          out.ascii(":20:30m")
        case _ =>
      for _ <- 0 until 6 + random.below(20) do
        out.word(random.pick(unicodeWords))
        if random.below(3) > 0 then out.byte(' ')
      out.ascii("\u001b[0m\r\n")

  /** One logical line that wraps over many rows, plain or with wide characters. */
  def long(): Unit =
    shell()
    val wide = random.below(3) == 0
    for _ <- 0 until 10 + random.below(40) do
      out.word(random.pick(if wide && random.below(4) == 0 then unicodeWords else phrases))
      out.byte(' ')
    out.ascii("\r\n")
