package xterm.program

import Vocabulary.{encode, unicodeWords}

/** The random part of the corpus: any sequence, valid or not. */
object Fuzz:
  private val finals = IndexedSeq(
    "@", " @", "A", " A", "B", "C", "D", "E", "F", "G", "H", "H", "I", "J", "?J", "K", "?K", "L", "M", "P", "S", "T",
    "X", "Z", "`", "a", "b", "c", ">c", "d", "e", "f", "g", "n", "?n", "!p", " q", "r", "r", "s", "u", "t", "'}",
    "'~", "\"q", "y", "=z", "#%x"
  )

  private val colors = IndexedSeq(
    "38;5;200", "48;5;17", "38;2;1;2;3", "48;2;250;128;7", "38:5:99", "48:2::9:8:7", "38:2:9:8:7", "58:5:130",
    "58:2::1:2:3", "58;5;44", "38", "48;5", "38;7", "59", "39", "49", "58;2;5"
  )

  private val privateModes = IndexedSeq(
    1, 2, 3, 6, 6, 7, 9, 12, 25, 45, 45, 47, 66, 1000, 1002, 1003, 1004, 1005, 1006, 1015, 1016, 1047, 1048, 1049,
    2004, 2026, 8, 67, 77
  )

  private val ansiModes = IndexedSeq(2, 4, 12, 20, 99)

  private val controls = IndexedSeq(
    7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127
  )

  private val escapes = encode(
    "\u001b7", "\u001b8", "\u001bD", "\u001bE", "\u001bH", "\u001bM", "\u001b=", "\u001b>", "\u001bc", "\u001bn",
    "\u001bo", "\u001b|", "\u001b}", "\u001b~", "\u001b%@", "\u001b%G", "\u001b(0", "\u001b(B", "\u001b)0",
    "\u001b)A", "\u001b*4", "\u001b+5", "\u001b-C", "\u001b.R", "\u001b/Q", "\u001b(K", "\u001b(Y", "\u001b(E",
    "\u001b(6", "\u001b(Z", "\u001b(H", "\u001b(7", "\u001b(=", "\u001b(<", "\u001b#8", "\u001b#3", "\u001b\\",
    "\u001bz", "\u009b2C", "\u0084", "\u0085", "\u0088"
  )

  private val strings = encode(
    "\u001b]0;both\u0007", "\u001b]1;icon\u001b\\", "\u001b]2;títle 端\u0007", "\u001b]2;aborted\u0018",
    "\u001b]2\u0007", "\u001b]7;file://host/dir\u0007", "\u001b]x;y\u0007", "\u001b]8;;https://a.test\u0007",
    "\u001b]8;id=7;https://b.test/x;y\u0007", "\u001b]8;k=v:id=;https://c.test\u0007", "\u001b]8;;\u0007",
    "\u001b]8;x;\u0007", "\u001b]8\u0007", "\u009d2;c1\u009c", "\u001bP$qm\u001b\\", "\u001bP$qr\u001b\\",
    "\u001bP$q\"q\u001b\\", "\u001bP$q\"p\u001b\\", "\u001bP$q q\u001b\\", "\u001bP$qz\u001b\\", "\u001bP$qr\u0018",
    "\u001bP1;2|x\u001b\\", "\u001bP>q\u001b\\", "\u001bPq#0é\u009c", "\u001b_apc\u001b\\", "\u001b^pm\u009c",
    "\u001bXsos\u001b\\"
  )

  extension (generator: Generator)
    /** Twenty random sequences, malformed ones and invalid UTF-8 included. */
    def fuzz(cols: Int, rows: Int): Unit =
      import generator.{out, random}
      for _ <- 0 until 20 do
        random.below(16) match
          case 0 | 1 | 2 | 3 | 4 => control(cols, rows)
          case 5 | 6             => rendition()
          case 7                 => out.word(random.pick(escapes))
          case 8                 => out.byte(random.pick(controls))
          case 9                 => out.word(random.pick(strings))
          case 10                => mode()
          case 11                => for _ <- 0 to random.below(4) do out.byte(random.below(256))
          case 12                => out.word(random.pick(unicodeWords))
          case _                 => generator.words(1 + random.below(2))

    private def parameter(cols: Int, rows: Int): Unit =
      import generator.{out, random}
      random.below(7) match
        case 0 =>
        case 1 => out.number(0)
        case 2 => out.number(random.below(cols + 3))
        case 3 => out.number(random.below(rows + 3))
        case 4 => out.number(999)
        case _ => out.number(1 + random.below(5))

    private def control(cols: Int, rows: Int): Unit =
      import generator.{out, random}
      val sequence = random.pick(finals)
      val isErase = sequence == "J" || sequence == "?J"
      // ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
      if isErase then out.ascii("\u001b[1G")
      out.ascii("\u001b[")
      val (prefix, rest) = sequence.splitAt(if sequence.length > 1 && "<=>?".contains(sequence.head) then 1 else 0)
      out.ascii(prefix)
      if isErase || sequence == "K" || sequence == "?K" || sequence == "g" then out.number(random.below(5))
      else
        for i <- 0 until random.below(4) do
          if i > 0 then out.byte(';')
          parameter(cols, rows)
      out.ascii(rest)

    private def rendition(): Unit =
      import generator.{out, random}
      out.ascii("\u001b[")
      for left <- random.below(5) to 0 by -1 do
        random.below(8) match
          case 0 => out.ascii(random.pick(colors))
          case 1 =>
            out.ascii("4:")
            out.number(random.below(8))
          case 2 => out.number(90 + random.below(20))
          case _ => out.number(random.below(60))
        if left > 0 then out.byte(';')
      out.byte('m')

    private def mode(): Unit =
      import generator.{out, random}
      val isQuery = random.below(4) == 0
      if random.below(5) == 0 then
        out.ascii("\u001b[")
        out.number(random.pick(ansiModes))
      else
        out.ascii("\u001b[?")
        out.number(random.pick(privateModes))
        if random.below(4) == 0 && !isQuery then
          out.byte(';')
          out.number(random.pick(privateModes))
      out.ascii(if isQuery then "$p" else if random.below(2) == 0 then "h" else "l")
