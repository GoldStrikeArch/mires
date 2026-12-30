package xterm.input

// Incremental decoders from UTF-16 and UTF-8 chunks to code points. Both keep a character that is
// cut at the end of a chunk and drop byte order marks.

private inline val ByteOrderMark = 0xfeff

/** Unpaired surrogates pass through. */
final class Utf16Decoder:
  private var interim = Option.empty[Char]

  /** Returns the number of code points written to `target`. */
  def decode(input: String, start: Int, end: Int, target: Array[Int]): Int =
    var size = 0
    var i = start
    def add(code: Int) =
      target(size) = code
      size += 1
    def addPair(high: Char, second: Char) =
      if second.isLowSurrogate then add(Character.toCodePoint(high, second))
      else
        add(high)
        add(second)

    if i < end then
      for high <- interim do
        addPair(high, input(i))
        i += 1
        interim = None
    while i < end do
      val char = input(i)
      i += 1
      if char.isHighSurrogate then
        if i < end then
          addPair(char, input(i))
          i += 1
        else interim = Some(char)
      else if char != ByteOrderMark then add(char)
    size

/** Malformed sequences are skipped. */
final class Utf8Decoder:
  import Utf8Decoder.*

  private val interim = new Array[Int](3)

  /** Returns the number of code points written to `target`. */
  def decode(input: Array[Byte], start: Int, end: Int, target: Array[Int]): Int =
    if start == end then return 0
    var size = 0
    var i = start
    if interim(0) != 0 then
      val length = sequenceLength(interim(0))
      var codepoint = interim(0) & 0x7f >> length
      // The original looks for the end of the kept bytes by their payload, so it also stops at a
      // continuation byte 0x80 and then expects one byte too many.
      var position = 1
      while position < 3 && (interim(position) & 0x3f) != 0 do
        codepoint = codepoint << 6 | interim(position) & 0x3f
        position += 1
      var missing = length - position
      while missing > 0 && i < end && isContinuation(input(i)) do
        val byte = input(i)
        i += 1
        if position < 3 then interim(position) = byte
        position += 1
        codepoint = codepoint << 6 | byte & 0x3f
        missing -= 1
      if missing > 0 && i >= end then return 0
      if missing <= 0 then
        if isValid(codepoint, length) then
          target(size) = codepoint
          size += 1
        else if length == 2 then i -= 1
      for kept <- interim.indices do interim(kept) = 0

    val fourStop = end - 4
    while i < end do
      // ASCII, four at a time. Bytes are signed: ASCII is what is not negative.
      while i < fourStop && (input(i) | input(i + 1) | input(i + 2) | input(i + 3)) >= 0 do
        target(size) = input(i)
        target(size + 1) = input(i + 1)
        target(size + 2) = input(i + 2)
        target(size + 3) = input(i + 3)
        size += 4
        i += 4
      val first = input(i) & 0xff
      i += 1
      if first < 0x80 then
        target(size) = first
        size += 1
      else if first >= 0xc0 && first < 0xf8 then
        val expected = sequenceLength(first)
        var codepoint = first & 0x7f >> expected
        var taken = 1
        while taken < expected && i < end && isContinuation(input(i)) do
          codepoint = codepoint << 6 | input(i) & 0x3f
          i += 1
          taken += 1
        if taken < expected then
          // A sequence that ends early is skipped; one that is cut by the end of the chunk is kept.
          if i >= end then for kept <- 0 until taken do interim(kept) = input(i - taken + kept) & 0xff
        else if isValid(codepoint, expected) then
          target(size) = codepoint
          size += 1
        else if expected == 2 then i -= 1
    size

object Utf8Decoder:
  private def isContinuation(byte: Byte) = (byte & 0xc0) == 0x80

  /** The length of a sequence by its first byte; 4 for anything that is not 2 or 3. */
  private def sequenceLength(byte: Int) =
    if (byte & 0xe0) == 0xc0 then 2 else if (byte & 0xf0) == 0xe0 then 3 else 4

  private def isSurrogate(codepoint: Int) = codepoint >= 0xd800 && codepoint <= 0xdfff

  /** Whether a sequence of `length` bytes may encode the code point. */
  private def isValid(codepoint: Int, length: Int) = length match
    case 2 => codepoint >= 0x80
    case 3 => codepoint >= 0x800 && !isSurrogate(codepoint) && codepoint != ByteOrderMark
    case _ => codepoint >= 0x10000 && codepoint <= 0x10ffff
