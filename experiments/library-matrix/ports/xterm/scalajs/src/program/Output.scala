package xterm.program

/** The bytes generated so far, as a pty would hold them. */
final class Output:
  private var buffer = new Array[Byte](65536)
  private var size = 0

  def bytes: Array[Byte] = buffer
  def length: Int = size

  private def reserve(count: Int): Unit =
    if size + count > buffer.length then buffer = buffer.padTo(buffer.length * 2, 0.toByte)

  def byte(value: Int): Unit =
    reserve(1)
    buffer(size) = value.toByte
    size += 1

  def word(word: Array[Byte]): Unit =
    reserve(word.length)
    for i <- word.indices do buffer(size + i) = word(i)
    size += word.length

  def ascii(text: String): Unit =
    reserve(text.length)
    for i <- 0 until text.length do buffer(size + i) = text(i).toByte
    size += text.length

  def number(value: Int): Unit =
    if value >= 10 then number(value / 10)
    byte('0' + value % 10)

  /** CSI with one or two numbers and whatever follows them. */
  def csi(value: Int, end: String): Unit =
    ascii("\u001b[")
    number(value)
    ascii(end)

  def csi(first: Int, second: Int, end: String): Unit =
    ascii("\u001b[")
    number(first)
    byte(';')
    number(second)
    ascii(end)

  def drop(count: Int): Unit =
    Array.copy(buffer, count, buffer, 0, size - count)
    size -= count
