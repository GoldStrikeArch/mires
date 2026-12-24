// The parts of lib0/encoding and lib0/decoding that update format V1 uses, and the format's own
// fields (UpdateEncoderV1, UpdateDecoderV1) on the same objects.
package yjs

import scala.scalajs.js
import scala.scalajs.js.typedarray.*

/** Scratch memory of the encoders, one per run: lib0's `_strBuffer` and `floatTestBed`. It is
  * always written before it is read.
  */
final class Scratch:
  val string: Uint8Array = Uint8Array(30000)
  val float: DataView = DataView(ArrayBuffer(4))

object Utf8:
  /** `TextEncoder.encodeInto` for a target that is known to be large enough. Returns the number of
    * bytes written; a lone surrogate becomes U+FFFD.
    */
  def encodeInto(source: String, target: Uint8Array): Int =
    val length = source.length
    var written = 0
    var i = 0
    while i < length do
      var c = source.charAt(i).toInt
      if c < 0x80 then
        target(written) = c.toShort
        written += 1
      else if c < 0x800 then
        target(written) = (0xc0 | (c >>> 6)).toShort
        target(written + 1) = (0x80 | (c & 0x3f)).toShort
        written += 2
      else
        var astral = false
        if c >= 0xd800 && c <= 0xdfff then
          val next = if c < 0xdc00 && i + 1 < length then source.charAt(i + 1).toInt else 0
          if next >= 0xdc00 && next <= 0xdfff then
            c = 0x10000 + ((c - 0xd800) << 10) + (next - 0xdc00)
            i += 1
            astral = true
          else c = 0xfffd
        if astral then
          target(written) = (0xf0 | (c >>> 18)).toShort
          target(written + 1) = (0x80 | ((c >>> 12) & 0x3f)).toShort
          written += 2
        else
          target(written) = (0xe0 | (c >>> 12)).toShort
          written += 1
        target(written) = (0x80 | ((c >>> 6) & 0x3f)).toShort
        target(written + 1) = (0x80 | (c & 0x3f)).toShort
        written += 2
      i += 1
    written

  /** `TextDecoder.decode` with `fatal`, for the UTF-8 that [[encodeInto]] writes. */
  def decode(bytes: Uint8Array, start: Int, end: Int): String =
    var string = ""
    var i = start
    while i < end do
      val b = bytes(i).toInt
      if b < 0x80 then
        string += b.toChar
        i += 1
      else
        val length = if b >= 0xf0 then 4 else if b >= 0xe0 then 3 else 2
        if b < 0xc2 || b > 0xf4 || i + length > end then throw new IllegalArgumentException("invalid UTF-8")
        var c = b & (0xff >> (length + 1))
        var k = 1
        while k < length do
          val next = bytes(i + k).toInt
          if (next & 0xc0) != 0x80 then throw new IllegalArgumentException("invalid UTF-8")
          c = (c << 6) | (next & 0x3f)
          k += 1
        if c >= 0x10000 then
          string += (0xd800 + ((c - 0x10000) >> 10)).toChar
          string += (0xdc00 + ((c - 0x10000) & 0x3ff)).toChar
        else string += c.toChar
        i += length
    string

final class Encoder(scratch: Scratch):
  private var cpos = 0
  private var cbuf = Uint8Array(100)
  private val bufs = js.Array[Uint8Array]()

  def toBytes: Uint8Array =
    var length = cpos
    var i = 0
    while i < bufs.length do
      length += bufs(i).length
      i += 1
    val bytes = Uint8Array(length)
    var position = 0
    i = 0
    while i < bufs.length do
      val buffer = bufs(i)
      bytes.set(buffer, position)
      position += buffer.length
      i += 1
    bytes.set(cbuf.subarray(0, cpos), position)
    bytes

  /** Makes room for `length` contiguous bytes. */
  private def verifyLength(length: Int): Unit =
    val bufferLength = cbuf.length
    if bufferLength - cpos < length then
      bufs.push(cbuf.subarray(0, cpos))
      cbuf = Uint8Array(math.max(bufferLength, length) * 2)
      cpos = 0

  def write(byte: Int): Unit =
    val bufferLength = cbuf.length
    if cpos == bufferLength then
      bufs.push(cbuf)
      cbuf = Uint8Array(bufferLength * 2)
      cpos = 0
    cbuf(cpos) = byte.toShort
    cpos += 1

  def writeVarUint(value: Int): Unit =
    var number = value
    while number > 0x7f do
      write(0x80 | (0x7f & number))
      number >>>= 7
    write(0x7f & number)

  /** `value` is an integer of at most 31 bits, or negative zero, whose sign is kept. */
  private def writeVarInt(value: Double): Unit =
    val isNegative = if value != 0 then value < 0 else 1 / value < 0
    var number = math.abs(value).toInt
    write((if number > 0x3f then 0x80 else 0) | (if isNegative then 0x40 else 0) | (0x3f & number))
    number >>>= 6
    while number > 0 do
      write((if number > 0x7f then 0x80 else 0) | (0x7f & number))
      number >>>= 7

  def writeVarString(string: String): Unit =
    val buffer = scratch.string
    if string.length < buffer.length / 3 then
      val written = Utf8.encodeInto(string, buffer)
      writeVarUint(written)
      var i = 0
      while i < written do
        write(buffer(i))
        i += 1
    else
      val bytes = Uint8Array(string.length * 3)
      writeVarBytes(bytes.subarray(0, Utf8.encodeInto(string, bytes)))

  private def writeVarBytes(bytes: Uint8Array): Unit =
    val length = bytes.length
    writeVarUint(length)
    val bufferLength = cbuf.length
    val leftLength = math.min(bufferLength - cpos, length)
    val rightLength = length - leftLength
    cbuf.set(bytes.subarray(0, leftLength), cpos)
    cpos += leftLength
    if rightLength > 0 then
      bufs.push(cbuf)
      cbuf = Uint8Array(math.max(bufferLength * 2, rightLength))
      cbuf.set(bytes.subarray(leftLength))
      cpos = rightLength

  private def writeOnDataView(length: Int): DataView =
    verifyLength(length)
    val view = DataView(cbuf.buffer, cbuf.byteOffset + cpos, length)
    cpos += length
    view

  private def isFloat32(number: Double): Boolean =
    val float = scratch.float
    float.setFloat32(0, number.toFloat)
    float.getFloat32(0).toDouble == number

  def writeAny(data: Value): Unit =
    data match
      case data: StringValue =>
        write(119)
        writeVarString(data.value)
      case data: NumberValue =>
        val number = data.value
        if math.abs(number) <= 0x7fffffff && math.floor(number) == number then
          write(125)
          writeVarInt(number)
        else if isFloat32(number) then
          write(124)
          writeOnDataView(4).setFloat32(0, number.toFloat)
        else
          write(123)
          writeOnDataView(8).setFloat64(0, number)
      case NullValue => write(126)
      case data: ArrayValue =>
        val items = data.items
        write(117)
        writeVarUint(items.length)
        var i = 0
        while i < items.length do
          writeAny(items(i))
          i += 1
      case data: ObjectValue =>
        val keys = data.keys
        write(118)
        writeVarUint(keys.length)
        var i = 0
        while i < keys.length do
          writeVarString(keys(i))
          writeAny(data.values(i))
          i += 1
      case data: BoolValue => write(if data.value then 120 else 121)
      case UndefinedValue => write(127)
      case _ => throw new IllegalArgumentException("a shared type is not plain data")

  def writeId(id: ID): Unit =
    writeVarUint(id.client)
    writeVarUint(id.clock)

  def writeParentInfo(isRootKey: Boolean): Unit = writeVarUint(if isRootKey then 1 else 0)

final class Decoder(bytes: Uint8Array):
  private var position = 0

  def readUint8(): Int =
    val r = bytes(position).toInt
    position += 1
    r

  /** Every number of the format is below 2^31 here. */
  def readVarUint(): Int =
    var r = readUint8()
    var number = r & 0x7f
    var shift = 7
    while r >= 0x80 do
      if position >= bytes.length then throw new IllegalArgumentException("Unexpected end of array")
      r = readUint8()
      number |= (r & 0x7f) << shift
      shift += 7
    number

  private def readVarInt(): Double =
    var r = readUint8()
    var number = r & 0x3f
    var shift = 6
    val sign = if (r & 0x40) > 0 then -1.0 else 1.0
    while r >= 0x80 do
      if position >= bytes.length then throw new IllegalArgumentException("Unexpected end of array")
      r = readUint8()
      number |= (r & 0x7f) << shift
      shift += 7
    sign * number

  def readVarString(): String =
    val length = readVarUint()
    val start = position
    position = start + length
    if position > bytes.length then throw new IllegalArgumentException("Unexpected end of array")
    Utf8.decode(bytes, start, position)

  private def readDataView(length: Int): DataView =
    val view = DataView(bytes.buffer, bytes.byteOffset + position, length)
    position += length
    view

  def readAny(): Value =
    readUint8() match
      case 127 => UndefinedValue
      case 126 => NullValue
      case 125 => NumberValue(readVarInt())
      case 124 => NumberValue(readDataView(4).getFloat32(0).toDouble)
      case 123 => NumberValue(readDataView(8).getFloat64(0))
      case 121 => BoolValue(false)
      case 120 => BoolValue(true)
      case 119 => StringValue(readVarString())
      case 118 =>
        val length = readVarUint()
        val keys = js.Array[String]()
        val values = js.Array[Value]()
        var i = 0
        while i < length do
          keys.push(readVarString())
          values.push(readAny())
          i += 1
        ObjectValue(keys, values)
      case 117 =>
        val length = readVarUint()
        val items = js.Array[Value]()
        var i = 0
        while i < length do
          items.push(readAny())
          i += 1
        ArrayValue(items)
      case _ => throw new IllegalArgumentException("Unexpected type of value")

  def readId(): ID =
    val client = readVarUint()
    ID(client, readVarUint())

  def readParentInfo(): Boolean = readVarUint() == 1
