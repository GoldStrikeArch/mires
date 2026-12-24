// The parts of lib0/encoding and lib0/decoding that update format V1 uses, and the format's own
// fields (UpdateEncoderV1, UpdateDecoderV1) on the same objects.

package yjs

import org.khronos.webgl.ArrayBuffer
import org.khronos.webgl.DataView
import org.khronos.webgl.Int8Array
import kotlin.math.abs
import kotlin.math.floor

/**
 * Scratch memory of the encoders, one per run: lib0's `_strBuffer` and `floatTestBed`. It is
 * always written before it is read.
 */
class Scratch {
    val string = ByteArray(30000)
    val float = DataView(ArrayBuffer(4))
}

/** A view of [length] bytes of [bytes], for the big-endian floats. */
private fun dataView(bytes: ByteArray, offset: Int, length: Int): DataView {
    val array = bytes.unsafeCast<Int8Array>()
    return DataView(array.buffer, array.byteOffset + offset, length)
}

/**
 * `TextEncoder.encodeInto` for a target that is known to be large enough. Returns the number of
 * bytes written; a lone surrogate becomes U+FFFD.
 */
private fun encodeInto(source: String, target: ByteArray): Int {
    val length = source.length
    var written = 0
    var i = 0
    while (i < length) {
        var c = source[i].code
        if (c < 0x80) {
            target[written++] = c.toByte()
        } else if (c < 0x800) {
            target[written++] = (0xc0 or (c ushr 6)).toByte()
            target[written++] = (0x80 or (c and 0x3f)).toByte()
        } else {
            var astral = false
            if (c in 0xd800..0xdfff) {
                val next = if (c < 0xdc00 && i + 1 < length) source[i + 1].code else 0
                if (next in 0xdc00..0xdfff) {
                    c = 0x10000 + ((c - 0xd800) shl 10) + (next - 0xdc00)
                    i++
                    astral = true
                } else {
                    c = 0xfffd
                }
            }
            if (astral) {
                target[written++] = (0xf0 or (c ushr 18)).toByte()
                target[written++] = (0x80 or ((c ushr 12) and 0x3f)).toByte()
            } else {
                target[written++] = (0xe0 or (c ushr 12)).toByte()
            }
            target[written++] = (0x80 or ((c ushr 6) and 0x3f)).toByte()
            target[written++] = (0x80 or (c and 0x3f)).toByte()
        }
        i++
    }
    return written
}

class Encoder(private val scratch: Scratch) {
    private var cpos = 0
    private var cbuf = ByteArray(100)
    private val bufs = ArrayList<ByteArray>()

    fun toByteArray(): ByteArray {
        var length = cpos
        for (i in 0 until bufs.size) length += bufs[i].size
        val bytes = ByteArray(length)
        var position = 0
        for (i in 0 until bufs.size) {
            val buffer = bufs[i]
            buffer.copyInto(bytes, position)
            position += buffer.size
        }
        cbuf.copyInto(bytes, position, 0, cpos)
        return bytes
    }

    /** Makes room for [length] contiguous bytes. */
    private fun verifyLength(length: Int) {
        val bufferLength = cbuf.size
        if (bufferLength - cpos < length) {
            bufs.add(cbuf.copyOf(cpos))
            cbuf = ByteArray((if (bufferLength > length) bufferLength else length) * 2)
            cpos = 0
        }
    }

    fun write(byte: Int) {
        val bufferLength = cbuf.size
        if (cpos == bufferLength) {
            bufs.add(cbuf)
            cbuf = ByteArray(bufferLength * 2)
            cpos = 0
        }
        cbuf[cpos++] = byte.toByte()
    }

    fun writeVarUint(value: Int) {
        var number = value
        while (number > 0x7f) {
            write(0x80 or (0x7f and number))
            number = number ushr 7
        }
        write(0x7f and number)
    }

    /** [value] is an integer of at most 31 bits, or negative zero, whose sign is kept. */
    private fun writeVarInt(value: Double) {
        val isNegative = if (value != 0.0) value < 0 else 1 / value < 0
        var number = abs(value).toInt()
        write((if (number > 0x3f) 0x80 else 0) or (if (isNegative) 0x40 else 0) or (0x3f and number))
        number = number ushr 6
        while (number > 0) {
            write((if (number > 0x7f) 0x80 else 0) or (0x7f and number))
            number = number ushr 7
        }
    }

    fun writeVarString(string: String) {
        val buffer = scratch.string
        if (string.length < buffer.size / 3) {
            val written = encodeInto(string, buffer)
            writeVarUint(written)
            for (i in 0 until written) write(buffer[i].toInt())
        } else {
            writeVarBytes(string.encodeToByteArray())
        }
    }

    private fun writeBytes(bytes: ByteArray) {
        val bufferLength = cbuf.size
        val room = bufferLength - cpos
        val leftLength = if (room < bytes.size) room else bytes.size
        val rightLength = bytes.size - leftLength
        bytes.copyInto(cbuf, cpos, 0, leftLength)
        cpos += leftLength
        if (rightLength > 0) {
            bufs.add(cbuf)
            cbuf = ByteArray(if (bufferLength * 2 > rightLength) bufferLength * 2 else rightLength)
            bytes.copyInto(cbuf, 0, leftLength)
            cpos = rightLength
        }
    }

    private fun writeVarBytes(bytes: ByteArray) {
        writeVarUint(bytes.size)
        writeBytes(bytes)
    }

    private fun writeOnDataView(length: Int): DataView {
        verifyLength(length)
        val view = dataView(cbuf, cpos, length)
        cpos += length
        return view
    }

    private fun isFloat32(number: Double): Boolean {
        val float = scratch.float
        float.setFloat32(0, number.toFloat())
        return float.getFloat32(0).toDouble() == number
    }

    fun writeAny(data: Value) {
        when (data) {
            is StringValue -> {
                write(119)
                writeVarString(data.value)
            }
            is NumberValue -> {
                val number = data.value
                if (abs(number) <= 0x7fffffff && floor(number) == number) {
                    write(125)
                    writeVarInt(number)
                } else if (isFloat32(number)) {
                    write(124)
                    writeOnDataView(4).setFloat32(0, number.toFloat())
                } else {
                    write(123)
                    writeOnDataView(8).setFloat64(0, number)
                }
            }
            is NullValue -> write(126)
            is ArrayValue -> {
                val items = data.items
                write(117)
                writeVarUint(items.size)
                for (i in 0 until items.size) writeAny(items[i])
            }
            is ObjectValue -> {
                val keys = data.keys
                write(118)
                writeVarUint(keys.size)
                for (i in 0 until keys.size) {
                    writeVarString(keys[i])
                    writeAny(data.values[i])
                }
            }
            is BoolValue -> write(if (data.value) 120 else 121)
            is UndefinedValue -> write(127)
            else -> error("a shared type is not plain data")
        }
    }

    fun writeId(id: ID) {
        writeVarUint(id.client)
        writeVarUint(id.clock)
    }

    fun writeParentInfo(isRootKey: Boolean) = writeVarUint(if (isRootKey) 1 else 0)
}

class Decoder(private val bytes: ByteArray) {
    private var position = 0

    fun readUint8(): Int = bytes[position++].toInt() and 0xff

    /** Every number of the format is below 2^31 here. */
    fun readVarUint(): Int {
        val bytes = this.bytes
        val length = bytes.size
        var number = 0
        var shift = 0
        while (position < length) {
            val r = bytes[position++].toInt()
            number = number or ((r and 0x7f) shl shift)
            shift += 7
            if (r >= 0) return number // the high bit is the sign
        }
        error("Unexpected end of array")
    }

    private fun readVarInt(): Double {
        val bytes = this.bytes
        var r = bytes[position++].toInt()
        var number = r and 0x3f
        var shift = 6
        val sign = if ((r and 0x40) > 0) -1.0 else 1.0
        if ((r and 0x80) == 0) return sign * number
        val length = bytes.size
        while (position < length) {
            r = bytes[position++].toInt()
            number = number or ((r and 0x7f) shl shift)
            shift += 7
            if (r >= 0) return sign * number
        }
        error("Unexpected end of array")
    }

    fun readVarString(): String {
        val length = readVarUint()
        val start = position
        position = start + length
        return bytes.decodeToString(start, position, throwOnInvalidSequence = true)
    }

    private fun readDataView(length: Int): DataView {
        val view = dataView(bytes, position, length)
        position += length
        return view
    }

    fun readAny(): Value = when (readUint8()) {
        127 -> UndefinedValue
        126 -> NullValue
        125 -> NumberValue(readVarInt())
        124 -> NumberValue(readDataView(4).getFloat32(0).toDouble())
        123 -> NumberValue(readDataView(8).getFloat64(0))
        121 -> BoolValue(false)
        120 -> BoolValue(true)
        119 -> StringValue(readVarString())
        118 -> {
            val keys = ArrayList<String>()
            val values = ArrayList<Value>()
            for (i in 0 until readVarUint()) {
                keys.add(readVarString())
                values.add(readAny())
            }
            ObjectValue(keys, values)
        }
        117 -> {
            val items = ArrayList<Value>()
            for (i in 0 until readVarUint()) items.add(readAny())
            ArrayValue(items)
        }
        else -> error("Unexpected type of value")
    }

    fun readId(): ID {
        val client = readVarUint()
        return ID(client, readVarUint())
    }

    fun readParentInfo(): Boolean = readVarUint() == 1
}
