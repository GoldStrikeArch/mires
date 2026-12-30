package input

// Incremental decoders from UTF-16 and UTF-8 chunks to code points. Both keep a character that is
// cut at the end of a chunk and drop byte order marks.

private const val BYTE_ORDER_MARK = 0xfeff

private fun joinSurrogates(high: Int, low: Int) = (high - 0xd800) * 0x400 + low - 0xdc00 + 0x10000

/** Unpaired surrogates pass through. */
class Utf16Decoder {
    private var interim = 0

    /** Returns the number of code points written to [target]. */
    fun decode(input: String, start: Int, end: Int, target: IntArray): Int {
        if (start == end) return 0
        var size = 0
        var i = start
        if (interim != 0) {
            val second = input[i++]
            if (second.isLowSurrogate()) {
                target[size++] = joinSurrogates(interim, second.code)
            } else {
                target[size++] = interim
                target[size++] = second.code
            }
            interim = 0
        }
        while (i < end) {
            val char = input[i++]
            if (char.isHighSurrogate()) {
                if (i >= end) {
                    interim = char.code
                    return size
                }
                val second = input[i++]
                if (second.isLowSurrogate()) {
                    target[size++] = joinSurrogates(char.code, second.code)
                } else {
                    target[size++] = char.code
                    target[size++] = second.code
                }
            } else if (char.code != BYTE_ORDER_MARK) {
                target[size++] = char.code
            }
        }
        return size
    }
}

private fun isContinuation(byte: Int) = byte and 0xc0 == 0x80

/** The length of a sequence by its first byte; 4 for anything that is not 2 or 3. */
private fun sequenceLength(byte: Int) = when {
    byte and 0xe0 == 0xc0 -> 2
    byte and 0xf0 == 0xe0 -> 3
    else -> 4
}

/** Whether a sequence of [length] bytes may encode the code point. */
private fun isValid(codepoint: Int, length: Int) = when (length) {
    2 -> codepoint >= 0x80
    3 -> codepoint >= 0x800 && codepoint !in 0xd800..0xdfff && codepoint != BYTE_ORDER_MARK
    else -> codepoint in 0x10000..0x10ffff
}

/** Malformed sequences are skipped. */
class Utf8Decoder {
    private val interim = IntArray(3)

    /** Returns the number of code points written to [target]. */
    fun decode(input: ByteArray, start: Int, end: Int, target: IntArray): Int {
        if (start == end) return 0
        var size = 0
        var i = start
        if (interim[0] != 0) {
            val type = sequenceLength(interim[0])
            var codepoint = interim[0] and (0x7f shr type)
            // The original looks for the end of the kept bytes by their payload, so it also stops
            // at a continuation byte 0x80 and then expects one byte too many.
            var position = 1
            while (position < 3 && interim[position] and 0x3f != 0) {
                codepoint = codepoint shl 6 or (interim[position++] and 0x3f)
            }
            var isComplete = true
            repeat(type - position) {
                if (!isComplete) return@repeat
                if (i >= end) return 0
                val byte = input[i].toInt()
                if (isContinuation(byte)) {
                    i++
                    if (position < 3) interim[position] = byte
                    position++
                    codepoint = codepoint shl 6 or (byte and 0x3f)
                } else {
                    isComplete = false
                }
            }
            if (isComplete) {
                if (isValid(codepoint, type)) target[size++] = codepoint else if (type == 2) i--
            }
            interim.fill(0)
        }

        val fourStop = end - 4
        while (i < end) {
            // ASCII, four at a time. Bytes are signed: ASCII is what is not negative.
            while (i < fourStop && input[i] >= 0 && input[i + 1] >= 0 && input[i + 2] >= 0 && input[i + 3] >= 0) {
                target[size++] = input[i].toInt()
                target[size++] = input[i + 1].toInt()
                target[size++] = input[i + 2].toInt()
                target[size++] = input[i + 3].toInt()
                i += 4
            }
            val first = input[i++].toInt() and 0xff
            if (first < 0x80) {
                target[size++] = first
                continue
            }
            if (first !in 0xc0 until 0xf8) continue
            val expected = sequenceLength(first)
            var codepoint = first and (0x7f shr expected)
            var taken = 1
            while (taken < expected) {
                if (i >= end) {
                    for (kept in 0 until taken) interim[kept] = input[i - taken + kept].toInt() and 0xff
                    return size
                }
                val byte = input[i].toInt()
                if (!isContinuation(byte)) break
                codepoint = codepoint shl 6 or (byte and 0x3f)
                i++
                taken++
            }
            if (taken < expected) continue
            if (isValid(codepoint, expected)) target[size++] = codepoint else if (expected == 2) i--
        }
        return size
    }
}
