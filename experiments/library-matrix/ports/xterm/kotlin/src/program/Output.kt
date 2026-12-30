package program

/** The bytes generated so far, as a pty would hold them. */
class Output {
    var bytes = ByteArray(65536)
        private set
    var length = 0
        private set

    private fun reserve(count: Int) {
        if (length + count > bytes.size) bytes = bytes.copyOf(bytes.size * 2)
    }

    fun byte(value: Int) {
        reserve(1)
        bytes[length++] = value.toByte()
    }

    fun word(word: ByteArray) {
        reserve(word.size)
        for (i in word.indices) bytes[length + i] = word[i]
        length += word.size
    }

    fun ascii(text: String) {
        reserve(text.length)
        for (i in text.indices) bytes[length + i] = text[i].code.toByte()
        length += text.length
    }

    fun number(value: Int) {
        if (value >= 10) number(value / 10)
        byte(48 + value % 10)
    }

    /** CSI with one or two numbers and whatever follows them. */
    fun csi(value: Int, end: String) {
        ascii("\u001b[")
        number(value)
        ascii(end)
    }

    fun csi(first: Int, second: Int, end: String) {
        ascii("\u001b[")
        number(first)
        byte(59)
        number(second)
        ascii(end)
    }

    fun drop(count: Int) {
        bytes.copyInto(bytes, 0, count, length)
        length -= count
    }
}
