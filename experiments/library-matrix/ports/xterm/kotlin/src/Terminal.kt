import buffer.BufferOptions
import input.InputHandler
import input.Utf16Decoder
import input.Utf8Decoder

/** Code points decoded and parsed at a time. */
private const val MAX_PARSE_BUFFER_LENGTH = 131072

private const val MINIMUM_COLS = 2
private const val MINIMUM_ROWS = 1

/** The terminal core: bytes in, a grid of cells out. */
class Terminal(options: BufferOptions, cols: Int, rows: Int, onReply: (String) -> Unit) {
    val input = InputHandler(options, maxOf(cols, MINIMUM_COLS), maxOf(rows, MINIMUM_ROWS), onReply)
    private val utf16 = Utf16Decoder()
    private val utf8 = Utf8Decoder()
    private var parseBuffer = IntArray(4096)

    fun write(data: String) =
        parse(0, data.length) { start, end -> utf16.decode(data, start, end, parseBuffer) }

    /** Writes the bytes from [start] to [end]. */
    fun write(data: ByteArray, start: Int, end: Int) =
        parse(start, end) { from, to -> utf8.decode(data, from, to, parseBuffer) }

    private inline fun parse(start: Int, end: Int, decode: (start: Int, end: Int) -> Int) {
        val needed = minOf(end - start, MAX_PARSE_BUFFER_LENGTH)
        if (parseBuffer.size < needed) parseBuffer = IntArray(needed)
        input.dirtyRows.clear(input.buffer.y)
        for (from in start until end step MAX_PARSE_BUFFER_LENGTH) {
            val size = decode(from, minOf(from + MAX_PARSE_BUFFER_LENGTH, end))
            input.parser.parse(parseBuffer, size)
        }
    }

    fun resize(cols: Int, rows: Int) {
        val service = input.service
        if (cols == service.cols && rows == service.rows) return
        service.resize(maxOf(cols, MINIMUM_COLS), maxOf(rows, MINIMUM_ROWS))
    }
}
