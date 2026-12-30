// The xterm.js 6.0.0 terminal core in Kotlin, driven as libraries/xterm/program.mjs drives the npm
// package. This file is the boundary: the input is read through an external interface and the
// result is built as plain JS objects.

import buffer.BufferOptions
import kotlin.js.Json
import kotlin.js.json
import program.Generator
import program.Session
import program.fuzz

external interface Input {
    val cols: Int
    val rows: Int
    val scrollback: Int
    val reflowCursorLine: Boolean
    val encoding: String
    val writes: Array<String>
    val split: Int
    val repeat: Int
    val sizes: Array<Array<Int>>
    val salt: Int
    val schedule: Array<String>
    val bytes: Int
    val chunk: Int
    val resizeEvery: Int
    val detail: Boolean
}

/** Scripted writes: strings as they are (UTF-16), or one byte per character (UTF-8 input). */
private fun script(session: Session, input: Input) {
    val isUtf16 = input.encoding == "utf16"
    repeat(input.repeat) {
        for (text in input.writes) {
            for (part in if (input.split > 0) text.chunked(input.split) else listOf(text)) {
                when {
                    part.isEmpty() -> {}
                    isUtf16 -> session.write(part)
                    else -> session.write(ByteArray(part.length) { part[it].code.toByte() }, 0, part.length)
                }
            }
        }
        for ((cols, rows) in input.sizes) session.resize(cols, rows)
    }
}

/**
 * Generated writes: operations in the order of `schedule` until `bytes` are produced, cut into
 * chunks of random size that ignore sequence and character boundaries. Resizes fall between
 * chunks, wherever the output happens to be cut.
 */
private fun generate(session: Session, input: Input) {
    if (input.schedule.isEmpty()) return
    val service = session.terminal.input.service
    val generator = Generator(input.salt)
    val out = generator.out
    val random = generator.random
    var produced = 0
    var size = 1 + random.below(input.chunk)
    var step = 0
    while (produced < input.bytes) {
        val before = out.length
        when (input.schedule[step % input.schedule.size]) {
            "log" -> generator.log()
            "frame" -> generator.frame(service.cols, service.rows)
            "unicode" -> generator.unicode()
            "long" -> generator.long()
            "fuzz" -> generator.fuzz(service.cols, service.rows)
        }
        produced += out.length - before
        var start = 0
        while (out.length - start >= size) {
            session.write(out.bytes, start, start + size)
            start += size
            size = 1 + random.below(input.chunk)
        }
        out.drop(start)
        if (input.resizeEvery > 0 && step % input.resizeEvery == input.resizeEvery - 1) {
            // Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md).
            session.resize(
                4 + 4 * ((input.cols shr 3) + random.below(input.cols shr 2)),
                maxOf(input.rows shr 1, 1) + random.below(input.rows + 1),
            )
        }
        step++
    }
    if (out.length > 0) session.write(out.bytes, 0, out.length)
}

private fun result(session: Session): Json {
    val terminal = session.terminal.input
    val buffers = terminal.service.buffers
    val active = buffers.active
    val result = json(
        "writes" to session.writes,
        "bytes" to session.bytes,
        "resizes" to session.resizes,
        "cols" to terminal.service.cols,
        "rows" to terminal.service.rows,
        "screen" to if (buffers.isAlternate) "alt" else "normal",
        "cursor" to arrayOf(active.x, active.y),
        "base" to active.ybase,
        "lines" to arrayOf(buffers.normal.lines.length, buffers.alternate.lines.length),
        "title" to terminal.windowTitle,
        "links" to terminal.links.links.size,
        "replies" to session.replyCount,
        "hash" to session.hash,
    )
    if (!session.detail) return result
    val modes = terminal.modes
    result["icon"] = terminal.iconName
    result["answers"] = session.replies.toTypedArray()
    result["modes"] = json(
        "insert" to modes.insert,
        "convertEol" to terminal.convertEol,
        "applicationCursor" to modes.applicationCursorKeys,
        "applicationKeypad" to modes.applicationKeypad,
        "bracketedPaste" to modes.bracketedPaste,
        "origin" to modes.origin,
        "reverseWraparound" to modes.reverseWraparound,
        "sendFocus" to modes.sendFocus,
        "synchronizedOutput" to modes.synchronizedOutput,
        "wraparound" to modes.wraparound,
        "cursorHidden" to terminal.cursorHidden,
        "cursorBlink" to terminal.cursorBlink,
        "cursorShape" to (modes.cursorShape?.name?.lowercase() ?: "default"),
        "cursorShapeBlink" to modes.cursorShapeBlink,
        "mouse" to terminal.mouseProtocol.name,
        "mouseEncoding" to terminal.mouseEncoding.name,
    )
    result["text"] = Array(active.lines.length) { active.lines[it]!!.trimmedText() }
    return result
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Json {
    val options = BufferOptions(input.scrollback, input.reflowCursorLine)
    val session = Session(options, input.cols, input.rows, input.detail)
    script(session, input)
    generate(session, input)
    session.finish()
    return result(session)
}
