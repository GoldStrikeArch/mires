package input

import parser.Params

// Titles, links and answers to queries.

private const val ESC = "\u001b"

/** What DECRQM answers for a mode. */
private enum class ModeState { NOT_RECOGNIZED, SET, RESET, PERMANENTLY_SET, PERMANENTLY_RESET }

private fun stateOf(value: Boolean) = if (value) ModeState.SET else ModeState.RESET

fun InputHandler.deviceAttributesPrimary(params: Params): Boolean {
    if (params[0] == 0) onReply("$ESC[?1;2c")
    return true
}

fun InputHandler.deviceAttributesSecondary(params: Params): Boolean {
    if (params[0] == 0) onReply("$ESC[>0;276;0c")
    return true
}

fun InputHandler.deviceStatus(params: Params): Boolean {
    when (params[0]) {
        5 -> onReply("$ESC[0n")
        6 -> onReply("$ESC[${buffer.y + 1};${buffer.x + 1}R")
    }
    return true
}

fun InputHandler.deviceStatusPrivate(params: Params): Boolean {
    if (params[0] == 6) onReply("$ESC[?${buffer.y + 1};${buffer.x + 1}R")
    return true
}

fun InputHandler.requestMode(params: Params): Boolean {
    val mode = params[0]
    val state = when (mode) {
        2 -> ModeState.PERMANENTLY_RESET
        4 -> stateOf(modes.insert)
        12 -> ModeState.PERMANENTLY_SET
        20 -> stateOf(convertEol)
        else -> ModeState.NOT_RECOGNIZED
    }
    onReply("$ESC[$mode;${state.ordinal}\$y")
    return true
}

fun InputHandler.requestModePrivate(params: Params): Boolean {
    val mode = params[0]
    val state = when (mode) {
        1 -> stateOf(modes.applicationCursorKeys)
        6 -> stateOf(modes.origin)
        7 -> stateOf(modes.wraparound)
        8 -> ModeState.PERMANENTLY_SET
        9 -> stateOf(mouseProtocol == MouseProtocol.X10)
        12 -> stateOf(cursorBlink)
        25 -> stateOf(!cursorHidden)
        45 -> stateOf(modes.reverseWraparound)
        66 -> stateOf(modes.applicationKeypad)
        67, 1005, 1015 -> ModeState.PERMANENTLY_RESET
        1000 -> stateOf(mouseProtocol == MouseProtocol.VT200)
        1002 -> stateOf(mouseProtocol == MouseProtocol.DRAG)
        1003 -> stateOf(mouseProtocol == MouseProtocol.ANY)
        1004 -> stateOf(modes.sendFocus)
        1006 -> stateOf(mouseEncoding == MouseEncoding.SGR)
        1016 -> stateOf(mouseEncoding == MouseEncoding.SGR_PIXELS)
        1048 -> ModeState.SET
        47, 1047, 1049 -> stateOf(service.buffers.isAlternate)
        2004 -> stateOf(modes.bracketedPaste)
        2026 -> stateOf(modes.synchronizedOutput)
        else -> ModeState.NOT_RECOGNIZED
    }
    onReply("$ESC[?$mode;${state.ordinal}\$y")
    return true
}

/** DECRQSS. */
fun InputHandler.requestStatusString(request: String): Boolean {
    val status = when (request) {
        "\"q" -> "P1\$r${if (attributes.isProtected) 1 else 0}\"q"
        "\"p" -> "P1\$r61;1\"p"
        "r" -> "P1\$r${buffer.scrollTop + 1};${buffer.scrollBottom + 1}r"
        "m" -> "P1\$r0m"
        // The style option is a block, 2, or 1 if it blinks.
        " q" -> "P1\$r${if (cursorBlink) 1 else 2} q"
        else -> "P0\$r"
    }
    onReply("$ESC$status$ESC\\")
    return true
}

fun InputHandler.setTitle(data: String): Boolean {
    windowTitle = data
    return true
}

fun InputHandler.setIconName(data: String): Boolean {
    iconName = data
    return true
}

/** OSC 8: `params;uri` opens a link and `;` closes it. */
fun InputHandler.setHyperlink(data: String): Boolean {
    if (';' !in data) return true
    val params = data.substringBefore(';').trim()
    val uri = data.substringAfter(';')
    when {
        uri.isNotEmpty() -> openHyperlink(params, uri)
        params.isNotEmpty() -> return false
        else -> closeHyperlink()
    }
    return true
}

private fun InputHandler.openHyperlink(params: String, uri: String) {
    if (attributes.extended.urlId != 0) closeHyperlink()
    val id = params.split(':').firstOrNull { it.startsWith("id=") }?.removePrefix("id=")?.ifEmpty { null }
    val urlId = links.register(buffer.markers, id, uri, buffer.row)
    attributes.updateExtended(attributes.extended.withUrlId(urlId))
}

private fun InputHandler.closeHyperlink() = attributes.updateExtended(attributes.extended.withUrlId(0))
