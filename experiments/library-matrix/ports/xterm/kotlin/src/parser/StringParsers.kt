package parser

import buffer.codepointToString

// Handlers for the two kinds of sequences that carry a string: OSC and DCS.

/** Handlers return whether they handled the sequence; if not, the one registered before is asked. */
typealias OscHandler = (data: String) -> Boolean
typealias DcsHandler = (data: String, params: Params) -> Boolean

/** Longer payloads are dropped. */
private const val PAYLOAD_LIMIT = 10_000_000

/** Collects the payload for one handler. */
private class Payload<H>(val handler: H) {
    private val data = StringBuilder()
    private var hitLimit = false

    fun start() {
        data.clear()
        hitLimit = false
    }

    fun put(codepoints: IntArray, start: Int, end: Int) {
        if (hitLimit) return
        for (i in start until end) data.append(codepointToString(codepoints[i]))
        if (data.length > PAYLOAD_LIMIT) {
            data.clear()
            hitLimit = true
        }
    }

    /** Runs the handler if the string ended well. */
    fun end(success: Boolean, run: (H, String) -> Boolean): Boolean {
        val handled = !hitLimit && success && run(handler, data.toString())
        start()
        return handled
    }
}

private fun <H> List<Payload<H>>.start() = forEach { it.start() }

private fun <H> List<Payload<H>>.put(codepoints: IntArray, start: Int, end: Int) =
    asReversed().forEach { it.put(codepoints, start, end) }

/** Newest handler first; the ones after the first that handles the sequence are told it failed. */
private fun <H> List<Payload<H>>.end(success: Boolean, run: (H, String) -> Boolean) {
    var open = success
    for (payload in asReversed()) {
        if (payload.end(open, run)) open = false
    }
}

private enum class OscState { START, ID, PAYLOAD, ABORT }

/** `OSC id ; payload ST`. */
class OscParser {
    private val handlers = HashMap<Int, MutableList<Payload<OscHandler>>>()
    private var state = OscState.START
    private var id = -1

    private val active: List<Payload<OscHandler>> get() = handlers[id].orEmpty()

    fun register(id: Int, handler: OscHandler) {
        handlers.getOrPut(id) { mutableListOf() } += Payload(handler)
    }

    fun reset() {
        if (state == OscState.PAYLOAD) active.end(false) { _, _ -> false }
        id = -1
        state = OscState.START
    }

    fun start() {
        reset()
        state = OscState.ID
    }

    fun put(codepoints: IntArray, start: Int, end: Int) {
        if (state == OscState.ABORT) return
        var position = start
        if (state == OscState.ID) {
            while (position < end) {
                val code = codepoints[position++]
                if (code == 0x3b) {
                    state = OscState.PAYLOAD
                    active.start()
                    break
                }
                if (code !in 0x30..0x39) {
                    state = OscState.ABORT
                    return
                }
                id = saturatingAppend(maxOf(id, 0), code - 48)
            }
        }
        if (state == OscState.PAYLOAD && end > position) active.put(codepoints, position, end)
    }

    fun end(success: Boolean) {
        if (state == OscState.START) return
        if (state != OscState.ABORT) {
            if (state == OscState.ID) active.start()
            active.end(success) { handler, data -> handler(data) }
        }
        id = -1
        state = OscState.START
    }
}

/** `DCS params intermediates final payload ST`. */
class DcsParser {
    private val handlers = HashMap<Int, MutableList<Payload<DcsHandler>>>()
    private var active: List<Payload<DcsHandler>> = emptyList()
    private var params = Params()

    fun register(identifier: Int, handler: DcsHandler) {
        handlers.getOrPut(identifier) { mutableListOf() } += Payload(handler)
    }

    fun reset() {
        active.end(false) { _, _ -> false }
        active = emptyList()
    }

    fun hook(identifier: Int, params: Params) {
        reset()
        active = handlers[identifier].orEmpty()
        if (active.isEmpty()) return
        this.params = params.copy()
        active.start()
    }

    fun put(codepoints: IntArray, start: Int, end: Int) = active.put(codepoints, start, end)

    fun unhook(success: Boolean) {
        active.end(success) { handler, data -> handler(data, params) }
        active = emptyList()
    }
}
