package parser

import input.CharProperties
import parser.ParserAction.*

typealias CsiHandler = (Params) -> Boolean
typealias PrintHandler = (codepoints: IntArray, start: Int, end: Int) -> Unit

/** Prefix, intermediates and final byte of a sequence, one byte each. */
private fun identifier(id: String) = id.fold(0) { identifier, byte -> identifier shl 8 or byte.code }

class EscapeSequenceParser(private val print: PrintHandler) {
    private val executeHandlers = HashMap<Int, () -> Unit>()
    private val csiHandlers = HashMap<Int, MutableList<CsiHandler>>()
    private val escHandlers = HashMap<Int, () -> Unit>()
    private val osc = OscParser()
    private val dcs = DcsParser()

    private var state = ParserState.GROUND
    private val params = Params().apply { reset() }
    private var collect = 0

    /** The character that a combining character would join, if one was just printed. */
    var preceding = CharProperties.NONE

    init {
        // The second half of a string terminator, ESC \.
        onEsc("\\") {}
    }

    fun onCsi(id: String, handler: CsiHandler) {
        csiHandlers.getOrPut(identifier(id)) { mutableListOf() } += handler
    }

    fun onEsc(id: String, handler: () -> Unit) {
        escHandlers[identifier(id)] = handler
    }

    fun onExecute(code: Int, handler: () -> Unit) {
        executeHandlers[code] = handler
    }

    fun onOsc(id: Int, handler: OscHandler) = osc.register(id, handler)

    fun onDcs(id: String, handler: DcsHandler) = dcs.register(identifier(id), handler)

    fun reset() {
        state = ParserState.GROUND
        osc.reset()
        dcs.reset()
        clear()
        preceding = CharProperties.NONE
    }

    private fun clear() {
        params.reset()
        collect = 0
    }

    /** Runs the handlers of a control sequence. Unknown sequences are ignored. */
    private fun dispatchCsi(code: Int) {
        val handlers = csiHandlers[collect shl 8 or code] ?: return
        for (i in handlers.lastIndex downTo 0) {
            if (handlers[i](params)) return
        }
    }

    /** Reads parameter characters from [start] on and returns where they end. */
    private fun readParams(data: IntArray, start: Int, length: Int): Int {
        var position = start
        while (position < length && data[position] in 0x30..0x3b) {
            when (val code = data[position++]) {
                0x3b -> params.addParam(0)
                0x3a -> params.addSubParam(-1)
                else -> params.addDigit(code - 48)
            }
        }
        return position
    }

    fun parse(data: IntArray, length: Int) {
        val table = VT500_TRANSITION_TABLE
        var i = 0
        while (i < length) {
            val code = data[i]
            val transition = table.lookup(state, code)
            var next = table.state(transition)
            var end = i + 1
            when (table.action(transition)) {
                PRINT -> {
                    // Printable characters are handed over in runs.
                    while (end < length && isPrintable(data[end])) end++
                    print(data, i, end)
                }
                EXECUTE -> {
                    executeHandlers[code]?.invoke()
                    preceding = CharProperties.NONE
                }
                IGNORE, ERROR -> {}
                CSI_DISPATCH -> {
                    dispatchCsi(code)
                    preceding = CharProperties.NONE
                }
                PARAM -> end = readParams(data, i, length)
                COLLECT -> collect = collect shl 8 or code
                ESC_DISPATCH -> {
                    escHandlers[collect shl 8 or code]?.invoke()
                    preceding = CharProperties.NONE
                }
                CLEAR -> clear()
                DCS_HOOK -> dcs.hook(collect shl 8 or code, params)
                DCS_PUT -> {
                    while (end < length && !endsDcsRun(data[end])) end++
                    dcs.put(data, i, end)
                }
                DCS_UNHOOK -> {
                    dcs.unhook(code != 0x18 && code != 0x1a)
                    if (code == 0x1b) next = ParserState.ESCAPE
                    clear()
                    preceding = CharProperties.NONE
                }
                OSC_START -> osc.start()
                OSC_PUT -> {
                    while (end < length && !endsOscRun(data[end])) end++
                    osc.put(data, i, end)
                }
                OSC_END -> {
                    osc.end(code != 0x18 && code != 0x1a)
                    if (code == 0x1b) next = ParserState.ESCAPE
                    clear()
                    preceding = CharProperties.NONE
                }
            }
            state = next
            i = end
        }
    }

    private fun isPrintable(code: Int) = code >= 0x20 && (code <= 0x7e || code >= NON_ASCII_PRINTABLE)

    private fun endsDcsRun(code: Int) =
        code == 0x18 || code == 0x1a || code == 0x1b || code in 0x80 until NON_ASCII_PRINTABLE

    private fun endsOscRun(code: Int) = code < 0x20 || code in 0x80 until NON_ASCII_PRINTABLE
}
