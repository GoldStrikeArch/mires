package parser

import parser.ParserAction.*
import parser.ParserState.*

// The transition table, after https://vt100.net/emu/dec_ansi_parser

enum class ParserState {
    GROUND, ESCAPE, ESCAPE_INTERMEDIATE, CSI_ENTRY, CSI_PARAM, CSI_INTERMEDIATE, CSI_IGNORE, SOS_PM_APC_STRING,
    OSC_STRING, DCS_ENTRY, DCS_PARAM, DCS_IGNORE, DCS_INTERMEDIATE, DCS_PASSTHROUGH,
}

enum class ParserAction {
    IGNORE, ERROR, PRINT, EXECUTE, OSC_START, OSC_PUT, OSC_END, CSI_DISPATCH, PARAM, COLLECT, ESC_DISPATCH, CLEAR,
    DCS_HOOK, DCS_PUT, DCS_UNHOOK,
}

/** Stands for every printable character outside of ASCII. */
const val NON_ASCII_PRINTABLE = 0xa0

/** One entry per state and character: the action in the upper four bits, the next state below. */
class TransitionTable(length: Int, action: ParserAction, next: ParserState) {
    private val table = IntArray(length) { entry(action, next) }
    private val states = ParserState.entries.toTypedArray()
    private val actions = ParserAction.entries.toTypedArray()

    private fun entry(action: ParserAction, next: ParserState) = action.ordinal shl 4 or next.ordinal

    fun add(code: Int, state: ParserState, action: ParserAction, next: ParserState) {
        table[state.ordinal shl 8 or code] = entry(action, next)
    }

    fun addMany(codes: Iterable<Int>, state: ParserState, action: ParserAction, next: ParserState) {
        for (code in codes) add(code, state, action, next)
    }

    fun lookup(state: ParserState, code: Int) = table[state.ordinal shl 8 or minOf(code, NON_ASCII_PRINTABLE)]

    fun action(transition: Int) = actions[transition shr 4]

    fun state(transition: Int) = states[transition and 15]
}

val VT500_TRANSITION_TABLE = buildTable()

private fun buildTable(): TransitionTable {
    val printables = 0x20 until 0x7f
    val digits = 0x30 until 0x3c
    val prefixes = 0x3c..0x3f
    val intermediates = 0x20 until 0x30
    val finals = 0x40 until 0x7f
    val executables = (0x00 until 0x18) + 0x19 + (0x1c until 0x20)

    val table = TransitionTable(4095, ERROR, GROUND)
    table.addMany(printables, GROUND, PRINT, GROUND)
    for (state in ParserState.entries) {
        table.addMany(listOf(0x18, 0x1a, 0x99, 0x9a), state, EXECUTE, GROUND)
        table.addMany(0x80 until 0x90, state, EXECUTE, GROUND)
        table.addMany(0x90 until 0x98, state, EXECUTE, GROUND)
        table.add(0x9c, state, IGNORE, GROUND)
        table.add(0x1b, state, CLEAR, ESCAPE)
        table.add(0x9d, state, OSC_START, OSC_STRING)
        table.addMany(listOf(0x98, 0x9e, 0x9f), state, IGNORE, SOS_PM_APC_STRING)
        table.add(0x9b, state, CLEAR, CSI_ENTRY)
        table.add(0x90, state, CLEAR, DCS_ENTRY)
    }
    // Executables and DEL.
    table.addMany(executables, GROUND, EXECUTE, GROUND)
    table.addMany(executables, ESCAPE, EXECUTE, ESCAPE)
    table.add(0x7f, ESCAPE, IGNORE, ESCAPE)
    table.addMany(executables, OSC_STRING, IGNORE, OSC_STRING)
    table.addMany(executables, CSI_ENTRY, EXECUTE, CSI_ENTRY)
    table.add(0x7f, CSI_ENTRY, IGNORE, CSI_ENTRY)
    table.addMany(executables, CSI_PARAM, EXECUTE, CSI_PARAM)
    table.add(0x7f, CSI_PARAM, IGNORE, CSI_PARAM)
    table.addMany(executables, CSI_IGNORE, EXECUTE, CSI_IGNORE)
    table.addMany(executables, CSI_INTERMEDIATE, EXECUTE, CSI_INTERMEDIATE)
    table.add(0x7f, CSI_INTERMEDIATE, IGNORE, CSI_INTERMEDIATE)
    table.addMany(executables, ESCAPE_INTERMEDIATE, EXECUTE, ESCAPE_INTERMEDIATE)
    table.add(0x7f, ESCAPE_INTERMEDIATE, IGNORE, ESCAPE_INTERMEDIATE)
    // OSC.
    table.add(0x5d, ESCAPE, OSC_START, OSC_STRING)
    table.addMany(printables, OSC_STRING, OSC_PUT, OSC_STRING)
    table.add(0x7f, OSC_STRING, OSC_PUT, OSC_STRING)
    table.addMany(listOf(0x9c, 0x1b, 0x18, 0x1a, 0x07), OSC_STRING, OSC_END, GROUND)
    table.addMany(0x1c until 0x20, OSC_STRING, IGNORE, OSC_STRING)
    // SOS, PM and APC do nothing.
    table.addMany(listOf(0x58, 0x5e, 0x5f), ESCAPE, IGNORE, SOS_PM_APC_STRING)
    table.addMany(printables, SOS_PM_APC_STRING, IGNORE, SOS_PM_APC_STRING)
    table.addMany(executables, SOS_PM_APC_STRING, IGNORE, SOS_PM_APC_STRING)
    table.add(0x9c, SOS_PM_APC_STRING, IGNORE, GROUND)
    table.add(0x7f, SOS_PM_APC_STRING, IGNORE, SOS_PM_APC_STRING)
    // CSI.
    table.add(0x5b, ESCAPE, CLEAR, CSI_ENTRY)
    table.addMany(finals, CSI_ENTRY, CSI_DISPATCH, GROUND)
    table.addMany(digits, CSI_ENTRY, PARAM, CSI_PARAM)
    table.addMany(prefixes, CSI_ENTRY, COLLECT, CSI_PARAM)
    table.addMany(digits, CSI_PARAM, PARAM, CSI_PARAM)
    table.addMany(finals, CSI_PARAM, CSI_DISPATCH, GROUND)
    table.addMany(prefixes, CSI_PARAM, IGNORE, CSI_IGNORE)
    table.addMany(0x20 until 0x40, CSI_IGNORE, IGNORE, CSI_IGNORE)
    table.add(0x7f, CSI_IGNORE, IGNORE, CSI_IGNORE)
    table.addMany(finals, CSI_IGNORE, IGNORE, GROUND)
    table.addMany(intermediates, CSI_ENTRY, COLLECT, CSI_INTERMEDIATE)
    table.addMany(intermediates, CSI_INTERMEDIATE, COLLECT, CSI_INTERMEDIATE)
    table.addMany(0x30 until 0x40, CSI_INTERMEDIATE, IGNORE, CSI_IGNORE)
    table.addMany(finals, CSI_INTERMEDIATE, CSI_DISPATCH, GROUND)
    table.addMany(intermediates, CSI_PARAM, COLLECT, CSI_INTERMEDIATE)
    // ESC.
    table.addMany(intermediates, ESCAPE, COLLECT, ESCAPE_INTERMEDIATE)
    table.addMany(intermediates, ESCAPE_INTERMEDIATE, COLLECT, ESCAPE_INTERMEDIATE)
    table.addMany(0x30 until 0x7f, ESCAPE_INTERMEDIATE, ESC_DISPATCH, GROUND)
    table.addMany(0x30 until 0x50, ESCAPE, ESC_DISPATCH, GROUND)
    table.addMany(0x51 until 0x58, ESCAPE, ESC_DISPATCH, GROUND)
    table.addMany(listOf(0x59, 0x5a, 0x5c), ESCAPE, ESC_DISPATCH, GROUND)
    table.addMany(0x60 until 0x7f, ESCAPE, ESC_DISPATCH, GROUND)
    // DCS.
    table.add(0x50, ESCAPE, CLEAR, DCS_ENTRY)
    table.addMany(executables, DCS_ENTRY, IGNORE, DCS_ENTRY)
    table.add(0x7f, DCS_ENTRY, IGNORE, DCS_ENTRY)
    table.addMany(0x1c until 0x20, DCS_ENTRY, IGNORE, DCS_ENTRY)
    table.addMany(intermediates, DCS_ENTRY, COLLECT, DCS_INTERMEDIATE)
    table.addMany(digits, DCS_ENTRY, PARAM, DCS_PARAM)
    table.addMany(prefixes, DCS_ENTRY, COLLECT, DCS_PARAM)
    table.addMany(executables, DCS_IGNORE, IGNORE, DCS_IGNORE)
    table.addMany(0x20 until 0x80, DCS_IGNORE, IGNORE, DCS_IGNORE)
    table.addMany(0x1c until 0x20, DCS_IGNORE, IGNORE, DCS_IGNORE)
    table.addMany(executables, DCS_PARAM, IGNORE, DCS_PARAM)
    table.add(0x7f, DCS_PARAM, IGNORE, DCS_PARAM)
    table.addMany(0x1c until 0x20, DCS_PARAM, IGNORE, DCS_PARAM)
    table.addMany(digits, DCS_PARAM, PARAM, DCS_PARAM)
    table.addMany(prefixes, DCS_PARAM, IGNORE, DCS_IGNORE)
    table.addMany(intermediates, DCS_PARAM, COLLECT, DCS_INTERMEDIATE)
    table.addMany(executables, DCS_INTERMEDIATE, IGNORE, DCS_INTERMEDIATE)
    table.add(0x7f, DCS_INTERMEDIATE, IGNORE, DCS_INTERMEDIATE)
    table.addMany(0x1c until 0x20, DCS_INTERMEDIATE, IGNORE, DCS_INTERMEDIATE)
    table.addMany(intermediates, DCS_INTERMEDIATE, COLLECT, DCS_INTERMEDIATE)
    table.addMany(0x30 until 0x40, DCS_INTERMEDIATE, IGNORE, DCS_IGNORE)
    table.addMany(finals, DCS_INTERMEDIATE, DCS_HOOK, DCS_PASSTHROUGH)
    table.addMany(finals, DCS_PARAM, DCS_HOOK, DCS_PASSTHROUGH)
    table.addMany(finals, DCS_ENTRY, DCS_HOOK, DCS_PASSTHROUGH)
    table.addMany(executables, DCS_PASSTHROUGH, DCS_PUT, DCS_PASSTHROUGH)
    table.addMany(printables, DCS_PASSTHROUGH, DCS_PUT, DCS_PASSTHROUGH)
    table.add(0x7f, DCS_PASSTHROUGH, IGNORE, DCS_PASSTHROUGH)
    table.addMany(listOf(0x1b, 0x9c, 0x18, 0x1a), DCS_PASSTHROUGH, DCS_UNHOOK, GROUND)
    // Printable characters outside of ASCII.
    table.add(NON_ASCII_PRINTABLE, GROUND, PRINT, GROUND)
    table.add(NON_ASCII_PRINTABLE, OSC_STRING, OSC_PUT, OSC_STRING)
    table.add(NON_ASCII_PRINTABLE, CSI_IGNORE, IGNORE, CSI_IGNORE)
    table.add(NON_ASCII_PRINTABLE, DCS_IGNORE, IGNORE, DCS_IGNORE)
    table.add(NON_ASCII_PRINTABLE, DCS_PASSTHROUGH, DCS_PUT, DCS_PASSTHROUGH)
    return table
}
