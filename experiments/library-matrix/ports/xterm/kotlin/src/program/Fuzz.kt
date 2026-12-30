package program

// The random part of the corpus: any sequence, valid or not.

private val FINALS = listOf(
    "@", " @", "A", " A", "B", "C", "D", "E", "F", "G", "H", "H", "I", "J", "?J", "K", "?K", "L", "M", "P", "S", "T",
    "X", "Z", "`", "a", "b", "c", ">c", "d", "e", "f", "g", "n", "?n", "!p", " q", "r", "r", "s", "u", "t", "'}",
    "'~", "\"q", "y", "=z", "#%x",
)

private val COLORS = listOf(
    "38;5;200", "48;5;17", "38;2;1;2;3", "48;2;250;128;7", "38:5:99", "48:2::9:8:7", "38:2:9:8:7", "58:5:130",
    "58:2::1:2:3", "58;5;44", "38", "48;5", "38;7", "59", "39", "49", "58;2;5",
)

private val MODES = listOf(
    1, 2, 3, 6, 6, 7, 9, 12, 25, 45, 45, 47, 66, 1000, 1002, 1003, 1004, 1005, 1006, 1015, 1016, 1047, 1048, 1049,
    2004, 2026, 8, 67, 77,
)

private val CONTROLS = listOf(
    7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127,
)

private val ESCAPES = encode(
    "\u001b7", "\u001b8", "\u001bD", "\u001bE", "\u001bH", "\u001bM", "\u001b=", "\u001b>", "\u001bc", "\u001bn",
    "\u001bo", "\u001b|", "\u001b}", "\u001b~", "\u001b%@", "\u001b%G", "\u001b(0", "\u001b(B", "\u001b)0",
    "\u001b)A", "\u001b*4", "\u001b+5", "\u001b-C", "\u001b.R", "\u001b/Q", "\u001b(K", "\u001b(Y", "\u001b(E",
    "\u001b(6", "\u001b(Z", "\u001b(H", "\u001b(7", "\u001b(=", "\u001b(<", "\u001b#8", "\u001b#3", "\u001b\\",
    "\u001bz", "\u009b2C", "\u0084", "\u0085", "\u0088",
)

private val STRINGS = encode(
    "\u001b]0;both\u0007", "\u001b]1;icon\u001b\\", "\u001b]2;títle 端\u0007", "\u001b]2;aborted\u0018",
    "\u001b]2\u0007", "\u001b]7;file://host/dir\u0007", "\u001b]x;y\u0007", "\u001b]8;;https://a.test\u0007",
    "\u001b]8;id=7;https://b.test/x;y\u0007", "\u001b]8;k=v:id=;https://c.test\u0007", "\u001b]8;;\u0007",
    "\u001b]8;x;\u0007", "\u001b]8\u0007", "\u009d2;c1\u009c", "\u001bP\$qm\u001b\\", "\u001bP\$qr\u001b\\",
    "\u001bP\$q\"q\u001b\\", "\u001bP\$q\"p\u001b\\", "\u001bP\$q q\u001b\\", "\u001bP\$qz\u001b\\",
    "\u001bP\$qr\u0018", "\u001bP1;2|x\u001b\\", "\u001bP>q\u001b\\", "\u001bPq#0é\u009c", "\u001b_apc\u001b\\",
    "\u001b^pm\u009c", "\u001bXsos\u001b\\",
)

/** Twenty random sequences, malformed ones and invalid UTF-8 included. */
fun Generator.fuzz(cols: Int, rows: Int) = repeat(20) {
    when (random.below(16)) {
        in 0..4 -> control(cols, rows)
        5, 6 -> rendition()
        7 -> out.word(random.pick(ESCAPES))
        8 -> out.byte(random.pick(CONTROLS))
        9 -> out.word(random.pick(STRINGS))
        10 -> mode()
        11 -> repeat(random.below(4) + 1) { out.byte(random.below(256)) }
        12 -> out.word(random.pick(UNICODE_WORDS))
        else -> words(1 + random.below(2))
    }
}

private fun Generator.parameter(cols: Int, rows: Int) {
    when (random.below(7)) {
        0 -> {}
        1 -> out.number(0)
        2 -> out.number(random.below(cols + 3))
        3 -> out.number(random.below(rows + 3))
        4 -> out.number(999)
        else -> out.number(1 + random.below(5))
    }
}

private fun Generator.control(cols: Int, rows: Int) {
    val sequence = random.pick(FINALS)
    val isErase = sequence == "J" || sequence == "?J"
    // ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
    if (isErase) out.ascii("\u001b[1G")
    out.ascii("\u001b[")
    val isPrefixed = sequence.length > 1 && sequence[0] in '<'..'?'
    if (isPrefixed) out.byte(sequence[0].code)
    if (isErase || sequence == "K" || sequence == "?K" || sequence == "g") {
        out.number(random.below(5))
    } else {
        repeat(random.below(4)) { i ->
            if (i > 0) out.byte(59)
            parameter(cols, rows)
        }
    }
    out.ascii(if (isPrefixed) sequence.drop(1) else sequence)
}

private fun Generator.rendition() {
    out.ascii("\u001b[")
    for (left in random.below(5) downTo 0) {
        when (random.below(8)) {
            0 -> out.ascii(random.pick(COLORS))
            1 -> {
                out.ascii("4:")
                out.number(random.below(8))
            }
            2 -> out.number(90 + random.below(20))
            else -> out.number(random.below(60))
        }
        if (left > 0) out.byte(59)
    }
    out.byte(109)
}

private val ANSI_MODES = listOf(2, 4, 12, 20, 99)

private fun Generator.mode() {
    val isQuery = random.below(4) == 0
    if (random.below(5) == 0) {
        out.ascii("\u001b[")
        out.number(random.pick(ANSI_MODES))
    } else {
        out.ascii("\u001b[?")
        out.number(random.pick(MODES))
        if (random.below(4) == 0 && !isQuery) {
            out.byte(59)
            out.number(random.pick(MODES))
        }
    }
    out.ascii(if (isQuery) "\$p" else if (random.below(2) == 0) "h" else "l")
}
