package program

/** Realistic terminal output, one operation at a time. */
class Generator(seed: Int) {
    val random = Random(seed)
    val out = Output()
    private var fullScreen = false

    fun words(count: Int) {
        repeat(count) { i ->
            if (i > 0) out.byte(32)
            out.word(random.pick(PHRASES))
        }
    }

    /** Leaves the alternate screen before anything that belongs to the shell. */
    private fun shell() {
        if (!fullScreen) return
        fullScreen = false
        out.ascii("\u001b[?25h\u001b[?1049l\u001b[23;0;0t\u001b[?1002l\u001b[?1006l\u001b[?2004l\u001b[?1l\u001b>")
    }

    /** Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line. */
    fun log() {
        shell()
        repeat(8) { logLine() }
    }

    private fun logLine() {
        out.ascii("\u001b[90m2026-01-")
        out.number(10 + random.below(20))
        out.byte(84)
        out.number(10 + random.below(14))
        out.byte(58)
        out.number(10 + random.below(50))
        out.ascii("Z\u001b[39m ")
        val level = random.pick(LEVELS)
        out.ascii("\u001b[1;")
        out.number(level.color)
        out.byte(109)
        out.word(level.name)
        out.ascii("\u001b[0m ")
        out.csi(38, 5, ";")
        out.number(random.below(256))
        out.byte(109)
        out.word(random.pick(PHRASES))
        out.ascii("\u001b[m ")
        words(1 + random.below(4))
        when (random.below(8)) {
            0 -> {
                out.ascii(" \u001b]8;id=")
                out.number(random.below(20))
                out.ascii(";https://example.test/")
                out.word(random.pick(PHRASES))
                out.ascii("\u001b\\\u001b[4mopen\u001b[24m\u001b]8;;\u001b\\")
            }
            1 -> {
                repeat(3) {
                    out.ascii("\r\u001b[K\u001b[32m[")
                    out.csi(1 + random.below(20), "C")
                    out.ascii("] ")
                    out.number(random.below(100))
                    out.ascii("%\u001b[0m")
                }
            }
            else -> {
                repeat(random.below(3)) {
                    out.ascii(" \u001b[3;38;2;")
                    out.number(random.below(256))
                    out.byte(59)
                    out.number(random.below(256))
                    out.byte(59)
                    out.number(random.below(256))
                    out.byte(109)
                    out.word(random.pick(KEYS))
                    out.ascii("\u001b[23;39m=")
                    out.number(random.below(100000))
                }
            }
        }
        out.ascii("\r\n")
    }

    /**
     * One frame of a full-screen program: borders in the line-drawing charset, cursor addressing,
     * repeated characters, a scroll region, inserted and deleted lines and characters.
     */
    fun frame(cols: Int, rows: Int) {
        if (!fullScreen) {
            fullScreen = true
            out.ascii("\u001b[?1049h\u001b[22;0;0t\u001b[?1h\u001b=\u001b[?2004h\u001b[?1002h\u001b[?1006h\u001b]2;")
            out.word(random.pick(PHRASES))
            out.ascii(" - monitor\u0007")
        }
        out.ascii("\u001b[?2026h\u001b[?25l\u001b[H\u001b[7m ")
        words(2)
        out.ascii("\u001b[K\u001b[0m\u001b[2;1H\u001b(0lq")
        out.csi(maxOf(cols - 3, 1), "bk\u001b(B")
        for (row in 3 until rows - 1) {
            tableRow(row, cols)
        }
        if (rows > 6) {
            out.csi(4, rows - 2, "r")
            out.csi(rows - 2, 2, "H\n")
            words(1)
            out.csi(5, 3, "H")
            out.csi(1 + random.below(2), "M")
            out.csi(1 + random.below(2), "L")
            words(1)
            out.ascii("\u001b[4;1H\u001bM\u001b[r")
        }
        out.csi(maxOf(rows - 1, 1), 1, "H\u001b7")
        words(1)
        out.ascii("\u001b8\u001b[4h> \u001b[4l")
        out.csi(1 + random.below(4), "@")
        out.csi(1 + random.below(4), "P")
        out.csi(rows, 1, "H\u001b[48;2;")
        out.number(random.below(256))
        out.ascii(";40;80;97m\t")
        words(1)
        out.ascii("\u001b[K\u001b[m\u001b[?2026l")
    }

    private fun tableRow(row: Int, cols: Int) {
        out.csi(row, 1, "H\u001b(0x\u001b(B")
        out.csi(38, 5, ";")
        out.number(random.below(256))
        out.byte(109)
        out.number(1000 + random.below(60000))
        out.ascii("\u001b[39m")
        out.csi(12, "G")
        out.word(random.pick(PHRASES))
        out.csi(4, "X")
        out.csi(2 + random.below(6), "C")
        out.csi(48, 5, ";")
        out.number(16 + random.below(216))
        out.ascii("m ")
        out.csi(1 + random.below(12), "b\u001b[49m ")
        words(1 + random.below(2))
        out.ascii("\u001b[K")
        out.csi(row, cols, "H\u001b(0x\u001b(B")
    }

    /** Three lines of mixed scripts with extended underline attributes. */
    fun unicode() {
        shell()
        repeat(3) {
            when (random.below(4)) {
                0 -> {
                    out.csi(4, ":3;58:5:")
                    out.number(random.below(256))
                    out.byte(109)
                }
                1 -> {
                    out.ascii("\u001b[9;53;58:2::")
                    out.number(random.below(256))
                    out.ascii(":20:30m")
                }
            }
            repeat(6 + random.below(20)) {
                out.word(random.pick(UNICODE_WORDS))
                if (random.below(3) > 0) out.byte(32)
            }
            out.ascii("\u001b[0m\r\n")
        }
    }

    /** One logical line that wraps over many rows, plain or with wide characters. */
    fun long() {
        shell()
        val wide = random.below(3) == 0
        repeat(10 + random.below(40)) {
            out.word(random.pick(if (wide && random.below(4) == 0) UNICODE_WORDS else PHRASES))
            out.byte(32)
        }
        out.ascii("\r\n")
    }
}
