package program

// generator writes realistic terminal output, one operation at a time.
type generator struct {
	random     random
	out        output
	fullScreen bool
}

func (g *generator) words(count int) {
	for i := 0; i < count; i++ {
		if i > 0 {
			g.out.byte(' ')
		}
		g.out.word(pick(&g.random, phrases))
	}
}

// shell leaves the alternate screen before anything that belongs to the shell.
func (g *generator) shell() {
	if !g.fullScreen {
		return
	}
	g.fullScreen = false
	g.out.ascii("\x1b[?25h\x1b[?1049l\x1b[23;0;0t\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?1l\x1b>")
}

// log writes eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line.
func (g *generator) log() {
	g.shell()
	for i := 0; i < 8; i++ {
		g.logLine()
	}
}

func (g *generator) logLine() {
	g.out.ascii("\x1b[90m2026-01-")
	g.out.number(10 + g.random.below(20))
	g.out.byte('T')
	g.out.number(10 + g.random.below(14))
	g.out.byte(':')
	g.out.number(10 + g.random.below(50))
	g.out.ascii("Z\x1b[39m ")
	level := pick(&g.random, levels)
	g.out.ascii("\x1b[1;")
	g.out.number(level.color)
	g.out.byte('m')
	g.out.word(level.name)
	g.out.ascii("\x1b[0m ")
	g.out.csi2(38, 5, ";")
	g.out.number(g.random.below(256))
	g.out.byte('m')
	g.out.word(pick(&g.random, phrases))
	g.out.ascii("\x1b[m ")
	g.words(1 + g.random.below(4))
	switch g.random.below(8) {
	case 0:
		g.out.ascii(" \x1b]8;id=")
		g.out.number(g.random.below(20))
		g.out.ascii(";https://example.test/")
		g.out.word(pick(&g.random, phrases))
		g.out.ascii("\x1b\\\x1b[4mopen\x1b[24m\x1b]8;;\x1b\\")
	case 1:
		for i := 0; i < 3; i++ {
			g.out.ascii("\r\x1b[K\x1b[32m[")
			g.out.csi(1+g.random.below(20), "C")
			g.out.ascii("] ")
			g.out.number(g.random.below(100))
			g.out.ascii("%\x1b[0m")
		}
	default:
		for i := g.random.below(3); i > 0; i-- {
			g.out.ascii(" \x1b[3;38;2;")
			g.out.number(g.random.below(256))
			g.out.byte(';')
			g.out.number(g.random.below(256))
			g.out.byte(';')
			g.out.number(g.random.below(256))
			g.out.byte('m')
			g.out.word(pick(&g.random, keys))
			g.out.ascii("\x1b[23;39m=")
			g.out.number(g.random.below(100000))
		}
	}
	g.out.ascii("\r\n")
}

// frame writes one frame of a full-screen program: borders in the line-drawing charset, cursor
// addressing, repeated characters, a scroll region, inserted and deleted lines and characters.
func (g *generator) frame(cols, rows int) {
	if !g.fullScreen {
		g.fullScreen = true
		g.out.ascii("\x1b[?1049h\x1b[22;0;0t\x1b[?1h\x1b=\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b]2;")
		g.out.word(pick(&g.random, phrases))
		g.out.ascii(" - monitor\a")
	}
	g.out.ascii("\x1b[?2026h\x1b[?25l\x1b[H\x1b[7m ")
	g.words(2)
	g.out.ascii("\x1b[K\x1b[0m\x1b[2;1H\x1b(0lq")
	g.out.csi(max(cols-3, 1), "bk\x1b(B")
	for row := 3; row < rows-1; row++ {
		g.tableRow(row, cols)
	}
	if rows > 6 {
		g.out.csi2(4, rows-2, "r")
		g.out.csi2(rows-2, 2, "H\n")
		g.words(1)
		g.out.csi2(5, 3, "H")
		g.out.csi(1+g.random.below(2), "M")
		g.out.csi(1+g.random.below(2), "L")
		g.words(1)
		g.out.ascii("\x1b[4;1H\x1bM\x1b[r")
	}
	g.out.csi2(max(rows-1, 1), 1, "H\x1b7")
	g.words(1)
	g.out.ascii("\x1b8\x1b[4h> \x1b[4l")
	g.out.csi(1+g.random.below(4), "@")
	g.out.csi(1+g.random.below(4), "P")
	g.out.csi2(rows, 1, "H\x1b[48;2;")
	g.out.number(g.random.below(256))
	g.out.ascii(";40;80;97m\t")
	g.words(1)
	g.out.ascii("\x1b[K\x1b[m\x1b[?2026l")
}

func (g *generator) tableRow(row, cols int) {
	g.out.csi2(row, 1, "H\x1b(0x\x1b(B")
	g.out.csi2(38, 5, ";")
	g.out.number(g.random.below(256))
	g.out.byte('m')
	g.out.number(1000 + g.random.below(60000))
	g.out.ascii("\x1b[39m")
	g.out.csi(12, "G")
	g.out.word(pick(&g.random, phrases))
	g.out.csi(4, "X")
	g.out.csi(2+g.random.below(6), "C")
	g.out.csi2(48, 5, ";")
	g.out.number(16 + g.random.below(216))
	g.out.ascii("m ")
	g.out.csi(1+g.random.below(12), "b\x1b[49m ")
	g.words(1 + g.random.below(2))
	g.out.ascii("\x1b[K")
	g.out.csi2(row, cols, "H\x1b(0x\x1b(B")
}

// unicode writes three lines of mixed scripts with extended underline attributes.
func (g *generator) unicode() {
	g.shell()
	for i := 0; i < 3; i++ {
		switch g.random.below(4) {
		case 0:
			g.out.csi(4, ":3;58:5:")
			g.out.number(g.random.below(256))
			g.out.byte('m')
		case 1:
			g.out.ascii("\x1b[9;53;58:2::")
			g.out.number(g.random.below(256))
			g.out.ascii(":20:30m")
		}
		for i := 6 + g.random.below(20); i > 0; i-- {
			g.out.word(pick(&g.random, unicodeWords))
			if g.random.below(3) > 0 {
				g.out.byte(' ')
			}
		}
		g.out.ascii("\x1b[0m\r\n")
	}
}

// long writes one logical line that wraps over many rows, plain or with wide characters.
func (g *generator) long() {
	g.shell()
	wide := g.random.below(3) == 0
	for i := 10 + g.random.below(40); i > 0; i-- {
		words := phrases
		if wide && g.random.below(4) == 0 {
			words = unicodeWords
		}
		g.out.word(pick(&g.random, words))
		g.out.byte(' ')
	}
	g.out.ascii("\r\n")
}
