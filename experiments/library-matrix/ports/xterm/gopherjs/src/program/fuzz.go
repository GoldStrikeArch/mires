package program

import "strings"

// The random part of the corpus: any sequence, valid or not.

var finals = []string{
	"@", " @", "A", " A", "B", "C", "D", "E", "F", "G", "H", "H", "I", "J", "?J", "K", "?K", "L", "M", "P", "S",
	"T", "X", "Z", "`", "a", "b", "c", ">c", "d", "e", "f", "g", "n", "?n", "!p", " q", "r", "r", "s", "u", "t",
	"'}", "'~", "\"q", "y", "=z", "#%x",
}

var colors = []string{
	"38;5;200", "48;5;17", "38;2;1;2;3", "48;2;250;128;7", "38:5:99", "48:2::9:8:7", "38:2:9:8:7", "58:5:130",
	"58:2::1:2:3", "58;5;44", "38", "48;5", "38;7", "59", "39", "49", "58;2;5",
}

var privateModes = []int{
	1, 2, 3, 6, 6, 7, 9, 12, 25, 45, 45, 47, 66, 1000, 1002, 1003, 1004, 1005, 1006, 1015, 1016, 1047, 1048, 1049,
	2004, 2026, 8, 67, 77,
}

var ansiModes = []int{2, 4, 12, 20, 99}

var controls = []byte{
	7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127,
}

var escapes = encode(
	"\x1b7", "\x1b8", "\x1bD", "\x1bE", "\x1bH", "\x1bM", "\x1b=", "\x1b>", "\x1bc", "\x1bn", "\x1bo", "\x1b|",
	"\x1b}", "\x1b~", "\x1b%@", "\x1b%G", "\x1b(0", "\x1b(B", "\x1b)0", "\x1b)A", "\x1b*4", "\x1b+5", "\x1b-C",
	"\x1b.R", "\x1b/Q", "\x1b(K", "\x1b(Y", "\x1b(E", "\x1b(6", "\x1b(Z", "\x1b(H", "\x1b(7", "\x1b(=", "\x1b(<",
	"\x1b#8", "\x1b#3", "\x1b\\", "\x1bz", "\u009b2C", "\u0084", "\u0085", "\u0088",
)

var stringSequences = encode(
	"\x1b]0;both\x07", "\x1b]1;icon\x1b\\", "\x1b]2;títle 端\x07", "\x1b]2;aborted\x18", "\x1b]2\x07",
	"\x1b]7;file://host/dir\x07", "\x1b]x;y\x07", "\x1b]8;;https://a.test\x07",
	"\x1b]8;id=7;https://b.test/x;y\x07", "\x1b]8;k=v:id=;https://c.test\x07", "\x1b]8;;\x07", "\x1b]8;x;\x07",
	"\x1b]8\x07", "\u009d2;c1\u009c", "\x1bP$qm\x1b\\", "\x1bP$qr\x1b\\", "\x1bP$q\"q\x1b\\", "\x1bP$q\"p\x1b\\",
	"\x1bP$q q\x1b\\", "\x1bP$qz\x1b\\", "\x1bP$qr\x18", "\x1bP1;2|x\x1b\\", "\x1bP>q\x1b\\", "\x1bPq#0é\u009c",
	"\x1b_apc\x1b\\", "\x1b^pm\u009c", "\x1bXsos\x1b\\",
)

// fuzz writes twenty random sequences, malformed ones and invalid UTF-8 included.
func (g *generator) fuzz(cols, rows int) {
	for i := 0; i < 20; i++ {
		switch g.random.below(16) {
		case 0, 1, 2, 3, 4:
			g.control(cols, rows)
		case 5, 6:
			g.rendition()
		case 7:
			g.out.word(pick(&g.random, escapes))
		case 8:
			g.out.byte(pick(&g.random, controls))
		case 9:
			g.out.word(pick(&g.random, stringSequences))
		case 10:
			g.mode()
		case 11:
			for n := g.random.below(4); n >= 0; n-- {
				g.out.byte(byte(g.random.below(256)))
			}
		case 12:
			g.out.word(pick(&g.random, unicodeWords))
		default:
			g.words(1 + g.random.below(2))
		}
	}
}

func (g *generator) parameter(cols, rows int) {
	switch g.random.below(7) {
	case 0:
	case 1:
		g.out.number(0)
	case 2:
		g.out.number(g.random.below(cols + 3))
	case 3:
		g.out.number(g.random.below(rows + 3))
	case 4:
		g.out.number(999)
	default:
		g.out.number(1 + g.random.below(5))
	}
}

func (g *generator) control(cols, rows int) {
	sequence := pick(&g.random, finals)
	isErase := sequence == "J" || sequence == "?J"
	if isErase {
		// ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
		g.out.ascii("\x1b[1G")
	}
	g.out.ascii("\x1b[")
	end := sequence
	if len(sequence) > 1 && strings.IndexByte("<=>?", sequence[0]) >= 0 {
		g.out.byte(sequence[0])
		end = sequence[1:]
	}
	if isErase || sequence == "K" || sequence == "?K" || sequence == "g" {
		g.out.number(g.random.below(5))
	} else {
		count := g.random.below(4)
		for i := 0; i < count; i++ {
			if i > 0 {
				g.out.byte(';')
			}
			g.parameter(cols, rows)
		}
	}
	g.out.ascii(end)
}

func (g *generator) rendition() {
	g.out.ascii("\x1b[")
	for left := g.random.below(5); left >= 0; left-- {
		switch g.random.below(8) {
		case 0:
			g.out.ascii(pick(&g.random, colors))
		case 1:
			g.out.ascii("4:")
			g.out.number(g.random.below(8))
		case 2:
			g.out.number(90 + g.random.below(20))
		default:
			g.out.number(g.random.below(60))
		}
		if left > 0 {
			g.out.byte(';')
		}
	}
	g.out.byte('m')
}

func (g *generator) mode() {
	isQuery := g.random.below(4) == 0
	if g.random.below(5) == 0 {
		g.out.ascii("\x1b[")
		g.out.number(pick(&g.random, ansiModes))
	} else {
		g.out.ascii("\x1b[?")
		g.out.number(pick(&g.random, privateModes))
		if g.random.below(4) == 0 && !isQuery {
			g.out.byte(';')
			g.out.number(pick(&g.random, privateModes))
		}
	}
	switch {
	case isQuery:
		g.out.ascii("$p")
	case g.random.below(2) == 0:
		g.out.ascii("h")
	default:
		g.out.ascii("l")
	}
}
