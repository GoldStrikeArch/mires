package program

import "matrix/xterm/src/buffer"

// Size is a terminal size.
type Size struct{ Cols, Rows int }

// Config says what a session writes.
type Config struct {
	Options buffer.Options
	Size    Size
	// Writes are JavaScript strings: UTF-16 output if IsUTF16, or else one byte per code unit.
	Writes  [][]uint16
	IsUTF16 bool
	// Split cuts the writes into chunks, unless it is 0.
	Split  int
	Repeat int
	Sizes  []Size

	// Schedule lists the operations of the generated part.
	Schedule    []string
	Salt        uint32
	Bytes       int
	Chunk       int
	ResizeEvery int
	Detail      bool
}

// Run writes the scripted and the generated output.
func Run(config *Config) *Session {
	s := newSession(config.Options, config.Size.Cols, config.Size.Rows, config.Detail)
	s.script(config)
	if len(config.Schedule) > 0 {
		s.generate(config)
	}
	s.finish()
	return s
}

func (s *Session) script(config *Config) {
	for round := 0; round < config.Repeat; round++ {
		for _, text := range config.Writes {
			for len(text) > 0 {
				size := len(text)
				if config.Split > 0 {
					size = min(size, config.Split)
				}
				s.writeScripted(text[:size], config.IsUTF16)
				text = text[size:]
			}
		}
		for _, size := range config.Sizes {
			s.resize(size.Cols, size.Rows)
		}
	}
}

func (s *Session) writeScripted(text []uint16, isUTF16 bool) {
	if isUTF16 {
		s.writeUTF16(text)
		return
	}
	data := make([]byte, len(text))
	for i, unit := range text {
		data[i] = byte(unit)
	}
	s.write(data)
}

// generate runs the operations of the schedule until enough bytes are produced, cut into chunks of
// random size that ignore sequence and character boundaries. Resizes fall between chunks, wherever
// the output happens to be cut.
func (s *Session) generate(config *Config) {
	g := &generator{random: random{config.Salt}, out: newOutput()}
	size := 1 + g.random.below(config.Chunk)
	for step, produced := 0, 0; produced < config.Bytes; step++ {
		before := g.out.length
		screens := s.Terminal.Screens
		switch config.Schedule[step%len(config.Schedule)] {
		case "log":
			g.log()
		case "frame":
			g.frame(screens.Cols, screens.Rows)
		case "unicode":
			g.unicode()
		case "long":
			g.long()
		case "fuzz":
			g.fuzz(screens.Cols, screens.Rows)
		}
		produced += g.out.length - before
		start := 0
		for g.out.length-start >= size {
			s.write(g.out.buffer[start : start+size])
			start += size
			size = 1 + g.random.below(config.Chunk)
		}
		g.out.drop(start)
		if config.ResizeEvery > 0 && step%config.ResizeEvery == config.ResizeEvery-1 {
			// Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md).
			cols := 4 + 4*(config.Size.Cols>>3+g.random.below(config.Size.Cols>>2))
			rows := max(config.Size.Rows>>1, 1) + g.random.below(config.Size.Rows+1)
			s.resize(cols, rows)
		}
	}
	if g.out.length > 0 {
		s.write(g.out.buffer[:g.out.length])
	}
}
