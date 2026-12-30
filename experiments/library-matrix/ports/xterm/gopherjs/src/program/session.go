// Package program drives the terminal as libraries/xterm/program.mjs drives the npm package.
package program

import (
	"matrix/xterm/src/buffer"
	"matrix/xterm/src/terminal"
)

// Session is the terminal under test and the running record of what it did.
type Session struct {
	Terminal   *terminal.Terminal
	Writes     int
	Bytes      int
	Resizes    int
	ReplyCount int
	// Replies are only kept for the detailed result.
	Replies []string
	Hash    int32

	detail bool
	cell   buffer.Cell
}

func newSession(options buffer.Options, cols, rows int, detail bool) *Session {
	s := &Session{Hash: 17, detail: detail}
	s.Terminal = terminal.New(options, cols, rows, s.onReply)
	return s
}

func (s *Session) onReply(reply string) {
	s.ReplyCount++
	s.addText(reply)
	if s.detail {
		s.Replies = append(s.Replies, reply)
	}
}

func (s *Session) add(value int) { s.Hash = s.Hash*31 + int32(value) }

func (s *Session) addWord(value uint32) { s.Hash = s.Hash*31 + int32(value) }

func (s *Session) addBool(value bool) {
	if value {
		s.add(1)
	} else {
		s.add(0)
	}
}

// addText adds the UTF-16 code units.
func (s *Session) addText(text string) {
	for _, r := range text {
		if r > 0xffff {
			s.add(0xd800 + int(r-0x10000)>>10)
			r = 0xdc00 + (r-0x10000)&0x3ff
		}
		s.add(int(r))
	}
}

func (s *Session) writeUTF16(data []uint16) {
	s.Terminal.WriteUTF16(data)
	s.recordWrite(len(data))
}

func (s *Session) write(data []byte) {
	s.Terminal.Write(data)
	s.recordWrite(len(data))
}

func (s *Session) recordWrite(length int) {
	s.Writes++
	s.Bytes += length
	b := s.Terminal.Screens.Active
	s.add(b.X)
	s.add(b.Y)
	s.add(b.YBase)
	s.add(b.YDisp)
	s.add(b.Lines.Len())
	s.add(s.Terminal.DirtyRows.Start)
	s.add(s.Terminal.DirtyRows.End)
}

func (s *Session) resize(cols, rows int) {
	s.Terminal.Resize(cols, rows)
	s.Resizes++
	b := s.Terminal.Screens.Active
	s.add(b.X)
	s.add(b.Y)
	s.addLines(b, b.YBase, b.YBase+s.Terminal.Screens.Rows)
}

func (s *Session) addLines(b *buffer.Buffer, start, end int) {
	cell := &s.cell
	for y := start; y < end; y++ {
		if y >= b.Lines.Len() {
			// Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
			s.add(-1)
			continue
		}
		line := b.Lines.At(y)
		s.addBool(line.IsWrapped)
		s.add(line.Len())
		for x := 0; x < line.Len(); x++ {
			line.LoadCell(x, cell)
			s.addWord(cell.Content)
			s.addWord(cell.Fg)
			s.addWord(cell.Bg)
			if cell.IsCombined() {
				s.addText(cell.Combined)
			}
			if cell.HasExtended() {
				s.addWord(cell.Extended.Packed())
				s.add(cell.Extended.URLID)
			}
		}
	}
}

func (s *Session) addBuffer(b *buffer.Buffer) {
	values := []int{b.X, b.Y, b.YBase, b.YDisp, b.ScrollTop, b.ScrollBottom, b.Saved.X, b.Saved.Y}
	for _, value := range values {
		s.add(value)
	}
	for x := 0; x < s.Terminal.Screens.Cols; x++ {
		s.addBool(b.Tabs[x])
	}
	s.add(b.Markers.Len())
	s.add(b.Lines.Len())
	s.addLines(b, 0, b.Lines.Len())
}

// finish adds everything that is left to compare.
func (s *Session) finish() {
	t := s.Terminal
	s.addBuffer(t.Screens.Normal)
	s.addBuffer(t.Screens.Alternate)
	s.addWord(t.Attributes.Fg)
	s.addWord(t.Attributes.Bg)
	for _, link := range t.Links.All() {
		s.add(link.ID)
		s.addText(link.URI)
		for _, marker := range link.Lines {
			s.add(marker.Line)
		}
	}
}
