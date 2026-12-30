package model

import (
	"strings"
	"unicode/utf8"
)

// Text is the text of a node, or a message about it. Positions in it count UTF-16 units; the string
// itself is UTF-8. A message can end in half of a surrogate pair, which is kept as the three bytes
// that UTF-8 would have for it.
type Text struct {
	utf8  string
	units int
}

const firstOfTwoUnits = 0x10000

// UnitCount is the number of UTF-16 units of a character.
func UnitCount(char rune) int {
	if char >= firstOfTwoUnits {
		return 2
	}
	return 1
}

func NewText(s string) Text {
	units := 0
	for _, char := range s {
		units += UnitCount(char)
	}
	return Text{s, units}
}

func (t Text) String() string { return t.utf8 }

// Len is the length in UTF-16 units.
func (t Text) Len() int { return t.units }

func (t Text) Equal(other Text) bool { return t.utf8 == other.utf8 }

func (t Text) concat(other Text) Text { return Text{t.utf8 + other.utf8, t.units + other.units} }

// cut returns the text between two offsets that do not split a pair.
func (t Text) cut(from, to int) Text {
	return Text{t.utf8[t.byteOffset(from):t.byteOffset(to)], to - from}
}

// byteOffset returns where the first character that starts at or after an offset is.
func (t Text) byteOffset(offset int) int {
	if t.units == len(t.utf8) || offset == 0 {
		return offset
	}
	units := 0
	for i, char := range t.utf8 {
		if units >= offset {
			return i
		}
		units += UnitCount(char)
	}
	return len(t.utf8)
}

// SplitsPair reports whether an offset is in the middle of a character of two units.
func (t Text) SplitsPair(offset int) bool {
	units := 0
	for _, char := range t.utf8 {
		if units >= offset {
			break
		}
		units += UnitCount(char)
	}
	return units > offset
}

// head returns the first units, and can end in the first half of a pair.
func (t Text) head(count int) Text {
	if count >= t.units {
		return t
	}
	if !t.SplitsPair(count) {
		return t.cut(0, count)
	}
	start := t.byteOffset(count - 1)
	char, _ := utf8.DecodeRuneInString(t.utf8[start:])
	half := 0xd800 + (char-firstOfTwoUnits)>>10
	bytes := []byte{0xe0 | byte(half>>12), 0x80 | byte(half>>6&0x3f), 0x80 | byte(half&0x3f)}
	return Text{t.utf8[:start] + string(bytes), count}
}

// Units returns the UTF-16 units.
func (t Text) Units() []uint16 {
	units := make([]uint16, 0, t.units)
	for i, char := range t.utf8 {
		switch {
		case char >= firstOfTwoUnits:
			offset := char - firstOfTwoUnits
			units = append(units, 0xd800+uint16(offset>>10), 0xdc00+uint16(offset&0x3ff))
		case len(units) == t.units-1 && i+3 == len(t.utf8) && t.utf8[i] == 0xed:
			// The half of a pair at the end of a message.
			return append(units, 0xd000|uint16(t.utf8[i+1]&0x3f)<<6|uint16(t.utf8[i+2]&0x3f))
		default:
			units = append(units, uint16(char))
		}
	}
	return units
}

// commonStart counts the units of the characters that two texts start with.
func commonStart(a, b Text) int {
	same := 0
	for i := 0; i < len(a.utf8) && i < len(b.utf8); {
		charA, size := utf8.DecodeRuneInString(a.utf8[i:])
		if charB, _ := utf8.DecodeRuneInString(b.utf8[i:]); charA != charB {
			break
		}
		same += UnitCount(charA)
		i += size
	}
	return same
}

// commonEnd counts the units of the characters that two texts end with.
func commonEnd(a, b Text) int {
	same := 0
	for i, j := len(a.utf8), len(b.utf8); i > 0 && j > 0; {
		charA, size := utf8.DecodeLastRuneInString(a.utf8[:i])
		if charB, _ := utf8.DecodeLastRuneInString(b.utf8[:j]); charA != charB {
			break
		}
		same += UnitCount(charA)
		i -= size
		j -= size
	}
	return same
}

const hexDigits = "0123456789abcdef"

// quote writes text the way JSON.stringify does.
func quote(text string) string {
	var out strings.Builder
	out.WriteByte('"')
	for i := 0; i < len(text); i++ {
		switch char := text[i]; {
		case char == '"' || char == '\\':
			out.WriteByte('\\')
			out.WriteByte(char)
		case char == '\n':
			out.WriteString("\\n")
		case char == '\r':
			out.WriteString("\\r")
		case char == '\t':
			out.WriteString("\\t")
		case char == '\b':
			out.WriteString("\\b")
		case char == '\f':
			out.WriteString("\\f")
		case char < ' ':
			out.WriteString("\\u00")
			out.WriteByte(hexDigits[char>>4])
			out.WriteByte(hexDigits[char&15])
		default:
			out.WriteByte(char)
		}
	}
	out.WriteByte('"')
	return out.String()
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
