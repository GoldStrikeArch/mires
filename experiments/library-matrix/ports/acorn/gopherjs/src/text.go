// Text. Go strings hold UTF-8, so offsets count bytes and a character is a whole code point. A lone
// surrogate, which JavaScript strings may contain, is encoded like any other code point of its size.

package main

import (
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

// eof is what charAt gives for the end of the text.
const eof rune = -1

// isSurrogateAt tells if a surrogate is encoded at the index: ED A0 80 .. ED BF BF.
func isSurrogateAt(text string, index int) bool {
	return index+2 < len(text) && text[index] == 0xed && text[index+1] >= 0xa0
}

func charAt(text string, index int) rune {
	if index >= len(text) {
		return eof
	}
	if char := text[index]; char < utf8.RuneSelf {
		return rune(char)
	}
	if isSurrogateAt(text, index) {
		return 0xd000 | rune(text[index+1]&0x3f)<<6 | rune(text[index+2]&0x3f)
	}
	char, _ := utf8.DecodeRuneInString(text[index:])
	return char
}

// width is the number of offsets a character takes. The end of the text counts as one.
func width(char rune) int {
	switch {
	case char < 0x80:
		return 1
	case char < 0x800:
		return 2
	case char < 0x10000:
		return 3
	default:
		return 4
	}
}

func isAt(text string, index int, char byte) bool {
	return index < len(text) && text[index] == char
}

func hasPrefixAt(text string, index int, prefix string) bool {
	return index <= len(text) && strings.HasPrefix(text[index:], prefix)
}

// indexFrom returns the index of the first occurrence from the index on, or -1.
func indexFrom(text, sub string, from int) int {
	if from > len(text) {
		return -1
	}
	if i := strings.Index(text[from:], sub); i >= 0 {
		return from + i
	}
	return -1
}

func isLeadSurrogate(char rune) bool  { return 0xd800 <= char && char <= 0xdbff }
func isTrailSurrogate(char rune) bool { return 0xdc00 <= char && char <= 0xdfff }

func encode(char rune) string {
	if isLeadSurrogate(char) || isTrailSurrogate(char) {
		return string([]byte{0xed, 0x80 | byte(char>>6&0x3f), 0x80 | byte(char&0x3f)})
	}
	return string(char)
}

// join concatenates texts. A lead surrogate at the end of the first and a trail surrogate at the start
// of the second become one character, as the halves of a pair do in a JavaScript string.
func join(first, second string) string {
	end := len(first) - 3
	if end >= 0 && isSurrogateAt(first, end) && isSurrogateAt(second, 0) {
		lead, trail := charAt(first, end), charAt(second, 0)
		if isLeadSurrogate(lead) && isTrailSurrogate(trail) {
			return first[:end] + string(utf16.DecodeRune(lead, trail)) + second[3:]
		}
	}
	return first + second
}

func hasLoneSurrogate(text string) bool {
	for i := strings.IndexByte(text, 0xed); i >= 0 && i < len(text); i++ {
		if isSurrogateAt(text, i) {
			return true
		}
	}
	return false
}

func utf16Units(text string) []uint16 {
	units := make([]uint16, 0, len(text))
	for i := 0; i < len(text); {
		char := charAt(text, i)
		i += width(char)
		if char < 0x10000 {
			units = append(units, uint16(char))
		} else {
			lead, trail := utf16.EncodeRune(char)
			units = append(units, uint16(lead), uint16(trail))
		}
	}
	return units
}

// A wideChar is a character outside ASCII: the offset of its end, and how many more bytes than UTF-16
// units precede that offset.
type wideChar struct{ end, surplus int }

// An offsetTable converts byte offsets to the UTF-16 offsets of the contract. It is empty for ASCII
// text.
type offsetTable []wideChar

func newOffsetTable(text string) offsetTable {
	var table offsetTable
	surplus := 0
	for i := 0; i < len(text); {
		if text[i] < utf8.RuneSelf {
			i++
			continue
		}
		size := width(charAt(text, i))
		i += size
		if size == 4 {
			surplus += 2
		} else {
			surplus += size - 1
		}
		table = append(table, wideChar{i, surplus})
	}
	return table
}

func (t offsetTable) utf16(offset int) int {
	// The number of characters that end at the offset or before it.
	low, high := 0, len(t)
	for low < high {
		middle := (low + high) / 2
		if t[middle].end <= offset {
			low = middle + 1
		} else {
			high = middle
		}
	}
	if low == 0 {
		return offset
	}
	return offset - t[low-1].surplus
}
