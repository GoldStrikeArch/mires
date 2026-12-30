package terminal

import "unicode/utf16"

// Incremental decoders from UTF-16 and UTF-8 chunks to code points. Both keep a character that is
// cut at the end of a chunk and drop byte order marks. The target must hold at least one code point
// per code unit of the input and one more.

const byteOrderMark = 0xfeff

func isHighSurrogate(unit uint16) bool { return unit >= 0xd800 && unit < 0xdc00 }

func isLowSurrogate(unit uint16) bool { return unit >= 0xdc00 && unit < 0xe000 }

// putPair joins two halves and returns the number of code points; unpaired surrogates pass through.
func putPair(target []rune, high, second uint16) int {
	if isLowSurrogate(second) {
		target[0] = utf16.DecodeRune(rune(high), rune(second))
		return 1
	}
	target[0], target[1] = rune(high), rune(second)
	return 2
}

type utf16Decoder struct{ interim uint16 }

// decode puts the code points of input into target and returns how many there are.
func (d *utf16Decoder) decode(input []uint16, target []rune) int {
	size := 0
	if len(input) > 0 && d.interim != 0 {
		size = putPair(target, d.interim, input[0])
		input = input[1:]
		d.interim = 0
	}
	for i := 0; i < len(input); i++ {
		unit := input[i]
		switch {
		case isHighSurrogate(unit):
			i++
			if i == len(input) {
				d.interim = unit
				return size
			}
			size += putPair(target[size:], unit, input[i])
		case unit != byteOrderMark:
			target[size] = rune(unit)
			size++
		}
	}
	return size
}

func isContinuation(b byte) bool { return b&0xc0 == 0x80 }

// sequenceLen returns the length of a sequence by its first byte; 4 for anything that is not 2 or 3.
func sequenceLen(first byte) int {
	switch {
	case first&0xe0 == 0xc0:
		return 2
	case first&0xf0 == 0xe0:
		return 3
	}
	return 4
}

// isValid reports whether a sequence of length bytes may encode the code point.
func isValid(codepoint rune, length int) bool {
	switch length {
	case 2:
		return codepoint >= 0x80
	case 3:
		return codepoint >= 0x800 && (codepoint < 0xd800 || codepoint > 0xdfff) && codepoint != byteOrderMark
	}
	return codepoint >= 0x10000 && codepoint <= 0x10ffff
}

type utf8Decoder struct{ interim [3]byte }

// decode puts the code points of input into target and returns how many there are. Malformed
// sequences are skipped.
func (d *utf8Decoder) decode(input []byte, target []rune) int {
	if len(input) == 0 {
		return 0
	}
	i, size := 0, 0
	if first := d.interim[0]; first != 0 {
		length := sequenceLen(first)
		codepoint := rune(first & (0x7f >> length))
		// The original looks for the end of the kept bytes by their payload, so it also stops at a
		// continuation byte 0x80 and then expects one byte too many.
		position := 1
		for ; position < 3 && d.interim[position]&0x3f != 0; position++ {
			codepoint = codepoint<<6 | rune(d.interim[position]&0x3f)
		}
		missing := length - position
		for ; missing > 0 && i < len(input) && isContinuation(input[i]); missing-- {
			if position < 3 {
				d.interim[position] = input[i]
			}
			position++
			codepoint = codepoint<<6 | rune(input[i]&0x3f)
			i++
		}
		if missing > 0 && i == len(input) {
			return 0
		}
		if missing <= 0 {
			if isValid(codepoint, length) {
				target[size] = codepoint
				size++
			} else if length == 2 {
				i--
			}
		}
		d.interim = [3]byte{}
	}

	for i < len(input) {
		// ASCII, four at a time.
		for i < len(input)-4 && (input[i]|input[i+1]|input[i+2]|input[i+3]) < 0x80 {
			target[size] = rune(input[i])
			target[size+1] = rune(input[i+1])
			target[size+2] = rune(input[i+2])
			target[size+3] = rune(input[i+3])
			size += 4
			i += 4
		}
		start := i
		first := input[i]
		i++
		if first < 0x80 {
			target[size] = rune(first)
			size++
			continue
		}
		if first < 0xc0 || first >= 0xf8 {
			continue
		}
		length := sequenceLen(first)
		codepoint := rune(first & (0x7f >> length))
		for i < len(input) && i < start+length && isContinuation(input[i]) {
			codepoint = codepoint<<6 | rune(input[i]&0x3f)
			i++
		}
		switch {
		case i < start+length:
			// A sequence that ends early is skipped; one that is cut by the end of the chunk is kept.
			if i == len(input) {
				copy(d.interim[:], input[start:])
			}
		case isValid(codepoint, length):
			target[size] = codepoint
			size++
		case length == 2:
			i--
		}
	}
	return size
}
