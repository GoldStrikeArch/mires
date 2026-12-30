// The regular expression validator: escapes and digits.

package main

import "unicode/utf16"

func (v *regExpValidator) eatAtomEscapeAfterBackslash() bool {
	start := v.pos
	if v.eat('\\') {
		if v.eatAtomEscape() {
			return true
		}
		v.pos = start
	}
	return false
}

func (v *regExpValidator) eatAtomEscape() bool {
	if v.eatBackReference() || v.eatCharacterClassEscape() != charSetNone || v.eatCharacterEscape() ||
		v.switchN && v.eatNamedBackReference() {
		return true
	}
	if v.switchU {
		// Make the same message as V8.
		if v.current() == 'c' {
			v.raise("Invalid unicode escape")
		}
		v.raise("Invalid escape")
	}
	return false
}

func (v *regExpValidator) eatBackReference() bool {
	start := v.pos
	if v.current() == '0' || !v.eatDigits(10) {
		return false
	}
	if v.switchU {
		// The groups are counted at the end of the pattern.
		if v.lastIntValue > v.maxBackReference {
			v.maxBackReference = v.lastIntValue
		}
		return true
	}
	if v.lastIntValue <= float64(v.numCapturingParens) {
		return true
	}
	v.pos = start
	return false
}

func (v *regExpValidator) eatNamedBackReference() bool {
	if !v.eat('k') {
		return false
	}
	if !v.eatGroupName() {
		v.raise("Invalid named reference")
	}
	v.backReferenceNames = append(v.backReferenceNames, v.lastStringValue)
	return true
}

// eatCharacterEscape eats an escape for one character into lastIntValue.
func (v *regExpValidator) eatCharacterEscape() bool {
	return v.eatControlEscape() || v.eatControlLetterEscape() || v.eatZero() || v.eatHexEscapeSequence() ||
		v.eatUnicodeEscape(false) || !v.switchU && v.eatLegacyOctalEscape() || v.eatIdentityEscape()
}

// eatValue eats a character that stands for the value.
func (v *regExpValidator) eatValue(value rune) bool {
	v.lastIntValue = float64(value)
	v.advance()
	return true
}

func (v *regExpValidator) eatControlEscape() bool {
	switch v.current() {
	case 't':
		return v.eatValue('\t')
	case 'n':
		return v.eatValue('\n')
	case 'v':
		return v.eatValue('\v')
	case 'f':
		return v.eatValue('\f')
	case 'r':
		return v.eatValue('\r')
	}
	return false
}

func isControlLetter(char rune) bool {
	return 'A' <= char && char <= 'Z' || 'a' <= char && char <= 'z'
}

func isDecimalDigit(char rune) bool { return '0' <= char && char <= '9' }

func (v *regExpValidator) eatControlLetterEscape() bool {
	start := v.pos
	if v.eat('c') {
		if isControlLetter(v.current()) {
			return v.eatValue(v.current() % 0x20)
		}
		v.pos = start
	}
	return false
}

func (v *regExpValidator) eatZero() bool {
	return v.current() == '0' && !isDecimalDigit(v.lookahead()) && v.eatValue(0)
}

func (v *regExpValidator) eatHexEscapeSequence() bool {
	start := v.pos
	if v.eat('x') {
		if v.eatFixedHexDigits(2) {
			return true
		}
		if v.switchU {
			v.raise("Invalid escape")
		}
		v.pos = start
	}
	return false
}

func (v *regExpValidator) eatUnicodeEscape(forceU bool) bool {
	start := v.pos
	unicode := forceU || v.switchU
	if !v.eat('u') {
		return false
	}
	if v.eatFixedHexDigits(4) {
		if lead := rune(v.lastIntValue); unicode && isLeadSurrogate(lead) {
			leadEnd := v.pos
			if v.eat('\\') && v.eat('u') && v.eatFixedHexDigits(4) {
				if trail := rune(v.lastIntValue); isTrailSurrogate(trail) {
					v.lastIntValue = float64(utf16.DecodeRune(lead, trail))
					return true
				}
			}
			v.pos = leadEnd
			v.lastIntValue = float64(lead)
		}
		return true
	}
	if unicode {
		if v.eat('{') && v.eatDigits(16) && v.eat('}') && v.lastIntValue <= 0x10ffff {
			return true
		}
		v.raise("Invalid unicode escape")
	}
	v.pos = start
	return false
}

func (v *regExpValidator) eatLegacyOctalEscape() bool {
	if !v.eatOctalDigit() {
		return false
	}
	first := v.lastIntValue
	if !v.eatOctalDigit() {
		v.lastIntValue = first
		return true
	}
	second := v.lastIntValue
	if first <= 3 && v.eatOctalDigit() {
		v.lastIntValue += first*64 + second*8
	} else {
		v.lastIntValue = first*8 + second
	}
	return true
}

func (v *regExpValidator) eatIdentityEscape() bool {
	char := v.current()
	allowed := char != eof && char != 'c' && (!v.switchN || char != 'k')
	if v.switchU {
		allowed = isSyntaxCharacter(char) || char == '/'
	}
	return allowed && v.eatValue(char)
}

// Digits. The values are floats because any number of digits may follow.

func (v *regExpValidator) eatDigits(radix int) bool {
	start := v.pos
	v.lastIntValue = 0
	for digit := digitValue(v.current()); digit < radix; digit = digitValue(v.current()) {
		v.lastIntValue = float64(radix)*v.lastIntValue + float64(digit)
		v.advance()
	}
	return v.pos != start
}

func (v *regExpValidator) eatOctalDigit() bool {
	digit := digitValue(v.current())
	return digit < 8 && v.eatValue(rune(digit))
}

func (v *regExpValidator) eatFixedHexDigits(length int) bool {
	start := v.pos
	v.lastIntValue = 0
	for i := 0; i < length; i++ {
		digit := digitValue(v.current())
		if digit >= 16 {
			v.pos = start
			return false
		}
		v.lastIntValue = 16*v.lastIntValue + float64(digit)
		v.advance()
	}
	return true
}
