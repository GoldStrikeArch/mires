// The regular expression validator: character classes, their set notation and class escapes.

package main

import "strings"

// A charSet tells what a class construct can match.
type charSet int

const (
	// charSetNone means that nothing was eaten.
	charSetNone charSet = iota
	charSetOK
	// charSetString means that it can match strings of other lengths than one.
	charSetString
)

// classValue is the value of an atom that stands for more than one character.
const classValue = -1

// Class escapes

// eatCharacterClassEscape eats `d`, `p{..}` and the like after a backslash.
func (v *regExpValidator) eatCharacterClassEscape() charSet {
	char := v.current()
	if strings.ContainsRune("dDsSwW", char) {
		v.eatValue(classValue)
		return charSetOK
	}
	if !v.switchU || v.ecmaVersion < 9 || char != 'p' && char != 'P' {
		return charSetNone
	}
	v.eatValue(classValue)
	if v.eat('{') {
		result := v.eatUnicodePropertyValueExpression()
		if result != charSetNone && v.eat('}') {
			if char == 'P' && result == charSetString {
				v.raise("Invalid property name")
			}
			return result
		}
	}
	v.raise("Invalid property name")
	return charSetNone
}

// eatUnicodePropertyValueExpression eats `name=value`, or a lone name or general category.
func (v *regExpValidator) eatUnicodePropertyValueExpression() charSet {
	start := v.pos
	if name := v.eatPropertyName(false); name != "" && v.eat('=') {
		if value := v.eatPropertyName(true); value != "" {
			valid, known := isPropertyValue(name, value, v.ecmaVersion)
			if !known {
				v.raise("Invalid property name")
			}
			if !valid {
				v.raise("Invalid property value")
			}
			return charSetOK
		}
	}
	v.pos = start
	nameOrValue := v.eatPropertyName(true)
	switch {
	case nameOrValue == "":
		return charSetNone
	case isBinaryProperty(nameOrValue, v.ecmaVersion):
		return charSetOK
	case v.switchV && isPropertyOfStrings(nameOrValue, v.ecmaVersion):
		return charSetString
	}
	v.raise("Invalid property name")
	return charSetNone
}

func (v *regExpValidator) eatPropertyName(allowDigits bool) string {
	name := ""
	for char := v.current(); isControlLetter(char) || char == '_' || allowDigits && isDecimalDigit(char); char = v.current() {
		name += string(char)
		v.advance()
	}
	return name
}

// Classes

func (v *regExpValidator) eatCharacterClass() bool {
	if !v.eat('[') {
		return false
	}
	negate := v.eat('^')
	result := v.classContents()
	if !v.eat(']') {
		v.raise("Unterminated character class")
	}
	if negate && result == charSetString {
		v.raise("Negated character class may contain strings")
	}
	return true
}

func (v *regExpValidator) classContents() charSet {
	if v.current() == ']' {
		return charSetOK
	}
	if v.switchV {
		return v.classSetExpression()
	}
	v.nonEmptyClassRanges()
	return charSetOK
}

func (v *regExpValidator) nonEmptyClassRanges() {
	for v.eatClassAtom() {
		left := v.lastIntValue
		if !v.eat('-') || !v.eatClassAtom() {
			continue
		}
		right := v.lastIntValue
		if left == classValue || right == classValue {
			if v.switchU {
				v.raise("Invalid character class")
			}
		} else if left > right {
			v.raise("Range out of order in character class")
		}
	}
}

func (v *regExpValidator) eatClassAtom() bool {
	start := v.pos
	if v.eat('\\') {
		if v.eatClassEscape() {
			return true
		}
		if v.switchU {
			// Make the same message as V8.
			if char := v.current(); char == 'c' || '0' <= char && char <= '7' {
				v.raise("Invalid class escape")
			}
			v.raise("Invalid escape")
		}
		v.pos = start
	}
	char := v.current()
	return char != eof && char != ']' && v.eatValue(char)
}

func (v *regExpValidator) eatClassEscape() bool {
	start := v.pos
	if v.current() == 'b' {
		return v.eatValue('\b')
	}
	if v.switchU && v.current() == '-' {
		return v.eatValue('-')
	}
	if !v.switchU && v.eat('c') {
		// \c takes digits and the underscore only in a class.
		if char := v.current(); isDecimalDigit(char) || char == '_' {
			return v.eatValue(char % 0x20)
		}
		v.pos = start
	}
	return v.eatCharacterClassEscape() != charSetNone || v.eatCharacterEscape()
}

// Set notation, with the v flag

const invalidCharacter = "Invalid character in character class"

func (v *regExpValidator) classSetExpression() charSet {
	result := charSetOK
	if !v.eatClassSetRange() {
		result = v.eatClassSetOperand()
		if result == charSetNone {
			v.raise(invalidCharacter)
		}
		start := v.pos
		for v.eatPair('&', '&') {
			if v.current() == '&' {
				v.raise(invalidCharacter)
			}
			switch v.eatClassSetOperand() {
			case charSetNone:
				v.raise(invalidCharacter)
			case charSetOK:
				result = charSetOK
			}
		}
		if v.pos != start {
			return result
		}
		for v.eatPair('-', '-') {
			if v.eatClassSetOperand() == charSetNone {
				v.raise(invalidCharacter)
			}
		}
		if v.pos != start {
			return result
		}
	}
	for {
		if v.eatClassSetRange() {
			continue
		}
		switch v.eatClassSetOperand() {
		case charSetNone:
			return result
		case charSetString:
			result = charSetString
		}
	}
}

func (v *regExpValidator) eatClassSetRange() bool {
	start := v.pos
	if v.eatClassSetCharacter() {
		left := v.lastIntValue
		if v.eat('-') && v.eatClassSetCharacter() {
			if left > v.lastIntValue {
				v.raise("Range out of order in character class")
			}
			return true
		}
		v.pos = start
	}
	return false
}

func (v *regExpValidator) eatClassSetOperand() charSet {
	if v.eatClassSetCharacter() {
		return charSetOK
	}
	if result := v.eatClassStringDisjunction(); result != charSetNone {
		return result
	}
	return v.eatNestedClass()
}

func (v *regExpValidator) eatNestedClass() charSet {
	start := v.pos
	if v.eat('[') {
		negate := v.eat('^')
		result := v.classContents()
		if v.eat(']') {
			if negate && result == charSetString {
				v.raise("Negated character class may contain strings")
			}
			return result
		}
		v.pos = start
	}
	if v.eat('\\') {
		if result := v.eatCharacterClassEscape(); result != charSetNone {
			return result
		}
		v.pos = start
	}
	return charSetNone
}

// eatClassStringDisjunction eats `\q{abc|d}`.
func (v *regExpValidator) eatClassStringDisjunction() charSet {
	start := v.pos
	if !v.eatPair('\\', 'q') {
		return charSetNone
	}
	if !v.eat('{') {
		v.raise("Invalid escape")
	}
	result := v.classString()
	for v.eat('|') {
		if v.classString() == charSetString {
			result = charSetString
		}
	}
	if v.eat('}') {
		return result
	}
	v.pos = start
	return charSetNone
}

func (v *regExpValidator) classString() charSet {
	count := 0
	for v.eatClassSetCharacter() {
		count++
	}
	if count == 1 {
		return charSetOK
	}
	return charSetString
}

func (v *regExpValidator) eatClassSetCharacter() bool {
	start := v.pos
	if v.eat('\\') {
		if v.eatCharacterEscape() {
			return true
		}
		switch char := v.current(); {
		case strings.ContainsRune("!#%&,-:;<=>@`~", char):
			return v.eatValue(char)
		case char == 'b':
			return v.eatValue('\b')
		}
		v.pos = start
		return false
	}
	char := v.current()
	if char == eof || char == v.lookahead() && strings.ContainsRune("!#$%&*+,.:;<=>?@^`~", char) {
		return false
	}
	return !strings.ContainsRune(`()-/[\]{|}`, char) && v.eatValue(char)
}
