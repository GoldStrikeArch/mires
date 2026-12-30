// The tokenizer's number, string, template and regular expression literals.

package main

import (
	"strconv"
	"strings"
)

// startLine counts the line break that ends at the current position.
func (p *parser) startLine() {
	if p.locations {
		p.curLine++
		p.lineStart = p.pos
	}
}

// skipLineBreak moves behind the line break at the current position; CRLF is one.
func (p *parser) skipLineBreak(char rune) {
	p.pos += width(char)
	if char == '\r' && p.isAt(p.pos, '\n') {
		p.pos++
	}
}

// Numbers

func withoutSeparators(text string) string { return strings.ReplaceAll(text, "_", "") }

func (p *parser) finishNumber(value literalValue) {
	p.literal = value
	p.finishToken(tokNum, "")
}

func (p *parser) readBigInt(start int) bigIntValue {
	digits := withoutSeparators(p.input[start:p.pos])
	p.pos++
	return bigIntValue(bigIntDigits(digits))
}

func (p *parser) checkNumberEnd() {
	if isIdentifierStart(p.charAt(p.pos), true) {
		p.raise(p.pos, "Identifier directly after number")
	}
}

func (p *parser) readRadixNumber(radix int) {
	start := p.pos
	p.pos += 2
	value, ok := p.readInt(radix, anyLength, false)
	if !ok {
		p.raise(p.start+2, "Expected number in radix "+strconv.Itoa(radix))
	}
	if p.ecmaVersion >= 11 && p.isAt(p.pos, 'n') {
		p.finishNumber(p.readBigInt(start))
		return
	}
	p.checkNumberEnd()
	p.finishNumber(numberValue(value))
}

func (p *parser) readNumericToken() {
	if p.isAt(p.pos, '0') {
		switch p.charAt(p.pos + 1) {
		case 'x', 'X':
			p.readRadixNumber(16)
			return
		case 'o', 'O':
			if p.ecmaVersion >= 6 {
				p.readRadixNumber(8)
				return
			}
		case 'b', 'B':
			if p.ecmaVersion >= 6 {
				p.readRadixNumber(2)
				return
			}
		}
	}
	p.readNumber(false)
}

func (p *parser) readNumber(startsWithDot bool) {
	start := p.pos
	if !startsWithDot {
		if _, ok := p.readInt(10, anyLength, true); !ok {
			p.raise(start, "Invalid number")
		}
	}
	octal := p.pos-start >= 2 && p.isAt(start, '0')
	if octal && p.strict {
		p.raise(start, "Invalid number")
	}
	if !octal && !startsWithDot && p.ecmaVersion >= 11 && p.isAt(p.pos, 'n') {
		value := p.readBigInt(start)
		p.checkNumberEnd()
		p.finishNumber(value)
		return
	}
	if octal && strings.ContainsAny(p.input[start:p.pos], "89") {
		octal = false
	}
	if !octal {
		if p.isAt(p.pos, '.') {
			p.pos++
			p.readInt(10, anyLength, false)
		}
		p.readExponent(start)
	}
	p.checkNumberEnd()
	text := p.input[start:p.pos]
	if octal {
		p.finishNumber(numberValue(parseOctal(text)))
		return
	}
	// The only error a number can give is that it is out of range, and then the value is infinite.
	value, _ := strconv.ParseFloat(withoutSeparators(text), 64)
	p.finishNumber(numberValue(value))
}

func (p *parser) readExponent(start int) {
	if !p.isAt(p.pos, 'E') && !p.isAt(p.pos, 'e') {
		return
	}
	p.pos++
	if p.isAt(p.pos, '+') || p.isAt(p.pos, '-') {
		p.pos++
	}
	if _, ok := p.readInt(10, anyLength, false); !ok {
		p.raise(start, "Invalid number")
	}
}

// Strings

func (p *parser) readString(quote rune) {
	out := ""
	p.pos++
	chunkStart := p.pos
	for {
		char := p.charAt(p.pos)
		if char == eof {
			p.raise(p.start, "Unterminated string constant")
		}
		if char == quote {
			break
		}
		if char == '\\' {
			out = join(out, p.input[chunkStart:p.pos])
			out = join(out, p.readEscapedChar(false))
			chunkStart = p.pos
			continue
		}
		if isNewLine(char) && (p.ecmaVersion < 10 || char == '\n' || char == '\r') {
			p.raise(p.start, "Unterminated string constant")
		}
		p.pos += width(char)
		if isNewLine(char) {
			p.startLine()
		}
	}
	out = join(out, p.input[chunkStart:p.pos])
	p.pos++
	p.literal = stringValue(out)
	p.finishToken(tokString, out)
}

// readEscapedChar reads an escape from its backslash on, and returns what it stands for.
func (p *parser) readEscapedChar(inTemplate bool) string {
	p.pos++
	char := p.charAt(p.pos)
	p.pos += width(char)
	switch char {
	case 'n':
		return "\n"
	case 'r':
		return "\r"
	case 'x':
		return encode(rune(p.readHexChar(2)))
	case 'u':
		return encode(p.readCodePoint())
	case 't':
		return "\t"
	case 'b':
		return "\b"
	case 'v':
		return "\v"
	case 'f':
		return "\f"
	case '8', '9':
		if p.strict {
			p.invalidStringToken(p.pos-1, "Invalid escape sequence")
		}
		if inTemplate {
			p.invalidStringToken(p.pos-1, "Invalid escape sequence in template string")
		}
		return string(char)
	case eof:
		return ""
	}
	if '0' <= char && char <= '7' {
		return encode(p.readOctalEscape(inTemplate))
	}
	if isNewLine(char) {
		if char == '\r' && p.isAt(p.pos, '\n') {
			p.pos++
		}
		p.startLine()
		return ""
	}
	return encode(char)
}

// readOctalEscape reads up to three octal digits, of which the first is already consumed, up to \377.
func (p *parser) readOctalEscape(inTemplate bool) rune {
	start := p.pos - 1
	octal := rune(0)
	p.pos = start
	for p.pos < start+3 {
		char := p.charAt(p.pos)
		if char < '0' || char > '7' || octal*8+char-'0' > 255 {
			break
		}
		octal = octal*8 + char - '0'
		p.pos++
	}
	isNull := p.pos == start+1 && octal == 0 && !p.isAt(p.pos, '8') && !p.isAt(p.pos, '9')
	if !isNull && (p.strict || inTemplate) {
		if inTemplate {
			p.invalidStringToken(start-1, "Octal literal in template string")
		}
		p.invalidStringToken(start-1, "Octal literal in strict mode")
	}
	return octal
}

// Templates

func (p *parser) readTemplateToken() {
	p.inTemplateElement = true
	if !p.tryReadTemplateToken() {
		p.readInvalidTemplateToken()
	}
	p.inTemplateElement = false
}

// tryReadTemplateToken returns false at a malformed escape.
func (p *parser) tryReadTemplateToken() (ok bool) {
	defer func() {
		if thrown := recover(); thrown != nil {
			if _, isInvalid := thrown.(invalidTemplateEscape); !isInvalid {
				panic(thrown)
			}
			ok = false
		}
	}()
	p.readTemplateElement()
	return true
}

func (p *parser) isSubstitution() bool { return p.isAt(p.pos, '$') && p.isAt(p.pos+1, '{') }

func (p *parser) readTemplateElement() {
	out := ""
	chunkStart := p.pos
	for {
		char := p.charAt(p.pos)
		switch {
		case char == eof:
			p.raise(p.start, "Unterminated template")
		case char == '`' || p.isSubstitution():
			if p.pos == p.start && (p.token == tokTemplate || p.token == tokInvalidTemplate) {
				if char == '$' {
					p.pos += 2
					p.finishToken(tokDollarBraceL, "")
				} else {
					p.pos++
					p.finishToken(tokBackQuote, "")
				}
				return
			}
			p.finishToken(tokTemplate, join(out, p.input[chunkStart:p.pos]))
			return
		case char == '\\':
			out = join(out, p.input[chunkStart:p.pos])
			out = join(out, p.readEscapedChar(true))
			chunkStart = p.pos
		case isNewLine(char):
			out = join(out, p.input[chunkStart:p.pos])
			p.skipLineBreak(char)
			p.startLine()
			if char == '\r' {
				char = '\n'
			}
			out += string(char)
			chunkStart = p.pos
		default:
			p.pos += width(char)
		}
	}
}

// readInvalidTemplateToken skips to the end of a template element with a malformed escape.
func (p *parser) readInvalidTemplateToken() {
	for {
		char := p.charAt(p.pos)
		switch {
		case char == eof:
			p.raise(p.start, "Unterminated template")
		case char == '`' || p.isSubstitution():
			p.finishToken(tokInvalidTemplate, p.input[p.start:p.pos])
			return
		case char == '\\':
			// An escaped line break is not counted.
			p.pos++
			p.pos += width(p.charAt(p.pos))
		case isNewLine(char):
			p.skipLineBreak(char)
			p.curLine++
			p.lineStart = p.pos
		default:
			p.pos += width(char)
		}
	}
}

// Regular expressions

// readRegExp reads a regular expression literal after its opening slash.
func (p *parser) readRegExp() {
	start := p.pos
	escaped, inClass := false, false
	for {
		char := p.charAt(p.pos)
		if char == eof || isNewLine(char) {
			p.raise(start, "Unterminated regular expression")
		}
		if escaped {
			escaped = false
		} else if char == '/' && !inClass {
			break
		} else {
			if char == '[' {
				inClass = true
			} else if char == ']' {
				inClass = false
			}
			escaped = char == '\\'
		}
		p.pos += width(char)
	}
	pattern := p.input[start:p.pos]
	p.pos++
	flagsStart := p.pos
	flags := p.readWord1()
	if p.containsEsc {
		p.unexpectedAt(flagsStart)
	}
	if message := validateRegExp(pattern, flags, p.ecmaVersion); message != "" {
		p.raise(start, message)
	}
	p.literal = &regExpValue{pattern, flags, isHostRegExp(pattern, flags)}
	p.finishToken(tokRegExp, "")
}
