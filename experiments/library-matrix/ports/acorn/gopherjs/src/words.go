// Number digits, code points and the tokens that are words.

package main

func (p *parser) finishToken(t token, value string) {
	p.end = p.pos
	if p.locations {
		p.endLoc = p.curPosition()
	}
	prev := p.token
	p.token = t
	p.value = value
	p.updateContext(prev)
}

// invalidTemplateEscape is what the reader panics with at a malformed escape inside a template, which
// is only an error if the template is untagged.
type invalidTemplateEscape struct{}

func (p *parser) invalidStringToken(pos int, message string) {
	if p.inTemplateElement && p.ecmaVersion >= 9 {
		panic(invalidTemplateEscape{})
	}
	p.raise(pos, message)
}

// digitValue returns the value of a digit or letter, or 36 for other characters.
func digitValue(char rune) int {
	switch {
	case 'a' <= char && char <= 'z':
		return int(char-'a') + 10
	case 'A' <= char && char <= 'Z':
		return int(char-'A') + 10
	case '0' <= char && char <= '9':
		return int(char - '0')
	}
	return 36
}

// anyLength lets readInt read as many digits as there are, with separators.
const anyLength = 1 << 30

// readInt reads digits of the radix, and tells if there are length of them, or any for anyLength.
func (p *parser) readInt(radix, length int, maybeLegacyOctal bool) (total float64, ok bool) {
	allowSeparators := p.ecmaVersion >= 12 && length == anyLength
	isLegacyOctal := maybeLegacyOctal && p.isAt(p.pos, '0')
	start := p.pos
	afterSeparator := false
	for ; p.pos-start < length; p.pos++ {
		char := p.charAt(p.pos)
		if allowSeparators && char == '_' {
			if isLegacyOctal {
				p.raise(p.pos, "Numeric separator is not allowed in legacy octal numeric literals")
			}
			if afterSeparator {
				p.raise(p.pos, "Numeric separator must be exactly one underscore")
			}
			if p.pos == start {
				p.raise(p.pos, "Numeric separator is not allowed at the first of digits")
			}
			afterSeparator = true
			continue
		}
		digit := digitValue(char)
		if digit >= radix {
			break
		}
		afterSeparator = false
		total = total*float64(radix) + float64(digit)
	}
	if afterSeparator {
		p.raise(p.pos-1, "Numeric separator is not allowed at the last of digits")
	}
	return total, p.pos > start && (length == anyLength || p.pos-start == length)
}

func (p *parser) readHexChar(length int) float64 {
	codePos := p.pos
	code, ok := p.readInt(16, length, false)
	if !ok {
		p.invalidStringToken(codePos, "Bad character escape sequence")
	}
	return code
}

// readCodePoint reads the digits of a \u escape, with or without braces.
func (p *parser) readCodePoint() rune {
	if !p.isAt(p.pos, '{') {
		return rune(p.readHexChar(4))
	}
	if p.ecmaVersion < 6 {
		p.unexpected()
	}
	p.pos++
	codePos := p.pos
	code := p.readHexChar(indexFrom(p.input, "}", p.pos) - p.pos)
	p.pos++
	if code > 0x10ffff {
		p.invalidStringToken(codePos, "Code point out of bounds")
	}
	return rune(code)
}

// readWord1 reads an identifier or the flags of a regular expression, with its escapes resolved.
func (p *parser) readWord1() string {
	p.containsEsc = false
	word := ""
	first := true
	chunkStart := p.pos
	astral := p.ecmaVersion >= 6
	for p.pos < len(p.input) {
		char := p.charAt(p.pos)
		if isIdentifierChar(char, astral) {
			p.pos += width(char)
		} else if char == '\\' {
			p.containsEsc = true
			word += p.input[chunkStart:p.pos]
			escStart := p.pos
			p.pos++
			if !p.isAt(p.pos, 'u') {
				p.invalidStringToken(p.pos, "Expecting Unicode escape sequence \\uXXXX")
			}
			p.pos++
			esc := p.readCodePoint()
			valid := isIdentifierChar(esc, astral)
			if first {
				valid = isIdentifierStart(esc, astral)
			}
			if !valid {
				p.invalidStringToken(escStart, "Invalid Unicode escape")
			}
			word += encode(esc)
			chunkStart = p.pos
		} else {
			break
		}
		first = false
	}
	return word + p.input[chunkStart:p.pos]
}

func (p *parser) readWord() {
	word := p.readWord1()
	t := tokName
	if p.keywords[word] {
		t = tokensByKeyword[word]
	}
	// Escaped, these two are read as names.
	if p.containsEsc && (t == tokIn || t == tokInstanceof) {
		t = tokName
	}
	p.finishToken(t, word)
}
