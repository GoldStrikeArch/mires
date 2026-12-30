// The tokenizer: white space, comments and punctuation.

package main

func (p *parser) nextToken() {
	inTemplate := p.curContext() == ctxTemplate
	if !inTemplate {
		p.skipSpace()
	}
	p.start = p.pos
	if p.locations {
		p.startLoc = p.curPosition()
	}
	char := p.charAt(p.pos)
	switch {
	case char == eof:
		p.finishToken(tokEOF, "")
	case inTemplate:
		p.readTemplateToken()
	case isIdentifierStart(char, p.ecmaVersion >= 6) || char == '\\':
		p.readWord()
	default:
		p.readTokenFromChar(char)
	}
}

// White space and comments

func (p *parser) skipSpace() {
	for {
		char := p.charAt(p.pos)
		switch {
		case char == ' ':
			p.pos++
		case isNewLine(char):
			p.skipLineBreak(char)
			p.startLine()
		case char == '/' && p.isAt(p.pos+1, '*'):
			p.skipBlockComment()
		case char == '/' && p.isAt(p.pos+1, '/'):
			p.skipLineComment(2)
		case isWhiteSpace(char):
			p.pos += width(char)
		default:
			return
		}
	}
}

// commentMark returns the current position if it is needed.
func (p *parser) commentMark() *mark {
	at := &mark{pos: p.pos}
	if p.locations {
		at.loc = p.curPosition()
	}
	return at
}

func (p *parser) addComment(at *mark, block bool, textStart, textEnd int) {
	if p.comments {
		end := p.commentMark()
		p.collected = append(p.collected, &comment{span{at.pos, end.pos, p.location(at.loc, end.loc), p.ranges}, block, p.input[textStart:textEnd]})
	}
}

func (p *parser) skipBlockComment() {
	at := p.commentMark()
	p.pos += 2
	end := indexFrom(p.input, "*/", p.pos)
	if end < 0 {
		p.raise(at.pos, "Unterminated comment")
	}
	p.pos = end + 2
	if p.locations {
		for from := at.pos; ; {
			from = nextLineBreak(p.input, from, p.pos)
			if from < 0 {
				break
			}
			p.curLine++
			p.lineStart = from
		}
	}
	p.addComment(at, true, at.pos+2, end)
}

func (p *parser) skipLineComment(startSkip int) {
	at := p.commentMark()
	p.pos = lineEnd(p.input, p.pos+startSkip)
	p.addComment(at, false, at.pos+startSkip, p.pos)
}

// Punctuation

func (p *parser) finishOp(t token, size int) {
	value := p.input[p.pos : p.pos+size]
	p.pos += size
	p.finishToken(t, value)
}

func (p *parser) finishPunctuation(t token, size int) {
	p.pos += size
	p.finishToken(t, "")
}

func (p *parser) unexpectedCharacter(char rune) {
	p.raise(p.pos, "Unexpected character '"+encode(char)+"'")
}

func (p *parser) readTokenFromChar(char rune) {
	switch char {
	case '.':
		p.readTokenDot()
	case '(':
		p.finishPunctuation(tokParenL, 1)
	case ')':
		p.finishPunctuation(tokParenR, 1)
	case ';':
		p.finishPunctuation(tokSemi, 1)
	case ',':
		p.finishPunctuation(tokComma, 1)
	case '[':
		p.finishPunctuation(tokBracketL, 1)
	case ']':
		p.finishPunctuation(tokBracketR, 1)
	case '{':
		p.finishPunctuation(tokBraceL, 1)
	case '}':
		p.finishPunctuation(tokBraceR, 1)
	case ':':
		p.finishPunctuation(tokColon, 1)
	case '`':
		if p.ecmaVersion < 6 {
			p.unexpectedCharacter(char)
		}
		p.finishPunctuation(tokBackQuote, 1)
	case '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		p.readNumericToken()
	case '"', '\'':
		p.readString(char)
	case '/':
		p.readTokenSlash()
	case '%', '*':
		p.readTokenStarOrModulo(char)
	case '|', '&':
		p.readTokenPipeOrAmpersand(char)
	case '^':
		p.readTokenCaret()
	case '+', '-':
		p.readTokenPlusOrMinus(char)
	case '<', '>':
		p.readTokenLessOrGreater(char)
	case '=', '!':
		p.readTokenEqualsOrExclamation(char)
	case '?':
		p.readTokenQuestion()
	case '~':
		p.finishOp(tokPrefix, 1)
	case '#':
		p.readTokenNumberSign()
	default:
		p.unexpectedCharacter(char)
	}
}

func (p *parser) readTokenDot() {
	next := p.charAt(p.pos + 1)
	switch {
	case '0' <= next && next <= '9':
		p.readNumber(true)
	case p.ecmaVersion >= 6 && next == '.' && p.isAt(p.pos+2, '.'):
		p.finishPunctuation(tokEllipsis, 3)
	default:
		p.finishPunctuation(tokDot, 1)
	}
}

func (p *parser) readTokenSlash() {
	switch {
	case p.exprAllowed:
		p.pos++
		p.readRegExp()
	case p.isAt(p.pos+1, '='):
		p.finishOp(tokAssign, 2)
	default:
		p.finishOp(tokSlash, 1)
	}
}

func (p *parser) readTokenStarOrModulo(char rune) {
	t, size := tokModulo, 1
	if char == '*' {
		t = tokStar
		if p.ecmaVersion >= 7 && p.isAt(p.pos+1, '*') {
			t, size = tokStarStar, 2
		}
	}
	if p.isAt(p.pos+size, '=') {
		t, size = tokAssign, size+1
	}
	p.finishOp(t, size)
}

func (p *parser) readTokenPipeOrAmpersand(char rune) {
	single, double := tokBitwiseOr, tokLogicalOr
	if char == '&' {
		single, double = tokBitwiseAnd, tokLogicalAnd
	}
	switch {
	case p.isAt(p.pos+1, byte(char)):
		if p.ecmaVersion >= 12 && p.isAt(p.pos+2, '=') {
			p.finishOp(tokAssign, 3)
		} else {
			p.finishOp(double, 2)
		}
	case p.isAt(p.pos+1, '='):
		p.finishOp(tokAssign, 2)
	default:
		p.finishOp(single, 1)
	}
}

func (p *parser) readTokenCaret() {
	if p.isAt(p.pos+1, '=') {
		p.finishOp(tokAssign, 2)
	} else {
		p.finishOp(tokBitwiseXor, 1)
	}
}

func (p *parser) readTokenPlusOrMinus(char rune) {
	switch {
	case p.isAt(p.pos+1, byte(char)):
		if char == '-' && !p.inModule && p.isAt(p.pos+2, '>') &&
			(p.lastTokEnd == 0 || hasLineBreak(p.input, p.lastTokEnd, p.pos)) {
			// A `-->` line comment.
			p.skipLineComment(3)
			p.skipSpace()
			p.nextToken()
			return
		}
		p.finishOp(tokIncDec, 2)
	case p.isAt(p.pos+1, '='):
		p.finishOp(tokAssign, 2)
	default:
		p.finishOp(tokPlusMin, 1)
	}
}

func (p *parser) readTokenLessOrGreater(char rune) {
	if p.isAt(p.pos+1, byte(char)) {
		size := 2
		if char == '>' && p.isAt(p.pos+2, '>') {
			size = 3
		}
		if p.isAt(p.pos+size, '=') {
			p.finishOp(tokAssign, size+1)
		} else {
			p.finishOp(tokBitShift, size)
		}
		return
	}
	if !p.inModule && hasPrefixAt(p.input, p.pos, "<!--") {
		p.skipLineComment(4)
		p.skipSpace()
		p.nextToken()
		return
	}
	if p.isAt(p.pos+1, '=') {
		p.finishOp(tokRelational, 2)
	} else {
		p.finishOp(tokRelational, 1)
	}
}

func (p *parser) readTokenEqualsOrExclamation(char rune) {
	switch {
	case p.isAt(p.pos+1, '='):
		if p.isAt(p.pos+2, '=') {
			p.finishOp(tokEquality, 3)
		} else {
			p.finishOp(tokEquality, 2)
		}
	case char == '!':
		p.finishOp(tokPrefix, 1)
	case p.isAt(p.pos+1, '>') && p.ecmaVersion >= 6:
		p.finishPunctuation(tokArrow, 2)
	default:
		p.finishOp(tokEq, 1)
	}
}

func (p *parser) readTokenQuestion() {
	next := p.charAt(p.pos + 1)
	next2 := p.charAt(p.pos + 2)
	switch {
	case p.ecmaVersion >= 11 && next == '.' && next2 != eof && (next2 < '0' || next2 > '9'):
		p.finishOp(tokQuestionDot, 2)
	case p.ecmaVersion >= 11 && next == '?':
		if p.ecmaVersion >= 12 && next2 == '=' {
			p.finishOp(tokAssign, 3)
		} else {
			p.finishOp(tokCoalesce, 2)
		}
	default:
		p.finishOp(tokQuestion, 1)
	}
}

func (p *parser) readTokenNumberSign() {
	char := '#'
	if p.ecmaVersion >= 13 && p.pos < len(p.input)-1 {
		p.pos++
		char = p.charAt(p.pos)
		if isIdentifierStart(char, true) || char == '\\' {
			p.finishToken(tokPrivateID, p.readWord1())
			return
		}
	}
	p.unexpectedCharacter(char)
}
