// The token context stack. It decides whether a slash starts a regular expression and whether a brace
// opens a block, without help from the parser.

package main

// A context tells if a bracket or function belongs to a statement or an expression.
type context int

const (
	ctxBraceStat context = iota
	ctxBraceExpr
	ctxBraceTemplate
	ctxParenStat
	ctxParenExpr
	ctxTemplate
	ctxFunctionStat
	ctxFunctionExpr
	ctxGeneratorStat
	ctxGeneratorExpr
)

func (c context) isExpr() bool {
	switch c {
	case ctxBraceExpr, ctxParenExpr, ctxTemplate, ctxFunctionExpr, ctxGeneratorExpr:
		return true
	}
	return false
}

func (c context) isFunction() bool { return c >= ctxFunctionStat }

func (c context) isGenerator() bool { return c >= ctxGeneratorStat }

func (p *parser) curContext() context   { return p.context[len(p.context)-1] }
func (p *parser) pushContext(c context) { p.context = append(p.context, c) }

func (p *parser) popContext() context {
	c := p.curContext()
	p.context = p.context[:len(p.context)-1]
	return c
}

func (p *parser) replaceContext(c context) { p.context[len(p.context)-1] = c }

func (p *parser) braceIsBlock(prev token) bool {
	current := p.curContext()
	switch {
	case current == ctxFunctionExpr || current == ctxFunctionStat:
		return true
	case prev == tokColon && (current == ctxBraceStat || current == ctxBraceExpr):
		return current == ctxBraceStat
	case prev == tokReturn || prev == tokName && p.exprAllowed:
		return p.hasLineBreakBeforeToken()
	}
	switch prev {
	case tokElse, tokSemi, tokEOF, tokParenR, tokArrow:
		return true
	case tokBraceL:
		return current == ctxBraceStat
	case tokVar, tokConst, tokName:
		return false
	}
	return !p.exprAllowed
}

func (p *parser) inGeneratorContext() bool {
	for i := len(p.context) - 1; i >= 1; i-- {
		if p.context[i].isFunction() {
			return p.context[i].isGenerator()
		}
	}
	return false
}

func (p *parser) isFunctionExpression(prev token) bool {
	switch prev {
	case tokElse:
		return false
	case tokSemi:
		return p.curContext() == ctxParenStat
	case tokReturn:
		return !p.hasLineBreakBeforeToken()
	case tokColon, tokBraceL:
		return p.curContext() != ctxBraceStat
	}
	return prev.props().beforeExpr
}

func (p *parser) closeBracket() {
	if len(p.context) == 1 {
		p.exprAllowed = true
		return
	}
	closed := p.popContext()
	if closed == ctxBraceStat && p.curContext().isFunction() {
		closed = p.popContext()
	}
	p.exprAllowed = !closed.isExpr()
}

// updateContext updates the stack after the current token was read behind one of type prev.
func (p *parser) updateContext(prev token) {
	afterDot := prev == tokDot || prev == tokQuestionDot
	if afterDot && p.token.isKeyword() {
		p.exprAllowed = false
		return
	}
	switch p.token {
	case tokParenR, tokBraceR:
		p.closeBracket()
	case tokBraceL:
		if p.braceIsBlock(prev) {
			p.pushContext(ctxBraceStat)
		} else {
			p.pushContext(ctxBraceExpr)
		}
		p.exprAllowed = true
	case tokDollarBraceL:
		p.pushContext(ctxBraceTemplate)
		p.exprAllowed = true
	case tokParenL:
		if prev == tokIf || prev == tokFor || prev == tokWith || prev == tokWhile {
			p.pushContext(ctxParenStat)
		} else {
			p.pushContext(ctxParenExpr)
		}
		p.exprAllowed = true
	case tokIncDec:
		// Whether an expression may follow stays as it was.
	case tokFunction, tokClass:
		if p.isFunctionExpression(prev) {
			p.pushContext(ctxFunctionExpr)
		} else {
			p.pushContext(ctxFunctionStat)
		}
		p.exprAllowed = false
	case tokColon:
		if p.curContext().isFunction() {
			p.popContext()
		}
		p.exprAllowed = true
	case tokBackQuote:
		if p.curContext() == ctxTemplate {
			p.popContext()
		} else {
			p.pushContext(ctxTemplate)
		}
		p.exprAllowed = false
	case tokStar:
		if prev == tokFunction {
			if p.curContext() == ctxFunctionExpr {
				p.replaceContext(ctxGeneratorExpr)
			} else {
				p.replaceContext(ctxGeneratorStat)
			}
		}
		p.exprAllowed = true
	case tokName:
		p.exprAllowed = p.ecmaVersion >= 6 && !afterDot &&
			(p.value == "of" && !p.exprAllowed || p.value == "yield" && p.inGeneratorContext())
	default:
		p.exprAllowed = p.token.props().beforeExpr
	}
}
