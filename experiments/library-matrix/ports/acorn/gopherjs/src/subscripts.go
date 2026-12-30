// Member accesses, calls and the atoms they apply to.

package main

import "strings"

func (p *parser) parseExprSubscripts(errs *destructuringErrors, init forInit) *node {
	at := p.mark()
	oldDoubleProto, oldShorthandAssign := -1, -1
	if errs != nil {
		oldDoubleProto, oldShorthandAssign = errs.doubleProto, errs.shorthandAssign
		errs.doubleProto, errs.shorthandAssign = -1, -1
	}
	atom := p.parseExprAtom(errs, init, false)
	if _, isArrow := atom.data.(*arrowFunctionExpression); isArrow && p.input[p.lastTokStart:p.lastTokEnd] != ")" {
		return atom
	}
	result := p.parseSubscripts(atom, at, false, init)
	if errs == nil {
		return result
	}
	if result.end > atom.end {
		// After a complete expression, what was detected inside it is valid or an error.
		start := result.start
		p.checkExpressionErrors(errs)
		if errs.parenthesizedAssign >= start {
			errs.parenthesizedAssign = -1
		}
		if errs.parenthesizedBind >= start {
			errs.parenthesizedBind = -1
		}
		if errs.trailingComma >= start {
			errs.trailingComma = -1
		}
	}
	if oldDoubleProto > -1 {
		errs.doubleProto = oldDoubleProto
	}
	if oldShorthandAssign > -1 {
		errs.shorthandAssign = oldShorthandAssign
	}
	return result
}

func (p *parser) parseSubscripts(base *node, at *mark, noCalls bool, init forInit) *node {
	// `async(..)` with nothing but the name before the parenthesis may be an arrow function.
	maybeAsyncArrow := p.ecmaVersion >= 8 && isNamed(base, "async") && p.lastTokEnd == base.end &&
		base.end-base.start == 5 && p.potentialArrowAt == base.start && !p.canInsertSemicolon()
	optionalChained := false
	for {
		element := p.parseSubscript(base, at, noCalls, maybeAsyncArrow, optionalChained, init)
		if element == nil {
			if optionalChained {
				return p.finish(at, &chainExpression{expression: base})
			}
			return base
		}
		switch n := element.data.(type) {
		case *arrowFunctionExpression:
			return element
		case *memberExpression:
			optionalChained = optionalChained || n.optional
		case *callExpression:
			optionalChained = optionalChained || n.optional
		}
		maybeAsyncArrow = false
		base = element
	}
}

// parseSubscript parses one member access, call or template after base, or returns nil.
func (p *parser) parseSubscript(base *node, at *mark, noCalls, maybeAsyncArrow, optionalChained bool, init forInit) *node {
	optional := p.ecmaVersion >= 11 && p.eat(tokQuestionDot)
	if noCalls && optional {
		p.raise(p.lastTokStart, "Optional chaining cannot appear in the callee of new expressions")
	}
	computed := p.eat(tokBracketL)
	if computed || optional && p.token != tokParenL && p.token != tokBackQuote || p.eat(tokDot) {
		member := &memberExpression{target: base, computed: computed, optional: optional}
		_, isSuper := base.data.(*super)
		if computed {
			member.property = p.parseExpression(notForInit, nil)
			p.expect(tokBracketR)
		} else if p.token == tokPrivateID && !isSuper {
			member.property = p.parsePrivateIdent()
		} else {
			member.property = p.parseIdent(true)
		}
		return p.finish(at, member)
	}
	if !noCalls && p.eat(tokParenL) {
		return p.parseCall(base, at, maybeAsyncArrow && !optional, optional, init)
	}
	if p.token == tokBackQuote {
		if optional || optionalChained {
			p.raise(p.start, "Optional chaining cannot appear in the tag of tagged template expressions")
		}
		return p.finish(at, &taggedTemplateExpression{tag: base, quasi: p.parseTemplate(true)})
	}
	return nil
}

// parseCall parses the arguments of a call, or the rest of an async arrow function.
func (p *parser) parseCall(callee *node, at *mark, maybeAsyncArrow, optional bool, init forInit) *node {
	errs := newDestructuringErrors()
	old := p.resetPositions()
	arguments := p.parseExprList(tokParenR, p.ecmaVersion >= 8, false, errs)
	if maybeAsyncArrow && !p.canInsertSemicolon() && p.eat(tokArrow) {
		p.checkPatternErrors(errs, false)
		p.checkYieldAwaitInDefaultParams()
		if p.awaitIdentPos > 0 {
			p.raise(p.awaitIdentPos, "Cannot use 'await' as identifier inside an async function")
		}
		p.restorePositions(old)
		return p.parseArrowExpression(at, arguments, true, init)
	}
	p.checkExpressionErrors(errs)
	if old.yield != 0 {
		p.yieldPos = old.yield
	}
	if old.await != 0 {
		p.awaitPos = old.await
	}
	if old.awaitIdent != 0 {
		p.awaitIdentPos = old.awaitIdent
	}
	return p.finish(at, &callExpression{callee: callee, arguments: arguments, optional: optional})
}

// parseExprList parses the elements of an array or the arguments of a call. Only arrays allow empty
// ones.
func (p *parser) parseExprList(close token, allowTrailingComma, allowEmpty bool, errs *destructuringErrors) []*node {
	var elements []*node
	for !p.eat(close) {
		if len(elements) > 0 {
			p.expect(tokComma)
			if allowTrailingComma && p.eat(close) {
				break
			}
		}
		var element *node
		if allowEmpty && p.token == tokComma {
			// A hole.
		} else if p.token == tokEllipsis {
			element = p.parseSpread(errs)
			if errs != nil && p.token == tokComma && errs.trailingComma < 0 {
				errs.trailingComma = p.start
			}
		} else {
			element = p.parseMaybeAssign(notForInit, errs)
		}
		elements = append(elements, element)
	}
	return elements
}

// Atoms

func (p *parser) parseExprAtom(errs *destructuringErrors, init forInit, forNew bool) *node {
	// The tokenizer took the start of a regular expression for a division.
	if p.token == tokSlash {
		p.readRegExp()
	}
	at := p.mark()
	switch p.token {
	case tokSuper:
		return p.parseSuper(at)
	case tokThis:
		p.next()
		return p.finish(at, &thisExpression{})
	case tokName:
		return p.parseNameOrArrow(at, init)
	case tokRegExp, tokNum, tokString:
		return p.parseLiteral()
	case tokNull:
		return p.parseConstant(at, nullValue{})
	case tokTrue:
		return p.parseConstant(at, boolValue(true))
	case tokFalse:
		return p.parseConstant(at, boolValue(false))
	case tokParenL:
		expression := p.parseParenAndDistinguishExpression(p.potentialArrowAt == at.pos, init)
		if errs != nil {
			if errs.parenthesizedAssign < 0 && !isSimpleTarget(expression) {
				errs.parenthesizedAssign = at.pos
			}
			if errs.parenthesizedBind < 0 {
				errs.parenthesizedBind = at.pos
			}
		}
		return expression
	case tokBracketL:
		p.next()
		return p.finish(at, &arrayExpression{elements: p.parseExprList(tokBracketR, true, true, errs)})
	case tokBraceL:
		p.replaceContext(ctxBraceExpr)
		return p.parseObj(false, errs)
	case tokFunction:
		p.next()
		return p.parseFunction(at, functionInExpression, false)
	case tokClass:
		return p.parseClassExpression(at)
	case tokNew:
		return p.parseNew(at)
	case tokBackQuote:
		return p.parseTemplate(false)
	case tokImport:
		if p.ecmaVersion >= 11 {
			return p.parseExprImport(at, forNew)
		}
	}
	p.unexpected()
	return nil
}

func isSimpleTarget(expression *node) bool {
	switch expression.data.(type) {
	case *identifier, *memberExpression:
		return true
	}
	return false
}

func (p *parser) parseSuper(at *mark) *node {
	if !p.allowSuper() {
		p.raise(at.pos, "'super' keyword outside a method")
	}
	p.next()
	switch p.token {
	case tokParenL:
		if !p.allowDirectSuper() {
			p.raise(at.pos, "super() call outside constructor of a subclass")
		}
	case tokDot, tokBracketL:
	default:
		// super must be followed by a call or a member access.
		p.unexpected()
	}
	return p.finish(at, &super{})
}

// parseNameOrArrow parses a name, an arrow function with one bare parameter, or an async function.
func (p *parser) parseNameOrArrow(at *mark, init forInit) *node {
	canBeArrow := p.potentialArrowAt == at.pos
	containsEsc := p.containsEsc
	id := p.parseIdent(false)
	async := p.ecmaVersion >= 8 && !containsEsc && isNamed(id, "async")
	if async && p.token == tokFunction && !p.canInsertSemicolon() {
		p.replaceContext(ctxFunctionExpr)
		p.next()
		return p.parseFunction(at, functionInExpression, true)
	}
	if !canBeArrow || p.canInsertSemicolon() {
		return id
	}
	if p.eat(tokArrow) {
		return p.parseArrowExpression(at, []*node{id}, false, init)
	}
	if async && p.token == tokName && !(p.arrowInForAwait && p.isContextual("of")) {
		param := p.parseIdent(false)
		if p.canInsertSemicolon() || !p.eat(tokArrow) {
			p.unexpected()
		}
		return p.parseArrowExpression(at, []*node{param}, true, init)
	}
	return id
}

// parseLiteral parses the number, string or regular expression that is the current token.
func (p *parser) parseLiteral() *node {
	at := p.mark()
	n := &literal{value: p.literal, raw: p.input[p.start:p.end]}
	p.next()
	return p.finish(at, n)
}

func (p *parser) parseConstant(at *mark, value literalValue) *node {
	n := &literal{value: value, raw: p.token.keyword()}
	p.next()
	return p.finish(at, n)
}

func (p *parser) parseParenExpression() *node {
	p.expect(tokParenL)
	expression := p.parseExpression(notForInit, nil)
	p.expect(tokParenR)
	return expression
}

// parseParenAndDistinguishExpression parses a parenthesized expression or an arrow function with
// parenthesized parameters.
func (p *parser) parseParenAndDistinguishExpression(canBeArrow bool, init forInit) *node {
	if p.ecmaVersion < 6 {
		return p.parseParenExpression()
	}
	outer := p.mark()
	p.next()
	inner := p.mark()
	var expressions []*node
	endsWithComma := false
	spreadStart := -1
	errs := newDestructuringErrors()
	// The position of the identifier await stays as it is, for an async arrow around this.
	oldYieldPos, oldAwaitPos := p.yieldPos, p.awaitPos
	p.yieldPos, p.awaitPos = 0, 0
	for p.token != tokParenR {
		if len(expressions) > 0 {
			p.expect(tokComma)
			if p.ecmaVersion >= 8 && p.token == tokParenR {
				endsWithComma = true
				break
			}
		}
		if p.token == tokEllipsis {
			spreadStart = p.start
			expressions = append(expressions, p.parseRestBinding())
			if p.token == tokComma {
				p.raise(p.start, "Comma is not permitted after the rest element")
			}
			break
		}
		expressions = append(expressions, p.parseMaybeAssign(notForInit, errs))
	}
	innerEnd, innerEndLoc := p.lastTokEnd, p.lastTokEndLoc
	p.expect(tokParenR)
	if canBeArrow && !p.canInsertSemicolon() && p.eat(tokArrow) {
		p.checkPatternErrors(errs, false)
		p.checkYieldAwaitInDefaultParams()
		p.yieldPos, p.awaitPos = oldYieldPos, oldAwaitPos
		return p.parseArrowExpression(outer, expressions, false, init)
	}
	if len(expressions) == 0 || endsWithComma {
		p.unexpectedAt(p.lastTokStart)
	}
	if spreadStart > -1 {
		p.unexpectedAt(spreadStart)
	}
	p.checkExpressionErrors(errs)
	if oldYieldPos != 0 {
		p.yieldPos = oldYieldPos
	}
	if oldAwaitPos != 0 {
		p.awaitPos = oldAwaitPos
	}
	if len(expressions) == 1 {
		return expressions[0]
	}
	return p.finishAt(inner, innerEnd, innerEndLoc, &sequenceExpression{expressions})
}

// parseNew parses new with its callee, whose calls belong to the arguments, or new.target.
func (p *parser) parseNew(at *mark) *node {
	if p.containsEsc {
		p.raise(p.start, "Escape sequence in keyword new")
	}
	p.next()
	if p.ecmaVersion >= 6 && p.token == tokDot {
		meta := p.parseMetaProperty(at, "new", "target")
		if !p.allowNewDotTarget() {
			p.raise(at.pos, "'new.target' can only be used in functions and class static block")
		}
		return p.finish(at, meta)
	}
	calleeAt := p.mark()
	callee := p.parseSubscripts(p.parseExprAtom(nil, notForInit, true), calleeAt, true, notForInit)
	if _, isSuper := callee.data.(*super); isSuper {
		p.raise(calleeAt.pos, "Invalid use of 'super'")
	}
	n := &newExpression{callee: callee}
	if p.eat(tokParenL) {
		n.arguments = p.parseExprList(tokParenR, p.ecmaVersion >= 8, false, nil)
	}
	return p.finish(at, n)
}

// parseMetaProperty parses the rest of import.meta or new.target from the dot on.
func (p *parser) parseMetaProperty(at *mark, keyword, name string) *metaProperty {
	meta := p.finish(at, &identifier{name: keyword})
	p.next()
	containsEsc := p.containsEsc
	property := p.parseIdent(true)
	if !isNamed(property, name) {
		p.raise(property.start, "The only valid meta property for "+keyword+" is '"+keyword+"."+name+"'")
	}
	if containsEsc {
		p.raise(at.pos, "'"+keyword+"."+name+"' must not contain escaped characters")
	}
	return &metaProperty{meta: meta, property: property}
}

func (p *parser) parseExprImport(at *mark, forNew bool) *node {
	if p.containsEsc {
		p.raise(p.start, "Escape sequence in keyword import")
	}
	p.next()
	if p.token == tokParenL && !forNew {
		return p.parseDynamicImport(at)
	}
	if p.token != tokDot {
		p.unexpected()
	}
	meta := p.parseMetaProperty(at, "import", "meta")
	if !p.inModule {
		p.raise(at.pos, "Cannot use 'import.meta' outside a module")
	}
	return p.finish(at, meta)
}

func (p *parser) parseDynamicImport(at *mark) *node {
	p.next()
	n := &importExpression{source: p.parseMaybeAssign(notForInit, nil)}
	if !p.eat(tokParenR) {
		if p.ecmaVersion >= 16 {
			n.options = p.parseImportOptions()
		} else {
			errorPos := p.start
			if p.eat(tokComma) && p.eat(tokParenR) {
				p.raise(errorPos, "Trailing comma is not allowed in import()")
			}
			p.unexpectedAt(errorPos)
		}
	}
	return p.finish(at, n)
}

func (p *parser) parseImportOptions() *node {
	p.expect(tokComma)
	if p.eat(tokParenR) {
		return nil
	}
	options := p.parseMaybeAssign(notForInit, nil)
	if !p.eat(tokParenR) {
		p.expect(tokComma)
		if !p.eat(tokParenR) {
			p.unexpected()
		}
	}
	return options
}

// Templates

func (p *parser) parseTemplate(isTagged bool) *node {
	at := p.mark()
	p.next()
	template := &templateLiteral{}
	for {
		element, isTail := p.parseTemplateElement(isTagged)
		template.quasis = append(template.quasis, element)
		if isTail {
			break
		}
		if p.token == tokEOF {
			p.raise(p.pos, "Unterminated template literal")
		}
		p.expect(tokDollarBraceL)
		template.expressions = append(template.expressions, p.parseExpression(notForInit, nil))
		p.expect(tokBraceR)
	}
	p.next()
	return p.finish(at, template)
}

func normalizeLineBreaks(text string) string {
	return strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
}

func (p *parser) parseTemplateElement(isTagged bool) (n *node, isTail bool) {
	at := p.mark()
	element := &templateElement{}
	if p.token == tokInvalidTemplate {
		if !isTagged {
			p.raise(p.start, "Bad escape sequence in untagged template literal")
		}
		element.raw = normalizeLineBreaks(p.value)
	} else {
		cooked := p.value
		element.raw = normalizeLineBreaks(p.input[p.start:p.end])
		element.cooked = &cooked
	}
	p.next()
	element.tail = p.token == tokBackQuote
	return p.finish(at, element), element.tail
}
