// Variable declarations, and the for statements that may start with one.

package main

// Looking ahead

// wordEnd returns the end of the identifier-like word at the offset.
func (p *parser) wordEnd(start int) int {
	end := start
	for {
		char := p.charAt(end)
		if end != start && !isIdentifierChar(char, true) {
			return end
		}
		end += width(char)
	}
}

func isWordPart(char rune) bool { return isIdentifierChar(char, true) || char == '\\' }

// isLet tells if let starts a declaration. isBody is set in single-statement positions, where only
// `let [` is certainly not an identifier.
func (p *parser) isLet(isBody bool) bool {
	if p.ecmaVersion < 6 || !p.isContextual("let") {
		return false
	}
	next := p.skipSpaceFrom(p.pos)
	char := p.charAt(next)
	switch {
	case char == '[' || char == '\\':
		return true
	case isBody:
		return false
	case char == '{':
		return true
	case !isIdentifierStart(char, true):
		return false
	}
	return p.isDeclaredWord(next)
}

// isDeclaredWord tells if the word at the offset is a name and not an operator.
func (p *parser) isDeclaredWord(start int) bool {
	end := p.wordEnd(start)
	if p.isAt(end, '\\') {
		return true
	}
	word := p.input[start:end]
	return word != "in" && word != "instanceof"
}

// isAsyncFunction tells if async is followed by function on the same line.
func (p *parser) isAsyncFunction() bool {
	if p.ecmaVersion < 8 || !p.isContextual("async") {
		return false
	}
	next := p.skipSpaceFrom(p.pos)
	return !hasLineBreak(p.input, p.pos, next) && hasPrefixAt(p.input, next, "function") &&
		!isWordPart(p.charAt(next+len("function")))
}

func (p *parser) isUsingKeyword(isAwaitUsing, isFor bool) bool {
	keyword := "using"
	if isAwaitUsing {
		keyword = "await"
	}
	if p.ecmaVersion < 17 || !p.isContextual(keyword) {
		return false
	}
	next := p.skipSpaceFrom(p.pos)
	if hasLineBreak(p.input, p.pos, next) {
		return false
	}
	if isAwaitUsing {
		usingEnd := next + len("using")
		if !hasPrefixAt(p.input, next, "using") || usingEnd == len(p.input) || isWordPart(p.charAt(usingEnd)) {
			return false
		}
		next = p.skipSpaceFrom(usingEnd)
		if hasLineBreak(p.input, usingEnd, next) {
			return false
		}
	}
	if char := p.charAt(next); !isIdentifierStart(char, true) && char != '\\' {
		return false
	}
	end := p.wordEnd(next)
	if isFor && !isAwaitUsing && p.input[next:end] == "of" && !p.isAt(end, '\\') {
		afterOf := p.skipSpaceFrom(end)
		return p.isAt(afterOf, '=') && !p.isAt(afterOf+1, '=') && !p.isAt(afterOf+1, '>')
	}
	return p.isDeclaredWord(next)
}

// usingKind returns the kind of the using or await using declaration that starts here, or an empty
// string.
func (p *parser) usingKind(isFor bool) string {
	switch {
	case p.isUsingKeyword(false, isFor):
		return "using"
	case p.isUsingKeyword(true, isFor):
		return "await using"
	}
	return ""
}

func (p *parser) isOf() bool { return p.ecmaVersion >= 6 && p.isContextual("of") }

func isUsing(kind string) bool { return kind == "using" || kind == "await using" }

// Declarations

func (p *parser) parseVarStatement(at *mark, kind string, isBody bool) *node {
	if isBody && kind != "var" {
		p.unexpected()
	}
	p.next()
	declarations := p.parseVar(false, kind)
	p.semicolon()
	return p.finish(at, &variableDeclaration{kind: kind, declarations: declarations})
}

// parseVar parses the declarators after the keyword.
func (p *parser) parseVar(isFor bool, kind string) []*node {
	bind := bindLexical
	if kind == "var" {
		bind = bindVar
	}
	init := notForInit
	if isFor {
		init = inForInit
	}
	var declarations []*node
	for {
		at := p.mark()
		declarator := &variableDeclarator{}
		if isUsing(kind) {
			declarator.id = p.parseIdent(false)
		} else {
			declarator.id = p.parseBindingAtom()
		}
		p.checkLValPattern(declarator.id, bind, nil)
		if p.eat(tokEq) {
			declarator.init = p.parseMaybeAssign(init, nil)
		} else if !isFor || p.token != tokIn && !p.isOf() {
			if !isName(declarator.id) {
				p.raise(p.lastTokEnd, "Complex binding patterns require an initialization value")
			}
			if kind != "var" && kind != "let" {
				p.raise(p.lastTokEnd, "Missing initializer in "+kind+" declaration")
			}
		}
		declarations = append(declarations, p.finish(at, declarator))
		if !p.eat(tokComma) {
			return declarations
		}
	}
}

// Loops

// parseForStatement tells apart `for (init; test; update)`, `for (left in right)` and
// `for (left of right)`.
func (p *parser) parseForStatement(at *mark) *node {
	p.next()
	awaitAt := -1
	if p.ecmaVersion >= 9 && p.canAwait() && p.eatContextual("await") {
		awaitAt = p.lastTokStart
	}
	p.labels = append(p.labels, &label{kind: labelLoop})
	p.enterScope(0)
	p.expect(tokParenL)
	if p.token == tokSemi {
		p.checkNotForAwait(awaitAt)
		return p.parseFor(at, nil)
	}
	initAt := p.mark()
	isLet := p.isLet(false)
	if p.token == tokVar || p.token == tokConst || isLet {
		kind := p.value
		p.next()
		return p.parseForAfterDeclaration(at, initAt, kind, awaitAt)
	}
	startsWithLet := p.isContextual("let")
	if kind := p.usingKind(true); kind != "" {
		p.next()
		if kind == "await using" {
			if !p.canAwait() {
				p.raise(p.start, "Await using cannot appear outside of async function")
			}
			p.next()
		}
		return p.parseForAfterDeclaration(at, initAt, kind, awaitAt)
	}
	containsEsc := p.containsEsc
	errs := newDestructuringErrors()
	var init *node
	if awaitAt > -1 {
		init = p.parseExprSubscripts(errs, inForAwaitInit)
	} else {
		init = p.parseExpression(inForInit, errs)
	}
	isForOf := p.token != tokIn && p.isOf()
	if p.token != tokIn && !isForOf {
		p.checkExpressionErrors(errs)
		p.checkNotForAwait(awaitAt)
		return p.parseFor(at, init)
	}
	if p.token == tokIn {
		p.checkNotForAwait(awaitAt)
	} else if awaitAt < 0 && p.ecmaVersion >= 8 && init.start == initAt.pos && !containsEsc && isNamed(init, "async") {
		// `for (async of` could start an arrow function.
		p.unexpected()
	}
	if startsWithLet && isForOf {
		p.raise(init.start, "The left-hand side of a for-of loop may not start with 'let'.")
	}
	p.toAssignable(init, false, errs)
	p.checkLValPattern(init, bindNone, nil)
	return p.parseForIn(at, init, awaitAt > -1)
}

func (p *parser) checkNotForAwait(awaitAt int) {
	if awaitAt > -1 {
		p.unexpectedAt(awaitAt)
	}
}

func (p *parser) parseForAfterDeclaration(at, initAt *mark, kind string, awaitAt int) *node {
	declarations := p.parseVar(true, kind)
	init := p.finish(initAt, &variableDeclaration{kind: kind, declarations: declarations})
	if (p.token == tokIn || p.isOf()) && len(declarations) == 1 {
		if p.token == tokIn {
			if isUsing(kind) && declarations[0].data.(*variableDeclarator).init == nil {
				p.raise(p.start, "Using declaration is not allowed in for-in loops")
			}
			p.checkNotForAwait(awaitAt)
		}
		return p.parseForIn(at, init, awaitAt > -1)
	}
	p.checkNotForAwait(awaitAt)
	return p.parseFor(at, init)
}

func (p *parser) parseFor(at *mark, init *node) *node {
	n := &forStatement{init: init}
	p.expect(tokSemi)
	if p.token != tokSemi {
		n.test = p.parseExpression(notForInit, nil)
	}
	p.expect(tokSemi)
	if p.token != tokParenR {
		n.update = p.parseExpression(notForInit, nil)
	}
	p.expect(tokParenR)
	n.body = p.parseLoopBody()
	return p.finish(at, n)
}

// parseLoopBody parses the body of a for statement, and leaves its scope and label.
func (p *parser) parseLoopBody() *node {
	body := p.parseStatement(inOther, nil)
	p.exitScope()
	p.popLabel()
	return body
}

func (p *parser) parseForIn(at *mark, left *node, isAwait bool) *node {
	isForIn := p.token == tokIn
	p.next()
	if declaration, isDeclaration := left.data.(*variableDeclaration); isDeclaration &&
		p.hasForbiddenInitializer(declaration, isForIn) {
		loop := "for-of"
		if isForIn {
			loop = "for-in"
		}
		p.raise(left.start, loop+" loop variable declaration may not have an initializer")
	}
	var right *node
	if isForIn {
		right = p.parseExpression(notForInit, nil)
	} else {
		right = p.parseMaybeAssign(notForInit, nil)
	}
	p.expect(tokParenR)
	body := p.parseLoopBody()
	if isForIn {
		return p.finish(at, &forInStatement{left: left, right: right, body: body})
	}
	return p.finish(at, &forOfStatement{isAwait: isAwait, left: left, right: right, body: body})
}

func (p *parser) hasForbiddenInitializer(declaration *variableDeclaration, isForIn bool) bool {
	declarator := declaration.declarations[0].data.(*variableDeclarator)
	// ES2017 allows `for (var name = value in object)` in sloppy mode.
	return declarator.init != nil &&
		!(isForIn && p.ecmaVersion >= 8 && !p.strict && declaration.kind == "var" && isName(declarator.id))
}
