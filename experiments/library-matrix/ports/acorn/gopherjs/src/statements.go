// Statements.

package main

// A statementContext tells whose single-statement body is being parsed.
type statementContext int

const (
	// inBlock is a statement list, where declarations are allowed.
	inBlock statementContext = iota
	inIf
	inLabel
	// inOther is a loop, with, or a label inside one of the others.
	inOther
)

func (p *parser) parseTopLevel(at *mark) *node {
	tree := &program{sourceType: "script"}
	if p.inModule {
		tree.sourceType = "module"
	}
	exports := make(map[string]bool)
	for p.token != tokEOF {
		tree.body = append(tree.body, p.parseStatement(inBlock, exports))
	}
	if p.inModule {
		p.checkUndefinedExports()
	}
	p.adaptDirectivePrologue(tree.body)
	p.next()
	return p.finish(at, tree)
}

// parseStatement parses a statement. exports holds the names exported so far, at the top level only.
func (p *parser) parseStatement(context statementContext, exports map[string]bool) *node {
	at := p.mark()
	p.statementStart = at.pos
	isBody := context != inBlock
	if p.isLet(isBody) {
		return p.parseVarStatement(at, "let", isBody)
	}
	switch p.token {
	case tokBreak, tokContinue:
		return p.parseBreakContinueStatement(at)
	case tokDebugger:
		p.next()
		p.semicolon()
		return p.finish(at, &debuggerStatement{})
	case tokDo:
		return p.parseDoStatement(at)
	case tokFor:
		return p.parseForStatement(at)
	case tokFunction:
		if isBody && (p.strict || context == inOther) && p.ecmaVersion >= 6 {
			p.unexpected()
		}
		return p.parseFunctionStatement(at, false, !isBody)
	case tokClass:
		if isBody {
			p.unexpected()
		}
		return p.parseClassDeclaration(at, false)
	case tokIf:
		return p.parseIfStatement(at)
	case tokReturn:
		return p.parseReturnStatement(at)
	case tokSwitch:
		return p.parseSwitchStatement(at)
	case tokThrow:
		return p.parseThrowStatement(at)
	case tokTry:
		return p.parseTryStatement(at)
	case tokConst, tokVar:
		return p.parseVarStatement(at, p.value, isBody)
	case tokWhile:
		return p.parseWhileStatement(at)
	case tokWith:
		return p.parseWithStatement(at)
	case tokBraceL:
		return p.parseBlock(true, false)
	case tokSemi:
		p.next()
		return p.finish(at, &emptyStatement{})
	case tokExport, tokImport:
		return p.parseModuleStatement(at, exports)
	}
	return p.parseOtherStatement(at, context)
}

func (p *parser) parseModuleStatement(at *mark, exports map[string]bool) *node {
	if p.ecmaVersion > 10 && p.token == tokImport {
		next := p.skipSpaceFrom(p.pos)
		if p.isAt(next, '(') || p.isAt(next, '.') {
			return p.parseExpressionStatement(at, p.parseExpression(notForInit, nil))
		}
	}
	if exports == nil {
		p.raise(at.pos, "'import' and 'export' may only appear at the top level")
	}
	if !p.inModule {
		p.raise(at.pos, "'import' and 'export' may appear only with 'sourceType: module'")
	}
	if p.token == tokImport {
		return p.parseImport(at)
	}
	return p.parseExport(at, exports)
}

// parseOtherStatement parses the statements that start with a name or an expression.
func (p *parser) parseOtherStatement(at *mark, context statementContext) *node {
	isBody := context != inBlock
	if p.isAsyncFunction() {
		if isBody {
			p.unexpected()
		}
		p.next()
		return p.parseFunctionStatement(at, true, true)
	}
	if kind := p.usingKind(false); kind != "" {
		return p.parseUsingStatement(at, kind, isBody)
	}
	startsWithName := p.token == tokName
	expression := p.parseExpression(notForInit, nil)
	if startsWithName && isName(expression) && p.eat(tokColon) {
		return p.parseLabeledStatement(at, expression, context)
	}
	return p.parseExpressionStatement(at, expression)
}

func (p *parser) parseUsingStatement(at *mark, kind string, isBody bool) *node {
	if !p.allowUsing() {
		p.raise(at.pos, "Using declaration cannot appear in the top level when source type is `script` or in the bare case statement")
	}
	if isBody {
		p.raise(at.pos, "Using declaration is not allowed in single-statement positions")
	}
	if kind == "await using" {
		if !p.canAwait() {
			p.raise(at.pos, "Await using cannot appear outside of async function")
		}
		p.next()
	}
	p.next()
	declarations := p.parseVar(false, kind)
	p.semicolon()
	return p.finish(at, &variableDeclaration{kind: kind, declarations: declarations})
}

// Labels

func (p *parser) popLabel() { p.labels = p.labels[:len(p.labels)-1] }

func (p *parser) parseBreakContinueStatement(at *mark) *node {
	isBreak := p.token == tokBreak
	p.next()
	var target *node
	name := ""
	if !p.eat(tokSemi) && !p.canInsertSemicolon() {
		if p.token != tokName {
			p.unexpected()
		}
		target = p.parseIdent(true)
		name = target.data.(*identifier).name
		p.semicolon()
	}
	if !p.hasLabel(name, isBreak) {
		if isBreak {
			p.raise(at.pos, "Unsyntactic break")
		}
		p.raise(at.pos, "Unsyntactic continue")
	}
	if isBreak {
		return p.finish(at, &breakStatement{label: target})
	}
	return p.finish(at, &continueStatement{label: target})
}

// hasLabel tells if a break or continue has a statement to go to. The name is empty if it names none.
func (p *parser) hasLabel(name string, isBreak bool) bool {
	for _, l := range p.labels {
		if name != "" && l.name != name || name == "" && l.kind == labelPlain {
			continue
		}
		if isBreak || l.kind == labelLoop {
			return true
		}
	}
	return false
}

func (p *parser) parseLabeledStatement(at *mark, id *node, context statementContext) *node {
	name := id.data.(*identifier).name
	for _, l := range p.labels {
		if l.name == name {
			p.raise(id.start, "Label '"+name+"' is already declared")
		}
	}
	kind := labelPlain
	if p.token.props().isLoop {
		kind = labelLoop
	} else if p.token == tokSwitch {
		kind = labelSwitch
	}
	for i := len(p.labels) - 1; i >= 0 && p.labels[i].statementStart == at.pos; i-- {
		// Labels in a row all name the statement after the last one.
		p.labels[i].statementStart = p.start
		p.labels[i].kind = kind
	}
	p.labels = append(p.labels, &label{name, kind, p.start})
	bodyContext := inOther
	if context == inBlock || context == inLabel {
		bodyContext = inLabel
	}
	body := p.parseStatement(bodyContext, nil)
	p.popLabel()
	return p.finish(at, &labeledStatement{label: id, body: body})
}

// Compound statements

func (p *parser) parseDoStatement(at *mark) *node {
	p.next()
	n := &doWhileStatement{body: p.parseWhileBody()}
	p.expect(tokWhile)
	n.test = p.parseParenExpression()
	if p.ecmaVersion >= 6 {
		p.eat(tokSemi)
	} else {
		p.semicolon()
	}
	return p.finish(at, n)
}

func (p *parser) parseWhileStatement(at *mark) *node {
	p.next()
	n := &whileStatement{test: p.parseParenExpression()}
	n.body = p.parseWhileBody()
	return p.finish(at, n)
}

func (p *parser) parseWhileBody() *node {
	p.labels = append(p.labels, &label{kind: labelLoop})
	body := p.parseStatement(inOther, nil)
	p.popLabel()
	return body
}

func (p *parser) parseIfStatement(at *mark) *node {
	p.next()
	n := &ifStatement{test: p.parseParenExpression()}
	n.consequent = p.parseStatement(inIf, nil)
	if p.eat(tokElse) {
		n.alternate = p.parseStatement(inIf, nil)
	}
	return p.finish(at, n)
}

func (p *parser) parseReturnStatement(at *mark) *node {
	if !p.inFunction() {
		p.raise(at.pos, "'return' outside of function")
	}
	p.next()
	n := &returnStatement{}
	if !p.eat(tokSemi) && !p.canInsertSemicolon() {
		n.argument = p.parseExpression(notForInit, nil)
		p.semicolon()
	}
	return p.finish(at, n)
}

func (p *parser) parseSwitchStatement(at *mark) *node {
	p.next()
	n := &switchStatement{discriminant: p.parseParenExpression()}
	p.expect(tokBraceL)
	p.labels = append(p.labels, &label{kind: labelSwitch})
	p.enterScope(scopeSwitch)
	sawDefault := false
	for p.token != tokBraceR {
		if p.token == tokDefault {
			if sawDefault {
				// The error is raised after the keyword.
				p.next()
				p.raise(p.lastTokStart, "Multiple default clauses")
			}
			sawDefault = true
		}
		n.cases = append(n.cases, p.parseSwitchCase())
	}
	p.exitScope()
	p.next()
	p.popLabel()
	return p.finish(at, n)
}

func (p *parser) parseSwitchCase() *node {
	at := p.mark()
	n := &switchCase{}
	if p.eat(tokCase) {
		n.test = p.parseExpression(notForInit, nil)
	} else {
		p.expect(tokDefault)
	}
	p.expect(tokColon)
	for p.token != tokBraceR && p.token != tokCase && p.token != tokDefault {
		n.consequent = append(n.consequent, p.parseStatement(inBlock, nil))
	}
	return p.finish(at, n)
}

func (p *parser) parseThrowStatement(at *mark) *node {
	p.next()
	if p.hasLineBreakBeforeToken() {
		p.raise(p.lastTokEnd, "Illegal newline after throw")
	}
	n := &throwStatement{argument: p.parseExpression(notForInit, nil)}
	p.semicolon()
	return p.finish(at, n)
}

func (p *parser) parseTryStatement(at *mark) *node {
	p.next()
	n := &tryStatement{block: p.parseBlock(true, false)}
	if p.token == tokCatch {
		n.handler = p.parseCatchClause()
	}
	if p.eat(tokFinally) {
		n.finalizer = p.parseBlock(true, false)
	}
	if n.handler == nil && n.finalizer == nil {
		p.raise(at.pos, "Missing catch or finally clause")
	}
	return p.finish(at, n)
}

func (p *parser) parseCatchClause() *node {
	at := p.mark()
	p.next()
	n := &catchClause{}
	if p.eat(tokParenL) {
		n.param = p.parseBindingAtom()
		if isName(n.param) {
			p.enterScope(scopeSimpleCatch)
			p.checkLValPattern(n.param, bindSimpleCatch, nil)
		} else {
			p.enterScope(0)
			p.checkLValPattern(n.param, bindLexical, nil)
		}
		p.expect(tokParenR)
	} else {
		if p.ecmaVersion < 10 {
			p.unexpected()
		}
		p.enterScope(0)
	}
	n.body = p.parseBlock(false, false)
	p.exitScope()
	return p.finish(at, n)
}

func (p *parser) parseWithStatement(at *mark) *node {
	if p.strict {
		p.raise(at.pos, "'with' in strict mode")
	}
	p.next()
	n := &withStatement{target: p.parseParenExpression()}
	n.body = p.parseStatement(inOther, nil)
	return p.finish(at, n)
}

func (p *parser) parseExpressionStatement(at *mark, expression *node) *node {
	p.semicolon()
	return p.finish(at, &expressionStatement{expression: expression})
}

// parseBlock parses a block. exitStrict ends the strict mode of a function body before the token after
// it is read.
func (p *parser) parseBlock(createsScope, exitStrict bool) *node {
	at := p.mark()
	p.expect(tokBraceL)
	if createsScope {
		p.enterScope(0)
	}
	block := &blockStatement{body: p.parseStatementsToBrace()}
	if exitStrict {
		p.strict = false
	}
	p.next()
	if createsScope {
		p.exitScope()
	}
	return p.finish(at, block)
}

// parseStatementsToBrace parses statements up to a closing brace.
func (p *parser) parseStatementsToBrace() []*node {
	var statements []*node
	for p.token != tokBraceR {
		statements = append(statements, p.parseStatement(inBlock, nil))
	}
	return statements
}

// parseFunctionStatement parses a function declaration from its keyword on.
func (p *parser) parseFunctionStatement(at *mark, async, isDeclaration bool) *node {
	p.next()
	if isDeclaration {
		return p.parseFunction(at, functionDeclared, async)
	}
	return p.parseFunction(at, functionHanging, async)
}
