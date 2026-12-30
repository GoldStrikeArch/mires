// Functions, methods and arrow functions, with the directives of their bodies.

package main

import "strings"

// Directives

// isKeywordOperatorAt tells if in or instanceof is at the offset.
func (p *parser) isKeywordOperatorAt(pos int) bool {
	end := pos
	for end == pos || end < pos+11 && isIdentifierChar(p.charAt(end), true) {
		end += width(p.charAt(end))
	}
	word := p.input[pos:end]
	return (word == "in" || word == "instanceof") && !p.isAt(end, '\\')
}

// endsDirective tells if the text after a directive's string cannot continue the expression.
func (p *parser) endsDirective(stringEnd int) bool {
	end := p.skipSpaceFrom(stringEnd)
	if end == len(p.input) {
		return true
	}
	next := p.input[end]
	switch next {
	case ';', '}':
		return true
	case '(', '`', '.', '[', '/', '*', '%', '<', '>', '=', ',', '?', '^', '&':
		return false
	}
	if !hasLineBreak(p.input, stringEnd, end) {
		return false
	}
	switch next {
	case '+', '-':
		return p.isAt(end+1, next)
	case '!':
		return !p.isAt(end+1, '=')
	case 'i':
		return !p.isKeywordOperatorAt(end)
	}
	return true
}

// strictDirective tells if a "use strict" directive is in the prologue at the offset.
func (p *parser) strictDirective(from int) bool {
	if p.ecmaVersion < 5 {
		return false
	}
	for {
		from = p.skipSpaceFrom(from)
		end := stringLiteralEnd(p.input, from)
		if end < 0 {
			return false
		}
		if p.input[from+1:end-1] == "use strict" {
			return p.endsDirective(end)
		}
		from = p.skipSpaceFrom(end)
		if p.isAt(from, ';') {
			from++
		}
	}
}

// adaptDirectivePrologue marks the leading string statements of a program or function body as
// directives.
func (p *parser) adaptDirectivePrologue(statements []*node) {
	if p.ecmaVersion < 5 {
		return
	}
	for _, n := range statements {
		statement, isExpression := n.data.(*expressionStatement)
		if !isExpression {
			return
		}
		expression, isLiteral := statement.expression.data.(*literal)
		// A parenthesized string starts after its statement.
		if !isLiteral || statement.expression.start != n.start {
			return
		}
		if _, isString := expression.value.(stringValue); !isString {
			return
		}
		directive := expression.raw[1 : len(expression.raw)-1]
		statement.directive = &directive
	}
}

// Functions

// A functionKind tells where a function appears.
type functionKind int

const (
	functionInExpression functionKind = iota
	functionDeclared
	// functionHanging is the body of an if statement or a label, which declares nothing.
	functionHanging
	// functionExportDefault may have no name.
	functionExportDefault
)

// A seenPositions holds where yield, await and the identifier await were seen outside of a function.
type seenPositions struct{ yield, await, awaitIdent int }

// resetPositions forgets the positions for a new function, and returns them.
func (p *parser) resetPositions() seenPositions {
	old := seenPositions{p.yieldPos, p.awaitPos, p.awaitIdentPos}
	p.restorePositions(seenPositions{})
	return old
}

func (p *parser) restorePositions(old seenPositions) {
	p.yieldPos, p.awaitPos, p.awaitIdentPos = old.yield, old.await, old.awaitIdent
}

// parseFunction parses a function after its keyword.
func (p *parser) parseFunction(at *mark, kind functionKind, async bool) *node {
	f := function{async: async}
	if p.ecmaVersion >= 9 || p.ecmaVersion >= 6 && !async {
		if p.token == tokStar && kind == functionHanging {
			p.unexpected()
		}
		f.generator = p.eat(tokStar)
	}
	if kind != functionInExpression && (kind != functionExportDefault || p.token == tokName) {
		f.id = p.parseIdent(false)
		if kind != functionHanging {
			bind := bindFunction
			if p.strict || f.generator || f.async {
				bind = p.strictFunctionBinding()
			}
			p.checkLValSimple(f.id, bind, nil)
		}
	}
	old := p.resetPositions()
	p.enterScope(functionFlags(f.async, f.generator))
	if kind == functionInExpression && p.token == tokName {
		f.id = p.parseIdent(false)
	}
	f.params = p.parseFunctionParams()
	f.body = p.parseFunctionBody(at.pos, &f, false, false)
	p.restorePositions(old)
	if kind == functionInExpression {
		return p.finish(at, &functionExpression{f})
	}
	return p.finish(at, &functionDeclaration{f})
}

func (p *parser) parseFunctionParams() []*node {
	p.expect(tokParenL)
	params := p.parseBindingList(tokParenR, false, p.ecmaVersion >= 8)
	p.checkYieldAwaitInDefaultParams()
	return params
}

// parseMethod parses the parameters and body of an object or class method.
func (p *parser) parseMethod(generator, async, allowDirectSuper bool) *node {
	at := p.mark()
	f := function{generator: generator, async: async}
	old := p.resetPositions()
	flags := functionFlags(async, generator) | scopeSuper
	if allowDirectSuper {
		flags |= scopeDirectSuper
	}
	p.enterScope(flags)
	f.params = p.parseFunctionParams()
	f.body = p.parseFunctionBody(at.pos, &f, false, true)
	p.restorePositions(old)
	return p.finish(at, &functionExpression{f})
}

// parseArrowExpression parses an arrow function after its arrow. The parameters were parsed as
// expressions.
func (p *parser) parseArrowExpression(at *mark, params []*node, async bool, init forInit) *node {
	old := p.resetPositions()
	p.enterScope(functionFlags(async, false) | scopeArrow)
	p.toAssignableList(params, true)
	f := function{async: async, params: params, expression: p.token != tokBraceL}
	if f.expression {
		f.body = p.parseMaybeAssign(init, nil)
		p.checkParams(params, false)
		p.exitScope()
	} else {
		f.body = p.parseFunctionBody(at.pos, &f, true, false)
	}
	p.restorePositions(old)
	return p.finish(at, &arrowFunctionExpression{f})
}

func isSimpleParamList(params []*node) bool {
	for _, param := range params {
		if !isName(param) {
			return false
		}
	}
	return true
}

// parseFunctionBody checks the parameters too: a directive in the body decides the mode they are read
// in.
func (p *parser) parseFunctionBody(start int, f *function, isArrow, isMethod bool) *node {
	oldStrict := p.strict
	useStrict := false
	nonSimple := p.ecmaVersion >= 7 && !isSimpleParamList(f.params)
	if !oldStrict || nonSimple {
		useStrict = p.strictDirective(p.end)
		if useStrict && nonSimple {
			p.raise(start, "Illegal 'use strict' directive in function with non-simple parameter list")
		}
	}
	oldLabels := p.labels
	p.labels = nil
	if useStrict {
		p.strict = true
	}
	p.checkParams(f.params, !oldStrict && !useStrict && !isArrow && !isMethod && isSimpleParamList(f.params))
	if p.strict && f.id != nil {
		p.checkLValSimple(f.id, bindOutside, nil)
	}
	body := p.parseBlock(false, useStrict && !oldStrict)
	p.adaptDirectivePrologue(body.data.(*blockStatement).body)
	p.labels = oldLabels
	p.exitScope()
	return body
}

func (p *parser) checkParams(params []*node, allowDuplicates bool) {
	var names map[string]bool
	if !allowDuplicates {
		names = make(map[string]bool)
	}
	for _, param := range params {
		p.checkLValInnerPattern(param, bindVar, names)
	}
}

// Identifiers

// checkUnreserved checks that a name is not reserved where it is used.
func (p *parser) checkUnreserved(id *node) {
	name := id.data.(*identifier).name
	if p.inGenerator() && name == "yield" {
		p.raise(id.start, "Cannot use 'yield' as identifier inside a generator")
	}
	if p.inAsync() && name == "await" {
		p.raise(id.start, "Cannot use 'await' as identifier inside an async function")
	}
	// `arguments:` is a label.
	isArguments := name == "arguments" && !(id.start == p.statementStart && p.token == tokColon)
	if p.inClassFieldInit() && isArguments {
		p.raise(id.start, "Cannot use 'arguments' in class field initializer")
	}
	if p.inClassStaticBlock() && (isArguments || name == "await") {
		p.raise(id.start, "Cannot use "+name+" in class static initialization block")
	}
	if p.keywords[name] {
		p.raise(id.start, "Unexpected keyword '"+name+"'")
	}
	if p.ecmaVersion < 6 && strings.Contains(p.input[id.start:id.end], "\\") {
		return
	}
	if p.reserved.contains(name, p.strict) {
		if !p.inAsync() && name == "await" {
			p.raise(id.start, "Cannot use keyword 'await' outside an async function")
		}
		p.raise(id.start, "The keyword '"+name+"' is reserved")
	}
}

// parseIdent parses an identifier. A liberal one may be any word, as after a dot.
func (p *parser) parseIdent(liberal bool) *node {
	at := p.mark()
	name := p.value
	if p.token != tokName {
		name = p.keywordAsName()
	}
	if liberal {
		p.nextAfterName()
	} else {
		p.next()
	}
	id := p.finish(at, &identifier{name: name})
	if !liberal {
		p.checkUnreserved(id)
		if name == "await" && p.awaitIdentPos == 0 {
			p.awaitIdentPos = id.start
		}
	}
	return id
}

// keywordAsName returns the current keyword, which is used as a name.
func (p *parser) keywordAsName() string {
	name := p.token.keyword()
	if name == "" {
		p.unexpected()
	}
	if p.token == tokClass || p.token == tokFunction {
		// The tokenizer opened a context for a class or function, unless the last token was a dot.
		if last := p.input[p.lastTokStart:p.lastTokEnd]; last != "." && last != "?." {
			p.popContext()
		}
	}
	p.token = tokName
	return name
}
