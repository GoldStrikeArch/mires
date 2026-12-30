// Class declarations and expressions, and private names.

package main

// A privateNames holds the private names a class body declares, and those it uses.
type privateNames struct {
	// declared maps a name to `true` or to the kind of accessor it is.
	declared map[string]string
	used     []privateUse
}

type privateUse struct {
	name string
	pos  int
}

func (p *parser) parseClassDeclaration(at *mark, nullableID bool) *node {
	oldStrict := p.strict
	id := p.parseClassID(bindLexical)
	if id == nil && !nullableID {
		p.unexpected()
	}
	superClass, body := p.parseClassTail(oldStrict)
	return p.finish(at, &classDeclaration{id: id, superClass: superClass, body: body})
}

func (p *parser) parseClassExpression(at *mark) *node {
	oldStrict := p.strict
	id := p.parseClassID(bindOutside)
	superClass, body := p.parseClassTail(oldStrict)
	return p.finish(at, &classExpression{id: id, superClass: superClass, body: body})
}

// parseClassID parses the name of a class after its keyword, and begins strict mode.
func (p *parser) parseClassID(kind binding) *node {
	p.next()
	p.strict = true
	if p.token != tokName {
		return nil
	}
	id := p.parseIdent(false)
	p.checkLValSimple(id, kind, nil)
	return id
}

// parseClassTail parses a class after its name.
func (p *parser) parseClassTail(oldStrict bool) (superClass, body *node) {
	if p.eat(tokExtends) {
		superClass = p.parseExprSubscripts(nil, notForInit)
	}
	names := p.enterClassBody()
	at := p.mark()
	var elements []*node
	hadConstructor := false
	p.expect(tokBraceL)
	for p.token != tokBraceR {
		element := p.parseClassElement(superClass != nil)
		if element == nil {
			continue
		}
		elements = append(elements, element)
		if method, isMethod := element.data.(*methodDefinition); isMethod && method.kind == "constructor" {
			if hadConstructor {
				p.raise(element.start, "Duplicate constructor in the same class")
			}
			hadConstructor = true
		} else {
			p.declarePrivateElement(names, element)
		}
	}
	p.strict = oldStrict
	p.next()
	body = p.finish(at, &classBody{body: elements})
	p.exitClassBody()
	return superClass, body
}

// parseClassElement returns nil for a lone semicolon.
func (p *parser) parseClassElement(constructorAllowsSuper bool) *node {
	if p.eat(tokSemi) {
		return nil
	}
	at := p.mark()
	// keyName is a modifier that no name follows, and that is a name itself then.
	keyName := ""
	kind := "method"
	generator, async, static := false, false, false
	if p.eatContextual("static") {
		if p.ecmaVersion >= 13 && p.eat(tokBraceL) {
			return p.parseClassStaticBlock(at)
		}
		if p.isClassElementNameStart() || p.token == tokStar {
			static = true
		} else {
			keyName = "static"
		}
	}
	if keyName == "" && p.ecmaVersion >= 8 && p.eatContextual("async") {
		if (p.isClassElementNameStart() || p.token == tokStar) && !p.canInsertSemicolon() {
			async = true
		} else {
			keyName = "async"
		}
	}
	if keyName == "" && (p.ecmaVersion >= 9 || !async) {
		generator = p.eat(tokStar)
	}
	if keyName == "" && !async && !generator {
		if last := p.value; p.eatContextual("get") || p.eatContextual("set") {
			if p.isClassElementNameStart() {
				kind = last
			} else {
				keyName = last
			}
		}
	}

	var key *node
	computed := false
	if keyName != "" {
		// The name is the token just read.
		key = p.finish(&mark{p.lastTokStart, p.lastTokStartLoc}, &identifier{name: keyName})
	} else {
		key, computed = p.parseClassElementName()
	}
	if p.ecmaVersion < 13 || p.token == tokParenL || kind != "method" || generator || async {
		method := &methodDefinition{kind: kind, isStatic: static, computed: computed, key: key}
		return p.parseClassMethod(at, method, generator, async, constructorAllowsSuper)
	}
	return p.parseClassField(at, &propertyDefinition{isStatic: static, computed: computed, key: key})
}

func (p *parser) isClassElementNameStart() bool {
	switch p.token {
	case tokName, tokPrivateID, tokNum, tokString, tokBracketL:
		return true
	}
	return p.token.isKeyword()
}

func (p *parser) parseClassElementName() (key *node, computed bool) {
	if p.token != tokPrivateID {
		return p.parsePropertyName()
	}
	if p.value == "constructor" {
		p.raise(p.start, "Classes can't have an element named '#constructor'")
	}
	return p.parsePrivateIdent(), false
}

func isKeyNamed(key *node, computed bool, name string) bool {
	if computed {
		return false
	}
	if n, isLiteral := key.data.(*literal); isLiteral {
		value, isString := n.value.(stringValue)
		return isString && string(value) == name
	}
	return isNamed(key, name)
}

func (p *parser) parseClassMethod(at *mark, method *methodDefinition, generator, async, constructorAllowsSuper bool) *node {
	keyStart := method.key.start
	isConstructor := !method.isStatic && isKeyNamed(method.key, method.computed, "constructor")
	if isConstructor {
		if method.kind != "method" {
			p.raise(keyStart, "Constructor can't have get/set modifier")
		}
		if generator {
			p.raise(keyStart, "Constructor can't be a generator")
		}
		if async {
			p.raise(keyStart, "Constructor can't be an async method")
		}
		method.kind = "constructor"
	} else if method.isStatic && isKeyNamed(method.key, method.computed, "prototype") {
		p.raise(keyStart, "Classes may not have a static property named prototype")
	}
	method.value = p.parseMethod(generator, async, isConstructor && constructorAllowsSuper)
	p.checkAccessorParams(method.kind, method.value)
	return p.finish(at, method)
}

func (p *parser) parseClassField(at *mark, field *propertyDefinition) *node {
	if isKeyNamed(field.key, field.computed, "constructor") {
		p.raise(field.key.start, "Classes can't have a field named 'constructor'")
	}
	if field.isStatic && isKeyNamed(field.key, field.computed, "prototype") {
		p.raise(field.key.start, "Classes can't have a static field named 'prototype'")
	}
	if p.eat(tokEq) {
		p.enterScope(scopeClassFieldInit | scopeSuper)
		field.value = p.parseMaybeAssign(notForInit, nil)
		p.exitScope()
	}
	p.semicolon()
	return p.finish(at, field)
}

// parseClassStaticBlock parses `static { .. }` after its opening brace.
func (p *parser) parseClassStaticBlock(at *mark) *node {
	oldLabels := p.labels
	p.labels = nil
	p.enterScope(scopeClassStaticBlock | scopeSuper)
	block := &staticBlock{body: p.parseStatementsToBrace()}
	p.next()
	p.exitScope()
	p.labels = oldLabels
	return p.finish(at, block)
}

// Private names

func (p *parser) enterClassBody() *privateNames {
	names := &privateNames{declared: make(map[string]string)}
	p.privateNameStack = append(p.privateNameStack, names)
	return names
}

// exitClassBody passes the names this class did not declare on to the class around it.
func (p *parser) exitClassBody() {
	last := len(p.privateNameStack) - 1
	names := p.privateNameStack[last]
	p.privateNameStack = p.privateNameStack[:last]
	for _, use := range names.used {
		if names.declared[use.name] != "" {
			continue
		}
		if last == 0 {
			p.raiseUndeclared(use)
		}
		parent := p.privateNameStack[last-1]
		parent.used = append(parent.used, use)
	}
}

func (p *parser) raiseUndeclared(use privateUse) {
	p.raise(use.pos, "Private field '#"+use.name+"' must be declared in an enclosing class")
}

// declarePrivateElement declares the private name of an element. A getter and a setter may share one if
// both or neither are static.
func (p *parser) declarePrivateElement(names *privateNames, element *node) {
	var key *node
	next := "true"
	switch n := element.data.(type) {
	case *methodDefinition:
		key = n.key
		if n.kind == "get" || n.kind == "set" {
			next = "i" + n.kind
			if n.isStatic {
				next = "s" + n.kind
			}
		}
	case *propertyDefinition:
		key = n.key
	default:
		return // A static block.
	}
	id, isPrivate := key.data.(*privateIdentifier)
	if !isPrivate {
		return
	}
	switch current := names.declared[id.name]; {
	case current == "":
		names.declared[id.name] = next
	case current == "iget" && next == "iset", current == "iset" && next == "iget",
		current == "sget" && next == "sset", current == "sset" && next == "sget":
		names.declared[id.name] = "true"
	default:
		p.raise(key.start, "Identifier '#"+id.name+"' has already been declared")
	}
}

// parsePrivateIdent parses `#name`, which a class around it must declare in the end.
func (p *parser) parsePrivateIdent() *node {
	at := p.mark()
	if p.token != tokPrivateID {
		p.unexpected()
	}
	use := privateUse{p.value, p.start}
	p.next()
	if len(p.privateNameStack) == 0 {
		p.raiseUndeclared(use)
	}
	names := p.privateNameStack[len(p.privateNameStack)-1]
	names.used = append(names.used, use)
	return p.finish(at, &privateIdentifier{name: use.name})
}
