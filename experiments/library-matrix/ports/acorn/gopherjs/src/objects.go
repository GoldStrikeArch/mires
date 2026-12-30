// Object literals and patterns.

package main

// A propertyHash holds what an object literal has defined so far. The names are used before ES2015,
// where no property may be defined twice.
type propertyHash struct {
	proto bool
	names map[string]*definitions
}

type definitions struct{ init, get, set bool }

// parseObj parses an object, which turns out to be a pattern if an assignment follows.
func (p *parser) parseObj(isPattern bool, errs *destructuringErrors) *node {
	at := p.mark()
	var properties []*node
	hash := propertyHash{names: make(map[string]*definitions)}
	p.next()
	for !p.eat(tokBraceR) {
		if len(properties) > 0 {
			p.expect(tokComma)
			if p.ecmaVersion >= 5 && p.eat(tokBraceR) {
				break
			}
		}
		n := p.parseProperty(isPattern, errs)
		if !isPattern {
			p.checkPropClash(n, &hash, errs)
		}
		properties = append(properties, n)
	}
	if isPattern {
		return p.finish(at, &objectPattern{properties: properties})
	}
	return p.finish(at, &objectExpression{properties: properties})
}

func (p *parser) parseProperty(isPattern bool, errs *destructuringErrors) *node {
	at := p.mark()
	if p.ecmaVersion >= 9 && p.eat(tokEllipsis) {
		if isPattern {
			rest := &restElement{argument: p.parseIdent(false)}
			if p.token == tokComma {
				p.raise(p.start, "Comma is not permitted after the rest element")
			}
			return p.finish(at, rest)
		}
		spread := &spreadElement{argument: p.parseMaybeAssign(notForInit, errs)}
		if p.token == tokComma && errs != nil && errs.trailingComma < 0 {
			errs.trailingComma = p.start
		}
		return p.finish(at, spread)
	}
	// The start of a shorthand value. An object that cannot become a pattern has none.
	valueAt := &mark{}
	if isPattern || errs != nil {
		valueAt = at
	}
	generator, async := false, false
	if p.ecmaVersion >= 6 && !isPattern {
		generator = p.eat(tokStar)
	}
	containsEsc := p.containsEsc
	key, computed := p.parsePropertyName()
	if !isPattern && !containsEsc && p.ecmaVersion >= 8 && !generator && p.isAsyncProp(key, computed) {
		async = true
		generator = p.ecmaVersion >= 9 && p.eat(tokStar)
		key, computed = p.parsePropertyName()
	}
	n := &property{kind: "init", key: key, computed: computed}
	p.parsePropertyValue(n, valueAt, isPattern, generator, async, containsEsc, errs)
	return p.finish(at, n)
}

// isAsyncProp tells if the name just read is the modifier of the name that follows on the same line.
func (p *parser) isAsyncProp(key *node, computed bool) bool {
	if computed || !isNamed(key, "async") {
		return false
	}
	switch p.token {
	case tokName, tokNum, tokString, tokBracketL:
	case tokStar:
		if p.ecmaVersion < 9 {
			return false
		}
	default:
		if !p.token.isKeyword() {
			return false
		}
	}
	return !p.hasLineBreakBeforeToken()
}

func isName(n *node) bool {
	_, ok := n.data.(*identifier)
	return ok
}

func isNamed(n *node, name string) bool {
	id, ok := n.data.(*identifier)
	return ok && id.name == name
}

func (p *parser) parsePropertyValue(
	n *property, valueAt *mark, isPattern, generator, async, containsEsc bool, errs *destructuringErrors,
) {
	if (generator || async) && p.token == tokColon {
		p.unexpected()
	}
	if p.eat(tokColon) {
		if isPattern {
			n.value = p.parseMaybeDefault(p.mark())
		} else {
			n.value = p.parseMaybeAssign(notForInit, errs)
		}
		return
	}
	if p.ecmaVersion >= 6 && p.token == tokParenL {
		if isPattern {
			p.unexpected()
		}
		n.method = true
		n.value = p.parseMethod(generator, async, false)
		return
	}
	name, isIdentifier := n.key.data.(*identifier)
	if !isIdentifier || n.computed {
		p.unexpected()
	}
	endsProperty := p.token == tokComma || p.token == tokBraceR || p.token == tokEq
	if !isPattern && !containsEsc && p.ecmaVersion >= 5 && (name.name == "get" || name.name == "set") && !endsProperty {
		if generator || async {
			p.unexpected()
		}
		n.kind = name.name
		n.key, n.computed = p.parsePropertyName()
		n.value = p.parseMethod(false, false, false)
		p.checkAccessorParams(n.kind, n.value)
		return
	}
	if p.ecmaVersion < 6 || generator || async {
		p.unexpected()
	}
	p.checkUnreserved(n.key)
	if name.name == "await" && p.awaitIdentPos == 0 {
		p.awaitIdentPos = valueAt.pos
	}
	n.shorthand = true
	n.value = n.key
	if isPattern {
		n.value = p.parseDefault(valueAt, n.key)
	} else if p.token == tokEq && errs != nil {
		if errs.shorthandAssign < 0 {
			errs.shorthandAssign = p.start
		}
		n.value = p.parseDefault(valueAt, n.key)
	}
}

// checkAccessorParams checks the parameters of a getter or setter.
func (p *parser) checkAccessorParams(kind string, value *node) {
	f := value.data.(*functionExpression)
	switch {
	case kind == "get" && len(f.params) != 0:
		p.raise(value.start, "getter should have no params")
	case kind == "set" && len(f.params) != 1:
		p.raise(value.start, "setter should have exactly one param")
	case kind == "set":
		if _, isRest := f.params[0].data.(*restElement); isRest {
			p.raise(f.params[0].start, "Setter cannot use rest params")
		}
	}
}

func (p *parser) parsePropertyName() (key *node, computed bool) {
	if p.ecmaVersion >= 6 && p.eat(tokBracketL) {
		key = p.parseMaybeAssign(notForInit, nil)
		p.expect(tokBracketR)
		return key, true
	}
	if p.token == tokNum || p.token == tokString {
		return p.parseLiteral(), false
	}
	return p.parseIdent(true), false
}

func (p *parser) checkPropClash(n *node, hash *propertyHash, errs *destructuringErrors) {
	prop, isProperty := n.data.(*property)
	if !isProperty || p.ecmaVersion >= 6 && (prop.computed || prop.method || prop.shorthand) {
		return
	}
	var name string
	switch key := prop.key.data.(type) {
	case *identifier:
		name = key.name
	case *literal:
		switch value := key.value.(type) {
		case stringValue:
			name = string(value)
		case numberValue:
			name = numberToString(float64(value))
		default:
			return
		}
	default:
		return
	}
	if p.ecmaVersion >= 6 {
		if name != "__proto__" || prop.kind != "init" {
			return
		}
		if hash.proto {
			if errs == nil {
				p.raise(prop.key.start, "Redefinition of __proto__ property")
			} else if errs.doubleProto < 0 {
				errs.doubleProto = prop.key.start
			}
		}
		hash.proto = true
		return
	}
	other := hash.names[name]
	if other == nil {
		other = &definitions{}
		hash.names[name] = other
	}
	redefinition := false
	switch prop.kind {
	case "init":
		redefinition = p.strict && other.init || other.get || other.set
		other.init = true
	case "get":
		redefinition = other.init || other.get
		other.get = true
	default:
		redefinition = other.init || other.set
		other.set = true
	}
	if redefinition {
		p.raise(prop.key.start, "Redefinition of property")
	}
}
