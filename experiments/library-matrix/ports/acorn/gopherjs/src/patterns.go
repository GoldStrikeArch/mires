// Patterns: converting expressions to them, parsing binding patterns, and checking what they assign to.

package main

// Conversion

// toAssignable turns an expression into the pattern it spells, in place. isBinding rules out member
// expressions.
func (p *parser) toAssignable(expression *node, isBinding bool, errs *destructuringErrors) {
	if p.ecmaVersion < 6 {
		p.checkPatternErrors(errs, true)
		return
	}
	switch n := expression.data.(type) {
	case *identifier:
		if p.inAsync() && n.name == "await" {
			p.raise(expression.start, "Cannot use 'await' as identifier inside an async function")
		}
	case *objectPattern, *arrayPattern, *assignmentPattern, *restElement:
	case *objectExpression:
		p.checkPatternErrors(errs, true)
		for _, property := range n.properties {
			p.toAssignable(property, isBinding, nil)
			if rest, isRest := property.data.(*restElement); isRest {
				switch rest.argument.data.(type) {
				case *arrayPattern, *objectPattern:
					p.unexpectedAt(rest.argument.start)
				}
			}
		}
		expression.data = &objectPattern{n.properties}
	case *property:
		if n.kind != "init" {
			p.raise(n.key.start, "Object pattern can't contain getter or setter")
		}
		p.toAssignable(n.value, isBinding, nil)
	case *arrayExpression:
		p.checkPatternErrors(errs, true)
		p.toAssignableList(n.elements, isBinding)
		expression.data = &arrayPattern{n.elements}
	case *spreadElement:
		p.toAssignable(n.argument, isBinding, nil)
		if _, hasDefault := n.argument.data.(*assignmentPattern); hasDefault {
			p.raise(n.argument.start, "Rest elements cannot have a default value")
		}
		expression.data = &restElement{n.argument}
	case *assignmentExpression:
		if n.operator != "=" {
			p.raise(n.left.end, "Only '=' operator can be used for specifying default value.")
		}
		p.toAssignable(n.left, isBinding, nil)
		expression.data = &assignmentPattern{n.left, n.right}
	case *chainExpression:
		p.raise(expression.start, "Optional chaining cannot appear in left-hand side")
	default:
		if _, isMember := n.(*memberExpression); !isMember || isBinding {
			p.raise(expression.start, "Assigning to rvalue")
		}
	}
}

func (p *parser) toAssignableList(elements []*node, isBinding bool) {
	for _, element := range elements {
		if element != nil {
			p.toAssignable(element, isBinding, nil)
		}
	}
	// ES2015 allows only a name after the dots of a rest binding.
	if p.ecmaVersion == 6 && isBinding && len(elements) > 0 && elements[len(elements)-1] != nil {
		if rest, isRest := elements[len(elements)-1].data.(*restElement); isRest && !isName(rest.argument) {
			p.unexpectedAt(rest.argument.start)
		}
	}
}

// Binding patterns

func (p *parser) parseSpread(errs *destructuringErrors) *node {
	at := p.mark()
	p.next()
	return p.finish(at, &spreadElement{argument: p.parseMaybeAssign(notForInit, errs)})
}

func (p *parser) parseRestBinding() *node {
	at := p.mark()
	p.next()
	if p.ecmaVersion == 6 && p.token != tokName {
		p.unexpected()
	}
	return p.finish(at, &restElement{argument: p.parseBindingAtom()})
}

func (p *parser) parseBindingAtom() *node {
	if p.ecmaVersion >= 6 {
		switch p.token {
		case tokBracketL:
			at := p.mark()
			p.next()
			return p.finish(at, &arrayPattern{elements: p.parseBindingList(tokBracketR, true, true)})
		case tokBraceL:
			return p.parseObj(true, nil)
		}
	}
	return p.parseIdent(false)
}

func (p *parser) parseBindingList(close token, allowEmpty, allowTrailingComma bool) []*node {
	var elements []*node
	for !p.eat(close) {
		if len(elements) > 0 {
			p.expect(tokComma)
		}
		if allowEmpty && p.token == tokComma {
			elements = append(elements, nil)
		} else if allowTrailingComma && p.eat(close) {
			break
		} else if p.token == tokEllipsis {
			elements = append(elements, p.parseRestBinding())
			if p.token == tokComma {
				p.raise(p.start, "Comma is not permitted after the rest element")
			}
			p.expect(close)
			break
		} else {
			elements = append(elements, p.parseMaybeDefault(p.mark()))
		}
	}
	return elements
}

// parseMaybeDefault parses a binding with its default value, if it has one.
func (p *parser) parseMaybeDefault(at *mark) *node { return p.parseDefault(at, p.parseBindingAtom()) }

// parseDefault parses the default value of left, if there is one.
func (p *parser) parseDefault(at *mark, left *node) *node {
	if p.ecmaVersion < 6 || !p.eat(tokEq) {
		return left
	}
	return p.finish(at, &assignmentPattern{left: left, right: p.parseMaybeAssign(notForInit, nil)})
}

// Checks

// checkLValSimple checks one target of a binding or assignment. names holds the names of a parameter
// list so far, if duplicates are an error.
func (p *parser) checkLValSimple(target *node, kind binding, names map[string]bool) {
	isBind := kind != bindNone
	switch n := target.data.(type) {
	case *identifier:
		if p.strict && p.reserved.strictBind[n.name] {
			verb := "Assigning to "
			if isBind {
				verb = "Binding "
			}
			p.raise(target.start, verb+n.name+" in strict mode")
		}
		if !isBind {
			return
		}
		if kind == bindLexical && n.name == "let" {
			p.raise(target.start, "let is disallowed as a lexically bound name")
		}
		if names != nil {
			if names[n.name] {
				p.raise(target.start, "Argument name clash")
			}
			names[n.name] = true
		}
		if kind != bindOutside {
			p.declareName(n.name, kind, target.start)
		}
	case *chainExpression:
		p.raise(target.start, "Optional chaining cannot appear in left-hand side")
	case *memberExpression:
		if isBind {
			p.raise(target.start, "Binding member expression")
		}
	default:
		if isBind {
			p.raise(target.start, "Binding rvalue")
		}
		p.raise(target.start, "Assigning to rvalue")
	}
}

func (p *parser) checkLValPattern(target *node, kind binding, names map[string]bool) {
	switch n := target.data.(type) {
	case *objectPattern:
		for _, property := range n.properties {
			p.checkLValInnerPattern(property, kind, names)
		}
	case *arrayPattern:
		for _, element := range n.elements {
			if element != nil {
				p.checkLValInnerPattern(element, kind, names)
			}
		}
	default:
		p.checkLValSimple(target, kind, names)
	}
}

func (p *parser) checkLValInnerPattern(target *node, kind binding, names map[string]bool) {
	switch n := target.data.(type) {
	case *property:
		p.checkLValInnerPattern(n.value, kind, names)
	case *assignmentPattern:
		p.checkLValPattern(n.left, kind, names)
	case *restElement:
		p.checkLValPattern(n.argument, kind, names)
	default:
		p.checkLValPattern(target, kind, names)
	}
}
