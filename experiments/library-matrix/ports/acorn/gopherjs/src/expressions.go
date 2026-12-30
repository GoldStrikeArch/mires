// Expressions down to unary operators. Everything that binds tighter is in subscripts.go.

package main

// parseExpression parses a full expression. errs collects what is only valid in a pattern. Without it
// the caller knows that the expression is not going to be a pattern, and the errors are reported at
// once.
func (p *parser) parseExpression(init forInit, errs *destructuringErrors) *node {
	at := p.mark()
	expression := p.parseMaybeAssign(init, errs)
	if p.token != tokComma {
		return expression
	}
	expressions := []*node{expression}
	for p.eat(tokComma) {
		expressions = append(expressions, p.parseMaybeAssign(init, errs))
	}
	return p.finish(at, &sequenceExpression{expressions: expressions})
}

func (p *parser) parseMaybeAssign(init forInit, errs *destructuringErrors) *node {
	if p.isContextual("yield") {
		if p.inGenerator() {
			return p.parseYield(init)
		}
		// The tokenizer takes yield for the operator.
		p.exprAllowed = false
	}
	ownErrs := errs == nil
	oldParenAssign, oldTrailingComma, oldDoubleProto := -1, -1, -1
	if ownErrs {
		errs = newDestructuringErrors()
	} else {
		oldParenAssign, oldTrailingComma, oldDoubleProto = errs.parenthesizedAssign, errs.trailingComma, errs.doubleProto
		errs.parenthesizedAssign, errs.trailingComma = -1, -1
	}
	at := p.mark()
	if p.token == tokParenL || p.token == tokName {
		p.potentialArrowAt = p.start
		p.arrowInForAwait = init == inForAwaitInit
	}
	left := p.parseMaybeConditional(init, errs)
	if p.token.props().isAssign {
		left = p.parseAssignment(at, left, init, errs, ownErrs)
		if oldDoubleProto > -1 {
			errs.doubleProto = oldDoubleProto
		}
	} else if ownErrs {
		p.checkExpressionErrors(errs)
	}
	if oldParenAssign > -1 {
		errs.parenthesizedAssign = oldParenAssign
	}
	if oldTrailingComma > -1 {
		errs.trailingComma = oldTrailingComma
	}
	return left
}

// parseAssignment parses an assignment from its operator on.
func (p *parser) parseAssignment(at *mark, left *node, init forInit, errs *destructuringErrors, ownErrs bool) *node {
	n := &assignmentExpression{operator: p.value}
	isPlain := p.token == tokEq
	if isPlain {
		p.toAssignable(left, false, errs)
	}
	if !ownErrs {
		errs.parenthesizedAssign, errs.trailingComma = -1, -1
		// What was detected inside this expression is valid now.
		if errs.shorthandAssign >= left.start {
			errs.shorthandAssign = -1
		}
		if errs.doubleProto >= left.start {
			errs.doubleProto = -1
		}
	}
	if isPlain {
		p.checkLValPattern(left, bindNone, nil)
	} else {
		p.checkLValSimple(left, bindNone, nil)
	}
	p.next()
	n.left = left
	n.right = p.parseMaybeAssign(init, nil)
	return p.finish(at, n)
}

func (p *parser) parseYield(init forInit) *node {
	at := p.mark()
	if p.yieldPos == 0 {
		p.yieldPos = p.start
	}
	p.next()
	n := &yieldExpression{}
	if p.token != tokSemi && !p.canInsertSemicolon() && (p.token == tokStar || p.token.props().startsExpr) {
		n.delegate = p.eat(tokStar)
		n.argument = p.parseMaybeAssign(init, nil)
	}
	return p.finish(at, n)
}

// isBareArrow tells if the expression is an arrow function without parentheses around it.
func isBareArrow(expression *node, at *mark) bool {
	_, isArrow := expression.data.(*arrowFunctionExpression)
	return isArrow && expression.start == at.pos
}

func (p *parser) parseMaybeConditional(init forInit, errs *destructuringErrors) *node {
	at := p.mark()
	test := p.parseExprOps(init, errs)
	if errs.hasExpressionErrors() || isBareArrow(test, at) || !p.eat(tokQuestion) {
		return test
	}
	n := &conditionalExpression{test: test}
	n.consequent = p.parseMaybeAssign(notForInit, nil)
	p.expect(tokColon)
	n.alternate = p.parseMaybeAssign(init, nil)
	return p.finish(at, n)
}

// Binary operators

func (p *parser) parseExprOps(init forInit, errs *destructuringErrors) *node {
	at := p.mark()
	expression := p.parseMaybeUnary(errs, false, false, init)
	if errs.hasExpressionErrors() || isBareArrow(expression, at) {
		return expression
	}
	return p.parseExprOp(expression, at, -1, init)
}

// parseExprOp parses the operators after left that bind tighter than minPrecedence.
func (p *parser) parseExprOp(left *node, at *mark, minPrecedence int, init forInit) *node {
	for {
		precedence := p.token.props().binop
		if precedence == 0 || precedence <= minPrecedence || init != notForInit && p.token == tokIn {
			return left
		}
		logical := p.token == tokLogicalOr || p.token == tokLogicalAnd
		coalesce := p.token == tokCoalesce
		if coalesce {
			// The operands are those of `&&`, so that a mix of the two is noticed below.
			precedence = logicalAndPrecedence
		}
		operator := p.value
		p.next()
		rightAt := p.mark()
		right := p.parseExprOp(p.parseMaybeUnary(nil, false, false, init), rightAt, precedence, init)
		left = p.buildBinary(at, left, right, operator, logical || coalesce)
		if logical && p.token == tokCoalesce || coalesce && (p.token == tokLogicalOr || p.token == tokLogicalAnd) {
			p.raise(p.start, "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses")
		}
	}
}

func (p *parser) buildBinary(at *mark, left, right *node, operator string, logical bool) *node {
	if _, isPrivate := right.data.(*privateIdentifier); isPrivate {
		p.raise(right.start, "Private identifier can only be left side of binary expression")
	}
	if logical {
		return p.finish(at, &logicalExpression{operator: operator, left: left, right: right})
	}
	return p.finish(at, &binaryExpression{operator: operator, left: left, right: right})
}

// Unary operators

// parseMaybeUnary parses an operand of a binary operator. sawUnary is set below another unary
// operator, which `**` may not follow, and incDec directly below `++` or `--`.
func (p *parser) parseMaybeUnary(errs *destructuringErrors, sawUnary, incDec bool, init forInit) *node {
	at := p.mark()
	var expression *node
	switch {
	case p.isContextual("await") && p.canAwait():
		expression = p.parseAwait(init)
		sawUnary = true
	case p.token.props().prefix:
		expression = p.parsePrefix(errs, init)
		if _, isUnary := expression.data.(*unaryExpression); isUnary {
			sawUnary = true
		}
	case !sawUnary && p.token == tokPrivateID:
		if init != notForInit || len(p.privateNameStack) == 0 {
			p.unexpected()
		}
		expression = p.parsePrivateIdent()
		// Only `#name in object` starts with a private name.
		if p.token != tokIn {
			p.unexpected()
		}
	default:
		expression = p.parseExprSubscripts(errs, init)
		if errs.hasExpressionErrors() {
			return expression
		}
		for p.token == tokIncDec && !p.canInsertSemicolon() {
			p.checkLValSimple(expression, bindNone, nil)
			n := &updateExpression{operator: p.value, argument: expression}
			p.next()
			expression = p.finish(at, n)
		}
	}
	if incDec || isBareArrow(expression, at) || !p.eat(tokStarStar) {
		return expression
	}
	if sawUnary {
		p.unexpectedAt(p.lastTokStart)
	}
	return p.buildBinary(at, expression, p.parseMaybeUnary(nil, false, false, init), "**", false)
}

func (p *parser) parsePrefix(errs *destructuringErrors, init forInit) *node {
	at := p.mark()
	update := p.token == tokIncDec
	operator := p.value
	p.next()
	argument := p.parseMaybeUnary(nil, true, update, init)
	p.checkExpressionErrors(errs)
	if update {
		p.checkLValSimple(argument, bindNone, nil)
		return p.finish(at, &updateExpression{operator: operator, prefix: true, argument: argument})
	}
	if operator == "delete" {
		if p.strict && isName(argument) {
			p.raise(at.pos, "Deleting local variable in strict mode")
		}
		if isPrivateFieldAccess(argument) {
			p.raise(at.pos, "Private fields can not be deleted")
		}
	}
	return p.finish(at, &unaryExpression{operator: operator, argument: argument})
}

func isPrivateFieldAccess(expression *node) bool {
	switch n := expression.data.(type) {
	case *memberExpression:
		_, isPrivate := n.property.data.(*privateIdentifier)
		return isPrivate
	case *chainExpression:
		return isPrivateFieldAccess(n.expression)
	}
	return false
}

func (p *parser) parseAwait(init forInit) *node {
	at := p.mark()
	if p.awaitPos == 0 {
		p.awaitPos = p.start
	}
	p.next()
	return p.finish(at, &awaitExpression{argument: p.parseMaybeUnary(nil, true, false, init)})
}
