// Expressions down to unary operators, and identifiers. Everything that binds tighter is in
// Subscripts.kt.

package acorn

// `errors` collects what is only valid in a pattern. Without it the caller knows that the expression
// is not going to be a pattern, and the errors are reported at once.

fun Parser.parseExpression(forInit: ForInit = ForInit.NO, errors: DestructuringErrors? = null): Node {
    val start = start
    val startLoc = startLoc
    val expression = parseMaybeAssign(forInit, errors)
    if (type != Token.COMMA) return expression
    val expressions = mutableListOf(expression)
    while (eat(Token.COMMA)) expressions.add(parseMaybeAssign(forInit, errors))
    return finishNode(SequenceExpression(expressions), start, startLoc)
}

fun Parser.parseParenExpression(): Node {
    expect(Token.PAREN_L)
    val expression = parseExpression()
    expect(Token.PAREN_R)
    return expression
}

fun Parser.parseMaybeAssign(forInit: ForInit = ForInit.NO, outerErrors: DestructuringErrors? = null): Node {
    if (isContextual("yield")) {
        if (inGenerator) return parseYield(forInit)
        // The tokenizer takes `yield` for the operator.
        exprAllowed = false
    }
    val ownsErrors = outerErrors == null
    val errors = outerErrors ?: DestructuringErrors()
    val oldParenAssign = errors.parenthesizedAssign
    val oldTrailingComma = errors.trailingComma
    val oldDoubleProto = errors.doubleProto
    errors.parenthesizedAssign = -1
    errors.trailingComma = -1

    val start = start
    val startLoc = startLoc
    if (type == Token.PAREN_L || type == Token.NAME) {
        potentialArrowAt = start
        potentialArrowInForAwait = forInit == ForInit.AWAIT
    }
    var left = parseMaybeConditional(forInit, errors)
    if (type.isAssign) {
        val operator = value!!
        val isPlain = type == Token.EQ
        if (isPlain) left = toAssignable(left, false, errors)
        if (!ownsErrors) {
            errors.parenthesizedAssign = -1
            errors.trailingComma = -1
            // What was detected inside this expression is valid now.
            if (errors.shorthandAssign >= left.start) errors.shorthandAssign = -1
            if (errors.doubleProto >= left.start) errors.doubleProto = -1
        }
        if (isPlain) checkLValPattern(left) else checkLValSimple(left)
        next()
        val right = parseMaybeAssign(forInit)
        if (oldDoubleProto > -1) errors.doubleProto = oldDoubleProto
        left = finishNode(AssignmentExpression(operator, left, right), start, startLoc)
    } else if (ownsErrors) {
        checkExpressionErrors(errors)
    }
    if (oldTrailingComma > -1) errors.trailingComma = oldTrailingComma
    if (oldParenAssign > -1) errors.parenthesizedAssign = oldParenAssign
    return left
}

private fun Parser.parseMaybeConditional(forInit: ForInit, errors: DestructuringErrors): Node {
    val start = start
    val startLoc = startLoc
    val test = parseExprOps(forInit, errors)
    if (errors.hasExpressionErrors || test is ArrowFunctionExpression && test.start == start) return test
    if (!eat(Token.QUESTION)) return test
    val consequent = parseMaybeAssign()
    expect(Token.COLON)
    val alternate = parseMaybeAssign(forInit)
    return finishNode(ConditionalExpression(test, consequent, alternate), start, startLoc)
}

// Binary operators

private fun Parser.parseExprOps(forInit: ForInit, errors: DestructuringErrors): Node {
    val start = start
    val startLoc = startLoc
    val expression = parseMaybeUnary(errors, forInit = forInit)
    if (errors.hasExpressionErrors || expression is ArrowFunctionExpression && expression.start == start) return expression
    return parseExprOp(expression, start, startLoc, -1, forInit)
}

/** Parses the operators after `left` that bind tighter than `minPrecedence`. */
private fun Parser.parseExprOp(left: Node, start: Int, startLoc: Position?, minPrecedence: Int, forInit: ForInit): Node {
    val precedence = type.binop
    if (precedence == null || forInit != ForInit.NO && type == Token.IN || precedence <= minPrecedence) return left
    val isLogical = type == Token.LOGICAL_OR || type == Token.LOGICAL_AND
    val isCoalesce = type == Token.COALESCE
    val operator = value!!
    next()
    val rightStart = this.start
    val rightStartLoc = this.startLoc
    val operand = parseMaybeUnary(null, forInit = forInit)
    // `??` takes operands like `&&`, so that a mix of the two is noticed below.
    val right = parseExprOp(operand, rightStart, rightStartLoc, if (isCoalesce) Token.LOGICAL_AND.binop!! else precedence, forInit)
    val node = buildBinary(start, startLoc, left, right, operator, isLogical || isCoalesce)
    if (isLogical && type == Token.COALESCE || isCoalesce && (type == Token.LOGICAL_OR || type == Token.LOGICAL_AND)) {
        raise(this.start, "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses")
    }
    return parseExprOp(node, start, startLoc, minPrecedence, forInit)
}

private fun Parser.buildBinary(start: Int, startLoc: Position?, left: Node, right: Node, operator: String, isLogical: Boolean): Node {
    if (right is PrivateIdentifier) raise(right.start, "Private identifier can only be left side of binary expression")
    return finishNode(if (isLogical) LogicalExpression(operator, left, right) else BinaryExpression(operator, left, right), start, startLoc)
}

// Unary operators

/**
 * `isOperand` is set below another unary operator, which `**` may not follow, and `isUpdateOperand`
 * directly below `++` or `--`.
 */
private fun Parser.parseMaybeUnary(
    errors: DestructuringErrors?,
    isOperand: Boolean = false,
    isUpdateOperand: Boolean = false,
    forInit: ForInit,
): Node {
    val start = start
    val startLoc = startLoc
    var sawUnary = isOperand
    var expression: Node
    if (isContextual("await") && canAwait) {
        expression = parseAwait(forInit)
        sawUnary = true
    } else if (type.prefix) {
        val isUpdate = type == Token.INC_DEC
        val operator = value!!
        next()
        val argument = parseMaybeUnary(null, isOperand = true, isUpdateOperand = isUpdate, forInit = forInit)
        if (errors != null) checkExpressionErrors(errors)
        if (isUpdate) {
            checkLValSimple(argument)
            expression = finishNode(UpdateExpression(operator, true, argument), start, startLoc)
        } else {
            if (operator == "delete") {
                if (strict && argument is Identifier) raise(start, "Deleting local variable in strict mode")
                if (isPrivateFieldAccess(argument)) raise(start, "Private fields can not be deleted")
            }
            sawUnary = true
            expression = finishNode(UnaryExpression(operator, argument), start, startLoc)
        }
    } else if (!isOperand && type == Token.PRIVATE_ID) {
        if (forInit != ForInit.NO || privateNameStack.isEmpty()) unexpected()
        expression = parsePrivateIdent()
        // Only `#name in object` starts with a private name.
        if (type != Token.IN) unexpected()
    } else {
        expression = parseExprSubscripts(errors, forInit)
        if (errors != null && errors.hasExpressionErrors) return expression
        while (type == Token.INC_DEC && !canInsertSemicolon()) {
            val operator = value!!
            checkLValSimple(expression)
            next()
            expression = finishNode(UpdateExpression(operator, false, expression), start, startLoc)
        }
    }
    if (isUpdateOperand || expression is ArrowFunctionExpression && expression.start == start || !eat(Token.STAR_STAR)) return expression
    if (sawUnary) unexpected(lastTokStart)
    val right = parseMaybeUnary(null, forInit = forInit)
    return buildBinary(start, startLoc, expression, right, "**", false)
}

private fun isPrivateFieldAccess(node: Node): Boolean =
    node is MemberExpression && node.property is PrivateIdentifier || node is ChainExpression && isPrivateFieldAccess(node.expression)

private fun Parser.parseYield(forInit: ForInit): Node {
    if (yieldPos == 0) yieldPos = start
    val start = start
    val startLoc = startLoc
    next()
    if (type == Token.SEMI || canInsertSemicolon() || type != Token.STAR && !type.startsExpr) {
        return finishNode(YieldExpression(false, null), start, startLoc)
    }
    val delegate = eat(Token.STAR)
    return finishNode(YieldExpression(delegate, parseMaybeAssign(forInit)), start, startLoc)
}

private fun Parser.parseAwait(forInit: ForInit): Node {
    if (awaitPos == 0) awaitPos = start
    val start = start
    val startLoc = startLoc
    next()
    val argument = parseMaybeUnary(null, isOperand = true, forInit = forInit)
    return finishNode(AwaitExpression(argument), start, startLoc)
}

// Identifiers

/** Parses an identifier. A `liberal` one may be any word, as after a dot. */
fun Parser.parseIdent(liberal: Boolean = true): Identifier {
    val start = start
    val startLoc = startLoc
    val name: String
    val keyword = type.keyword
    if (type == Token.NAME) {
        name = value!!
    } else if (keyword != null) {
        name = keyword
        // The tokenizer opened a context for a class or function, unless the last token was a dot. Here
        // the word is a name.
        if ((type == Token.CLASS || type == Token.FUNCTION) && input.substring(lastTokStart, lastTokEnd).let { it != "." && it != "?." }) {
            context.removeAt(context.size - 1)
        }
        type = Token.NAME
    } else {
        unexpected()
    }
    next(liberal)
    val id = finishNode(Identifier(name), start, startLoc)
    if (!liberal) {
        checkUnreserved(id)
        if (name == "await" && awaitIdentPos == 0) awaitIdentPos = start
    }
    return id
}

/** Checks that a name is not reserved where it is used. */
fun Parser.checkUnreserved(node: Node) {
    if (node !is Identifier) return
    val name = node.name
    if (inGenerator && name == "yield") raise(node.start, "Cannot use 'yield' as identifier inside a generator")
    if (inAsync && name == "await") raise(node.start, "Cannot use 'await' as identifier inside an async function")
    // `arguments:` is a label.
    val isArguments = name == "arguments" && !(node.start == statementStart && type == Token.COLON)
    if (inClassFieldInit && isArguments) raise(node.start, "Cannot use 'arguments' in class field initializer")
    if (inClassStaticBlock && (isArguments || name == "await")) {
        raise(node.start, "Cannot use $name in class static initialization block")
    }
    if (name in keywords) raise(node.start, "Unexpected keyword '$name'")
    if (ecmaVersion < 6 && '\\' in input.substring(node.start, node.end)) return
    if (reservedWords.contains(name, strict)) {
        if (!inAsync && name == "await") raise(node.start, "Cannot use keyword 'await' outside an async function")
        raise(node.start, "The keyword '$name' is reserved")
    }
}
