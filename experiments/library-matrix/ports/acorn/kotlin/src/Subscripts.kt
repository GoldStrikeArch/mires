// Member accesses, calls and the atoms they apply to.

package acorn

fun Parser.parseExprSubscripts(errors: DestructuringErrors?, forInit: ForInit): Node {
    val start = start
    val startLoc = startLoc
    var oldDoubleProto = -1
    var oldShorthandAssign = -1
    if (errors != null) {
        oldDoubleProto = errors.doubleProto
        oldShorthandAssign = errors.shorthandAssign
        errors.doubleProto = -1
        errors.shorthandAssign = -1
    }
    val atom = parseExprAtom(errors, forInit)
    if (atom is ArrowFunctionExpression && input.substring(lastTokStart, lastTokEnd) != ")") return atom
    val result = parseSubscripts(atom, start, startLoc, noCalls = false, forInit)
    if (errors != null) {
        if (result.end > atom.end) {
            checkExpressionErrors(errors)
            if (errors.parenthesizedAssign >= result.start) errors.parenthesizedAssign = -1
            if (errors.parenthesizedBind >= result.start) errors.parenthesizedBind = -1
            if (errors.trailingComma >= result.start) errors.trailingComma = -1
        }
        if (oldDoubleProto > -1) errors.doubleProto = oldDoubleProto
        if (oldShorthandAssign > -1) errors.shorthandAssign = oldShorthandAssign
    }
    return result
}

private fun Parser.parseSubscripts(atom: Node, start: Int, startLoc: Position?, noCalls: Boolean, forInit: ForInit): Node {
    // `async(..)` with nothing but the name before the parenthesis may be an arrow function.
    var maybeAsyncArrow = ecmaVersion >= 8 && atom is Identifier && atom.name == "async" && lastTokEnd == atom.end &&
        !canInsertSemicolon() && atom.end - atom.start == 5 && potentialArrowAt == atom.start
    var optionalChained = false
    var base = atom
    while (true) {
        val element = parseSubscript(base, start, startLoc, noCalls, maybeAsyncArrow, optionalChained, forInit)
        if (element is MemberExpression && element.optional || element is CallExpression && element.optional) optionalChained = true
        if (element === base || element is ArrowFunctionExpression) {
            return if (optionalChained) finishNode(ChainExpression(element), start, startLoc) else element
        }
        base = element
        maybeAsyncArrow = false
    }
}

/** Parses one member access, call or template after `base`, or returns it as it is. */
private fun Parser.parseSubscript(
    base: Node,
    start: Int,
    startLoc: Position?,
    noCalls: Boolean,
    maybeAsyncArrow: Boolean,
    optionalChained: Boolean,
    forInit: ForInit,
): Node {
    val optional = ecmaVersion >= 11 && eat(Token.QUESTION_DOT)
    if (noCalls && optional) raise(lastTokStart, "Optional chaining cannot appear in the callee of new expressions")
    val computed = eat(Token.BRACKET_L)
    if (computed || optional && type != Token.PAREN_L && type != Token.BACK_QUOTE || eat(Token.DOT)) {
        val property = if (computed) {
            parseExpression().also { expect(Token.BRACKET_R) }
        } else if (type == Token.PRIVATE_ID && base !is Super) {
            parsePrivateIdent()
        } else {
            parseIdent()
        }
        return finishNode(MemberExpression(base, property, computed, optional), start, startLoc)
    }
    if (!noCalls && eat(Token.PAREN_L)) {
        return parseCall(base, start, startLoc, maybeAsyncArrow && !optional, optional, forInit)
    }
    if (type == Token.BACK_QUOTE) {
        if (optional || optionalChained) {
            raise(this.start, "Optional chaining cannot appear in the tag of tagged template expressions")
        }
        return finishNode(TaggedTemplateExpression(base, parseTemplate(isTagged = true)), start, startLoc)
    }
    return base
}

/** Parses the arguments of a call, or the rest of an async arrow function. */
private fun Parser.parseCall(
    callee: Node,
    start: Int,
    startLoc: Position?,
    maybeAsyncArrow: Boolean,
    optional: Boolean,
    forInit: ForInit,
): Node {
    val errors = DestructuringErrors()
    val oldYieldPos = yieldPos
    val oldAwaitPos = awaitPos
    val oldAwaitIdentPos = awaitIdentPos
    yieldPos = 0
    awaitPos = 0
    awaitIdentPos = 0
    val arguments = parseExprList(Token.PAREN_R, allowTrailingComma = ecmaVersion >= 8, allowEmpty = false, errors)
    if (maybeAsyncArrow && !canInsertSemicolon() && eat(Token.ARROW)) {
        checkPatternErrors(errors, false)
        checkYieldAwaitInDefaultParams()
        if (awaitIdentPos > 0) raise(awaitIdentPos, "Cannot use 'await' as identifier inside an async function")
        yieldPos = oldYieldPos
        awaitPos = oldAwaitPos
        awaitIdentPos = oldAwaitIdentPos
        return parseArrowExpression(start, startLoc, arguments, isAsync = true, forInit)
    }
    checkExpressionErrors(errors)
    if (oldYieldPos != 0) yieldPos = oldYieldPos
    if (oldAwaitPos != 0) awaitPos = oldAwaitPos
    if (oldAwaitIdentPos != 0) awaitIdentPos = oldAwaitIdentPos
    return finishNode(CallExpression(callee, arguments, optional), start, startLoc)
}

/** Parses the elements of an array or the arguments of a call. Only arrays allow empty ones. */
private fun Parser.parseExprList(
    close: Token,
    allowTrailingComma: Boolean,
    allowEmpty: Boolean,
    errors: DestructuringErrors? = null,
): List<Node?> {
    val elements = mutableListOf<Node?>()
    var first = true
    while (!eat(close)) {
        if (!first) {
            expect(Token.COMMA)
            if (allowTrailingComma && afterTrailingComma(close)) break
        } else {
            first = false
        }
        if (allowEmpty && type == Token.COMMA) {
            elements.add(null)
        } else if (type == Token.ELLIPSIS) {
            elements.add(parseSpread(errors))
            if (errors != null && type == Token.COMMA && errors.trailingComma < 0) errors.trailingComma = start
        } else {
            elements.add(parseMaybeAssign(ForInit.NO, errors))
        }
    }
    return elements
}

// Atoms

private fun Parser.parseExprAtom(errors: DestructuringErrors?, forInit: ForInit, forNew: Boolean = false): Node {
    // The tokenizer took the start of a regular expression for a division.
    if (type == Token.SLASH) readRegexp()
    val start = start
    val startLoc = startLoc
    return when (type) {
        Token.SUPER -> parseSuper()
        Token.THIS -> {
            next()
            finishNode(ThisExpression(), start, startLoc)
        }
        Token.NAME -> parseNameOrArrow(forInit)
        Token.REGEXP, Token.NUM, Token.STRING -> parseLiteral()
        Token.NULL -> parseConstant(NullValue)
        Token.TRUE -> parseConstant(BooleanValue(true))
        Token.FALSE -> parseConstant(BooleanValue(false))
        Token.PAREN_L -> {
            val expression = parseParenAndDistinguishExpression(potentialArrowAt == start, forInit)
            if (errors != null) {
                if (errors.parenthesizedAssign < 0 && expression !is Identifier && expression !is MemberExpression) {
                    errors.parenthesizedAssign = start
                }
                if (errors.parenthesizedBind < 0) errors.parenthesizedBind = start
            }
            expression
        }
        Token.BRACKET_L -> {
            next()
            val elements = parseExprList(Token.BRACKET_R, allowTrailingComma = true, allowEmpty = true, errors)
            finishNode(ArrayExpression(elements), start, startLoc)
        }
        Token.BRACE_L -> {
            overrideContext(TokContext.BRACE_EXPR)
            parseObj(false, errors)
        }
        Token.FUNCTION -> {
            next()
            parseFunction(start, startLoc, FunctionKind.EXPRESSION, isAsync = false)
        }
        Token.CLASS -> parseClassExpression(start, startLoc)
        Token.NEW -> parseNew()
        Token.BACK_QUOTE -> parseTemplate()
        Token.IMPORT -> if (ecmaVersion >= 11) parseExprImport(forNew) else unexpected()
        else -> unexpected()
    }
}

private fun Parser.parseSuper(): Node {
    if (!allowSuper) raise(start, "'super' keyword outside a method")
    val start = start
    val startLoc = startLoc
    next()
    if (type == Token.PAREN_L && !allowDirectSuper) raise(start, "super() call outside constructor of a subclass")
    // `super` must be followed by a call or a member access.
    if (type != Token.DOT && type != Token.BRACKET_L && type != Token.PAREN_L) unexpected()
    return finishNode(Super(), start, startLoc)
}

/** Parses a name, an arrow function with one bare parameter, or an async function. */
private fun Parser.parseNameOrArrow(forInit: ForInit): Node {
    val start = start
    val startLoc = startLoc
    val canBeArrow = potentialArrowAt == start
    val containsEsc = containsEsc
    val id = parseIdent(liberal = false)
    val isAsync = ecmaVersion >= 8 && !containsEsc && id.name == "async"
    if (isAsync && !canInsertSemicolon() && type == Token.FUNCTION) {
        overrideContext(TokContext.FUNCTION_EXPR)
        next()
        return parseFunction(start, startLoc, FunctionKind.EXPRESSION, isAsync = true)
    }
    if (canBeArrow && !canInsertSemicolon()) {
        if (eat(Token.ARROW)) return parseArrowExpression(start, startLoc, listOf(id), isAsync = false, forInit)
        if (isAsync && type == Token.NAME && (!potentialArrowInForAwait || value != "of" || this.containsEsc)) {
            val param = parseIdent(liberal = false)
            if (canInsertSemicolon() || !eat(Token.ARROW)) unexpected()
            return parseArrowExpression(start, startLoc, listOf(param), isAsync = true, forInit)
        }
    }
    return id
}

/** Parses the number, string or regular expression that is the current token. */
fun Parser.parseLiteral(): Literal {
    val start = start
    val startLoc = startLoc
    val node = Literal(literal, input.substring(start, end))
    next()
    return finishNode(node, start, startLoc)
}

private fun Parser.parseConstant(value: LiteralValue): Literal {
    val start = start
    val startLoc = startLoc
    val node = Literal(value, type.keyword!!)
    next()
    return finishNode(node, start, startLoc)
}

/** Parses a parenthesized expression or an arrow function with parenthesized parameters. */
private fun Parser.parseParenAndDistinguishExpression(canBeArrow: Boolean, forInit: ForInit): Node {
    if (ecmaVersion < 6) return parseParenExpression()
    val start = start
    val startLoc = startLoc
    next()
    val innerStart = this.start
    val innerStartLoc = this.startLoc
    val expressions = mutableListOf<Node>()
    var first = true
    var lastIsComma = false
    val errors = DestructuringErrors()
    // The position of the identifier `await` stays as it is, for an async arrow around this.
    val oldYieldPos = yieldPos
    val oldAwaitPos = awaitPos
    var spreadStart = -1
    yieldPos = 0
    awaitPos = 0
    while (type != Token.PAREN_R) {
        if (first) first = false else expect(Token.COMMA)
        if (ecmaVersion >= 8 && type == Token.PAREN_R) {
            lastIsComma = true
            break
        }
        if (type == Token.ELLIPSIS) {
            spreadStart = this.start
            expressions.add(parseRestBinding())
            if (type == Token.COMMA) raise(this.start, "Comma is not permitted after the rest element")
            break
        }
        expressions.add(parseMaybeAssign(ForInit.NO, errors))
    }
    val innerEnd = lastTokEnd
    val innerEndLoc = lastTokEndLoc
    expect(Token.PAREN_R)
    if (canBeArrow && !canInsertSemicolon() && eat(Token.ARROW)) {
        checkPatternErrors(errors, false)
        checkYieldAwaitInDefaultParams()
        yieldPos = oldYieldPos
        awaitPos = oldAwaitPos
        return parseArrowExpression(start, startLoc, expressions, isAsync = false, forInit)
    }
    if (expressions.isEmpty() || lastIsComma) unexpected(lastTokStart)
    if (spreadStart > -1) unexpected(spreadStart)
    checkExpressionErrors(errors)
    if (oldYieldPos != 0) yieldPos = oldYieldPos
    if (oldAwaitPos != 0) awaitPos = oldAwaitPos
    if (expressions.size == 1) return expressions[0]
    return finishNodeAt(SequenceExpression(expressions), innerStart, innerStartLoc, innerEnd, innerEndLoc)
}

// `import` and `new`

private fun Parser.parseExprImport(forNew: Boolean): Node {
    val start = start
    val startLoc = startLoc
    if (containsEsc) raise(start, "Escape sequence in keyword import")
    next()
    if (type == Token.PAREN_L && !forNew) return parseDynamicImport(start, startLoc)
    if (type == Token.DOT) {
        val meta = finishNode(Identifier("import"), start, startLoc)
        return parseImportMeta(start, startLoc, meta)
    }
    unexpected()
}

private fun Parser.parseDynamicImport(start: Int, startLoc: Position?): Node {
    next()
    val source = parseMaybeAssign()
    var options: Node? = null
    if (ecmaVersion >= 16) {
        if (!eat(Token.PAREN_R)) {
            expect(Token.COMMA)
            if (!afterTrailingComma(Token.PAREN_R)) {
                options = parseMaybeAssign()
                if (!eat(Token.PAREN_R)) {
                    expect(Token.COMMA)
                    if (!afterTrailingComma(Token.PAREN_R)) unexpected()
                }
            }
        }
    } else if (!eat(Token.PAREN_R)) {
        val errorPos = this.start
        if (eat(Token.COMMA) && eat(Token.PAREN_R)) raise(errorPos, "Trailing comma is not allowed in import()")
        unexpected(errorPos)
    }
    return finishNode(ImportExpression(source, options), start, startLoc)
}

private fun Parser.parseImportMeta(start: Int, startLoc: Position?, meta: Node): Node {
    next()
    val containsEsc = containsEsc
    val property = parseIdent()
    if (property.name != "meta") raise(property.start, "The only valid meta property for import is 'import.meta'")
    if (containsEsc) raise(start, "'import.meta' must not contain escaped characters")
    if (!inModule) raise(start, "Cannot use 'import.meta' outside a module")
    return finishNode(MetaProperty(meta, property), start, startLoc)
}

/** Parses `new` with its callee, whose calls belong to the arguments, or `new.target`. */
private fun Parser.parseNew(): Node {
    if (containsEsc) raise(start, "Escape sequence in keyword new")
    val start = start
    val startLoc = startLoc
    next()
    if (ecmaVersion >= 6 && type == Token.DOT) {
        val meta = finishNode(Identifier("new"), start, startLoc)
        next()
        val containsEsc = containsEsc
        val property = parseIdent()
        if (property.name != "target") raise(property.start, "The only valid meta property for new is 'new.target'")
        if (containsEsc) raise(start, "'new.target' must not contain escaped characters")
        if (!allowNewDotTarget) raise(start, "'new.target' can only be used in functions and class static block")
        return finishNode(MetaProperty(meta, property), start, startLoc)
    }
    val calleeStart = this.start
    val calleeStartLoc = this.startLoc
    val callee = parseSubscripts(parseExprAtom(null, ForInit.NO, forNew = true), calleeStart, calleeStartLoc, noCalls = true, ForInit.NO)
    if (callee is Super) raise(calleeStart, "Invalid use of 'super'")
    val arguments = if (eat(Token.PAREN_L)) {
        parseExprList(Token.PAREN_R, allowTrailingComma = ecmaVersion >= 8, allowEmpty = false)
    } else {
        emptyList()
    }
    return finishNode(NewExpression(callee, arguments), start, startLoc)
}

// Templates

private val carriageReturn = Regex("\\r\\n?")

private fun Parser.parseTemplate(isTagged: Boolean = false): Node {
    val start = start
    val startLoc = startLoc
    next()
    val expressions = mutableListOf<Node>()
    var element = parseTemplateElement(isTagged)
    val quasis = mutableListOf(element)
    while (!element.tail) {
        if (type == Token.EOF) raise(pos, "Unterminated template literal")
        expect(Token.DOLLAR_BRACE_L)
        expressions.add(parseExpression())
        expect(Token.BRACE_R)
        element = parseTemplateElement(isTagged)
        quasis.add(element)
    }
    next()
    return finishNode(TemplateLiteral(quasis, expressions), start, startLoc)
}

private fun Parser.parseTemplateElement(isTagged: Boolean): TemplateElement {
    val start = start
    val startLoc = startLoc
    val isInvalid = type == Token.INVALID_TEMPLATE
    if (isInvalid && !isTagged) raise(start, "Bad escape sequence in untagged template literal")
    val raw = (if (isInvalid) value!! else input.substring(start, end)).replace(carriageReturn, "\n")
    val cooked = if (isInvalid) null else value
    next()
    return finishNode(TemplateElement(raw, cooked, type == Token.BACK_QUOTE), start, startLoc)
}
