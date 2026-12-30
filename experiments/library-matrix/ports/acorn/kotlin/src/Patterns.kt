// Patterns: parsing them, converting expressions to them and checking what they assign to.

package acorn

// Conversion

private fun <T : Node> T.withSpanOf(node: Node): T {
    start = node.start
    end = node.end
    loc = node.loc
    range = node.range
    return this
}

/** Turns an expression into the pattern it spells. `isBinding` rules out member expressions. */
fun Parser.toAssignable(node: Node, isBinding: Boolean, errors: DestructuringErrors? = null): Node {
    if (ecmaVersion < 6) {
        if (errors != null) checkPatternErrors(errors, true)
        return node
    }
    when (node) {
        is Identifier -> {
            if (inAsync && node.name == "await") raise(node.start, "Cannot use 'await' as identifier inside an async function")
            return node
        }
        is ObjectPattern, is ArrayPattern, is AssignmentPattern, is RestElement -> return node
        is ObjectExpression -> {
            if (errors != null) checkPatternErrors(errors, true)
            val properties = node.properties.map {
                val property = toAssignable(it, isBinding)
                val rest = (property as? RestElement)?.argument
                if (rest is ArrayPattern || rest is ObjectPattern) unexpected(rest.start)
                property
            }
            return ObjectPattern(properties).withSpanOf(node)
        }
        is Property -> {
            if (node.kind != "init") raise(node.key.start, "Object pattern can't contain getter or setter")
            node.value = toAssignable(node.value, isBinding)
            return node
        }
        is ArrayExpression -> {
            if (errors != null) checkPatternErrors(errors, true)
            return ArrayPattern(toAssignableList(node.elements, isBinding)).withSpanOf(node)
        }
        is SpreadElement -> {
            val argument = toAssignable(node.argument, isBinding)
            if (argument is AssignmentPattern) raise(argument.start, "Rest elements cannot have a default value")
            return RestElement(argument).withSpanOf(node)
        }
        is AssignmentExpression -> {
            if (node.operator != "=") raise(node.left.end, "Only '=' operator can be used for specifying default value.")
            return AssignmentPattern(toAssignable(node.left, isBinding), node.right).withSpanOf(node)
        }
        is ChainExpression -> raise(node.start, "Optional chaining cannot appear in left-hand side")
        is MemberExpression -> if (!isBinding) return node
        else -> {}
    }
    raise(node.start, "Assigning to rvalue")
}

/** Converts the elements of an array or the parameters of an arrow function. */
fun Parser.toAssignableList(expressions: List<Node?>, isBinding: Boolean): List<Node?> {
    val patterns = expressions.map { if (it == null) null else toAssignable(it, isBinding) }
    checkLastBinding(patterns.lastOrNull(), isBinding)
    return patterns
}

fun Parser.toAssignableParams(expressions: List<Node?>): List<Node> {
    val params = expressions.mapNotNull { if (it == null) null else toAssignable(it, isBinding = true) }
    checkLastBinding(params.lastOrNull(), isBinding = true)
    return params
}

/** ES2015 allows only a name after the dots of a rest binding. */
private fun Parser.checkLastBinding(last: Node?, isBinding: Boolean) {
    if (ecmaVersion == 6 && isBinding && last is RestElement && last.argument !is Identifier) unexpected(last.argument.start)
}

// Parsing

fun Parser.parseSpread(errors: DestructuringErrors?): Node {
    val start = start
    val startLoc = startLoc
    next()
    return finishNode(SpreadElement(parseMaybeAssign(ForInit.NO, errors)), start, startLoc)
}

fun Parser.parseRestBinding(): Node {
    val start = start
    val startLoc = startLoc
    next()
    if (ecmaVersion == 6 && type != Token.NAME) unexpected()
    return finishNode(RestElement(parseBindingAtom()), start, startLoc)
}

fun Parser.parseBindingAtom(): Node {
    if (ecmaVersion >= 6) {
        if (type == Token.BRACKET_L) {
            val start = start
            val startLoc = startLoc
            next()
            val elements = mutableListOf<Node?>()
            parseBindingList(elements, Token.BRACKET_R, allowTrailingComma = true) { elements.add(null) }
            return finishNode(ArrayPattern(elements), start, startLoc)
        }
        if (type == Token.BRACE_L) return parseObj(true)
    }
    return parseIdent(liberal = false)
}

/** Adds the bindings before [close] to [elements]. Only array patterns have holes, which [addHole] adds. */
fun Parser.parseBindingList(
    elements: MutableList<in Node>,
    close: Token,
    allowTrailingComma: Boolean,
    addHole: (() -> Unit)? = null,
) {
    var first = true
    while (!eat(close)) {
        if (first) first = false else expect(Token.COMMA)
        if (addHole != null && type == Token.COMMA) {
            addHole()
        } else if (allowTrailingComma && afterTrailingComma(close)) {
            break
        } else if (type == Token.ELLIPSIS) {
            elements.add(parseRestBinding())
            if (type == Token.COMMA) raise(start, "Comma is not permitted after the rest element")
            expect(close)
            break
        } else {
            elements.add(parseMaybeDefault(start, startLoc))
        }
    }
}

/** Parses a binding with its default value, if it has one. `left` is the binding if it is already read. */
fun Parser.parseMaybeDefault(start: Int, startLoc: Position?, left: Node = parseBindingAtom()): Node {
    if (ecmaVersion < 6 || !eat(Token.EQ)) return left
    return finishNode(AssignmentPattern(left, parseMaybeAssign()), start, startLoc)
}

// Checks

/**
 * Checks one target of a binding, or of an assignment if `binding` is null. `checkClashes` holds
 * the names of a parameter list so far, if duplicates are an error.
 */
fun Parser.checkLValSimple(node: Node, binding: Binding? = null, checkClashes: MutableSet<String>? = null) {
    when (node) {
        is Identifier -> {
            if (strict && reservedWords.forbidsStrictBinding(node.name)) {
                raise(node.start, "${if (binding != null) "Binding" else "Assigning to"} ${node.name} in strict mode")
            }
            if (binding == null) return
            if (binding == Binding.LEXICAL && node.name == "let") raise(node.start, "let is disallowed as a lexically bound name")
            if (checkClashes != null && !checkClashes.add(node.name)) raise(node.start, "Argument name clash")
            declareName(node.name, binding, node.start)
        }
        is ChainExpression -> raise(node.start, "Optional chaining cannot appear in left-hand side")
        is MemberExpression -> if (binding != null) raise(node.start, "Binding member expression")
        else -> raise(node.start, if (binding != null) "Binding rvalue" else "Assigning to rvalue")
    }
}

fun Parser.checkLValPattern(node: Node, binding: Binding? = null, checkClashes: MutableSet<String>? = null) {
    when (node) {
        is ObjectPattern -> for (property in node.properties) checkLValInnerPattern(property, binding, checkClashes)
        is ArrayPattern -> for (element in node.elements) {
            if (element != null) checkLValInnerPattern(element, binding, checkClashes)
        }
        else -> checkLValSimple(node, binding, checkClashes)
    }
}

fun Parser.checkLValInnerPattern(node: Node, binding: Binding?, checkClashes: MutableSet<String>?) {
    when (node) {
        is Property -> checkLValInnerPattern(node.value, binding, checkClashes)
        is AssignmentPattern -> checkLValPattern(node.left, binding, checkClashes)
        is RestElement -> checkLValPattern(node.argument, binding, checkClashes)
        else -> checkLValPattern(node, binding, checkClashes)
    }
}
