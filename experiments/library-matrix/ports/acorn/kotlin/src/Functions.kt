// Functions, methods and arrow functions.

package acorn

/**
 * Where a function appears. HANGING is the body of an `if` or a label, which declares nothing. After
 * `export default` the name is optional.
 */
enum class FunctionKind { EXPRESSION, DECLARATION, HANGING, EXPORT_DEFAULT }

private class FunctionBody(val node: Node, val isExpression: Boolean)

/** Parses a function after its keyword. */
fun Parser.parseFunction(start: Int, startLoc: Position?, kind: FunctionKind, isAsync: Boolean): Node {
    var generator = false
    if (ecmaVersion >= 9 || ecmaVersion >= 6 && !isAsync) {
        if (type == Token.STAR && kind == FunctionKind.HANGING) unexpected()
        generator = eat(Token.STAR)
    }
    var id: Identifier? = null
    val isStatement = kind != FunctionKind.EXPRESSION
    if (isStatement && !(kind == FunctionKind.EXPORT_DEFAULT && type != Token.NAME)) {
        id = parseIdent(liberal = false)
        if (kind != FunctionKind.HANGING) {
            checkLValSimple(id, if (strict || generator || isAsync) strictFunctionBinding() else Binding.FUNCTION)
        }
    }
    val oldYieldPos = yieldPos
    val oldAwaitPos = awaitPos
    val oldAwaitIdentPos = awaitIdentPos
    yieldPos = 0
    awaitPos = 0
    awaitIdentPos = 0
    enterScope(functionFlags(isAsync, generator))
    if (!isStatement && type == Token.NAME) id = parseIdent(liberal = false)
    val params = parseFunctionParams()
    val body = parseFunctionBody(start, id, params).node
    yieldPos = oldYieldPos
    awaitPos = oldAwaitPos
    awaitIdentPos = oldAwaitIdentPos
    val node = if (isStatement) FunctionDeclaration(id, generator, isAsync, params, body) else FunctionExpression(id, generator, isAsync, params, body)
    return finishNode(node, start, startLoc)
}

private fun Parser.parseFunctionParams(): List<Node> {
    expect(Token.PAREN_L)
    val params = mutableListOf<Node>()
    parseBindingList(params, Token.PAREN_R, allowTrailingComma = ecmaVersion >= 8)
    checkYieldAwaitInDefaultParams()
    return params
}

/** Parses the parameters and body of an object or class method. */
fun Parser.parseMethod(isGenerator: Boolean, isAsync: Boolean, allowDirectSuper: Boolean = false): FunctionExpression {
    val start = start
    val startLoc = startLoc
    val oldYieldPos = yieldPos
    val oldAwaitPos = awaitPos
    val oldAwaitIdentPos = awaitIdentPos
    yieldPos = 0
    awaitPos = 0
    awaitIdentPos = 0
    enterScope(functionFlags(isAsync, isGenerator) or SCOPE_SUPER or if (allowDirectSuper) SCOPE_DIRECT_SUPER else 0)
    val params = parseFunctionParams()
    val body = parseFunctionBody(start, null, params, isMethod = true).node
    yieldPos = oldYieldPos
    awaitPos = oldAwaitPos
    awaitIdentPos = oldAwaitIdentPos
    return finishNode(FunctionExpression(null, isGenerator, isAsync, params, body), start, startLoc)
}

/** Parses an arrow function after its arrow. The parameters were parsed as expressions. */
fun Parser.parseArrowExpression(start: Int, startLoc: Position?, params: List<Node?>, isAsync: Boolean, forInit: ForInit): Node {
    val oldYieldPos = yieldPos
    val oldAwaitPos = awaitPos
    val oldAwaitIdentPos = awaitIdentPos
    enterScope(functionFlags(isAsync, false) or SCOPE_ARROW)
    yieldPos = 0
    awaitPos = 0
    awaitIdentPos = 0
    val patterns = toAssignableParams(params)
    val body = parseFunctionBody(start, null, patterns, isArrow = true, forInit = forInit)
    yieldPos = oldYieldPos
    awaitPos = oldAwaitPos
    awaitIdentPos = oldAwaitIdentPos
    return finishNode(ArrowFunctionExpression(isAsync, patterns, body.node, body.isExpression), start, startLoc)
}

/** Checks the parameters too: a directive in the body decides the mode they are read in. */
private fun Parser.parseFunctionBody(
    start: Int,
    id: Identifier?,
    params: List<Node>,
    isArrow: Boolean = false,
    isMethod: Boolean = false,
    forInit: ForInit = ForInit.NO,
): FunctionBody {
    if (isArrow && type != Token.BRACE_L) {
        val body = parseMaybeAssign(forInit)
        checkParams(params, allowDuplicates = false)
        exitScope()
        return FunctionBody(body, true)
    }
    val oldStrict = strict
    val nonSimple = ecmaVersion >= 7 && !isSimpleParamList(params)
    var useStrict = false
    if (!oldStrict || nonSimple) {
        useStrict = strictDirective(end)
        if (useStrict && nonSimple) raise(start, "Illegal 'use strict' directive in function with non-simple parameter list")
    }
    val oldLabels = labels
    labels = mutableListOf()
    if (useStrict) strict = true
    checkParams(params, !oldStrict && !useStrict && !isArrow && !isMethod && isSimpleParamList(params))
    if (strict && id != null) checkLValSimple(id, Binding.OUTSIDE)
    val body = parseBlock(this.start, this.startLoc, createsScope = false, exitStrict = useStrict && !oldStrict)
    adaptDirectivePrologue(body.body)
    labels = oldLabels
    exitScope()
    return FunctionBody(body, false)
}

private fun isSimpleParamList(params: List<Node>): Boolean = params.all { it is Identifier }

private fun Parser.checkParams(params: List<Node>, allowDuplicates: Boolean) {
    val nameHash = mutableSetOf<String>()
    for (param in params) checkLValInnerPattern(param, Binding.VAR, if (allowDuplicates) null else nameHash)
}
