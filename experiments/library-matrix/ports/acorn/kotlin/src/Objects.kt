// Object literals and patterns.

package acorn

/** The name of a property or class element. */
class PropertyKey(val key: Node, val computed: Boolean) {
    fun isNamed(name: String): Boolean =
        !computed && (key is Identifier && key.name == name || key is Literal && key.value.let { it is StringValue && it.value == name })
}

/** What an object literal has defined so far. The names are used before ES2015, where no property may be defined twice. */
private class PropertyHash {
    class Definitions(var init: Boolean = false, var get: Boolean = false, var set: Boolean = false)

    var proto = false
    val names = mutableMapOf<String, Definitions>()
}

/** Parses an object, which turns out to be a pattern if an assignment follows. */
fun Parser.parseObj(isPattern: Boolean, errors: DestructuringErrors? = null): Node {
    val start = start
    val startLoc = startLoc
    var first = true
    val propertyHash = PropertyHash()
    val properties = mutableListOf<Node>()
    next()
    while (!eat(Token.BRACE_R)) {
        if (!first) {
            expect(Token.COMMA)
            if (ecmaVersion >= 5 && afterTrailingComma(Token.BRACE_R)) break
        } else {
            first = false
        }
        val property = parseProperty(isPattern, errors)
        if (!isPattern) checkPropClash(property, propertyHash, errors)
        properties.add(property)
    }
    return finishNode(if (isPattern) ObjectPattern(properties) else ObjectExpression(properties), start, startLoc)
}

private fun Parser.checkPropClash(property: Node, propertyHash: PropertyHash, errors: DestructuringErrors?) {
    if (property !is Property) return
    if (ecmaVersion >= 6 && (property.computed || property.method || property.shorthand)) return
    val key = property.key
    val name = when (key) {
        is Identifier -> key.name
        is Literal -> when (val value = key.value) {
            is StringValue -> value.value
            is NumberValue -> value.value.toString()
            else -> return
        }
        else -> return
    }
    if (ecmaVersion >= 6) {
        if (name != "__proto__" || property.kind != "init") return
        if (propertyHash.proto) {
            if (errors == null) raise(key.start, "Redefinition of __proto__ property")
            if (errors.doubleProto < 0) errors.doubleProto = key.start
        }
        propertyHash.proto = true
        return
    }
    val other = propertyHash.names.getOrPut(name) { PropertyHash.Definitions() }
    val redefinition = when (property.kind) {
        "init" -> strict && other.init || other.get || other.set
        "get" -> other.init || other.get
        else -> other.init || other.set
    }
    if (redefinition) raise(key.start, "Redefinition of property")
    when (property.kind) {
        "init" -> other.init = true
        "get" -> other.get = true
        else -> other.set = true
    }
}

private fun Parser.parseProperty(isPattern: Boolean, errors: DestructuringErrors?): Node {
    val start = start
    val startLoc = startLoc
    if (ecmaVersion >= 9 && eat(Token.ELLIPSIS)) return parseRestOrSpreadProperty(start, startLoc, isPattern, errors)
    // The start of a shorthand value. An object that cannot become a pattern has none.
    var valueStart = 0
    var valueStartLoc: Position? = null
    var isGenerator = false
    if (ecmaVersion >= 6) {
        if (isPattern || errors != null) {
            valueStart = this.start
            valueStartLoc = this.startLoc
        }
        if (!isPattern) isGenerator = eat(Token.STAR)
    }
    val containsEsc = containsEsc
    var name = parsePropertyName()
    var isAsync = false
    if (!isPattern && !containsEsc && ecmaVersion >= 8 && !isGenerator && isAsyncProp(name)) {
        isAsync = true
        isGenerator = ecmaVersion >= 9 && eat(Token.STAR)
        name = parsePropertyName()
    }
    val property = parsePropertyValue(name, isPattern, isGenerator, isAsync, valueStart, valueStartLoc, errors, containsEsc)
    return finishNode(property, start, startLoc)
}

private fun Parser.parseRestOrSpreadProperty(start: Int, startLoc: Position?, isPattern: Boolean, errors: DestructuringErrors?): Node {
    if (isPattern) {
        val argument = parseIdent(liberal = false)
        if (type == Token.COMMA) raise(this.start, "Comma is not permitted after the rest element")
        return finishNode(RestElement(argument), start, startLoc)
    }
    val argument = parseMaybeAssign(ForInit.NO, errors)
    if (type == Token.COMMA && errors != null && errors.trailingComma < 0) errors.trailingComma = this.start
    return finishNode(SpreadElement(argument), start, startLoc)
}

/** Whether the name just read is the modifier of the name that follows on the same line. */
private fun Parser.isAsyncProp(name: PropertyKey): Boolean =
    !name.computed && name.key is Identifier && name.key.name == "async" &&
        (type == Token.NAME || type == Token.NUM || type == Token.STRING || type == Token.BRACKET_L || type.keyword != null ||
            ecmaVersion >= 9 && type == Token.STAR) &&
        !hasLineBreakBeforeToken()

private fun Parser.parsePropertyValue(
    name: PropertyKey,
    isPattern: Boolean,
    isGenerator: Boolean,
    isAsync: Boolean,
    start: Int,
    startLoc: Position?,
    errors: DestructuringErrors?,
    containsEsc: Boolean,
): Property {
    val key = name.key
    if ((isGenerator || isAsync) && type == Token.COLON) unexpected()
    if (eat(Token.COLON)) {
        val value = if (isPattern) parseMaybeDefault(this.start, this.startLoc) else parseMaybeAssign(ForInit.NO, errors)
        return Property("init", method = false, shorthand = false, name.computed, key, value)
    }
    if (ecmaVersion >= 6 && type == Token.PAREN_L) {
        if (isPattern) unexpected()
        return Property("init", method = true, shorthand = false, name.computed, key, parseMethod(isGenerator, isAsync))
    }
    val isAccessor = !isPattern && !containsEsc && ecmaVersion >= 5 && !name.computed && key is Identifier &&
        (key.name == "get" || key.name == "set") && type != Token.COMMA && type != Token.BRACE_R && type != Token.EQ
    if (isAccessor) {
        if (isGenerator || isAsync) unexpected()
        return parseGetterSetter(key.name)
    }
    if (ecmaVersion >= 6 && !name.computed && key is Identifier) {
        if (isGenerator || isAsync) unexpected()
        checkUnreserved(key)
        if (key.name == "await" && awaitIdentPos == 0) awaitIdentPos = start
        val value = if (isPattern) {
            parseMaybeDefault(start, startLoc, key)
        } else if (type == Token.EQ && errors != null) {
            if (errors.shorthandAssign < 0) errors.shorthandAssign = this.start
            parseMaybeDefault(start, startLoc, key)
        } else {
            key
        }
        return Property("init", method = false, shorthand = true, computed = false, key, value)
    }
    unexpected()
}

private fun Parser.parseGetterSetter(kind: String): Property {
    val name = parsePropertyName()
    val value = parseMethod(isGenerator = false, isAsync = false)
    checkAccessorParams(kind, value)
    return Property(kind, method = false, shorthand = false, name.computed, name.key, value)
}

fun Parser.parsePropertyName(): PropertyKey {
    if (ecmaVersion >= 6 && eat(Token.BRACKET_L)) {
        val key = parseMaybeAssign()
        expect(Token.BRACKET_R)
        return PropertyKey(key, true)
    }
    return PropertyKey(if (type == Token.NUM || type == Token.STRING) parseLiteral() else parseIdent(), false)
}
