// Class declarations and expressions, and private names.

package acorn

private class ClassTail(val superClass: Node?, val body: ClassBody)

fun Parser.parseClassDeclaration(start: Int, startLoc: Position?, nullableId: Boolean): ClassDeclaration {
    next()
    val oldStrict = strict
    strict = true
    var id: Identifier? = null
    if (type == Token.NAME) {
        id = parseIdent(liberal = false)
        checkLValSimple(id, Binding.LEXICAL)
    } else if (!nullableId) {
        unexpected()
    }
    val tail = parseClassTail(oldStrict)
    return finishNode(ClassDeclaration(id, tail.superClass, tail.body), start, startLoc)
}

fun Parser.parseClassExpression(start: Int, startLoc: Position?): ClassExpression {
    next()
    val oldStrict = strict
    strict = true
    var id: Identifier? = null
    if (type == Token.NAME) {
        id = parseIdent(liberal = false)
        checkLValSimple(id, Binding.OUTSIDE)
    }
    val tail = parseClassTail(oldStrict)
    return finishNode(ClassExpression(id, tail.superClass, tail.body), start, startLoc)
}

/** Parses a class after its name. */
private fun Parser.parseClassTail(oldStrict: Boolean): ClassTail {
    val superClass = if (eat(Token.EXTENDS)) parseExprSubscripts(null, ForInit.NO) else null
    privateNameStack.add(PrivateNames())
    val start = start
    val startLoc = startLoc
    val members = mutableListOf<Node>()
    var hadConstructor = false
    expect(Token.BRACE_L)
    while (type != Token.BRACE_R) {
        val element = parseClassElement(superClass != null) ?: continue
        members.add(element)
        if (element is MethodDefinition && element.kind == "constructor") {
            if (hadConstructor) raise(element.start, "Duplicate constructor in the same class")
            hadConstructor = true
        } else {
            declarePrivateName(element)
        }
    }
    strict = oldStrict
    next()
    val body = finishNode(ClassBody(members), start, startLoc)
    exitClassBody()
    return ClassTail(superClass, body)
}

private fun Parser.parseClassElement(constructorAllowsSuper: Boolean): Node? {
    if (eat(Token.SEMI)) return null
    val start = start
    val startLoc = startLoc
    // A modifier that no name follows is the name itself.
    var keyName = ""
    var isGenerator = false
    var isAsync = false
    var kind = "method"
    var isStatic = false
    if (eatContextual("static")) {
        if (ecmaVersion >= 13 && eat(Token.BRACE_L)) return parseClassStaticBlock(start, startLoc)
        if (isClassElementNameStart() || type == Token.STAR) isStatic = true else keyName = "static"
    }
    if (keyName.isEmpty() && ecmaVersion >= 8 && eatContextual("async")) {
        if ((isClassElementNameStart() || type == Token.STAR) && !canInsertSemicolon()) isAsync = true else keyName = "async"
    }
    if (keyName.isEmpty() && (ecmaVersion >= 9 || !isAsync) && eat(Token.STAR)) isGenerator = true
    if (keyName.isEmpty() && !isAsync && !isGenerator) {
        val lastValue = value
        if (eatContextual("get") || eatContextual("set")) {
            if (isClassElementNameStart()) kind = lastValue!! else keyName = lastValue!!
        }
    }
    val key = if (keyName.isEmpty()) {
        parseClassElementName()
    } else {
        // The name is the token just read.
        PropertyKey(finishNode(Identifier(keyName), lastTokStart, lastTokStartLoc), false)
    }
    if (ecmaVersion < 13 || type == Token.PAREN_L || kind != "method" || isGenerator || isAsync) {
        return parseClassMethod(start, startLoc, key, kind, isStatic, isGenerator, isAsync, constructorAllowsSuper)
    }
    return parseClassField(start, startLoc, key, isStatic)
}

private fun Parser.isClassElementNameStart(): Boolean =
    type == Token.NAME || type == Token.PRIVATE_ID || type == Token.NUM || type == Token.STRING || type == Token.BRACKET_L ||
        type.keyword != null

private fun Parser.parseClassElementName(): PropertyKey {
    if (type != Token.PRIVATE_ID) return parsePropertyName()
    if (value == "constructor") raise(start, "Classes can't have an element named '#constructor'")
    return PropertyKey(parsePrivateIdent(), false)
}

private fun Parser.parseClassMethod(
    start: Int,
    startLoc: Position?,
    name: PropertyKey,
    kind: String,
    isStatic: Boolean,
    isGenerator: Boolean,
    isAsync: Boolean,
    constructorAllowsSuper: Boolean,
): Node {
    val key = name.key
    val isConstructor = !isStatic && name.isNamed("constructor")
    if (isConstructor) {
        if (kind != "method") raise(key.start, "Constructor can't have get/set modifier")
        if (isGenerator) raise(key.start, "Constructor can't be a generator")
        if (isAsync) raise(key.start, "Constructor can't be an async method")
    } else if (isStatic && name.isNamed("prototype")) {
        raise(key.start, "Classes may not have a static property named prototype")
    }
    val value = parseMethod(isGenerator, isAsync, isConstructor && constructorAllowsSuper)
    checkAccessorParams(kind, value)
    val method = MethodDefinition(if (isConstructor) "constructor" else kind, isStatic, name.computed, key, value)
    return finishNode(method, start, startLoc)
}

/** Checks the parameters of a getter or setter. */
fun Parser.checkAccessorParams(kind: String, value: FunctionExpression) {
    val params = value.params
    if (kind == "get" && params.isNotEmpty()) raise(value.start, "getter should have no params")
    if (kind == "set" && params.size != 1) raise(value.start, "setter should have exactly one param")
    if (kind == "set" && params[0] is RestElement) raise(params[0].start, "Setter cannot use rest params")
}

private fun Parser.parseClassField(start: Int, startLoc: Position?, name: PropertyKey, isStatic: Boolean): Node {
    if (name.isNamed("constructor")) raise(name.key.start, "Classes can't have a field named 'constructor'")
    if (isStatic && name.isNamed("prototype")) raise(name.key.start, "Classes can't have a static field named 'prototype'")
    var value: Node? = null
    if (eat(Token.EQ)) {
        enterScope(SCOPE_CLASS_FIELD_INIT or SCOPE_SUPER)
        value = parseMaybeAssign()
        exitScope()
    }
    semicolon()
    return finishNode(PropertyDefinition(isStatic, name.computed, name.key, value), start, startLoc)
}

// Private names

private fun Parser.declarePrivateName(element: Node) {
    val key: Node
    val kind: PrivateElement
    when (element) {
        is MethodDefinition -> {
            key = element.key
            kind = when (element.kind) {
                "get" -> if (element.isStatic) PrivateElement.STATIC_GET else PrivateElement.GET
                "set" -> if (element.isStatic) PrivateElement.STATIC_SET else PrivateElement.SET
                else -> PrivateElement.OTHER
            }
        }
        is PropertyDefinition -> {
            key = element.key
            kind = PrivateElement.OTHER
        }
        else -> return
    }
    if (key !is PrivateIdentifier) return
    val declared = privateNameStack.last().declared
    val current = declared[key.name]
    declared[key.name] = when {
        current == null -> kind
        areAccessorPair(current, kind) -> PrivateElement.OTHER
        else -> raise(key.start, "Identifier '#${key.name}' has already been declared")
    }
}

private fun areAccessorPair(first: PrivateElement, second: PrivateElement): Boolean = when (first) {
    PrivateElement.GET -> second == PrivateElement.SET
    PrivateElement.SET -> second == PrivateElement.GET
    PrivateElement.STATIC_GET -> second == PrivateElement.STATIC_SET
    PrivateElement.STATIC_SET -> second == PrivateElement.STATIC_GET
    PrivateElement.OTHER -> false
}

private fun Parser.raiseUndeclared(id: PrivateIdentifier): Nothing =
    raise(id.start, "Private field '#${id.name}' must be declared in an enclosing class")

/** Passes the names this class did not declare on to the class around it. */
private fun Parser.exitClassBody() {
    val names = privateNameStack.removeAt(privateNameStack.size - 1)
    val parent = privateNameStack.lastOrNull()
    for (id in names.used) {
        if (id.name in names.declared) continue
        if (parent != null) parent.used.add(id) else raiseUndeclared(id)
    }
}

fun Parser.parsePrivateIdent(): PrivateIdentifier {
    val start = start
    val startLoc = startLoc
    if (type != Token.PRIVATE_ID) unexpected()
    val id = PrivateIdentifier(value!!)
    next()
    finishNode(id, start, startLoc)
    val names = privateNameStack.lastOrNull() ?: raiseUndeclared(id)
    names.used.add(id)
    return id
}
