// Import and export declarations.

package acorn

/** The name of an `import` or `export` specifier, or of an attribute. */
private fun specifierName(node: Node): String = when (node) {
    is Identifier -> node.name
    is Literal -> (node.value as StringValue).value
    else -> error("a specifier is an identifier or a string")
}

// Exports

fun Parser.parseExport(start: Int, startLoc: Position?, exports: MutableSet<String>): Node {
    next()
    if (eat(Token.STAR)) return parseExportAllDeclaration(start, startLoc, exports)
    if (eat(Token.DEFAULT)) {
        checkExport(exports, "default", lastTokStart)
        return finishNode(ExportDefaultDeclaration(parseExportDefaultDeclaration()), start, startLoc)
    }
    if (shouldParseExportStatement()) {
        val declaration = parseStatement(StatementContext.BLOCK)
        when (declaration) {
            is VariableDeclaration -> declaration.declarations.forEach { checkPatternExport(exports, it.id) }
            is FunctionDeclaration -> declaration.id?.let { checkExport(exports, it.name, it.start) }
            is ClassDeclaration -> declaration.id?.let { checkExport(exports, it.name, it.start) }
            else -> {}
        }
        return finishNode(ExportNamedDeclaration(declaration, emptyList(), null, emptyList()), start, startLoc)
    }
    val specifiers = parseBracedList { parseExportSpecifier(exports) }
    var source: Node? = null
    var attributes = emptyList<Node>()
    if (eatContextual("from")) {
        source = parseModuleSource()
        if (ecmaVersion >= 16) attributes = parseWithClause()
    } else {
        for (specifier in specifiers) {
            val local = specifier.local
            if (local !is Identifier) {
                raise(local.start, "A string literal cannot be used as an exported binding without `from`.")
            }
            checkUnreserved(local)
            checkLocalExport(local)
        }
    }
    semicolon()
    return finishNode(ExportNamedDeclaration(null, specifiers, source, attributes), start, startLoc)
}

private fun Parser.parseExportAllDeclaration(start: Int, startLoc: Position?, exports: MutableSet<String>): Node {
    var exported: Node? = null
    if (ecmaVersion >= 11 && eatContextual("as")) {
        exported = parseModuleExportName()
        checkExport(exports, specifierName(exported), lastTokStart)
    }
    expectContextual("from")
    val source = parseModuleSource()
    val attributes = if (ecmaVersion >= 16) parseWithClause() else emptyList()
    semicolon()
    return finishNode(ExportAllDeclaration(exported, source, attributes), start, startLoc)
}

private fun Parser.parseModuleSource(): Node = if (type == Token.STRING) parseLiteral() else unexpected()

private fun Parser.shouldParseExportStatement(): Boolean =
    type == Token.VAR || type == Token.CONST || type == Token.CLASS || type == Token.FUNCTION || isLet() || isAsyncFunction()

private fun Parser.parseExportDefaultDeclaration(): Node {
    val start = start
    val startLoc = startLoc
    val isAsync = isAsyncFunction()
    if (type == Token.FUNCTION || isAsync) {
        next()
        if (isAsync) next()
        return parseFunction(start, startLoc, FunctionKind.EXPORT_DEFAULT, isAsync)
    }
    if (type == Token.CLASS) return parseClassDeclaration(start, startLoc, nullableId = true)
    val declaration = parseMaybeAssign()
    semicolon()
    return declaration
}

private fun Parser.checkExport(exports: MutableSet<String>, name: String, pos: Int) {
    if (name in exports) raise(pos, "Duplicate export '$name'")
    exports.add(name)
}

private fun Parser.checkPatternExport(exports: MutableSet<String>, pattern: Node?) {
    when (pattern) {
        is Identifier -> checkExport(exports, pattern.name, pattern.start)
        is ObjectPattern -> pattern.properties.forEach { checkPatternExport(exports, it) }
        is ArrayPattern -> pattern.elements.forEach { checkPatternExport(exports, it) }
        is Property -> checkPatternExport(exports, pattern.value)
        is AssignmentPattern -> checkPatternExport(exports, pattern.left)
        is RestElement -> checkPatternExport(exports, pattern.argument)
        else -> {}
    }
}

private fun Parser.parseExportSpecifier(exports: MutableSet<String>): ExportSpecifier {
    val start = start
    val startLoc = startLoc
    val local = parseModuleExportName()
    val exported = if (eatContextual("as")) parseModuleExportName() else local
    checkExport(exports, specifierName(exported), exported.start)
    return finishNode(ExportSpecifier(local, exported), start, startLoc)
}

/** Parses `{ item, item }` with an optional trailing comma. */
private inline fun <T : Node> Parser.parseBracedList(parseItem: () -> T): List<T> {
    val nodes = mutableListOf<T>()
    expect(Token.BRACE_L)
    while (!eat(Token.BRACE_R)) {
        if (nodes.isNotEmpty()) {
            expect(Token.COMMA)
            if (afterTrailingComma(Token.BRACE_R)) break
        }
        nodes.add(parseItem())
    }
    return nodes
}

// Imports

fun Parser.parseImport(start: Int, startLoc: Position?): Node {
    next()
    var specifiers = emptyList<Node>()
    if (type != Token.STRING) {
        specifiers = parseImportSpecifiers()
        expectContextual("from")
    }
    val source = parseModuleSource()
    val attributes = if (ecmaVersion >= 16) parseWithClause() else emptyList()
    semicolon()
    return finishNode(ImportDeclaration(specifiers, source, attributes), start, startLoc)
}

private fun Parser.parseImportSpecifiers(): List<Node> {
    val nodes = mutableListOf<Node>()
    if (type == Token.NAME) {
        nodes.add(parseImportDefaultSpecifier())
        if (!eat(Token.COMMA)) return nodes
    }
    if (type == Token.STAR) {
        nodes.add(parseImportNamespaceSpecifier())
        return nodes
    }
    nodes.addAll(parseBracedList { parseImportSpecifier() })
    return nodes
}

private fun Parser.parseImportDefaultSpecifier(): Node {
    val start = start
    val startLoc = startLoc
    val local = parseIdent(liberal = false)
    checkLValSimple(local, Binding.LEXICAL)
    return finishNode(ImportDefaultSpecifier(local), start, startLoc)
}

private fun Parser.parseImportNamespaceSpecifier(): Node {
    val start = start
    val startLoc = startLoc
    next()
    expectContextual("as")
    val local = parseIdent(liberal = false)
    checkLValSimple(local, Binding.LEXICAL)
    return finishNode(ImportNamespaceSpecifier(local), start, startLoc)
}

private fun Parser.parseImportSpecifier(): Node {
    val start = start
    val startLoc = startLoc
    val imported = parseModuleExportName()
    var local = imported
    if (eatContextual("as")) local = parseIdent(liberal = false) else checkUnreserved(imported)
    checkLValSimple(local, Binding.LEXICAL)
    return finishNode(ImportSpecifier(imported, local), start, startLoc)
}

/** Parses `with { type: "json" }`, if it is there. */
private fun Parser.parseWithClause(): List<Node> {
    if (!eat(Token.WITH)) return emptyList()
    val attributeKeys = mutableSetOf<String>()
    return parseBracedList {
        val attribute = parseImportAttribute()
        val name = specifierName(attribute.key)
        if (!attributeKeys.add(name)) raise(attribute.key.start, "Duplicate attribute key '$name'")
        attribute
    }
}

private fun Parser.parseImportAttribute(): ImportAttribute {
    val start = start
    val startLoc = startLoc
    val key = if (type == Token.STRING) parseLiteral() else parseIdent()
    expect(Token.COLON)
    val value = parseModuleSource()
    return finishNode(ImportAttribute(key, value), start, startLoc)
}

private val loneSurrogate = Regex("[\\uD800-\\uDFFF]")

private fun Parser.parseModuleExportName(): Node {
    if (ecmaVersion < 13 || type != Token.STRING) return parseIdent()
    val literal = parseLiteral()
    // The pattern takes a surrogate pair for one character.
    if (loneSurrogate.containsMatchIn(specifierName(literal))) {
        raise(literal.start, "An export name cannot include a lone surrogate.")
    }
    return literal
}
