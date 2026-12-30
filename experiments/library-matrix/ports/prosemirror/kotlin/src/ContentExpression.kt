package prosemirror

/** A parsed content expression. */
sealed interface Expression {
    class Choice(val options: List<Expression>) : Expression
    class Sequence(val parts: List<Expression>) : Expression
    class Plus(val inner: Expression) : Expression
    class Star(val inner: Expression) : Expression
    class Optional(val inner: Expression) : Expression

    /** `max` is null for an open range. */
    class Range(val min: Int, val max: Int?, val inner: Expression) : Expression
    class Name(val type: NodeType) : Expression
}

class TokenStream(private val source: String, val nodeTypes: Map<String, NodeType>) {
    /** Whether the names so far are inline nodes. */
    var inline: Boolean? = null
    private var pos = 0
    private val tokens = TOKEN.findAll(source).map { it.value }.toList()

    val next: String? get() = tokens.getOrNull(pos)

    fun advance() {
        pos++
    }

    fun eat(token: String): Boolean {
        val found = next == token
        if (found) pos++
        return found
    }

    fun fail(message: String): Nothing = throw ProseMirrorException("$message (in content expression '$source')")

    private companion object {
        val TOKEN = Regex("\\w+|[^\\w\\s]")
    }
}

fun parseExpression(stream: TokenStream): Expression {
    val options = mutableListOf<Expression>()
    do options.add(parseSequence(stream)) while (stream.eat("|"))
    return options.singleOrNull() ?: Expression.Choice(options)
}

private fun parseSequence(stream: TokenStream): Expression {
    val parts = mutableListOf<Expression>()
    do parts.add(parseSubscript(stream)) while (stream.next.let { it != null && it != ")" && it != "|" })
    return parts.singleOrNull() ?: Expression.Sequence(parts)
}

private fun parseSubscript(stream: TokenStream): Expression {
    var expression = parseAtom(stream)
    while (true) {
        expression = when {
            stream.eat("+") -> Expression.Plus(expression)
            stream.eat("*") -> Expression.Star(expression)
            stream.eat("?") -> Expression.Optional(expression)
            stream.eat("{") -> parseRange(stream, expression)
            else -> return expression
        }
    }
}

private fun parseNumber(stream: TokenStream): Int {
    val number = stream.next?.toIntOrNull() ?: stream.fail("Expected number, got '${stream.next}'")
    stream.advance()
    return number
}

private fun parseRange(stream: TokenStream, inner: Expression): Expression {
    val min = parseNumber(stream)
    var max: Int? = min
    if (stream.eat(",")) max = if (stream.next != "}") parseNumber(stream) else null
    if (!stream.eat("}")) stream.fail("Unclosed braced range")
    return Expression.Range(min, max, inner)
}

private fun resolveName(stream: TokenStream, name: String): List<NodeType> {
    stream.nodeTypes[name]?.let { return listOf(it) }
    val types = stream.nodeTypes.values.filter { it.isInGroup(name) }
    if (types.isEmpty()) stream.fail("No node type or group '$name' found")
    return types
}

private fun parseAtom(stream: TokenStream): Expression {
    if (stream.eat("(")) {
        val expression = parseExpression(stream)
        if (!stream.eat(")")) stream.fail("Missing closing paren")
        return expression
    }
    val name = stream.next
    if (name == null || !name.all { it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it == '_' }) {
        stream.fail("Unexpected token '$name'")
    }
    val options = resolveName(stream, name).map { type ->
        if (stream.inline == null) stream.inline = type.isInline
        else if (stream.inline != type.isInline) stream.fail("Mixing inline and block content")
        Expression.Name(type)
    }
    stream.advance()
    return options.singleOrNull() ?: Expression.Choice(options)
}
