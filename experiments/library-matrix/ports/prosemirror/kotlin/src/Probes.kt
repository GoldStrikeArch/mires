import prosemirror.*

/** The value as text, or the message of the exception that it ends with. */
fun message(run: () -> Any): String = try {
    run().toString()
} catch (error: ProseMirrorException) {
    error.message
}

private fun text(value: String) = JsonString(value)

private fun node(type: String, vararg fields: Pair<String, Json>) = jsonObjectOf("type" to text(type), *fields)

private fun step(type: String, vararg fields: Pair<String, Json>) = jsonObjectOf("stepType" to text(type), *fields)

/** Invalid calls, slices and JSON. */
fun probe(content: Content, doc: Node): List<String> {
    val schema = content.schema
    val size = doc.content.size
    val p = schema.node("paragraph", content = Fragment.from(schema.text("a\"b\n😀")))
    val deep = Slice(Fragment.from(schema.node("blockquote", content = Fragment.from(p))), 2, 2)
    val em = listOf(content.em)
    return listOf<() -> Any>(
        { schema.node("nope") },
        { schema.text("") },
        { schema.text.create() },
        { content.image.create() },
        { content.image.create(mapOf("src" to JsonNumber(5))) },
        { content.image.create(mapOf("src" to text("/"), "alt" to JsonBoolean(false))) },
        { schema.marks.getValue("comment").create(emptyMap()).type.name },
        { schema.node("paragraph", content = Fragment.from(p)) },
        { schema.node("code_block", content = Fragment.from(listOf(schema.text("x", em), schema.text("y")))) },
        { doc.resolve(size + 1) },
        { doc.resolve(size) },
        { doc.resolve(0).before() },
        { doc.resolve(0).after() },
        { doc.nodeAt(size + 3)!! },
        { doc.replace(0, 0, deep) },
        { doc.replace(0, 0, Slice(Fragment.from(p), 0, 1)) },
        { deep },
        { deep.eq(Slice.fromJson(schema, deep.toJson())) },
        { Slice.maxOpen(deep.content) },
        { Transform(doc).apply { setBlockType(0, size, content.blockquote) }.doc },
        { Transform(doc).apply { setNodeMarkup(0, content.table) }.doc },
        { Transform(doc).step(ReplaceStep(0, size, Slice.empty)).doc },
        { Node.fromJson(schema, JsonNull) },
        { Node.fromJson(schema, node("text")) },
        { Node.fromJson(schema, node("nope")) },
        { Node.fromJson(schema, node("paragraph", "content" to text("x"))) },
        { Node.fromJson(schema, node("paragraph", "marks" to text("x"))) },
        { Node.fromJson(schema, node("text", "text" to text("x"), "marks" to JsonArray(listOf(node("nope"))))) },
        { Node.fromJson(schema, node("heading", "attrs" to jsonObjectOf("level" to text("1")))) },
        {
            val attrs = jsonObjectOf("level" to JsonNumber(4))
            val inner = JsonArray(listOf(node("text", "text" to text("x"))))
            Node.fromJson(schema, node("heading", "attrs" to attrs, "content" to inner))
        },
        { Step.fromJson(schema, jsonObjectOf()) },
        { Step.fromJson(schema, step("nope")) },
        { Step.fromJson(schema, step("replace", "from" to text("1"), "to" to JsonNumber(2))) },
        { Step.fromJson(schema, step("replaceAround", "from" to JsonNumber(1), "to" to JsonNumber(2))) },
        { Step.fromJson(schema, step("addMark", "from" to JsonNumber(1))) },
        { Step.fromJson(schema, step("attr", "pos" to JsonNumber(1))) },
        { Step.fromJson(schema, step("markSet", "steps" to JsonArray(listOf(step("attr"))))) },
    ).map(::message)
}
