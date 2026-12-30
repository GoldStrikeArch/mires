// Entry of the Kotlin/JS port: the seeded program of libraries/prosemirror/program.mjs. The input is
// read in place through an external interface. `run` is a native ES module export through @JsExport.

import prosemirror.*

external interface Input {
    val seed: Int
    val salt: Int
    val blocks: Int
    val edits: Int
    val undo: Int
    val rounds: Int
    val burst: Int
    val expressions: Array<String>
    val probe: Boolean
    val detail: Boolean
}

private fun jsObject(vararg fields: Pair<String, Any?>): Any = kotlin.js.json(*fields)

private fun toJs(json: Json): Any? = when (json) {
    is JsonNull -> null
    is JsonBoolean -> json.value
    is JsonNumber -> json.value
    is JsonString -> json.value
    is JsonArray -> Array(json.items.size) { toJs(json.items[it]) }
    is JsonObject -> jsObject(*json.fields.map { (name, value) -> name to toJs(value) }.toTypedArray())
}

private fun stepsToJs(steps: List<Step>): Array<Any?> = Array(steps.size) { toJs(steps[it].toJson()) }

private fun describe(doc: Node): Array<Any?> {
    doc.check()
    val size = doc.content.size
    return arrayOf(size, doc.childCount, hashNode(0, doc), hashString(0, doc.textBetween(0, size, "\n", "\ufffc")))
}

private fun difference(a: Node, b: Node): Array<Int>? {
    val start = a.content.findDiffStart(b.content) ?: return null
    val end = a.content.findDiffEnd(b.content)!!
    return arrayOf(start, end.a, end.b)
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Any {
    val schema = Schema(nodeSpecs, markSpecs)
    val random = Mulberry32(input.seed)
    val content = Content(schema, random, Mulberry32(input.seed + input.salt))
    val editing = Editing(random, Commands(content), input.detail)

    val expressions = input.expressions.map { source -> message { ContentMatch.parse(source, schema.nodes) } }
    val start = content.document(input.blocks)
    val phases = mutableListOf(describe(start))
    val probes = if (input.probe) probe(content, start) else emptyList()

    val author = Author(start)
    repeat(input.edits) { editing.edit(author) }
    val edited = author.doc
    phases.add(describe(edited))
    val saved = Node.fromJson(schema, edited.toJson())

    val tr = Transform(edited)
    val undone = replay(tr, author.done, input.undo, Entry::inverted)
    val middle = tr.doc
    phases.add(describe(middle))
    replay(tr, undone, undone.size, Entry::step)

    var shared = tr.doc
    val rounds = List(input.rounds) {
        collaborate(schema, editing, shared, input.burst).also { shared = it.doc }
    }
    val history = compress(author.log.map { it.step })

    val fields = mutableListOf(
        "expressions" to expressions.toTypedArray(),
        "probes" to probes.toTypedArray(),
        "phases" to phases.toTypedArray(),
        "operations" to editing.tallies.map { arrayOf(it.applied, it.idle, it.rejected) }.toTypedArray(),
        "steps" to arrayOf(author.log.size, history.size, author.done.size, undone.size),
        "differences" to arrayOf(difference(start, edited), difference(edited, middle), difference(edited, shared)),
        "restored" to arrayOf(saved.eq(edited), tr.doc.eq(edited)),
        "rounds" to rounds.map {
            arrayOf(it.first, it.sent, it.second, it.rebased.size, it.cursor, *describe(it.doc), it.equal)
        }.toTypedArray(),
        "hash" to editing.hash,
    )
    if (input.detail) {
        fields += "detail" to jsObject(
            "start" to toJs(start.toJson()),
            "steps" to stepsToJs(history),
            "rejections" to editing.rejections.toTypedArray(),
            "edited" to toJs(edited.toJson()),
            "middle" to middle.toString(),
            "rebased" to rounds.map { stepsToJs(it.rebased) }.toTypedArray(),
            "shared" to toJs(shared.toJson()),
        )
    }
    return jsObject(*fields.toTypedArray())
}
