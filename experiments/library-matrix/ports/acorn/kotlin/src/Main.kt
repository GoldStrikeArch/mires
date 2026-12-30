// acorn 8.19.2's `parse`. Entry of the Kotlin/JS port: parses every source and walks its AST. `run`
// is a native ES module export through @JsExport.

import acorn.Digest
import acorn.JsObject
import acorn.Options
import acorn.Parser
import acorn.SyntaxError
import acorn.Tree
import acorn.set

external interface Input {
    val sources: Array<String>
    val sourceType: String
    val ecmaVersion: Int
    val locations: Boolean
    val ranges: Boolean
    val comments: Boolean
    val detail: Boolean
}

private fun parseSource(source: String, input: Input): JsObject {
    val options = Options(
        ecmaVersion = if (input.ecmaVersion >= 2015) input.ecmaVersion - 2009 else input.ecmaVersion,
        inModule = input.sourceType == "module",
        locations = input.locations,
        ranges = input.ranges,
        comments = input.comments,
    )
    val result = JsObject()
    val parser = Parser(options, source)
    val program = try {
        parser.parse()
    } catch (error: SyntaxError) {
        result["ok"] = false
        result["message"] = error.message
        result["pos"] = error.pos
        result["line"] = error.loc.line
        result["column"] = error.loc.column
        result["raisedAt"] = error.raisedAt
        return result
    }
    val digest = Digest()
    digest.node(program)
    parser.comments.forEach(digest::comment)
    val types = JsObject()
    for ((type, count) in digest.types()) types[type.name] = count
    result["ok"] = true
    result["nodes"] = digest.nodes
    result["types"] = types
    result["comments"] = parser.comments.size
    result["hash"] = digest.hash
    if (input.detail) {
        result["tree"] = Tree.of(program)
        result["commentList"] = parser.comments.map(Tree::of).toTypedArray()
    }
    return result
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): JsObject {
    val result = JsObject()
    result["files"] = input.sources.map { parseSource(it, input) }.toTypedArray()
    return result
}
