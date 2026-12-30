// The ESTree JSON of the `detail` cases.

package acorn

class Tree private constructor(private val json: JsObject) : Sink {
    companion object {
        fun of(node: Node?): JsObject? {
            if (node == null) return null
            val json = JsObject()
            json["type"] = node.type.name
            span(json, node.start, node.end, node.loc, node.range)
            node.fields(Tree(json))
            return json
        }

        fun of(comment: Comment): JsObject {
            val json = JsObject()
            json["type"] = if (comment.isBlock) "Block" else "Line"
            span(json, comment.start, comment.end, comment.loc, comment.range)
            json["value"] = comment.text
            return json
        }

        private fun span(json: JsObject, start: Int, end: Int, loc: SourceLocation?, range: Range?) {
            json["start"] = start
            json["end"] = end
            if (loc != null) {
                json["loc"] = JsObject().also {
                    it["start"] = position(loc.start)
                    it["end"] = position(loc.end)
                }
            }
            if (range != null) json["range"] = arrayOf(range.start, range.end)
        }

        private fun position(position: Position): JsObject {
            val json = JsObject()
            json["line"] = position.line
            json["column"] = position.column
            return json
        }
    }

    override fun text(name: String, text: String) {
        json[name] = text
    }

    override fun optionalText(name: String, text: String?) {
        json[name] = text
    }

    override fun flag(name: String, value: Boolean) {
        json[name] = value
    }

    override fun child(name: String, node: Node?) {
        json[name] = of(node)
    }

    override fun list(name: String, nodes: List<Node?>) {
        json[name] = Array(nodes.size) { of(nodes[it]) }
    }

    override fun value(value: LiteralValue) {
        when (value) {
            is NullValue -> json["value"] = null
            is BooleanValue -> json["value"] = value.value
            is NumberValue -> json["value"] = value.value
            is StringValue -> json["value"] = value.value
            is BigIntValue -> {
                json["value"] = null
                json["bigint"] = value.digits
            }
            is RegExpValue -> {
                json["value"] = if (value.isValid) JsObject() else null
                json["regex"] = JsObject().also {
                    it["pattern"] = value.pattern
                    it["flags"] = value.flags
                }
            }
        }
    }
}
