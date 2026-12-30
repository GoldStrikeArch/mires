package prosemirror

class AttrStep(val pos: Int, val attr: String, val value: Json) : Step("attr") {
    override fun apply(doc: Node): StepResult {
        val node = doc.nodeAt(pos) ?: return StepResult.Failed("No node at attribute step's position")
        val updated = try {
            node.type.create(node.attrs + (attr to value), marks = node.marks)
        } catch (error: ValidationException) {
            return StepResult.Failed(error.message)
        }
        return replaceNode(doc, pos, updated)
    }

    override fun invert(doc: Node): Step = AttrStep(pos, attr, doc.nodeAt(pos)!!.attrs.getValue(attr))

    override fun map(mapping: Mappable): Step? {
        val result = mapping.mapResult(pos, 1)
        return if (result.deletedAfter) null else AttrStep(result.pos, attr, value)
    }

    override fun toJson() = json("pos" to JsonNumber(pos), "attr" to JsonString(attr), "value" to value)

    companion object {
        fun fromJson(json: JsonObject) = AttrStep(
            json.int("pos") ?: invalidStep("AttrStep"),
            json.string("attr") ?: invalidStep("AttrStep"),
            json["value"] ?: JsonNull,
        )
    }
}

/** Sets an attribute of the document node itself. */
class DocAttrStep(val attr: String, val value: Json) : Step("docAttr") {
    override fun apply(doc: Node): StepResult = try {
        StepResult.Applied(doc.type.create(doc.attrs + (attr to value), doc.content, doc.marks))
    } catch (error: ValidationException) {
        StepResult.Failed(error.message)
    }

    override fun invert(doc: Node): Step = DocAttrStep(attr, doc.attrs.getValue(attr))

    override fun map(mapping: Mappable): Step = this

    override fun toJson() = json("attr" to JsonString(attr), "value" to value)

    companion object {
        fun fromJson(json: JsonObject) =
            DocAttrStep(json.string("attr") ?: invalidStep("DocAttrStep"), json["value"] ?: JsonNull)
    }
}
