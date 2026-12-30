package prosemirror

sealed interface StepResult {
    class Applied(val doc: Node) : StepResult
    class Failed(val message: String) : StepResult

    companion object {
        fun fromReplace(doc: Node, from: Int, to: Int, slice: Slice): StepResult = try {
            Applied(doc.replace(from, to, slice))
        } catch (error: ReplaceException) {
            Failed(error.message)
        }
    }
}

/** An atomic change of a document that can be inverted, mapped through other changes and serialized. */
sealed class Step(val id: String) {
    abstract fun apply(doc: Node): StepResult

    open fun getMap(): StepMap = StepMap.empty

    /** The step that undoes this one; `doc` is the document before it. */
    abstract fun invert(doc: Node): Step

    /** The step with its positions mapped, or null if its content was deleted. */
    abstract fun map(mapping: Mappable): Step?

    /** One step with the effect of this one and `other` after it, where that is simple. */
    open fun merge(other: Step): Step? = null

    abstract fun toJson(): Json

    protected fun json(vararg fields: Pair<String, Json?>): Json {
        val json = linkedMapOf<String, Json>("stepType" to JsonString(id))
        for ((name, value) in fields) if (value != null) json[name] = value
        return JsonObject(json)
    }

    companion object {
        private val decoders: Map<String, (Schema, JsonObject) -> Step> = mapOf(
            "replace" to ReplaceStep.Companion::fromJson,
            "replaceAround" to ReplaceAroundStep.Companion::fromJson,
            "addMark" to AddMarkStep.Companion::fromJson,
            "removeMark" to RemoveMarkStep.Companion::fromJson,
            "markSet" to MarkSetStep.Companion::fromJson,
            "addNodeMark" to AddNodeMarkStep.Companion::fromJson,
            "removeNodeMark" to RemoveNodeMarkStep.Companion::fromJson,
            "attr" to { _, json -> AttrStep.fromJson(json) },
            "docAttr" to { _, json -> DocAttrStep.fromJson(json) },
        )

        fun fromJson(schema: Schema, json: Json?): Step {
            val id = (json as? JsonObject)?.string("stepType")
                ?: throw ProseMirrorException("Invalid input for Step.fromJSON")
            val decode = decoders[id] ?: throw ProseMirrorException("No step type $id defined")
            return decode(schema, json)
        }
    }
}

internal fun invalidStep(name: String): Nothing = throw ProseMirrorException("Invalid input for $name.fromJSON")
