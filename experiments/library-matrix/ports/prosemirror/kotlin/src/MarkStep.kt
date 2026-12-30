package prosemirror

import kotlin.math.max
import kotlin.math.min

private fun mapFragment(fragment: Fragment, parent: Node, change: (child: Node, parent: Node) -> Node): Fragment =
    Fragment.from(
        fragment.content.map { node ->
            val child = if (node.content.size > 0) node.copy(mapFragment(node.content, node, change)) else node
            if (child.isInline) change(child, parent) else child
        },
    )

/** A step that changes one mark on the inline content of a range. */
sealed class InlineMarkStep(id: String, val from: Int, val to: Int, val mark: Mark) : Step(id) {
    abstract fun withRange(from: Int, to: Int): InlineMarkStep

    override fun map(mapping: Mappable): Step? {
        val start = mapping.map(from, 1)
        val end = mapping.map(to, -1)
        return if (start >= end) null else withRange(start, end)
    }

    override fun merge(other: Step): Step? =
        if (other is InlineMarkStep && other.id == id && other.mark.eq(mark) && from <= other.to && to >= other.from) {
            withRange(min(from, other.from), max(to, other.to))
        } else {
            null
        }

    override fun toJson() = json("mark" to mark.toJson(), "from" to JsonNumber(from), "to" to JsonNumber(to))
}

class AddMarkStep(from: Int, to: Int, mark: Mark) : InlineMarkStep("addMark", from, to, mark) {
    override fun withRange(from: Int, to: Int) = AddMarkStep(from, to, mark)

    override fun apply(doc: Node): StepResult {
        val oldSlice = doc.slice(from, to)
        val start = doc.resolve(from)
        val parent = start.node(start.sharedDepth(to))
        val content = mapFragment(oldSlice.content, parent) { node, around ->
            if (!node.isAtom || !around.type.allowsMarkType(mark.type)) node else node.mark(mark.addToSet(node.marks))
        }
        return StepResult.fromReplace(doc, from, to, Slice(content, oldSlice.openStart, oldSlice.openEnd))
    }

    override fun invert(doc: Node): Step {
        val steps = mutableListOf<InlineMarkStep>()
        doc.nodesBetween(from, to) { node, pos, _, _ ->
            if (node.isInline && node.isAtom) {
                val added = mark.addToSet(node.marks)
                if (!Mark.sameSet(added, node.marks)) {
                    val start = max(from, pos)
                    val end = min(to, pos + node.nodeSize)
                    steps.push(RemoveMarkStep(start, end, mark))
                    for (old in node.marks) if (!old.isInSet(added)) steps.push(AddMarkStep(start, end, old))
                }
            }
            true
        }
        return steps.singleOrNull() ?: MarkSetStep(steps)
    }

    companion object {
        fun fromJson(schema: Schema, json: JsonObject) = AddMarkStep(
            json.int("from") ?: invalidStep("AddMarkStep"),
            json.int("to") ?: invalidStep("AddMarkStep"),
            Mark.fromJson(schema, json["mark"]),
        )
    }
}

class RemoveMarkStep(from: Int, to: Int, mark: Mark) : InlineMarkStep("removeMark", from, to, mark) {
    override fun withRange(from: Int, to: Int) = RemoveMarkStep(from, to, mark)

    override fun apply(doc: Node): StepResult {
        val oldSlice = doc.slice(from, to)
        val content = mapFragment(oldSlice.content, doc) { node, _ -> node.mark(mark.removeFromSet(node.marks)) }
        return StepResult.fromReplace(doc, from, to, Slice(content, oldSlice.openStart, oldSlice.openEnd))
    }

    override fun invert(doc: Node): Step {
        val steps = mutableListOf<InlineMarkStep>()
        doc.nodesBetween(from, to) { node, pos, _, _ ->
            if (node.isInline && node.isAtom && mark.isInSet(node.marks)) {
                steps.push(AddMarkStep(max(from, pos), min(to, pos + node.nodeSize), mark))
            }
            true
        }
        return steps.singleOrNull() ?: MarkSetStep(steps)
    }

    companion object {
        fun fromJson(schema: Schema, json: JsonObject) = RemoveMarkStep(
            json.int("from") ?: invalidStep("RemoveMarkStep"),
            json.int("to") ?: invalidStep("RemoveMarkStep"),
            Mark.fromJson(schema, json["mark"]),
        )
    }
}

/** Adds a step, or extends the last one when that is of the same kind and ends where this one starts. */
fun MutableList<InlineMarkStep>.push(step: InlineMarkStep) {
    val last = lastOrNull()
    if (last != null && last.id == step.id && last.to == step.from && last.mark.eq(step.mark)) {
        this[lastIndex] = step.withRange(last.from, step.to)
    } else {
        add(step)
    }
}

/** Several mark steps that are applied as one. None of them moves a position. */
class MarkSetStep(val steps: List<InlineMarkStep>) : Step("markSet") {
    override fun apply(doc: Node): StepResult {
        var current = doc
        for (step in steps) {
            when (val result = step.apply(current)) {
                is StepResult.Applied -> current = result.doc
                is StepResult.Failed -> return result
            }
        }
        return StepResult.Applied(current)
    }

    override fun invert(doc: Node): Step = MarkSetStep(
        steps.flatMap { step ->
            when (val inverted = step.invert(doc)) {
                is MarkSetStep -> inverted.steps
                is InlineMarkStep -> listOf(inverted)
                else -> error("A mark step inverts to mark steps")
            }
        },
    )

    override fun map(mapping: Mappable): Step? =
        steps.mapNotNull { it.map(mapping) as InlineMarkStep? }.takeIf { it.isNotEmpty() }?.let(::MarkSetStep)

    override fun toJson() = json("steps" to JsonArray(steps.map { it.toJson() }))

    companion object {
        fun fromJson(schema: Schema, json: JsonObject): Step {
            val items = (json["steps"] as? JsonArray)?.items
            val ids = items?.map { (it as? JsonObject)?.string("stepType") }
            if (items == null || ids!!.any { it != "addMark" && it != "removeMark" }) {
                throw ProseMirrorException("Invalid JSON for MarkSetStep")
            }
            return MarkSetStep(items.map { Step.fromJson(schema, it) as InlineMarkStep })
        }
    }
}

/** Replaces the node at `pos` by `updated` without content; the content stays as the open end of the slice. */
internal fun replaceNode(doc: Node, pos: Int, updated: Node): StepResult =
    StepResult.fromReplace(doc, pos, pos + 1, Slice(Fragment.from(updated), 0, if (updated.isLeaf) 0 else 1))

class AddNodeMarkStep(val pos: Int, val mark: Mark) : Step("addNodeMark") {
    override fun apply(doc: Node): StepResult {
        val node = doc.nodeAt(pos) ?: return StepResult.Failed("No node at mark step's position")
        return replaceNode(doc, pos, node.type.create(node.attrs, marks = mark.addToSet(node.marks)))
    }

    override fun invert(doc: Node): Step {
        val node = doc.nodeAt(pos)
        if (node != null) {
            val newSet = mark.addToSet(node.marks)
            if (newSet.size == node.marks.size) {
                return AddNodeMarkStep(pos, node.marks.find { !it.isInSet(newSet) } ?: mark)
            }
        }
        return RemoveNodeMarkStep(pos, mark)
    }

    override fun map(mapping: Mappable): Step? {
        val result = mapping.mapResult(pos, 1)
        return if (result.deletedAfter) null else AddNodeMarkStep(result.pos, mark)
    }

    override fun toJson() = json("pos" to JsonNumber(pos), "mark" to mark.toJson())

    companion object {
        fun fromJson(schema: Schema, json: JsonObject) =
            AddNodeMarkStep(json.int("pos") ?: invalidStep("AddNodeMarkStep"), Mark.fromJson(schema, json["mark"]))
    }
}

class RemoveNodeMarkStep(val pos: Int, val mark: Mark) : Step("removeNodeMark") {
    override fun apply(doc: Node): StepResult {
        val node = doc.nodeAt(pos) ?: return StepResult.Failed("No node at mark step's position")
        return replaceNode(doc, pos, node.type.create(node.attrs, marks = mark.removeFromSet(node.marks)))
    }

    override fun invert(doc: Node): Step {
        val node = doc.nodeAt(pos)
        return if (node == null || !mark.isInSet(node.marks)) this else AddNodeMarkStep(pos, mark)
    }

    override fun map(mapping: Mappable): Step? {
        val result = mapping.mapResult(pos, 1)
        return if (result.deletedAfter) null else RemoveNodeMarkStep(result.pos, mark)
    }

    override fun toJson() = json("pos" to JsonNumber(pos), "mark" to mark.toJson())

    companion object {
        fun fromJson(schema: Schema, json: JsonObject) =
            RemoveNodeMarkStep(json.int("pos") ?: invalidStep("RemoveNodeMarkStep"), Mark.fromJson(schema, json["mark"]))
    }
}
