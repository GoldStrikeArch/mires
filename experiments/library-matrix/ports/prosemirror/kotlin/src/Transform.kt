package prosemirror

import kotlin.math.max
import kotlin.math.min

data class PositionRange(val from: Int, val to: Int)

/** A document with the steps that made it from an earlier one. */
class Transform(doc: Node) {
    var doc: Node = doc
        private set
    val steps = mutableListOf<Step>()

    /** The documents before each step. */
    val docs = mutableListOf<Node>()
    val mapping = Mapping()

    val docChanged: Boolean get() = steps.isNotEmpty()

    /** Applies a step that must not fail. */
    fun step(step: Step): Transform {
        val result = maybeStep(step)
        if (result is StepResult.Failed) throw TransformException(result.message)
        return this
    }

    fun maybeStep(step: Step): StepResult {
        val result = step.apply(doc)
        if (result is StepResult.Applied) {
            docs.add(doc)
            steps.add(step)
            mapping.appendMap(step.getMap())
            doc = result.doc
        }
        return result
    }

    /** The smallest range of the current document that covers all changes. */
    fun changedRange(): PositionRange? {
        var from = 1_000_000_000
        var to = -1_000_000_000
        for ((i, map) in mapping.maps.withIndex()) {
            if (i > 0) {
                from = map.map(from, 1)
                to = map.map(to, -1)
            }
            map.forEach { _, _, start, end ->
                from = min(from, start)
                to = max(to, end)
            }
        }
        return if (from == 1_000_000_000) null else PositionRange(from, to)
    }

    fun replace(from: Int, to: Int, slice: Slice = Slice.empty): Transform {
        replaceStep(doc, from, to, slice)?.let { step(it) }
        return this
    }

    fun replaceWith(from: Int, to: Int, node: Node) = replace(from, to, Slice(Fragment.from(node), 0, 0))

    fun delete(from: Int, to: Int) = replace(from, to)

    fun insert(pos: Int, node: Node) = replaceWith(pos, pos, node)

    fun setNodeAttribute(pos: Int, attr: String, value: Json) = step(AttrStep(pos, attr, value))

    fun setDocAttribute(attr: String, value: Json) = step(DocAttrStep(attr, value))

    fun addNodeMark(pos: Int, mark: Mark) = step(AddNodeMarkStep(pos, mark))

    fun removeNodeMark(pos: Int, mark: Mark): Transform {
        if (mark.isInSet(nodeAt(pos).marks)) step(RemoveNodeMarkStep(pos, mark))
        return this
    }

    fun removeNodeMark(pos: Int, type: MarkType): Transform {
        val found = nodeAt(pos).marks.filter { it.type === type }
        for (mark in found.asReversed()) step(RemoveNodeMarkStep(pos, mark))
        return this
    }

    private fun nodeAt(pos: Int): Node = doc.nodeAt(pos) ?: throw ProseMirrorException("No node at position $pos")
}
