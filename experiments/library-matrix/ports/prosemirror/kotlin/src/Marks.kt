package prosemirror

import kotlin.math.max
import kotlin.math.min

fun Transform.addMark(from: Int, to: Int, mark: Mark) {
    val added = mutableListOf<InlineMarkStep>()
    doc.nodesBetween(from, to) { node, pos, parent, _ ->
        if (node.isInline && !mark.isInSet(node.marks) && parent!!.type.allowsMarkType(mark.type)) {
            added.push(AddMarkStep(max(pos, from), min(pos + node.nodeSize, to), mark))
        }
        true
    }
    added.forEach { step(it) }
}

fun Transform.removeMark(from: Int, to: Int, mark: Mark) =
    removeMarks(from, to) { marks -> if (mark.isInSet(marks)) listOf(mark) else emptyList() }

fun Transform.removeMark(from: Int, to: Int, type: MarkType) =
    removeMarks(from, to) { marks -> marks.filter { it.type === type } }

fun Transform.removeAllMarks(from: Int, to: Int) = removeMarks(from, to) { it }

private class Match(val style: Mark, val from: Int, var to: Int, var step: Int)

private fun Transform.removeMarks(from: Int, to: Int, select: (List<Mark>) -> List<Mark>) {
    val matched = mutableListOf<Match>()
    var step = 0
    doc.nodesBetween(from, to) { node, pos, _, _ ->
        if (node.isInline && node.isAtom) {
            step++
            val end = min(pos + node.nodeSize, to)
            for (style in select(node.marks)) {
                // A run of nodes with the same mark becomes one step.
                val found = matched.lastOrNull { it.step == step - 1 && style.eq(it.style) }
                if (found != null) {
                    found.to = end
                    found.step = step
                } else {
                    matched.add(Match(style, max(pos, from), end, step))
                }
            }
        }
        true
    }
    for (match in matched) step(RemoveMarkStep(match.from, match.to, match.style))
}

private val NEWLINE = Regex("\\r?\\n|\\r")

/** Removes what a node of `parentType` cannot hold from the node at `pos`. */
fun Transform.clearIncompatible(
    pos: Int, parentType: NodeType, start: ContentMatch = parentType.contentMatch, clearNewlines: Boolean = true,
) {
    var match = start
    val node = doc.nodeAt(pos)!!
    val replacements = mutableListOf<Step>()
    var current = pos + 1
    for (child in node.content.content) {
        val end = current + child.nodeSize
        val allowed = match.matchType(child.type)
        if (allowed == null) {
            replacements.add(ReplaceStep(current, end, Slice.empty))
        } else {
            match = allowed
            for (mark in child.marks) {
                if (!parentType.allowsMarkType(mark.type)) step(RemoveMarkStep(current, end, mark))
            }
            if (clearNewlines && child is TextNode && parentType.whitespace != Whitespace.PRE) {
                val newlines = NEWLINE.findAll(child.text).toList()
                if (newlines.isNotEmpty()) {
                    val space = parentType.schema.text(" ", parentType.allowedMarks(child.marks))
                    val slice = Slice(Fragment.from(space), 0, 0)
                    for (newline in newlines) {
                        val at = current + newline.range.first
                        replacements.add(ReplaceStep(at, at + newline.value.length, slice))
                    }
                }
            }
        }
        current = end
    }
    if (!match.validEnd) {
        val fill = match.fillBefore(Fragment.empty, true)!!
        replace(current, current, Slice(fill, 0, 0))
    }
    for (step in replacements.asReversed()) step(step)
}
