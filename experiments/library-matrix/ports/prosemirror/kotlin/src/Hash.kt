import prosemirror.AddNodeMarkStep
import prosemirror.AttrStep
import prosemirror.Attrs
import prosemirror.DocAttrStep
import prosemirror.Fragment
import prosemirror.InlineMarkStep
import prosemirror.Json
import prosemirror.JsonNumber
import prosemirror.JsonString
import prosemirror.Mark
import prosemirror.MarkSetStep
import prosemirror.Node
import prosemirror.RemoveNodeMarkStep
import prosemirror.ReplaceAroundStep
import prosemirror.ReplaceStep
import prosemirror.Slice
import prosemirror.Step
import prosemirror.TextNode

fun mix(h: Int, v: Int): Int = h * 31 + v

fun hashString(h: Int, s: String): Int = s.fold(h) { hash, char -> mix(hash, char.code) }

private fun hashValue(h: Int, value: Json): Int = when (value) {
    is JsonNumber -> mix(h, value.value)
    is JsonString -> hashString(h, value.value)
    else -> mix(h, 7)
}

private fun hashAttrs(h: Int, attrs: Attrs): Int =
    attrs.entries.fold(h) { hash, (name, value) -> hashValue(hashString(hash, name), value) }

private fun hashMarks(h: Int, marks: List<Mark>): Int =
    marks.fold(h) { hash, mark -> hashAttrs(hashString(hash, mark.type.name), mark.attrs) }

fun hashNode(h: Int, node: Node): Int {
    val hash = hashMarks(hashAttrs(hashString(h, node.type.name), node.attrs), node.marks)
    return if (node is TextNode) hashString(hash, node.text) else hashFragment(hash, node.content)
}

private fun hashFragment(h: Int, fragment: Fragment): Int = fragment.content.fold(mix(h, fragment.childCount), ::hashNode)

private fun hashSlice(h: Int, slice: Slice): Int =
    mix(mix(hashFragment(h, slice.content), slice.openStart), slice.openEnd)

fun hashStep(h: Int, step: Step): Int {
    val hash = step.getMap().ranges.fold(hashString(h, step.id), ::mix)
    return when (step) {
        is ReplaceStep -> mix(mix(hashSlice(hash, step.slice), step.from), step.to)
        is ReplaceAroundStep -> mix(mix(hashSlice(hash, step.slice), step.from), step.to)
        is InlineMarkStep -> mix(mix(hashMarks(hash, listOf(step.mark)), step.from), step.to)
        is MarkSetStep -> step.steps.fold(hash, ::hashStep)
        is AddNodeMarkStep -> mix(hashMarks(hash, listOf(step.mark)), step.pos)
        is RemoveNodeMarkStep -> mix(hashMarks(hash, listOf(step.mark)), step.pos)
        is AttrStep -> hashValue(hashString(hash, step.attr), step.value)
        is DocAttrStep -> hashValue(hashString(hash, step.attr), step.value)
    }
}
