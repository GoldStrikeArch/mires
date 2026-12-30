import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import prosemirror.*

/** The random choices of one edit. */
class Choice(val from: Int, val to: Int, val span: Double, val far: Double, val pick: Int)

private fun ResolvedPos.splitsSurrogatePair() =
    textOffset > 0 && (parent.child(index()) as TextNode).text[textOffset].isLowSurrogate()

/** Never splits a surrogate pair, like the selections an editor gets from the browser. */
fun settle(doc: Node, pos: Int): Int = if (doc.resolve(pos).splitsSurrogatePair()) pos - 1 else pos

fun after(doc: Node, from: Int, distance: Double): Int =
    settle(doc, min(doc.content.size, from + floor(distance).toInt()))

fun anywhere(doc: Node, at: Double): Int = settle(doc, floor(at * (doc.content.size + 1)).toInt())

/** What the user does. Each command edits the transform, or leaves it alone when it does not apply. */
class Commands(private val content: Content) {
    private val schema = content.schema

    // A text selection starts and ends in textblocks.
    private fun copy(doc: Node, from: Int, to: Int, includeParents: Boolean): Slice =
        if (doc.resolve(from).parent.inlineContent && doc.resolve(to).parent.inlineContent) {
            doc.slice(from, to, includeParents)
        } else {
            Slice.empty
        }

    fun type(tr: Transform, choice: Choice) {
        val from = tr.doc.resolve(choice.from)
        val text = content.write(1 + choice.pick % 20, from.parent.type.spec.code)
        if (from.parent.inlineContent) {
            val end = if (choice.pick % 4 != 0) choice.from else choice.to
            tr.replaceWith(choice.from, end, schema.text(text, from.marks()))
        } else {
            tr.insert(choice.from, content.paragraph.createChecked(content = Fragment.from(schema.text(text))))
        }
    }

    fun backspace(tr: Transform, choice: Choice) {
        tr.delete(choice.from, choice.to)
    }

    fun deleteRange(tr: Transform, choice: Choice) =
        tr.deleteRange(choice.from, after(tr.doc, choice.to, choice.far * choice.far * 120))

    fun toggleMark(tr: Transform, choice: Choice) {
        val mark = when (choice.pick % 6) {
            0 -> content.link(choice.pick)
            1 -> content.comment(choice.pick)
            2 -> content.em
            3 -> content.strong
            4 -> content.code
            else -> return tr.removeAllMarks(choice.from, choice.to)
        }
        when {
            !tr.doc.rangeHasMark(choice.from, choice.to, mark.type) -> tr.addMark(choice.from, choice.to, mark)
            choice.pick and 64 != 0 -> tr.removeMark(choice.from, choice.to, mark.type)
            else -> tr.removeMark(choice.from, choice.to, mark)
        }
    }

    fun split(tr: Transform, choice: Choice) {
        val from = tr.doc.resolve(choice.from)
        val depth = 1 + choice.pick % 2
        val atEnd = from.parentOffset == from.parent.content.size
        val typesAfter = when {
            !atEnd || from.parent.type !== content.heading -> emptyList()
            depth == 1 -> listOf(NodeSpecifier(content.paragraph))
            else -> listOf(null, NodeSpecifier(content.paragraph))
        }
        if (canSplit(tr.doc, choice.from, depth, typesAfter)) tr.split(choice.from, depth, typesAfter)
    }

    fun join(tr: Transform, choice: Choice) {
        if (choice.pick % 3 != 0) {
            joinPoint(tr.doc, choice.from, if (choice.pick and 8 != 0) 1 else -1)?.let { tr.join(it) }
            return
        }
        val from = tr.doc.resolve(choice.from)
        if (from.depth > 0 && canJoin(tr.doc, from.before())) tr.join(from.before())
    }

    fun wrap(tr: Transform, choice: Choice) {
        val range = tr.doc.resolve(choice.from).blockRange(tr.doc.resolve(choice.to)) ?: return
        val wrapping = when (choice.pick % 3) {
            0 -> findWrapping(range, content.blockquote)
            1 -> findWrapping(range, content.bulletList)
            else -> findWrapping(range, content.orderedList, content.order(1 + choice.pick % 9))
        }
        if (wrapping != null) tr.wrap(range, wrapping)
    }

    fun lift(tr: Transform, choice: Choice) {
        val inList = { node: Node -> node.childCount > 0 && node.firstChild!!.type === content.listItem }
        val range = tr.doc.resolve(choice.from)
            .blockRange(tr.doc.resolve(choice.to), if (choice.pick % 4 != 0) null else inList) ?: return
        liftTarget(range)?.let { tr.lift(range, it) }
    }

    fun setBlockType(tr: Transform, choice: Choice) = when (choice.pick % 3) {
        0 -> tr.setBlockType(choice.from, choice.to, content.paragraph)
        1 -> tr.setBlockType(choice.from, choice.to, content.heading, content.level(1 + choice.pick % 4))
        else -> tr.setBlockType(choice.from, choice.to, content.codeBlock)
    }

    fun paste(tr: Transform, choice: Choice) {
        val start = anywhere(tr.doc, choice.far)
        val slice = copy(tr.doc, start, after(tr.doc, start, choice.span * 160), choice.pick % 8 == 0)
        if (slice.size == 0) return
        if (choice.pick and 16 != 0) tr.replace(choice.from, choice.to, slice)
        else tr.replaceRange(choice.from, choice.to, slice)
    }

    fun insertNode(tr: Transform, choice: Choice) {
        val node = when (choice.pick % 4) {
            0 -> content.horizontalRule.create()
            1 -> content.randomImage()
            2 -> content.table.createAndFill()!!
            else -> content.heading.createChecked(content.level(2), Fragment.from(schema.text(content.write(5))))
        }
        tr.replaceRangeWith(choice.from, if (choice.pick and 16 != 0) choice.to else choice.from, node)
    }

    fun setAttrs(tr: Transform, choice: Choice) {
        val from = tr.doc.resolve(choice.from)
        val value = 1 + choice.pick % 9
        val depth = (from.depth downTo 1).firstOrNull {
            from.node(it).type === content.heading || from.node(it).type === content.orderedList
        }
        if (depth != null) {
            val pos = from.before(depth)
            val isHeading = from.node(depth).type === content.heading
            if (choice.pick and 16 != 0) {
                tr.setNodeAttribute(pos, if (isHeading) "level" else "order", JsonNumber(value))
            } else {
                tr.setNodeMarkup(pos, if (isHeading) content.paragraph else content.bulletList)
            }
        } else if (from.depth > 0 && choice.pick and 32 != 0) {
            tr.setNodeMarkup(from.before(), content.heading, content.level(value))
        } else {
            tr.setDocAttribute("version", if (choice.pick and 64 != 0) JsonNumber(value) else JsonString("x$value"))
        }
    }

    fun nodeMark(tr: Transform, choice: Choice) {
        var found: Int? = null
        val end = min(tr.doc.content.size, choice.from + 400)
        tr.doc.nodesBetween(choice.from, end) { node, pos, _, _ ->
            if (found == null && pos >= choice.from && node.type === content.image) found = pos
            found == null
        }
        val pos = found ?: return
        val mark = if (choice.pick % 3 != 0) content.comment(choice.pick) else content.em
        when {
            !mark.isInSet(tr.doc.nodeAt(pos)!!.marks) -> tr.addNodeMark(pos, mark)
            choice.pick and 64 != 0 -> tr.removeNodeMark(pos, mark.type)
            else -> tr.removeNodeMark(pos, mark)
        }
    }

    fun move(tr: Transform, choice: Choice) {
        val slice = copy(tr.doc, choice.from, choice.to, false)
        val target = anywhere(tr.doc, choice.far)
        if (slice.size == 0) return
        val point = dropPoint(tr.doc, target, slice) ?: target
        tr.deleteRange(choice.from, choice.to)
        val pos = tr.mapping.map(point)
        if (slice.openStart == 0 && slice.openEnd == 0 && slice.content.childCount == 1) {
            tr.replaceRangeWith(pos, pos, slice.content.firstChild!!)
        } else {
            tr.replaceRange(pos, pos, slice)
        }
    }

    /** Steps that no command has checked, as a faulty or malicious peer would send them. */
    fun raw(tr: Transform, choice: Choice) {
        val structure = choice.pick and 16 != 0
        when (choice.pick % 4) {
            0 -> {
                val start = anywhere(tr.doc, choice.far)
                val slice = tr.doc.slice(start, after(tr.doc, start, 30.0))
                tr.step(ReplaceStep(choice.from, choice.to, slice, structure))
            }
            1 -> {
                val end = after(tr.doc, choice.to, choice.far * 40)
                val slice = Slice(Fragment.from(content.blockquote.create()), 0, 0)
                tr.step(ReplaceAroundStep(choice.from, end, choice.from, choice.to, slice, 1, structure))
            }
            2 -> tr.split(choice.from, min(tr.doc.resolve(choice.from).depth, 1 + (choice.pick shr 4) % 3))
            else -> {
                val node = tr.doc.nodeAt(choice.from)
                if (node == null || node is TextNode || node.type === content.heading) {
                    tr.step(AttrStep(choice.from, "level", JsonString("x")))
                }
            }
        }
    }
}
