import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import prosemirror.*

/** A step with the step that undoes it. */
class Entry(val step: Step, val inverted: Step)

/** An author's copy of the document, with a log of all its steps and a history that can be undone. */
class Author(var doc: Node) {
    var cursor = 0
    var anchors = listOf(0, 0, 0, 0)
    val log = mutableListOf<Entry>()
    val done = mutableListOf<Entry>()
    val undone = mutableListOf<Entry>()
}

/** Applies up to `count` entries from the top of a history stack, and returns them. */
fun replay(tr: Transform, stack: List<Entry>, count: Int, direction: (Entry) -> Step): List<Entry> {
    val entries = stack.takeLast(count).asReversed().toList()
    for (entry in entries) tr.step(direction(entry))
    return entries
}

class Tally {
    var applied = 0
    var idle = 0
    var rejected = 0
}

/** Makes random edits, and keeps the running hash and the counts. */
class Editing(
    private val random: Mulberry32, private val commands: Commands, private val keepMessages: Boolean,
) {
    var hash = 0
    val rejections = mutableListOf<String>()

    private class Operation(val weight: Int, val command: (Transform, Choice) -> Unit)

    private val operations = listOf(
        Operation(26, commands::type),
        Operation(12, commands::backspace),
        Operation(6, commands::deleteRange),
        Operation(10, commands::toggleMark),
        Operation(8, commands::split),
        Operation(6, commands::join),
        Operation(5, commands::wrap),
        Operation(5, commands::lift),
        Operation(5, commands::setBlockType),
        Operation(5, commands::paste),
        Operation(3, commands::insertNode),
        Operation(3, commands::setAttrs),
        Operation(1, commands::nodeMark),
        Operation(1, commands::move),
        Operation(2, commands::raw),
    )

    /** The counts of each operation, followed by undo and redo. */
    val tallies = List(operations.size + 2) { Tally() }

    fun edit(author: Author) {
        var roll = random.below(100)
        var operation = 0
        while (operation < operations.size && roll >= operations[operation].weight) {
            roll -= operations[operation++].weight
        }
        // Undo and redo have one percent each.
        if (operation == operations.size) operation += roll
        val jump = random.next()
        val at = random.next()
        val span = random.next()
        val far = random.next()
        val pick = random.below(0x10000)
        val doc = author.doc
        val near = max(0, min(doc.content.size, author.cursor + floor(at * 41).toInt() - 20))
        val from = if (jump < 0.2) anywhere(doc, at) else settle(doc, near)
        val to = after(doc, from, span * span * 24)
        val tr = Transform(doc)
        val tally = tallies[operation]
        try {
            val applied = when (operation) {
                operations.size -> travel(author, tr, from, 1 + pick % 16, author.done, author.undone, Entry::inverted)
                operations.size + 1 -> travel(author, tr, from, 1 + pick % 16, author.undone, author.done, Entry::step)
                else -> {
                    operations[operation].command(tr, Choice(from, to, span, far, pick))
                    if (tr.docChanged) {
                        author.done.addAll(commit(author, tr, from))
                        author.undone.clear()
                    }
                    tr.docChanged
                }
            }
            if (applied) tally.applied++ else tally.idle++
        } catch (error: ProseMirrorException) {
            tally.rejected++
            hash = hashString(hash, error.message)
            if (keepMessages) rejections.add(error.message)
        }
    }

    /** Moves a run of entries from one history stack to the other. */
    private fun travel(
        author: Author, tr: Transform, at: Int, count: Int,
        source: MutableList<Entry>, target: MutableList<Entry>, direction: (Entry) -> Step,
    ): Boolean {
        val entries = replay(tr, source, count, direction)
        commit(author, tr, at)
        repeat(entries.size) { source.removeLast() }
        target.addAll(entries)
        return entries.isNotEmpty()
    }

    // The library checks the nodes along the edges of a replacement only. When it closes an open node of a
    // slice, the result can have invalid content, and undoing that step would fail later.
    private fun validate(doc: Node, range: PositionRange) = doc.nodesBetween(range.from, range.to) { node, _, _, _ ->
        node.type.checkContent(node.content)
        true
    }

    private fun commit(author: Author, tr: Transform, from: Int): List<Entry> {
        val range = tr.changedRange()
        if (range != null) validate(tr.doc, range)
        val entries = tr.steps.mapIndexed { i, step -> Entry(step, step.invert(tr.docs[i])) }
        for (entry in entries) hash = hashStep(hashStep(hash, entry.step), entry.inverted)
        author.log.addAll(entries)
        tr.mapping.maps.fold(StepMap.empty, StepMap::compose).forEach { oldStart, oldEnd, newStart, newEnd ->
            hash = mix(mix(mix(mix(hash, oldStart), oldEnd), newStart), newEnd)
        }
        author.anchors = author.anchors.mapIndexed { i, pos ->
            val result = tr.mapping.mapResult(pos, if (i % 2 == 1) 1 else -1)
            val flags = (if (result.deleted) 1 else 0) + (if (result.deletedBefore) 2 else 0) +
                (if (result.deletedAfter) 4 else 0) + (if (result.deletedAcross) 8 else 0)
            hash = mix(mix(hash, result.pos), flags)
            if (result.deleted) from else result.pos
        }
        author.cursor = range?.to ?: from
        hash = mix(mix(hash, tr.mapping.invert().map(author.cursor, -1)), tr.doc.content.size)
        author.doc = tr.doc
        return entries
    }
}
