import prosemirror.*

/** Merges the steps that can be merged with the one before them. */
fun compress(steps: List<Step>): List<Step> {
    val result = mutableListOf<Step>()
    for (step in steps) {
        val merged = result.lastOrNull()?.merge(step)
        if (merged != null) result[result.lastIndex] = merged else result.add(step)
    }
    return result
}

/**
 * Moves the steps of one author over those of another, as prosemirror-collab does: undo them, apply the
 * other steps, and apply what is left of them after mapping. A step mirrors the map that undid it.
 */
private fun rebase(entries: List<Entry>, over: List<Step>, tr: Transform): List<Step> {
    for (entry in entries.asReversed()) tr.step(entry.inverted)
    for (step in over) tr.step(step)
    val result = mutableListOf<Step>()
    var mapFrom = entries.size
    for (entry in entries) {
        val mapped = entry.step.map(tr.mapping.slice(mapFrom))
        mapFrom--
        if (mapped != null && tr.maybeStep(mapped) is StepResult.Applied) {
            tr.mapping.setMirror(mapFrom, tr.steps.lastIndex)
            result.add(mapped)
        }
    }
    return result
}

/** What one round of concurrent editing did. */
class Round(
    val first: Int, val sent: Int, val second: Int, val rebased: List<Step>, val cursor: Int, val doc: Node,
    val equal: Boolean,
)

/** Two authors edit the same document, and the second one's steps are rebased over the first one's. */
fun collaborate(schema: Schema, editing: Editing, base: Node, burst: Int): Round {
    val first = Author(base)
    val second = Author(base)
    repeat(burst) { editing.edit(first) }
    repeat(burst) { editing.edit(second) }
    val sent = compress(first.log.map { it.step }).map { Step.fromJson(schema, it.toJson()) }
    val tr = Transform(second.doc)
    val rebased = rebase(second.log, sent, tr)
    editing.hash = rebased.fold(editing.hash, ::hashStep)
    val received = Transform(first.doc)
    for (step in rebased) received.step(step)
    return Round(
        first.log.size, sent.size, second.log.size, rebased, tr.mapping.map(second.cursor), tr.doc,
        received.doc.eq(tr.doc),
    )
}
