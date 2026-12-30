// The element half of element/delta.ts: what changed between two states of the scene, in both
// directions, and how to apply it to a later state.

package excalidraw

/** The properties before and after a change. */
class Delta(val deleted: Update, val inserted: Update) {
    fun inverse() = Delta(deleted = inserted, inserted = deleted)
}

private typealias Deltas = MutableMap<String, Delta>

private fun Deltas.inverse(): Deltas = mapValuesTo(LinkedHashMap()) { (_, delta) -> delta.inverse() }

/** Deltas by element. Which map an element is in depends on what happens to `isDeleted`. */
class Changes private constructor(
    private val added: Deltas = mutableMapOf(),
    private val removed: Deltas = mutableMapOf(),
    private val updated: Deltas = mutableMapOf(),
) {
    val isEmpty get() = added.isEmpty() && removed.isEmpty() && updated.isEmpty()
    private val deltas get() = listOf(added, removed, updated).flatMap { it.entries }

    /** The changes that lead back. */
    fun inverse() = Changes(added = removed.inverse(), removed = added.inverse(), updated = updated.inverse())

    /** Updates both sides of each delta to the elements before and after it was applied. */
    fun applyLatest(previous: ElementMap, next: ElementMap): Changes {
        val changes = Changes()
        for ((id, old) in deltas) {
            val delta = Delta(
                deleted = previous[id]?.let(old.deleted::refresh) ?: old.deleted,
                inserted = next[id]?.let(old.inserted::refresh) ?: old.inserted,
            )
            if (isInnerDifferent(delta.deleted, delta.inserted)) {
                changes.kind(delta.deleted.isDeleted == true, delta.inserted.isDeleted == true)[id] = delta
            }
        }
        return changes
    }

    /**
     * Applies the changes to new versions of the elements. Also tells whether anything shows. The scene
     * keeps its deleted elements, so every element of a delta is there.
     */
    fun applyTo(elements: ElementMap): Pair<ElementMap, Boolean> {
        val next = LinkedHashMap(elements)
        val application = Application()
        for ((id, delta) in deltas) next[id]?.let { next[id] = application.apply(it, delta) }
        val ordered = application.reorder(next)
        // The package makes a scene here to update bindings with. There are none, but it also checks all
        // indices and takes a random number for its nonce.
        Scene(ordered.values.toList())
        return Pair(ordered, application.isVisible)
    }

    private fun kind(wasDeleted: Boolean, isDeleted: Boolean): Deltas = when {
        wasDeleted && !isDeleted -> added
        !wasDeleted && isDeleted -> removed
        else -> updated
    }

    companion object {
        fun between(previous: ElementMap, next: ElementMap): Changes {
            val changes = Changes()
            for (element in previous.values) {
                if (element.id !in next) {
                    changes.removed[element.id] = Delta(present(element), gone(element.version + 1))
                }
            }
            for (element in next.values) {
                val before = previous[element.id]
                if (before == null) {
                    changes.added[element.id] = Delta(gone(element.version - 1), present(element))
                } else if (before.versionNonce != element.versionNonce) {
                    changes.kind(before.isDeleted, element.isDeleted)[element.id] =
                        Delta(differences(before, element), differences(element, before))
                }
            }
            return changes
        }

        private fun present(element: Element) = everythingOf(element).copy(isDeleted = false)

        /** The other side of a delta that creates or removes an element. */
        private fun gone(version: Int) = Update(isDeleted = true, version = version, versionNonce = Nonces.next())
    }
}

/** What is known while changes are applied. */
private class Application {
    var isVisible = false
        private set
    private var isReordered = false
    private val changed = mutableSetOf<String>()

    fun apply(element: Element, delta: Delta): Element {
        // A change that is undone is a new change, so it gets a version of its own.
        val side = delta.inserted.copy(version = null, versionNonce = null)
        if (!isVisible) isVisible = isVisibleChange(element, side)
        if (!isReordered) isReordered = delta.deleted.index != delta.inserted.index
        changed += element.id
        return element.with(side)
    }

    /** Would the change show? A new index alone does not. */
    private fun isVisibleChange(element: Element, side: Update): Boolean = when {
        element.isDeleted -> side.isDeleted == false
        side.isDeleted == true -> true
        else -> isInnerDifferent(everythingOf(element), side.copy(index = null))
    }

    /** Sorts the elements by their index and repairs the indices of the changed ones that moved. */
    fun reorder(elements: ElementMap): ElementMap {
        if (!isReordered) return elements
        val unordered = elements.values.toList()
        val ordered = unordered.sortedWith(byIndex)
        val moved = toMap(unordered.filterIndexed { i, element -> element !== ordered[i] && element.id in changed })
        if (moved.isNotEmpty()) isVisible = true
        syncMovedIndices(ordered, moved)
        return toMap(ordered)
    }
}
