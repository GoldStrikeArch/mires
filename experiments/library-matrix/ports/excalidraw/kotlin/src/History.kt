// Undo and redo over the element deltas, as in history.mjs of the reference, and the snapshots of
// element/store.ts that the deltas are made from.

package excalidraw

class History(private val scene: Scene) {
    private var snapshot = capture(LinkedHashMap(), scene.byId)
    private val undoStack = ArrayDeque<Changes>()
    private val redoStack = ArrayDeque<Changes>()

    val undoDepth get() = undoStack.size
    val redoDepth get() = redoStack.size

    fun undo() = travel(undoStack, redoStack)
    fun redo() = travel(redoStack, undoStack)

    fun record() {
        val next = capture(snapshot, scene.byId)
        if (next === snapshot) return
        val changes = Changes.between(snapshot, next)
        snapshot = next
        if (!changes.isEmpty) {
            undoStack.addLast(changes.inverse())
            redoStack.clear()
        }
    }

    /**
     * Goes through the entries of one stack until something shows, and puts their inverse on the other
     * stack.
     */
    private fun travel(from: ArrayDeque<Changes>, to: ArrayDeque<Changes>): Boolean {
        if (from.isEmpty()) return false
        var elements = scene.byId
        var isVisible = false
        while (!isVisible) {
            val changes = from.removeLastOrNull() ?: break
            val (next, shows) = changes.applyTo(elements)
            val nextSnapshot = capture(snapshot, next)
            val latest = changes.applyLatest(snapshot, nextSnapshot)
            to.addLast((if (latest.isEmpty) changes else latest).inverse())
            snapshot = nextSnapshot
            elements = next
            isVisible = shows
        }
        scene.replaceAll(elements.values.toList())
        return true
    }
}

/**
 * A snapshot of the elements that shares the copies of unchanged ones with the previous snapshot; the
 * previous snapshot itself if nothing changed.
 */
private fun capture(previous: ElementMap, elements: ElementMap): ElementMap {
    val changed: ElementMap = LinkedHashMap()
    for (element in previous.values) {
        if (element.id !in elements) changed[element.id] = element.with(Update(isDeleted = true))
    }
    for (element in elements.values) {
        val before = previous[element.id]
        if (before == null || before.version < element.version) changed[element.id] = element
    }
    if (changed.isEmpty()) return previous
    val snapshot = LinkedHashMap(previous)
    for (element in changed.values) snapshot[element.id] = element.deepCopy()
    return snapshot
}
