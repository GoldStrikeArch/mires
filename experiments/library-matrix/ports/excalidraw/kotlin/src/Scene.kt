// element/Scene.ts: the elements in their z-order, deleted ones included, and the maps over them.

package excalidraw

class Scene(initial: List<Element>) {
    /** All elements, deleted ones included. */
    var elements: List<Element> = emptyList()
        private set
    var byId: ElementMap = LinkedHashMap()
        private set

    /** The elements that are not deleted. */
    var visible: List<Element> = emptyList()
        private set
    private var visibleById: ElementMap = LinkedHashMap()

    /** A new number after every change. */
    private var nonce = 0

    init {
        replaceAll(initial)
    }

    fun triggerUpdate() {
        nonce = Nonces.next()
    }

    fun replaceAll(next: List<Element>) {
        syncInvalidIndices(next)
        elements = next
        byId = toMap(next)
        visible = next.filterNot { it.isDeleted }
        visibleById = toMap(visible)
        triggerUpdate()
    }

    fun insert(element: Element, position: Int = elements.size) {
        val next = elements.take(position) + element + elements.drop(position)
        syncMovedIndices(next, toMap(listOf(element)))
        replaceAll(next)
    }

    fun positionOf(id: String) = elements.indexOfFirst { it.id == id }

    fun mutate(element: Element, update: Update) {
        val version = element.version
        element.mutate(update)
        if (element.id in byId && element.version != version) triggerUpdate()
    }
}
