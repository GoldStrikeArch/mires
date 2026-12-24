// changes/{index,apply,utils}.ts of @xyflow/system.

internal enum class ChangeType { Add, Position, Select, Data, Remove }

internal sealed class Change<out E>(val id: String, val type: ChangeType)
internal class AddChange<out E>(id: String, val item: E) : Change<E>(id, ChangeType.Add)
internal class PositionChange(id: String, val position: XYPosition, val dragging: Boolean) :
    Change<Nothing>(id, ChangeType.Position)
internal class SelectionChange(id: String, val selected: Boolean) : Change<Nothing>(id, ChangeType.Select)
internal class DataChange(id: String, val data: NodeData) : Change<Nothing>(id, ChangeType.Data)
internal class RemoveChange(id: String) : Change<Nothing>(id, ChangeType.Remove)

internal abstract class Changeset<E : FlowElement>(changes: List<Change<E>>) {
    private val changeTypes = BooleanArray(5)
    private val changeMap = stringMap<ArrayList<Change<E>>>()
    private val addChanges = stringMap<AddChange<E>>()

    init {
        add(changes)
    }

    protected abstract fun copyOf(element: E): E
    protected abstract fun applyChange(element: E, change: Change<E>)

    fun add(changes: List<Change<E>>) {
        for (change in changes) {
            changeTypes[change.type.ordinal] = true
            if (change is AddChange) {
                addChanges[change.id] = change
                continue
            }
            val existing = changeMap[change.id]
            if (existing != null) existing.add(change) else changeMap[change.id] = arrayListOf(change)
        }
    }

    fun getForElement(id: String): List<Change<E>> = changeMap[id] ?: emptyList()

    fun getNewElements(): List<E> {
        val elements = ArrayList<E>()
        for (change in addChanges.values) elements.add(change.item)
        return elements
    }

    fun applyTo(previousElements: List<E>): List<E> {
        val newElements = ArrayList<E>()
        val addedElements = getNewElements()
        val addedIds = stringSetOf()
        for (element in addedElements) addedIds.add(element.id)
        for (element in previousElements) addChanged(element, newElements, addedIds)
        for (element in addedElements) if (element.id in addedIds) addChanged(element, newElements, addedIds)
        return newElements
    }

    /** The body of the original's loop over the elements. */
    private fun addChanged(element: E, newElements: ArrayList<E>, addedIds: HashSet<String>) {
        val elementChanges = getForElement(element.id)
        if (elementChanges.isEmpty()) {
            newElements.add(element)
            addedIds.remove(element.id)
            return
        }
        val updated = copyOf(element)
        for (change in elementChanges) {
            if (change is RemoveChange) {
                addedIds.remove(element.id)
                return
            }
            applyChange(updated, change)
        }
        newElements.add(updated)
        addedIds.remove(element.id)
    }
}

internal class NodeChangeset(changes: List<Change<FlowNode>>) : Changeset<FlowNode>(changes) {
    override fun copyOf(element: FlowNode) = element.copy()

    override fun applyChange(element: FlowNode, change: Change<FlowNode>) {
        when (change) {
            is SelectionChange -> element.selected = change.selected
            is PositionChange -> {
                element.position = change.position
                element.dragging = change.dragging
            }
            is DataChange -> element.data = NodeData(change.data.label)
            else -> {}
        }
    }
}

internal class EdgeChangeset(changes: List<Change<FlowEdge>>) : Changeset<FlowEdge>(changes) {
    override fun copyOf(element: FlowEdge) = element.copy()

    override fun applyChange(element: FlowEdge, change: Change<FlowEdge>) {
        if (change is SelectionChange) element.selected = change.selected
    }
}

internal fun getSelectionChanges(items: Map<String, FlowElement>, selectedIds: Set<String>): ArrayList<SelectionChange> {
    val changes = ArrayList<SelectionChange>()
    for (item in items.values) {
        val willBeSelected = item.id in selectedIds
        if (!(item.selected == null && !willBeSelected) && item.selected != willBeSelected) {
            changes.add(SelectionChange(item.id, willBeSelected))
        }
    }
    return changes
}
