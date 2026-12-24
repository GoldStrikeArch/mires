// changes/{index,apply,utils}.ts of @xyflow/system.
package reactflow

import scala.scalajs.js

enum ChangeType:
  case Add, Position, Select, Data, Remove

sealed abstract class Change[+E](val id: String, val kind: ChangeType)
final class AddChange[+E](id: String, val item: E) extends Change[E](id, ChangeType.Add)
final class PositionChange(id: String, val position: XYPosition, val dragging: Boolean)
    extends Change[Nothing](id, ChangeType.Position)
final class SelectionChange(id: String, val selected: Boolean) extends Change[Nothing](id, ChangeType.Select)
final class DataChange(id: String, val data: NodeData) extends Change[Nothing](id, ChangeType.Data)
final class RemoveChange(id: String) extends Change[Nothing](id, ChangeType.Remove)

abstract class Changeset[E <: FlowElement](changes: js.Array[? <: Change[E]]):
  private val changeTypes = ValueSet[ChangeType]()
  private val changeMap = StringMap[js.Array[Change[E]]]()
  private val addChanges = StringMap[AddChange[E]]()
  add(changes)

  protected def copyOf(element: E): E
  protected def applyChange(element: E, change: Change[E]): Unit

  def add(changes: js.Array[? <: Change[E]]): Unit =
    var i = 0
    while i < changes.length do
      val change: Change[E] = changes(i)
      changeTypes.add(change.kind)
      change match
        case added: AddChange[E] => addChanges.set(change.id, added)
        case _ =>
          val existing = changeMap.get(change.id)
          if existing.isDefined then existing.get.push(change) else changeMap.set(change.id, js.Array(change))
      i += 1

  def getForElement(id: String): js.Array[Change[E]] = changeMap.get(id).getOrElse(js.Array())

  def getNewElements: js.Array[E] =
    val elements = js.Array[E]()
    addChanges.forEach((change, _) => elements.push(change.item))
    elements

  def applyTo(previousElements: js.Array[E]): js.Array[E] =
    val newElements = js.Array[E]()
    val addedElements = getNewElements
    val addedIds = ValueSet(addedElements.map(_.id))

    def applyAll(elements: js.Array[E], isPrevious: Boolean): Unit =
      var i = 0
      while i < elements.length do
        val element = elements(i)
        if isPrevious || addedIds.has(element.id) then
          val elementChanges = getForElement(element.id)
          if elementChanges.length == 0 then newElements.push(element)
          else
            val updated = copyOf(element)
            var removed = false
            var j = 0
            while j < elementChanges.length && !removed do
              val change = elementChanges(j)
              if change.kind eq ChangeType.Remove then removed = true else applyChange(updated, change)
              j += 1
            if !removed then newElements.push(updated)
          addedIds.delete(element.id)
        i += 1

    applyAll(previousElements, true)
    applyAll(addedElements, false)
    newElements

final class NodeChangeset(changes: js.Array[? <: Change[Node]]) extends Changeset[Node](changes):
  protected def copyOf(node: Node): Node = node.copy()
  protected def applyChange(node: Node, change: Change[Node]): Unit = change match
    case select: SelectionChange => node.selected = select.selected
    case move: PositionChange =>
      node.position = move.position
      node.dragging = move.dragging
    case change: DataChange => node.data = NodeData(change.data.label)
    case _                  =>

final class EdgeChangeset(changes: js.Array[? <: Change[Edge]]) extends Changeset[Edge](changes):
  protected def copyOf(edge: Edge): Edge = edge.copy()
  protected def applyChange(edge: Edge, change: Change[Edge]): Unit = change match
    case select: SelectionChange => edge.selected = select.selected
    case _                       =>

def getSelectionChanges(items: StringMap[? <: FlowElement], selectedIds: ValueSet[String]): js.Array[SelectionChange] =
  val changes = js.Array[SelectionChange]()
  items.asInstanceOf[StringMap[FlowElement]].forEach { (item, _) =>
    val willBeSelected = selectedIds.has(item.id)
    val selected = item.selected
    if !(selected.isEmpty && !willBeSelected) && (selected.isEmpty || selected.get != willBeSelected) then
      changes.push(SelectionChange(item.id, willBeSelected))
  }
  changes
