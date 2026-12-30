package program

import excalidraw.*

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** The pointer and menu actions of the editor over one scene, as in editor.mjs of the reference. Each
  * returns the elements it hit or changed.
  */
final class Editor(val scene: Scene, random: Mulberry32, generator: Generator, input: Input):
  private type Elements = ArraySeq[Element]
  private val HitThreshold = 10.0
  private var selection = Selection.empty
  private var groups = 0

  def clearSelection(): Unit = select(mutable.Set.empty)
  def selected: Elements = Selection.elements(scene.visible, selection.elementIds)

  def click(): Elements =
    val point = pointNearElement()
    val hits = scene.visible.filter(HitTest.hits(_, point, HitThreshold))
    val target = hits.lastOption.map: top =>
      // A hit in the margin of the top element gives way to the one below it.
      if hits.length < 2 || HitTest.hits(top, point, HitThreshold / 2) then top else hits(hits.length - 2)
    val extend = random.isOneIn(3)
    target match
      case Some(target) => select((if extend then selection.elementIds.clone() else mutable.Set.empty) += target.id)
      case None => if !extend then clearSelection()
    hits

  def marquee(): Elements =
    val box = Element(
      id = "selection",
      kind = Kind.Selection,
      x = random.next() * input.spread,
      y = random.next() * input.spread,
      width = random.next() * input.marquee,
      height = random.next() * input.marquee,
    )
    select(idsOf(Selection.inBox(scene.visible, box)))
    selected

  def drag(): Elements =
    val elements = grab()
    val originals = this.originals
    val gridSize = Option.when(random.isOneIn(4))(20.0)
    var offset = Point.Origin
    for _ <- 0 until input.moves do
      offset = offset + Point((random.next() - 0.5) * 80, (random.next() - 0.5) * 80)
      excalidraw.drag(scene, elements, originals, offset, gridSize)
    elements

  def resize(): Elements =
    val handle = random.pick(ArraySeq.from(Handle.values))
    transform: (elements, originals, pointer, _, modifiers) =>
      excalidraw.resize(scene, elements, originals, handle, pointer, modifiers)

  def rotate(): Elements = transform(excalidraw.rotate(scene, _, _, _, _, _))

  def group(): Elements =
    val elements = grab()
    if elements.length < 2 || isOneGroup(elements) then ArraySeq.empty
    else
      val groupId = s"g$groups"
      groups += 1
      val chosen = idsOf(elements)
      val grouped = scene.elements.map: element =>
        if chosen.contains(element.id) then element.updated(Update(groupIds = Some(element.groupIds :+ groupId)))
        else element
      // The group takes the place of its highest element.
      val members = Selection.elementsInGroup(grouped, groupId)
      val last = grouped.lastIndexWhere(_.groupIds.contains(groupId))
      val before = grouped.take(last).filterNot(_.groupIds.contains(groupId))
      val reordered = before ++ members ++ grouped.drop(last + 1)
      Order.syncMoved(reordered, toMap(members))
      scene.replaceAll(reordered)
      selection = selection.withGroup(groupId, scene.visible)
      selected

  def ungroup(): Elements =
    if selection.selectedGroups.isEmpty then ArraySeq.empty
    else
      val elements = selected
      scene.replaceAll(scene.elements.map: element =>
        val groupIds = element.groupIds.filterNot(selection.hasGroup)
        if groupIds.length == element.groupIds.length then element
        else element.updated(Update(groupIds = Some(groupIds))))
      select(selection.elementIds)
      elements

  def reorder(): Elements =
    grab()
    // One step is the common case: it is the one that makes the indices longer.
    val next = random.below(6) match
      case 0 | 2 => Zindex.moveByOne(scene.elements, selection.elementIds, Direction.Left)
      case 1 | 3 => Zindex.moveByOne(scene.elements, selection.elementIds, Direction.Right)
      case 4 => Zindex.moveToEnd(scene.elements, selection.elementIds, Direction.Left)
      case _ => Zindex.moveToEnd(scene.elements, selection.elementIds, Direction.Right)
    scene.replaceAll(next)
    selected

  def create(): Elements =
    val element = generator.element()
    selected.headOption match
      // Mostly right below the selection, which makes the indices longer; otherwise on top.
      case Some(above) if !random.isOneIn(8) => scene.insertAt(element, scene.positionOf(above.id))
      case _ => scene.insert(element)
    val created = ArraySeq(element)
    select(idsOf(created))
    created

  def restyle(): Elements =
    grab()
    random.below(3) match
      case 0 =>
        val update = Update(backgroundColor = Some(random.pick(Generator.Colors)))
        updateSelected(_ => update)
      case 1 =>
        val update = Update(strokeWidth = Some(1 + random.below(4)))
        updateSelected(_ => update)
      case _ =>
        val isRound = random.isOneIn(2)
        updateSelected: element =>
          Update(roundness = Some(if isRound then Generator.roundnessOf(element.kind) else Roundness.Sharp))
    selected

  def remove(): Elements =
    val elements = grab()
    updateSelected(_ => Update(isDeleted = Some(true)))
    clearSelection()
    elements

  private def idsOf(elements: Elements): mutable.Set[String] = elements.iterator.map(_.id).to(mutable.Set)

  private def select(ids: mutable.Set[String]): Unit =
    selection = Selection.ofElements(ids, scene.visible, selection)

  /** The selection, or a click on some element when there is none. */
  private def grab(): Elements =
    if selected.isEmpty then select(mutable.Set(random.pick(scene.visible).id))
    selected

  /** What pointer down keeps for the length of a gesture. */
  private def originals: ElementMap = toMap(scene.visible.map(_.deepCopy))

  private def pointNearElement(): Point =
    val anywhere = Point(random.next() * input.spread, random.next() * input.spread)
    if random.isOneIn(4) then anywhere
    else
      val near = random.pick(scene.visible)
      Point(
        near.x + (random.next() * 1.2 - 0.1) * near.width,
        near.y + (random.next() * 1.2 - 0.1) * near.height,
      )

  private def transform(apply: (Elements, ElementMap, Point, Point, Modifiers) => Unit): Elements =
    val elements = grab()
    val originals = this.originals
    val center = ElementBounds.common(elements).middle
    val modifiers = Modifiers(
      discreteAngle = random.isOneIn(4),
      fromCenter = random.isOneIn(4),
      keepRatio = random.isOneIn(3),
    )
    for _ <- 0 until input.moves do
      val pointer = center + Point((random.next() - 0.5) * 600, (random.next() - 0.5) * 600)
      apply(elements, originals, pointer, center, modifiers)
    elements

  private def isOneGroup(elements: Elements): Boolean = selection.selectedGroups match
    case Seq(groupId) =>
      val members = idsOf(Selection.elementsInGroup(scene.elements, groupId))
      elements.forall(element => members.contains(element.id))
    case _ => false

  /** Replaces the selected elements by changed ones. */
  private def updateSelected(change: Element => Update): Unit =
    scene.replaceAll(scene.elements.map: element =>
      if selection.elementIds.contains(element.id) then element.updated(change(element)) else element)
