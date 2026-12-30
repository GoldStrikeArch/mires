package prosemirror

import scala.collection.immutable.ArraySeq

enum StepResult:
  case Applied(doc: Node)
  case Failed(message: String)

object StepResult:
  def fromReplace(doc: Node, from: Int, to: Int, slice: Slice): StepResult =
    try Applied(doc.replace(from, to, slice))
    catch case error: ReplaceException => Failed(error.getMessage)

/** An atomic change of a document that can be inverted, mapped through other changes and serialized. */
sealed trait Step:
  def id: String

  def apply(doc: Node): StepResult

  def getMap: StepMap = StepMap.empty

  /** The step that undoes this one; `doc` is the document before it. */
  def invert(doc: Node): Step

  /** The step with its positions mapped, or nothing if its content was deleted. */
  def map(mapping: Mappable): Option[Step]

  /** One step with the effect of this one and `other` after it, where that is simple. */
  def merge(other: Step): Option[Step] = None

  protected def fields: List[(String, Json)]

  final def toJson: Json = Json.obj(("stepType" -> Json.Str(id)) :: fields*)

object Step:
  private def invalid(name: String): Nothing = fail(s"Invalid input for $name.fromJSON")

  private def position(json: Json, field: String, name: String) = json.int(field).getOrElse(invalid(name))
  private def mark(schema: Schema, json: Json) = Mark.fromJson(schema, json.get("mark"))
  private def slice(schema: Schema, json: Json) = Slice.fromJson(schema, json.get("slice"))
  private def structure(json: Json) = json.get("structure").contains(Json.Bool(true))
  private def attr(json: Json, name: String) = json.string("attr").getOrElse(invalid(name))
  private def value(json: Json) = json.get("value").getOrElse(Json.Null)

  /** The functions that read steps, by the ID of the step. */
  private val decoders = Map[String, (Schema, Json) => Step](
    "replace" -> { (schema, json) =>
      val at = position(json, _, "ReplaceStep")
      ReplaceStep(at("from"), at("to"), slice(schema, json), structure(json))
    },
    "replaceAround" -> { (schema, json) =>
      val at = position(json, _, "ReplaceAroundStep")
      val inserted = slice(schema, json)
      ReplaceAroundStep(at("from"), at("to"), at("gapFrom"), at("gapTo"), inserted, at("insert"), structure(json))
    },
    "addMark" -> { (schema, json) =>
      val at = position(json, _, "AddMarkStep")
      AddMarkStep(at("from"), at("to"), mark(schema, json))
    },
    "removeMark" -> { (schema, json) =>
      val at = position(json, _, "RemoveMarkStep")
      RemoveMarkStep(at("from"), at("to"), mark(schema, json))
    },
    "markSet" -> { (schema, json) =>
      val steps = json.get("steps").collect {
        case Json.Arr(items) if items.forall(_.string("stepType").exists(Set("addMark", "removeMark"))) =>
          items.map(fromJson(schema, _)).collect { case step: InlineMarkStep => step }.to(ArraySeq)
      }
      MarkSetStep(steps.getOrElse(fail("Invalid JSON for MarkSetStep")))
    },
    "addNodeMark" -> ((schema, json) => AddNodeMarkStep(position(json, "pos", "AddNodeMarkStep"), mark(schema, json))),
    "removeNodeMark" ->
      ((schema, json) => RemoveNodeMarkStep(position(json, "pos", "RemoveNodeMarkStep"), mark(schema, json))),
    "attr" -> ((_, json) => AttrStep(position(json, "pos", "AttrStep"), attr(json, "AttrStep"), value(json))),
    "docAttr" -> ((_, json) => DocAttrStep(attr(json, "DocAttrStep"), value(json)))
  )

  def fromJson(schema: Schema, json: Json): Step =
    val id = json.string("stepType").getOrElse(invalid("Step"))
    decoders.getOrElse(id, fail(s"No step type $id defined"))(schema, json)

private def positionField(name: String, pos: Int): (String, Json) = name -> Json.Num(pos)

private def sliceFields(slice: Slice, structure: Boolean): List[(String, Json)] =
  Option.when(slice.size > 0)("slice" -> slice.toJson).toList ++ Option.when(structure)("structure" -> Json.Bool(true))

/** With `structure`, a step fails when it would overwrite content rather than only open and close tokens. */
final case class ReplaceStep(from: Int, to: Int, slice: Slice, structure: Boolean = false) extends Step:
  def id = "replace"

  def apply(doc: Node): StepResult =
    if structure && contentBetween(doc, from, to) then
      StepResult.Failed("Structure replace would overwrite content")
    else StepResult.fromReplace(doc, from, to, slice)

  override def getMap: StepMap = StepMap.of((from, to - from, slice.size))

  def invert(doc: Node): Step = ReplaceStep(from, from + slice.size, doc.slice(from, to))

  def map(mapping: Mappable): Option[Step] =
    val end = mapping.mapResult(to, -1)
    val start = mapping.mapResult(from, 1)
    Option.when(!(start.deletedAcross && end.deletedAcross)) {
      copy(from = start.pos, to = start.pos.max(end.pos))
    }

  override def merge(other: Step): Option[Step] = other match
    case ReplaceStep(otherFrom, otherTo, otherSlice, false) if !structure =>
      if from + slice.size == otherFrom && slice.openEnd == 0 && otherSlice.openStart == 0 then
        Some(ReplaceStep(from, to + (otherTo - otherFrom), join(slice, otherSlice)))
      else if otherTo == from && slice.openStart == 0 && otherSlice.openEnd == 0 then
        Some(ReplaceStep(otherFrom, to, join(otherSlice, slice)))
      else None
    case _ => None

  private def join(before: Slice, after: Slice): Slice =
    if before.size + after.size == 0 then Slice.empty
    else Slice(before.content.append(after.content), before.openStart, after.openEnd)

  protected def fields: List[(String, Json)] =
    positionField("from", from) :: positionField("to", to) :: sliceFields(slice, structure)

/** Replaces a range but keeps the part between `gapFrom` and `gapTo`, which moves to `insert` in the slice. */
final case class ReplaceAroundStep(
    from: Int,
    to: Int,
    gapFrom: Int,
    gapTo: Int,
    slice: Slice,
    insert: Int,
    structure: Boolean = false
) extends Step:
  def id = "replaceAround"

  def apply(doc: Node): StepResult =
    if structure && (contentBetween(doc, from, gapFrom) || contentBetween(doc, gapTo, to)) then
      StepResult.Failed("Structure gap-replace would overwrite content")
    else
      val gap = doc.slice(gapFrom, gapTo)
      if gap.openStart > 0 || gap.openEnd > 0 then StepResult.Failed("Gap is not a flat range")
      else
        slice.insertAt(insert, gap.content) match
          case Some(inserted) => StepResult.fromReplace(doc, from, to, inserted)
          case None => StepResult.Failed("Content does not fit in gap")

  override def getMap: StepMap =
    StepMap.of((from, gapFrom - from, insert), (gapTo, to - gapTo, slice.size - insert))

  def invert(doc: Node): Step =
    val gap = gapTo - gapFrom
    ReplaceAroundStep(
      from,
      from + slice.size + gap,
      from + insert,
      from + insert + gap,
      doc.slice(from, to).removeBetween(gapFrom - from, gapTo - from),
      gapFrom - from,
      structure
    )

  def map(mapping: Mappable): Option[Step] =
    val start = mapping.mapResult(from, 1)
    val end = mapping.mapResult(to, -1)
    val gapStart = if from == gapFrom then start.pos else mapping.map(gapFrom, -1)
    val gapEnd = if to == gapTo then end.pos else mapping.map(gapTo, 1)
    val deleted = start.deletedAcross && end.deletedAcross
    Option.when(!deleted && gapStart >= start.pos && gapEnd <= end.pos && gapStart <= gapEnd) {
      copy(from = start.pos, to = end.pos, gapFrom = gapStart, gapTo = gapEnd)
    }

  protected def fields: List[(String, Json)] =
    val positions = List("from" -> from, "to" -> to, "gapFrom" -> gapFrom, "gapTo" -> gapTo, "insert" -> insert)
    positions.map(positionField) ++ sliceFields(slice, structure)

/** Whether there is more than closing and opening tokens between two positions. */
private def contentBetween(doc: Node, from: Int, to: Int): Boolean =
  val start = doc.resolve(from)
  var distance = to - from
  var depth = start.depth
  while distance > 0 && depth > 0 && start.indexAfter(depth) == start.node(depth).childCount do
    depth -= 1
    distance -= 1
  var next = start.node(depth).maybeChild(start.indexAfter(depth))
  while distance > 0 && next.exists(!_.isLeaf) do
    next = next.flatMap(_.firstChild)
    distance -= 1
  distance > 0

/** Maps the position of a node, unless the node was deleted. */
private def mapNodePosition(pos: Int, mapping: Mappable): Option[Int] =
  val result = mapping.mapResult(pos, 1)
  Option.when(!result.deletedAfter)(result.pos)

/** Replaces the node at `pos` by `updated` without content; the content stays as the open end of the slice. */
private def replaceNode(doc: Node, pos: Int, updated: Node): StepResult =
  StepResult.fromReplace(doc, pos, pos + 1, Slice(Fragment.of(updated), 0, if updated.isLeaf then 0 else 1))

private def mapInline(fragment: Fragment, parent: Node)(change: (Node, Node) => Node): Fragment =
  Fragment.from(fragment.nodes.map { node =>
    val child = if node.content.size > 0 then node.copy(mapInline(node.content, node)(change)) else node
    if child.isInline then change(child, parent) else child
  })

/** A step that changes one mark on the inline content of a range. */
sealed trait InlineMarkStep extends Step:
  def from: Int
  def to: Int
  def mark: Mark
  def withRange(from: Int, to: Int): InlineMarkStep

  def isSameChange(other: InlineMarkStep): Boolean = other.id == id && other.mark.sameAs(mark)

  def map(mapping: Mappable): Option[InlineMarkStep] =
    val start = mapping.map(from, 1)
    val end = mapping.map(to, -1)
    Option.when(start < end)(withRange(start, end))

  override def merge(other: Step): Option[Step] = other match
    case other: InlineMarkStep if isSameChange(other) && from <= other.to && to >= other.from =>
      Some(withRange(from.min(other.from), to.max(other.to)))
    case _ => None

  protected def fields: List[(String, Json)] =
    List("mark" -> mark.toJson, positionField("from", from), positionField("to", to))

final case class AddMarkStep(from: Int, to: Int, mark: Mark) extends InlineMarkStep:
  def id = "addMark"

  def withRange(from: Int, to: Int): AddMarkStep = copy(from, to)

  def apply(doc: Node): StepResult =
    val old = doc.slice(from, to)
    val start = doc.resolve(from)
    val content = mapInline(old.content, start.node(start.sharedDepth(to))) { (node, parent) =>
      if node.isAtom && parent.nodeType.allowsMarkType(mark.markType) then node.withMarks(mark.addToSet(node.marks))
      else node
    }
    StepResult.fromReplace(doc, from, to, Slice(content, old.openStart, old.openEnd))

  def invert(doc: Node): Step =
    val steps = MarkSteps()
    doc.nodesBetween(from, to) { (node, pos, _) =>
      if node.isInline && node.isAtom then
        val added = mark.addToSet(node.marks)
        if !Mark.sameSet(added, node.marks) then
          val start = from.max(pos)
          val end = to.min(pos + node.nodeSize)
          steps.add(RemoveMarkStep(start, end, mark))
          for old <- node.marks if !old.isInSet(added) do steps.add(AddMarkStep(start, end, old))
      true
    }
    steps.combined

final case class RemoveMarkStep(from: Int, to: Int, mark: Mark) extends InlineMarkStep:
  def id = "removeMark"

  def withRange(from: Int, to: Int): RemoveMarkStep = copy(from, to)

  def apply(doc: Node): StepResult =
    val old = doc.slice(from, to)
    val content = mapInline(old.content, doc)((node, _) => node.withMarks(mark.removeFromSet(node.marks)))
    StepResult.fromReplace(doc, from, to, Slice(content, old.openStart, old.openEnd))

  def invert(doc: Node): Step =
    val steps = MarkSteps()
    doc.nodesBetween(from, to) { (node, pos, _) =>
      if node.isInline && node.isAtom && mark.isInSet(node.marks) then
        steps.add(AddMarkStep(from.max(pos), to.min(pos + node.nodeSize), mark))
      true
    }
    steps.combined

/** Several mark steps that are applied as one. None of them moves a position. */
final case class MarkSetStep(steps: ArraySeq[InlineMarkStep]) extends Step:
  def id = "markSet"

  def apply(doc: Node): StepResult = steps.foldLeft(StepResult.Applied(doc): StepResult) {
    case (StepResult.Applied(doc), step) => step.apply(doc)
    case (failed, _) => failed
  }

  def invert(doc: Node): Step = MarkSetStep(steps.map(_.invert(doc)).flatMap {
    case MarkSetStep(steps) => steps
    case step: InlineMarkStep => ArraySeq(step)
    case _ => ArraySeq.empty
  })

  def map(mapping: Mappable): Option[Step] =
    val mapped = steps.flatMap(_.map(mapping))
    Option.when(mapped.nonEmpty)(MarkSetStep(mapped))

  protected def fields: List[(String, Json)] = List("steps" -> Json.Arr(steps.map(_.toJson)))

final case class AddNodeMarkStep(pos: Int, mark: Mark) extends Step:
  def id = "addNodeMark"

  def apply(doc: Node): StepResult = doc.nodeAt(pos) match
    case None => StepResult.Failed("No node at mark step's position")
    case Some(node) =>
      replaceNode(doc, pos, node.nodeType.create(Some(node.attrs), marks = mark.addToSet(node.marks)))

  def invert(doc: Node): Step = doc.nodeAt(pos) match
    case Some(node) if mark.addToSet(node.marks).length == node.marks.length =>
      val added = mark.addToSet(node.marks)
      AddNodeMarkStep(pos, node.marks.find(!_.isInSet(added)).getOrElse(mark))
    case _ => RemoveNodeMarkStep(pos, mark)

  def map(mapping: Mappable): Option[Step] = mapNodePosition(pos, mapping).map(pos => copy(pos))

  protected def fields: List[(String, Json)] = List(positionField("pos", pos), "mark" -> mark.toJson)

final case class RemoveNodeMarkStep(pos: Int, mark: Mark) extends Step:
  def id = "removeNodeMark"

  def apply(doc: Node): StepResult = doc.nodeAt(pos) match
    case None => StepResult.Failed("No node at mark step's position")
    case Some(node) =>
      replaceNode(doc, pos, node.nodeType.create(Some(node.attrs), marks = mark.removeFromSet(node.marks)))

  def invert(doc: Node): Step =
    if doc.nodeAt(pos).exists(node => mark.isInSet(node.marks)) then AddNodeMarkStep(pos, mark) else this

  def map(mapping: Mappable): Option[Step] = mapNodePosition(pos, mapping).map(pos => copy(pos))

  protected def fields: List[(String, Json)] = List(positionField("pos", pos), "mark" -> mark.toJson)

final case class AttrStep(pos: Int, attr: String, value: Json) extends Step:
  def id = "attr"

  def apply(doc: Node): StepResult = doc.nodeAt(pos) match
    case None => StepResult.Failed("No node at attribute step's position")
    case Some(node) =>
      try
        val updated = node.nodeType.create(Some(node.attrs.updated(attr, value)), marks = node.marks)
        replaceNode(doc, pos, updated)
      catch case error: ValidationException => StepResult.Failed(error.getMessage)

  def invert(doc: Node): Step = AttrStep(pos, attr, doc.nodeAt(pos).get.attrs(attr))

  def map(mapping: Mappable): Option[Step] = mapNodePosition(pos, mapping).map(pos => copy(pos))

  protected def fields: List[(String, Json)] =
    List(positionField("pos", pos), "attr" -> Json.Str(attr), "value" -> value)

/** Sets an attribute of the document node itself. */
final case class DocAttrStep(attr: String, value: Json) extends Step:
  def id = "docAttr"

  def apply(doc: Node): StepResult =
    try StepResult.Applied(doc.nodeType.create(Some(doc.attrs.updated(attr, value)), doc.content, doc.marks))
    catch case error: ValidationException => StepResult.Failed(error.getMessage)

  def invert(doc: Node): Step = DocAttrStep(attr, doc.attrs(attr))

  def map(mapping: Mappable): Option[Step] = Some(this)

  protected def fields: List[(String, Json)] = List("attr" -> Json.Str(attr), "value" -> value)
