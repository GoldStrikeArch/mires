package prosemirror

import scala.collection.immutable.ArraySeq

/** A piece of information that is attached to a node, such as emphasis or a link. */
final class Mark(val markType: MarkType, val attrs: Attrs):
  /** The set with this mark added, in the order of the schema and without the marks it excludes. */
  def addToSet(set: ArraySeq[Mark]): ArraySeq[Mark] =
    val unchanged = set.exists(other =>
      sameAs(other) || (!markType.excludes(other.markType) && other.markType.excludes(markType)))
    if unchanged then set
    else
      val (before, after) = set.filterNot(other => markType.excludes(other.markType)).span(_.markType.rank <= markType.rank)
      (before :+ this) ++ after

  def removeFromSet(set: ArraySeq[Mark]): ArraySeq[Mark] = set.indexWhere(sameAs) match
    case -1 => set
    case index => set.patch(index, Mark.none, 1)

  def isInSet(set: ArraySeq[Mark]): Boolean = set.exists(sameAs)

  def sameAs(other: Mark): Boolean = (this eq other) || ((markType eq other.markType) && attrs == other.attrs)

  def toJson: Json =
    val name = "type" -> Json.Str(markType.name)
    if attrs.isEmpty then Json.obj(name) else Json.obj(name, "attrs" -> Json.Obj(attrs))

object Mark:
  val none: ArraySeq[Mark] = ArraySeq.empty

  def fromJson(schema: Schema, json: Option[Json]): Mark = json match
    case Some(json: Json.Obj) =>
      val name = json.string("type").getOrElse("undefined")
      schema.marks.getOrElse(name, fail(s"There is no mark type $name in this schema")).create(json.attrs)
    case _ => fail("Invalid input for Mark.fromJSON")

  def sameSet(a: ArraySeq[Mark], b: ArraySeq[Mark]): Boolean = (a eq b) || a.corresponds(b)(_.sameAs(_))

  def setFrom(marks: ArraySeq[Mark]): ArraySeq[Mark] = if marks.isEmpty then none else marks.sortBy(_.markType.rank)
