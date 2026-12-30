package prosemirror

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** A document with the steps that made it from an earlier one. */
final class Transform(start: Node):
  private var current = start
  private val applied = mutable.ArrayBuffer.empty[Step]
  private val before = mutable.ArrayBuffer.empty[Node]
  val mapping: Mapping = Mapping()

  def doc: Node = current
  def steps: collection.IndexedSeq[Step] = applied

  /** The documents before each step. */
  def docs: collection.IndexedSeq[Node] = before

  def docChanged: Boolean = applied.nonEmpty

  /** Applies a step that must not fail. */
  def step(step: Step): this.type = maybeStep(step) match
    case StepResult.Failed(message) => throw TransformException(message)
    case StepResult.Applied(_) => this

  def maybeStep(step: Step): StepResult =
    val result = step.apply(current)
    result match
      case StepResult.Applied(doc) =>
        before += current
        applied += step
        mapping.appendMap(step.getMap)
        current = doc
      case StepResult.Failed(_) =>
    result

  /** The smallest range of the current document that covers all changes. */
  def changedRange: Option[(Int, Int)] = mapping.maps.foldLeft(Option.empty[(Int, Int)]) { (changed, map) =>
    var range = changed.map((from, to) => (map.map(from, 1), map.map(to, -1)))
    map.foreach { (_, _, start, end) =>
      range = range.map((from, to) => (from.min(start), to.max(end))).orElse(Some((start, end)))
    }
    range
  }

  def replace(from: Int, to: Int, slice: Slice = Slice.empty): this.type =
    replaceStep(doc, from, to, slice).foreach(step)
    this

  def replaceWith(from: Int, to: Int, node: Node): this.type = replace(from, to, Slice(Fragment.of(node)))

  def delete(from: Int, to: Int): this.type = replace(from, to)

  def insert(pos: Int, node: Node): this.type = replaceWith(pos, pos, node)

  def setNodeAttribute(pos: Int, attr: String, value: Json): this.type = step(AttrStep(pos, attr, value))

  def setDocAttribute(attr: String, value: Json): this.type = step(DocAttrStep(attr, value))

  def addNodeMark(pos: Int, mark: Mark): this.type = step(AddNodeMarkStep(pos, mark))

  def removeNodeMark(pos: Int, mark: Mark | MarkType): this.type =
    val marks = doc.nodeAt(pos).getOrElse(fail(s"No node at position $pos")).marks
    val found = mark match
      case mark: Mark => if mark.isInSet(marks) then ArraySeq(mark) else Mark.none
      case markType: MarkType => marks.filter(_.markType eq markType)
    for mark <- found.reverse do step(RemoveNodeMarkStep(pos, mark))
    this
