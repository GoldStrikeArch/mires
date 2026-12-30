package prosemirror

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** Collects mark steps, and extends the last one when the next is of the same kind and starts at its end. */
private final class MarkSteps:
  private val steps = mutable.ArrayBuffer.empty[InlineMarkStep]

  def add(step: InlineMarkStep): Unit = steps.lastOption match
    case Some(last) if last.to == step.from && last.isSameChange(step) =>
      steps(steps.length - 1) = step.withRange(last.from, step.to)
    case _ => steps += step

  def result: ArraySeq[InlineMarkStep] = steps.to(ArraySeq)

  /** One step for all. */
  def combined: Step = if steps.length == 1 then steps.head else MarkSetStep(result)

private final class MarkRun(val style: Mark, val from: Int, var to: Int, var step: Int)

private val newline = "\r?\n|\r".r

extension (tr: Transform)
  def addMark(from: Int, to: Int, mark: Mark): Unit =
    val added = MarkSteps()
    tr.doc.nodesBetween(from, to) { (node, pos, parent) =>
      val allowed = parent.exists(_.nodeType.allowsMarkType(mark.markType))
      if node.isInline && !mark.isInSet(node.marks) && allowed then
        added.add(AddMarkStep(pos.max(from), (pos + node.nodeSize).min(to), mark))
      true
    }
    added.result.foreach(tr.step)

  def removeMark(from: Int, to: Int, mark: Mark | MarkType): Unit = mark match
    case mark: Mark => removeMarks(from, to)(mark.sameAs)
    case markType: MarkType => removeMarks(from, to)(_.markType eq markType)

  def removeAllMarks(from: Int, to: Int): Unit = removeMarks(from, to)(_ => true)

  private def removeMarks(from: Int, to: Int)(select: Mark => Boolean): Unit =
    val matched = mutable.ArrayBuffer.empty[MarkRun]
    var step = 0
    tr.doc.nodesBetween(from, to) { (node, pos, _) =>
      if node.isInline && node.isAtom then
        step += 1
        val end = (pos + node.nodeSize).min(to)
        for style <- node.marks if select(style) do
          // A run of nodes with the same mark becomes one step.
          matched.findLast(run => run.step == step - 1 && style.sameAs(run.style)) match
            case Some(run) =>
              run.to = end
              run.step = step
            case None => matched += MarkRun(style, pos.max(from), end, step)
      true
    }
    for run <- matched do tr.step(RemoveMarkStep(run.from, run.to, run.style))

  /** Removes what a node of `parentType` cannot hold from the node at `pos`, whose content starts in `start`. */
  private[prosemirror] def clearIncompatible(
      pos: Int,
      parentType: NodeType,
      start: ContentMatch,
      clearNewlines: Boolean
  ): Unit =
    val replacements = mutable.ArrayBuffer.empty[Step]
    var state = start
    var end = pos + 1
    for child <- tr.doc.nodeAt(pos).get.content.nodes do
      val current = end
      end += child.nodeSize
      state.matchType(child.nodeType) match
        case None => replacements += ReplaceStep(current, end, Slice.empty)
        case Some(next) =>
          state = next
          for mark <- child.marks if !parentType.allowsMarkType(mark.markType) do
            tr.step(RemoveMarkStep(current, end, mark))
          child match
            case child: TextNode if clearNewlines && parentType.whitespace != Whitespace.Pre =>
              lazy val space = parentType.schema.text(" ", parentType.allowedMarks(child.marks))
              for found <- newline.findAllMatchIn(child.text) do
                replacements += ReplaceStep(current + found.start, current + found.end, Slice(Fragment.of(space)))
            case _ =>
    if !state.validEnd then
      val fill = state.fillBefore(Fragment.empty, toEnd = true).get
      tr.replace(end, end, Slice(fill))
    replacements.reverseIterator.foreach(tr.step)
