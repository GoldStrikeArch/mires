package program

import prosemirror.*

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** Merges the steps that can be merged with the one before them. */
def compress(steps: Iterable[Step]): collection.IndexedSeq[Step] =
  val result = mutable.ArrayBuffer.empty[Step]
  for step <- steps do
    result.lastOption.flatMap(_.merge(step)) match
      case Some(merged) => result(result.length - 1) = merged
      case None => result += step
  result

/** Moves the steps of one author over those of another, as prosemirror-collab does: undo them, apply the other
  * steps, and apply what is left of them after mapping. A step mirrors the map that undid it.
  */
private def rebase(entries: collection.IndexedSeq[Entry], over: Iterable[Step], tr: Transform): ArraySeq[Step] =
  for entry <- entries.reverseIterator do tr.step(entry.inverted)
  for step <- over do tr.step(step)
  val result = ArraySeq.newBuilder[Step]
  for
    (entry, i) <- entries.zipWithIndex
    mapFrom = entries.length - i
    mapped <- entry.step.map(tr.mapping.slice(mapFrom))
  do
    tr.maybeStep(mapped) match
      case StepResult.Applied(_) =>
        tr.mapping.setMirror(mapFrom - 1, tr.steps.length - 1)
        result += mapped
      case StepResult.Failed(_) =>
  result.result()

/** What one round of concurrent editing did. */
final case class Round(
    first: Int,
    sent: Int,
    second: Int,
    rebased: ArraySeq[Step],
    cursor: Int,
    doc: Node,
    equal: Boolean
)

/** Two authors edit the same document, and the second one's steps are rebased over the first one's. */
def collaborate(schema: Schema, editing: Editing, base: Node, burst: Int): Round =
  val first = Author(base)
  val second = Author(base)
  for _ <- 0 until burst do editing.edit(first)
  for _ <- 0 until burst do editing.edit(second)
  val sent = compress(first.log.map(_.step)).map(step => Step.fromJson(schema, step.toJson))
  val tr = Transform(second.doc)
  val rebased = rebase(second.log, sent, tr)
  editing.hash = rebased.foldLeft(editing.hash)(hashStep)
  val received = Transform(first.doc)
  rebased.foreach(received.step)
  Round(
    first.log.length,
    sent.length,
    second.log.length,
    rebased,
    tr.mapping.map(second.cursor),
    tr.doc,
    received.doc.sameAs(tr.doc)
  )
