package program

import prosemirror.*

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** A step with the step that undoes it. */
final case class Entry(step: Step, inverted: Step)

/** An author's copy of the document, with a log of all its steps and a history that can be undone. */
final class Author(var doc: Node):
  var cursor = 0
  var anchors = ArraySeq(0, 0, 0, 0)
  val log = mutable.ArrayBuffer.empty[Entry]
  val done = mutable.ArrayBuffer.empty[Entry]
  val undone = mutable.ArrayBuffer.empty[Entry]

/** Applies up to `count` entries from the top of a history stack, and returns them. */
def replay(tr: Transform, stack: collection.Seq[Entry], count: Int, direction: Entry => Step): ArraySeq[Entry] =
  val entries = stack.takeRight(count).reverseIterator.to(ArraySeq)
  for entry <- entries do tr.step(direction(entry))
  entries

/** How often an operation was applied, had nothing to do, and was rejected. */
final class Tally:
  var applied = 0
  var idle = 0
  var rejected = 0

private enum Operation:
  case Command(run: (Transform, Choice) => Unit)
  case Undo, Redo

/** Makes random edits, and keeps the running hash and the counts. */
final class Editing(random: Mulberry32, commands: Commands):
  var hash = 0
  val rejections = mutable.ArrayBuffer.empty[String]

  /** The operations of an edit and their weights, in percent. */
  private val operations = Vector(
    Operation.Command(commands.typeText) -> 26,
    Operation.Command(commands.backspace) -> 12,
    Operation.Command(commands.deleteRange) -> 6,
    Operation.Command(commands.toggleMark) -> 10,
    Operation.Command(commands.split) -> 8,
    Operation.Command(commands.join) -> 6,
    Operation.Command(commands.wrap) -> 5,
    Operation.Command(commands.lift) -> 5,
    Operation.Command(commands.setBlockType) -> 5,
    Operation.Command(commands.paste) -> 5,
    Operation.Command(commands.insertNode) -> 3,
    Operation.Command(commands.setAttrs) -> 3,
    Operation.Command(commands.nodeMark) -> 1,
    Operation.Command(commands.move) -> 1,
    Operation.Command(commands.raw) -> 2,
    Operation.Undo -> 1,
    Operation.Redo -> 1
  )
  val tallies: Vector[Tally] = operations.map(_ => Tally())

  def edit(author: Author): Unit =
    var roll = random.below(100)
    var index = 0
    while roll >= operations(index)._2 do
      roll -= operations(index)._2
      index += 1
    val jump = random.next()
    val at = random.next()
    val span = random.next()
    val far = random.next()
    val pick = random.below(0x10000)
    val doc = author.doc
    val near = (author.cursor + (at * 41).toInt - 20).min(doc.content.size).max(0)
    val from = if jump < 0.2 then anywhere(doc, at) else settle(doc, near)
    val to = after(doc, from, span * span * 24)
    val tally = tallies(index)
    try
      val applied = run(operations(index)._1, author, Choice(from, to, span, far, pick))
      if applied then tally.applied += 1 else tally.idle += 1
    catch
      case error: ProseMirrorException =>
        tally.rejected += 1
        hash = hashString(hash, error.getMessage)
        rejections += error.getMessage

  /** Runs an operation, and returns whether it did anything. */
  private def run(operation: Operation, author: Author, choice: Choice): Boolean =
    val tr = Transform(author.doc)
    val count = 1 + choice.pick % 16
    operation match
      case Operation.Command(command) =>
        command(tr, choice)
        if tr.docChanged then
          author.done ++= commit(author, tr, choice.from)
          author.undone.clear()
        tr.docChanged
      case Operation.Undo => travel(author, tr, choice.from, count, author.done, author.undone, _.inverted)
      case Operation.Redo => travel(author, tr, choice.from, count, author.undone, author.done, _.step)

  /** Moves a run of entries from one history stack to the other. */
  private def travel(
      author: Author,
      tr: Transform,
      at: Int,
      count: Int,
      source: mutable.ArrayBuffer[Entry],
      target: mutable.ArrayBuffer[Entry],
      direction: Entry => Step
  ): Boolean =
    val entries = replay(tr, source, count, direction)
    commit(author, tr, at)
    source.dropRightInPlace(entries.length)
    target ++= entries
    entries.nonEmpty

  // The library checks the nodes along the edges of a replacement only. When it closes an open node of a slice,
  // the result can have invalid content, and undoing that step would fail later.
  private def validate(doc: Node, from: Int, to: Int): Unit = doc.nodesBetween(from, to) { (node, _, _) =>
    node.nodeType.checkContent(node.content)
    true
  }

  private def commit(author: Author, tr: Transform, from: Int): ArraySeq[Entry] =
    val range = tr.changedRange
    for (from, to) <- range do validate(tr.doc, from, to)
    val entries = tr.steps.lazyZip(tr.docs).map((step, doc) => Entry(step, step.invert(doc))).to(ArraySeq)
    for entry <- entries do hash = hashStep(hashStep(hash, entry.step), entry.inverted)
    author.log ++= entries
    tr.mapping.maps.foldLeft(StepMap.empty)(_.compose(_)).foreach { (oldStart, oldEnd, newStart, newEnd) =>
      hash = List(oldStart, oldEnd, newStart, newEnd).foldLeft(hash)(mix)
    }
    author.anchors = author.anchors.zipWithIndex.map { (pos, i) =>
      val result = tr.mapping.mapResult(pos, if i % 2 == 1 then 1 else -1)
      val flags = List(result.deleted, result.deletedBefore, result.deletedAfter, result.deletedAcross)
      hash = mix(mix(hash, result.pos), flags.foldRight(0)((flag, bits) => bits * 2 + (if flag then 1 else 0)))
      if result.deleted then from else result.pos
    }
    author.cursor = range.fold(from)((_, to) => to)
    hash = mix(mix(hash, tr.mapping.invert.map(author.cursor, -1)), tr.doc.content.size)
    author.doc = tr.doc
    entries
