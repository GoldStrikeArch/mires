// Entry of the Scala.js port: the seeded program of libraries/prosemirror/program.mjs. The input is read in
// place through a facade trait. `run` is a native ES module export.

package program

import prosemirror.*

import scala.collection.immutable.ArraySeq
import scala.scalajs.js
import scala.scalajs.js.JSConverters.*
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native
trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Int = js.native
  val blocks: Int = js.native
  val edits: Int = js.native
  val undo: Int = js.native
  val rounds: Int = js.native
  val burst: Int = js.native
  val expressions: js.Array[String] = js.native
  val probe: Boolean = js.native
  val detail: Boolean = js.native

private def toJs(json: Json): js.Any = json match
  case Json.Null => null
  case Json.Bool(value) => value
  case Json.Num(value) => value
  case Json.Str(value) => value
  case Json.Arr(items) => items.map(toJs).toJSArray
  case Json.Obj(fields) => js.Dynamic.literal.applyDynamic("apply")(fields.map((name, value) => name -> toJs(value)).toSeq*)

private def stepsToJs(steps: Iterable[Step]): js.Array[js.Any] = steps.map(step => toJs(step.toJson)).toJSArray

private def describe(doc: Node): js.Array[js.Any] =
  doc.check()
  val size = doc.content.size
  js.Array(size, doc.childCount, hashNode(0, doc), hashString(0, doc.textBetween(0, size, "\n", "\ufffc")))

private def difference(a: Node, b: Node): js.Any =
  val difference =
    for
      start <- findDiffStart(a.content, b.content)
      end <- findDiffEnd(a.content, b.content, a.content.size, b.content.size)
    yield js.Array(start, end.a, end.b)
  difference.orNull

private def roundToJs(round: Round): js.Array[js.Any] =
  js.Array[js.Any](round.first, round.sent, round.second, round.rebased.length, round.cursor) ++
    describe(round.doc) ++ js.Array[js.Any](round.equal)

@JSExportTopLevel("run")
def run(input: Input): js.Object =
  val schema = Schema(nodeSpecs, markSpecs)
  val random = Mulberry32(input.seed)
  val content = Content(schema, random, Mulberry32(input.seed + input.salt))
  val editing = Editing(random, Commands(content))

  val expressions = input.expressions.map(source => message(ContentMatch.parse(source, schema.nodes)))
  val start = content.document(input.blocks)
  val probes = if input.probe then probe(content, start) else ArraySeq.empty[String]

  val author = Author(start)
  for _ <- 0 until input.edits do editing.edit(author)
  val edited = author.doc
  val saved = Node.fromJson(schema, edited.toJson)

  val tr = Transform(edited)
  val undone = replay(tr, author.done, input.undo, _.inverted)
  val middle = tr.doc
  replay(tr, undone, undone.length, _.step)

  val rounds = ArraySeq.unfold((tr.doc, 0)) { (doc, count) =>
    Option.when(count < input.rounds) {
      val round = collaborate(schema, editing, doc, input.burst)
      (round, (round.doc, count + 1))
    }
  }
  val shared = rounds.lastOption.fold(tr.doc)(_.doc)
  val history = compress(author.log.map(_.step))

  val result = js.Dynamic.literal(
    expressions = expressions,
    probes = probes.toJSArray,
    phases = js.Array(start, edited, middle).map(describe),
    operations = editing.tallies.map(tally => js.Array(tally.applied, tally.idle, tally.rejected)).toJSArray,
    steps = js.Array(author.log.length, history.length, author.done.length, undone.length),
    differences = js.Array(difference(start, edited), difference(edited, middle), difference(edited, shared)),
    restored = js.Array(saved.sameAs(edited), tr.doc.sameAs(edited)),
    rounds = rounds.map(roundToJs).toJSArray,
    hash = editing.hash
  )
  if input.detail then
    result.detail = js.Dynamic.literal(
      start = toJs(start.toJson),
      steps = stepsToJs(history),
      rejections = editing.rejections.toJSArray,
      edited = toJs(edited.toJson),
      middle = middle.toString,
      rebased = rounds.map(round => stepsToJs(round.rebased)).toJSArray,
      shared = toJs(shared.toJson)
    )
  result
