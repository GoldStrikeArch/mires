// acorn 8.19.2's `parse`. Entry of the Scala.js port: parses every source and walks its AST. `run`
// is a native ES module export.

package acorn

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native
trait Input extends js.Object:
  val sources: js.Array[String] = js.native
  val sourceType: String = js.native
  val ecmaVersion: Int = js.native
  val locations: Boolean = js.native
  val ranges: Boolean = js.native
  val comments: Boolean = js.native
  val detail: Boolean = js.native

object Main:
  @JSExportTopLevel("run")
  def run(input: Input): js.Dictionary[js.Any] =
    val options = Options(
      ecmaVersion = if input.ecmaVersion >= 2015 then input.ecmaVersion - 2009 else input.ecmaVersion,
      inModule = input.sourceType == "module",
      locations = input.locations,
      ranges = input.ranges,
      comments = input.comments,
    )
    js.Dictionary("files" -> input.sources.map(parseSource(_, options, input.detail)))

  private def parseSource(source: String, options: Options, detail: Boolean): Json =
    val parser = Parser(options, source)
    try accepted(parser.parse(), parser.comments.toIndexedSeq, detail)
    catch
      case error: SyntaxError =>
        js.Dictionary(
          "ok" -> false,
          "message" -> error.message,
          "pos" -> error.pos,
          "line" -> error.loc.line,
          "column" -> error.loc.column,
          "raisedAt" -> error.raisedAt,
        )

  private def accepted(program: Program, comments: IndexedSeq[Comment], detail: Boolean): Json =
    val digest = Digest()
    digest.node(program)
    comments.foreach(digest.comment)
    val types: Json = js.Dictionary()
    for (nodeType, count) <- digest.types do types(nodeType.toString) = count
    val result: Json = js.Dictionary(
      "ok" -> true,
      "nodes" -> digest.nodes,
      "types" -> types,
      "comments" -> comments.length,
      "hash" -> digest.hash,
    )
    if detail then
      result("tree") = Tree.of(program)
      result("commentList") = comments.map(Tree.of).toJSArray
    result
