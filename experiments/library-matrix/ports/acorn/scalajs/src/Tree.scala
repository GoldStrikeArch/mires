// The ESTree JSON of the `detail` cases.

package acorn

import scala.collection.IndexedSeq as Seq
import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

type Json = js.Dictionary[js.Any]

final class Tree private (json: Json) extends Sink:
  def text(name: String, text: String): Unit = json(name) = text

  def optionalText(name: String, text: Option[String]): Unit = json(name) = text.fold[js.Any](null)(text => text)

  def flag(name: String, value: Boolean): Unit = json(name) = value

  def child(name: String, node: Node): Unit = json(name) = Tree.of(node)

  def optionalChild(name: String, node: Option[Node]): Unit = json(name) = Tree.ofOption(node)

  def list(name: String, nodes: Seq[Node]): Unit = json(name) = nodes.map(Tree.of).toJSArray

  def optionalList(name: String, nodes: Seq[Option[Node]]): Unit = json(name) = nodes.map(Tree.ofOption).toJSArray

  def value(value: LiteralValue): Unit = value match
    case LiteralValue.Null => json("value") = null
    case LiteralValue.Bool(value) => json("value") = value
    case LiteralValue.Number(value) => json("value") = value
    case LiteralValue.Text(value) => json("value") = value
    case LiteralValue.BigInteger(digits) =>
      json("value") = null
      json("bigint") = digits
    case LiteralValue.Pattern(pattern, flags, isValid) =>
      json("value") = if isValid then js.Dictionary[js.Any]() else null
      json("regex") = js.Dictionary[js.Any]("pattern" -> pattern, "flags" -> flags)

object Tree:
  def of(node: Node): Json =
    val json: Json = js.Dictionary("type" -> node.nodeType.toString)
    span(json, node.start, node.end, node.loc, node.range)
    node.fields(Tree(json))
    json

  def ofOption(node: Option[Node]): js.Any = node.fold[js.Any](null)(of)

  def of(comment: Comment): Json =
    val json: Json = js.Dictionary("type" -> (if comment.isBlock then "Block" else "Line"))
    span(json, comment.start, comment.end, comment.loc, comment.range)
    json("value") = comment.text
    json

  private def span(json: Json, start: Int, end: Int, loc: Option[SourceLocation], range: Option[Range]): Unit =
    json("start") = start
    json("end") = end
    for loc <- loc do json("loc") = js.Dictionary[js.Any]("start" -> position(loc.start), "end" -> position(loc.end))
    for range <- range do json("range") = js.Array(range.start, range.end)

  private def position(position: Position): Json = js.Dictionary("line" -> position.line, "column" -> position.column)
