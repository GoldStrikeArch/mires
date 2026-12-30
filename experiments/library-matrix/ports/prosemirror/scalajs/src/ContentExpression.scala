package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** A parsed content expression. */
enum Expression:
  case Choice(options: ArraySeq[Expression])
  case Sequence(parts: ArraySeq[Expression])
  case Plus(inner: Expression)
  case Star(inner: Expression)
  case Optional(inner: Expression)

  /** `max` is empty for an open range. */
  case Range(min: Int, max: Option[Int], inner: Expression)
  case Name(nodeType: NodeType)

def failExpression(source: String, message: String): Nothing = fail(s"$message (in content expression '$source')")

final class ExpressionParser(source: String, nodeTypes: Map[String, NodeType]):
  // ECMAScript whitespace differs from the Java regex classes for horizontal and vertical space.
  private val tokens =
    """\w+|[^\w\s\xA0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000\uFEFF]""".r.findAllIn(source).to(ArraySeq)
  private var pos = 0

  /** Whether the names so far are inline nodes. */
  private var inline: Option[Boolean] = None

  /** The parsed expression, or nothing if the source is empty. */
  def parse(): Option[Expression] = Option.when(tokens.nonEmpty) {
    val expression = parseExpression()
    if pos < tokens.length then error("Unexpected trailing text")
    expression
  }

  private def error(message: String): Nothing = failExpression(source, message)

  private def next: Option[String] = tokens.lift(pos)

  private def nextOrUndefined: String = next.getOrElse("undefined")

  private def eat(token: String): Boolean =
    val found = next.contains(token)
    if found then pos += 1
    found

  private def parseExpression(): Expression =
    val options = mutable.ArrayBuffer(parseSequence())
    while eat("|") do options += parseSequence()
    single(options.to(ArraySeq), Expression.Choice(_))

  private def parseSequence(): Expression =
    val parts = mutable.ArrayBuffer(parseSubscript())
    while next.exists(token => token != ")" && token != "|") do parts += parseSubscript()
    single(parts.to(ArraySeq), Expression.Sequence(_))

  private def parseSubscript(): Expression =
    @tailrec def subscripts(expression: Expression): Expression =
      if eat("+") then subscripts(Expression.Plus(expression))
      else if eat("*") then subscripts(Expression.Star(expression))
      else if eat("?") then subscripts(Expression.Optional(expression))
      else if eat("{") then subscripts(parseRange(expression))
      else expression
    subscripts(parseAtom())

  private def parseNumber(): Int =
    val number = nextOrUndefined.toIntOption.getOrElse(error(s"Expected number, got '$nextOrUndefined'"))
    pos += 1
    number

  private def parseRange(inner: Expression): Expression =
    val min = parseNumber()
    val max =
      if !eat(",") then Some(min)
      else if next.contains("}") then None
      else Some(parseNumber())
    if !eat("}") then error("Unclosed braced range")
    Expression.Range(min, max, inner)

  private def resolveName(name: String): ArraySeq[NodeType] = nodeTypes.get(name) match
    case Some(nodeType) => ArraySeq(nodeType)
    case None =>
      val types = nodeTypes.values.filter(_.isInGroup(name)).to(ArraySeq)
      if types.isEmpty then error(s"No node type or group '$name' found")
      types

  private def parseAtom(): Expression =
    if eat("(") then
      val expression = parseExpression()
      if !eat(")") then error("Missing closing paren")
      expression
    else if !next.exists(_.matches("\\w+")) then error(s"Unexpected token '$nextOrUndefined'")
    else
      val options = for nodeType <- resolveName(nextOrUndefined) yield
        if inline.exists(_ != nodeType.isInline) then error("Mixing inline and block content")
        inline = Some(nodeType.isInline)
        Expression.Name(nodeType)
      pos += 1
      single(options, Expression.Choice(_))

  private def single(list: ArraySeq[Expression], combine: ArraySeq[Expression] => Expression): Expression =
    if list.length == 1 then list(0) else combine(list)
