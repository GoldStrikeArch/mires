// The parser state and the helpers every part of the grammar shares. The grammar itself is mixed in,
// one trait per concern.

package acorn

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** `ecmaVersion` is the edition: 3, 5, 6 for ES2015 and so on. */
final case class Options(ecmaVersion: Int, inModule: Boolean, locations: Boolean, ranges: Boolean, comments: Boolean)

final case class Comment(isBlock: Boolean, text: String, start: Int, end: Int, loc: Option[SourceLocation], range: Option[Range])

final class SyntaxError(val message: String, val pos: Int, val loc: Position, val raisedAt: Int) extends Exception(message)

enum LabelKind:
  case Loop, Switch

/** `name` is empty for the label a loop or switch statement sets itself. */
final class Label(val name: Option[String], var kind: Option[LabelKind], var statementStart: Int = -1)

/** Positions of what is valid in a pattern or in an expression but not in both, or -1. */
final class DestructuringErrors:
  var shorthandAssign = -1
  var trailingComma = -1
  var parenthesizedAssign = -1
  var parenthesizedBind = -1
  var doubleProto = -1

  def hasExpressionErrors: Boolean = shorthandAssign >= 0 || doubleProto >= 0

/** Whether `in` ends the expression, as in the head of a `for` loop. */
enum ForInit:
  case No, Yes, Await

object Parser:
  private val whitespace =
    StickyPattern("(?:[\\n\\r\\u2028\\u2029]\\s*(:?-->.*)?|\\s|\\/\\/.*|<!--.*|\\/\\*[^]*?\\*\\/)*")
  private val moduleWhitespace = StickyPattern("(?:\\s|\\/\\/.*|\\/\\*[^]*?\\*\\/)*")
  private val stringLiteral = StickyPattern("(?:'((?:\\\\[^]|[^'\\\\])*?)'|\"((?:\\\\[^]|[^\"\\\\])*?)\")")

final class Parser(val options: Options, val input: String)
    extends Contexts,
      Tokenizer,
      Literals,
      Scopes,
      Statements,
      Declarations,
      Modules,
      Classes,
      Functions,
      Patterns,
      Objects,
      Expressions,
      Subscripts:
  import options.{ecmaVersion, inModule}

  val keywords: Set[String] = Token.keywordsOf(ecmaVersion, inModule)
  val reservedWords: ReservedWords = ReservedWords(ecmaVersion, inModule)

  var pos = 0
  var curLine = 1
  var lineStart = 0

  /** Whether the last word had an escape in it. */
  var containsEsc = false

  // The current token. `value` is the text of a word, operator, string or template element, and
  // `literal` the value of a number, string or regular expression.
  var token: Token = Token.Eof
  var value = ""
  var literal: LiteralValue = LiteralValue.Null
  var start = 0
  var end = 0
  var startLoc: Option[Position] = curPosition
  var endLoc: Option[Position] = startLoc

  // The previous token.
  var lastTokStart = 0
  var lastTokEnd = 0
  var lastTokStartLoc: Option[Position] = None
  var lastTokEndLoc: Option[Position] = None

  /** Tells a regular expression from a division, and a block from an object. */
  val context: ArrayBuffer[TokContext] = ArrayBuffer(TokContext.BraceStat)
  var exprAllowed = true
  var inTemplateElement = false

  var strict: Boolean = inModule || strictDirective(0)

  /** Where a parenthesis or a name could start an arrow function. */
  var potentialArrowAt = -1
  var potentialArrowInForAwait = false
  var statementStart = -1

  // Where `yield`, `await` and the identifier `await` were seen, or 0, for the functions they turn
  // out to be parameters of.
  var yieldPos = 0
  var awaitPos = 0
  var awaitIdentPos = 0

  var labels: ArrayBuffer[Label] = ArrayBuffer.empty

  /** Exported names without a declaration so far, with their positions. */
  val undefinedExports: mutable.LinkedHashMap[String, Int] = mutable.LinkedHashMap.empty
  val scopeStack: ArrayBuffer[Scope] = ArrayBuffer(Scope(Scope.Top))
  val privateNameStack: ArrayBuffer[PrivateNames] = ArrayBuffer.empty
  val comments: ArrayBuffer[Comment] = ArrayBuffer.empty

  if ecmaVersion >= 14 && input.startsWith("#!") then skipLineComment(2)

  def parse(): Program =
    val (start, startLoc) = (this.start, this.startLoc)
    nextToken()
    parseTopLevel(start, startLoc)

  // Characters

  def codeAt(index: Int): Int = if index < input.length then input.charAt(index) else End

  def fullCodeAt(index: Int): Int = if index < input.length then input.codePointAt(index) else End

  /** The end of the white space and comments at `index`, for looking ahead. */
  def skipSpaceFrom(index: Int): Int =
    val pattern = if inModule then Parser.moduleWhitespace else Parser.whitespace
    pattern.endOfMatch(input, index).getOrElse(index)

  def hasLineBreak(from: Int, to: Int): Boolean = containsLineBreak(input.substring(from, to))

  // Nodes

  def curPosition: Option[Position] = Option.when(options.locations)(Position(curLine, pos - lineStart))

  def finishNode[T <: Node](node: T, start: Int, startLoc: Option[Position]): T =
    finishNodeAt(node, start, startLoc, lastTokEnd, lastTokEndLoc)

  def finishNodeAt[T <: Node](node: T, start: Int, startLoc: Option[Position], end: Int, endLoc: Option[Position]): T =
    node.start = start
    node.end = end
    node.loc = for start <- startLoc; end <- endLoc yield SourceLocation(start, end)
    if options.ranges then node.range = Some(Range(start, end))
    node

  // Errors

  def raise(pos: Int, message: String): Nothing =
    val loc = lineInfo(input, pos)
    throw SyntaxError(s"$message (${loc.line}:${loc.column})", pos, loc, this.pos)

  def unexpected(pos: Int = start): Nothing = raise(pos, "Unexpected token")

  // Tokens

  def eat(token: Token): Boolean =
    val found = this.token == token
    if found then next()
    found

  def expect(token: Token): Unit = if !eat(token) then unexpected()

  def isContextual(name: String): Boolean = token == Token.Name && value == name && !containsEsc

  def eatContextual(name: String): Boolean =
    val found = isContextual(name)
    if found then next()
    found

  def expectContextual(name: String): Unit = if !eatContextual(name) then unexpected()

  def hasLineBreakBeforeToken: Boolean = hasLineBreak(lastTokEnd, start)

  def canInsertSemicolon: Boolean = token == Token.Eof || token == Token.BraceR || hasLineBreakBeforeToken

  def semicolon(): Unit = if !eat(Token.Semi) && !canInsertSemicolon then unexpected()

  /** Whether a list ends after a trailing comma; also eats the closing token. */
  def afterTrailingComma(close: Token): Boolean = eat(close)

  // Destructuring errors

  def checkPatternErrors(errors: DestructuringErrors, isAssign: Boolean): Unit =
    if errors.trailingComma > -1 then raise(errors.trailingComma, "Comma is not permitted after the rest element")
    val parens = if isAssign then errors.parenthesizedAssign else errors.parenthesizedBind
    if parens > -1 then raise(parens, if isAssign then "Assigning to rvalue" else "Parenthesized pattern")

  def checkExpressionErrors(errors: DestructuringErrors): Unit =
    if errors.shorthandAssign >= 0 then
      raise(errors.shorthandAssign, "Shorthand property assignments are valid only in destructuring patterns")
    if errors.doubleProto >= 0 then raise(errors.doubleProto, "Redefinition of __proto__ property")

  def checkYieldAwaitInDefaultParams(): Unit =
    if yieldPos != 0 && (awaitPos == 0 || yieldPos < awaitPos) then raise(yieldPos, "Yield expression cannot be a default value")
    if awaitPos != 0 then raise(awaitPos, "Await expression cannot be a default value")

  // Directives

  /** Whether a `"use strict"` directive is in the prologue at `from`. */
  def strictDirective(from: Int): Boolean =
    @annotation.tailrec
    def search(from: Int): Boolean =
      val start = skipSpaceFrom(from)
      Parser.stringLiteral.endOfMatch(input, start) match
        case None => false
        case Some(end) if input.substring(start + 1, end - 1) == "use strict" => endsDirective(end)
        case Some(end) =>
          val next = skipSpaceFrom(end)
          search(if codeAt(next) == ';' then next + 1 else next)
    ecmaVersion >= 5 && search(from)

  /** Whether the text after a directive's string cannot continue the expression. */
  private def endsDirective(stringEnd: Int): Boolean =
    val end = skipSpaceFrom(stringEnd)
    end == input.length || {
      val after = codeAt(end + 1)
      input.charAt(end) match
        case ';' | '}' => true
        case _ if !hasLineBreak(stringEnd, end) => false
        case '(' | '`' | '.' | '[' | '/' | '*' | '%' | '<' | '>' | '=' | ',' | '?' | '^' | '&' => false
        case next @ ('+' | '-') => after == next
        case '!' => after != '='
        case 'i' => !isKeywordOperatorAt(end)
        case _ => true
    }

  /** Whether `in` or `instanceof` is at `pos`. */
  private def isKeywordOperatorAt(pos: Int): Boolean =
    var end = pos + 1
    while end < input.length && end < pos + 11 && isIdentifierChar(fullCodeAt(end)) do end += unitsOf(fullCodeAt(end))
    val word = input.substring(pos, end)
    codeAt(end) != '\\' && (word == "in" || word == "instanceof")
