// Patterns: parsing them, converting expressions to them and checking what they assign to.

package acorn

import scala.collection.IndexedSeq as Seq
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

trait Patterns:
  self: Parser =>

  import options.ecmaVersion

  // Conversion

  /** Gives a converted node the span of the node it replaces. */
  private def withSpanOf(node: Node)(pattern: Node): Node =
    pattern.start = node.start
    pattern.end = node.end
    pattern.loc = node.loc
    pattern.range = node.range
    pattern

  /** Turns an expression into the pattern it spells. `isBinding` rules out member expressions. */
  def toAssignable(node: Node, isBinding: Boolean, errors: Option[DestructuringErrors] = None): Node =
    def convert(node: Node) = toAssignable(node, isBinding)
    if ecmaVersion < 6 then
      errors.foreach(checkPatternErrors(_, isAssign = true))
      node
    else
      node match
        case Identifier(name) if inAsync && name == "await" => raise(node.start, "Cannot use 'await' as identifier inside an async function")
        case _: (Identifier | ObjectPattern | ArrayPattern | AssignmentPattern | RestElement) => node
        case ObjectExpression(properties) =>
          errors.foreach(checkPatternErrors(_, isAssign = true))
          withSpanOf(node)(ObjectPattern(properties.map(property => checkRestProperty(convert(property)))))
        case property: Property =>
          if property.kind != "init" then raise(property.key.start, "Object pattern can't contain getter or setter")
          withSpanOf(node)(property.copy(value = convert(property.value)))
        case ArrayExpression(elements) =>
          errors.foreach(checkPatternErrors(_, isAssign = true))
          val patterns = elements.map(_.map(convert))
          checkLastBinding(patterns.lastOption.flatten, isBinding)
          withSpanOf(node)(ArrayPattern(patterns))
        case SpreadElement(argument) =>
          val pattern = convert(argument)
          if pattern.isInstanceOf[AssignmentPattern] then raise(pattern.start, "Rest elements cannot have a default value")
          withSpanOf(node)(RestElement(pattern))
        case AssignmentExpression(operator, left, right) =>
          if operator != "=" then raise(left.end, "Only '=' operator can be used for specifying default value.")
          withSpanOf(node)(AssignmentPattern(convert(left), right))
        case _: ChainExpression => raise(node.start, "Optional chaining cannot appear in left-hand side")
        case _: MemberExpression if !isBinding => node
        case _ => raise(node.start, "Assigning to rvalue")

  private def checkRestProperty(property: Node): Node = property match
    case RestElement(argument: (ArrayPattern | ObjectPattern)) => unexpected(argument.start)
    case _ => property

  /** ES2015 allows only a name after the dots of a rest binding. */
  def checkLastBinding(last: Option[Node], isBinding: Boolean): Unit = last match
    case Some(RestElement(argument)) if ecmaVersion == 6 && isBinding && !argument.isInstanceOf[Identifier] =>
      unexpected(argument.start)
    case _ =>

  // Parsing

  def parseSpread(errors: Option[DestructuringErrors]): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    next()
    finishNode(SpreadElement(parseMaybeAssign(ForInit.No, errors)), start, startLoc)

  def parseRestBinding(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    next()
    if ecmaVersion == 6 && token != Token.Name then unexpected()
    finishNode(RestElement(parseBindingAtom()), start, startLoc)

  def parseBindingAtom(): Node = token match
    case Token.BracketL if ecmaVersion >= 6 =>
      val (start, startLoc) = (this.start, this.startLoc)
      next()
      val elements = parseBindingList(Token.BracketR, allowTrailingComma = true, Option(_), hole = Some(None))
      finishNode(ArrayPattern(elements), start, startLoc)
    case Token.BraceL if ecmaVersion >= 6 => parseObj(isPattern = true)
    case _ => parseIdent(liberal = false)

  /** Only array patterns have a `hole`. */
  def parseBindingList[E](
      close: Token,
      allowTrailingComma: Boolean,
      element: Node => E,
      hole: Option[E],
  ): ArrayBuffer[E] =
    val elements = ArrayBuffer.empty[E]
    var first = true
    var done = eat(close)
    while !done do
      if first then first = false else expect(Token.Comma)
      if hole.nonEmpty && token == Token.Comma then
        elements ++= hole
        done = eat(close)
      else if allowTrailingComma && afterTrailingComma(close) then done = true
      else if token == Token.Ellipsis then
        elements += element(parseRestBinding())
        if token == Token.Comma then raise(start, "Comma is not permitted after the rest element")
        expect(close)
        done = true
      else
        elements += element(parseMaybeDefault(start, startLoc, parseBindingAtom()))
        done = eat(close)
    elements

  /** Parses the default value of a binding, if it has one. */
  def parseMaybeDefault(start: Int, startLoc: Option[Position], left: Node): Node =
    if ecmaVersion < 6 || !eat(Token.Eq) then left
    else finishNode(AssignmentPattern(left, parseMaybeAssign()), start, startLoc)

  // Checks

  /** Checks one target of a binding, or of an assignment if there is no `binding`. `checkClashes`
    * holds the names of a parameter list so far, if duplicates are an error.
    */
  def checkLValSimple(node: Node, binding: Option[Binding] = None, checkClashes: Option[mutable.Set[String]] = None): Unit =
    node match
      case Identifier(name) =>
        if strict && reservedWords.forbidsStrictBinding(name) then
          raise(node.start, s"${if binding.isDefined then "Binding" else "Assigning to"} $name in strict mode")
        for binding <- binding do
          if binding == Binding.Lexical && name == "let" then raise(node.start, "let is disallowed as a lexically bound name")
          if !checkClashes.forall(_.add(name)) then raise(node.start, "Argument name clash")
          declareName(name, binding, node.start)
      case _: ChainExpression => raise(node.start, "Optional chaining cannot appear in left-hand side")
      case _: MemberExpression => if binding.isDefined then raise(node.start, "Binding member expression")
      case _ => raise(node.start, if binding.isDefined then "Binding rvalue" else "Assigning to rvalue")

  def checkLValPattern(node: Node, binding: Option[Binding] = None, checkClashes: Option[mutable.Set[String]] = None): Unit =
    node match
      case ObjectPattern(properties) => for property <- properties do checkLValInnerPattern(property, binding, checkClashes)
      case ArrayPattern(elements) =>
        for element <- elements; pattern <- element do checkLValInnerPattern(pattern, binding, checkClashes)
      case _ => checkLValSimple(node, binding, checkClashes)

  def checkLValInnerPattern(node: Node, binding: Option[Binding], checkClashes: Option[mutable.Set[String]]): Unit = node match
    case property: Property => checkLValInnerPattern(property.value, binding, checkClashes)
    case AssignmentPattern(left, _) => checkLValPattern(left, binding, checkClashes)
    case RestElement(argument) => checkLValPattern(argument, binding, checkClashes)
    case _ => checkLValPattern(node, binding, checkClashes)
