// Object literals and patterns.

package acorn

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** The name of a property or class element. */
final case class PropertyKey(key: Node, computed: Boolean):
  def isNamed(name: String): Boolean = !computed && (key match
    case Identifier(`name`) | Literal(LiteralValue.Text(`name`), _) => true
    case _ => false
  )

/** What an object literal has defined so far. The names are used before ES2015, where no property may
  * be defined twice.
  */
final class PropertyHash:
  var proto = false
  val names: mutable.Map[String, PropertyHash.Definitions] = mutable.HashMap.empty

object PropertyHash:
  final class Definitions:
    var init = false
    var get = false
    var set = false

trait Objects:
  self: Parser =>

  import options.ecmaVersion

  /** Parses an object, which turns out to be a pattern if an assignment follows. */
  def parseObj(isPattern: Boolean, errors: Option[DestructuringErrors] = None): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val propertyHash = PropertyHash()
    val properties = ArrayBuffer.empty[Node]
    next()
    while !eat(Token.BraceR) && !(properties.nonEmpty && isObjectEnd()) do
      val property = parseProperty(isPattern, errors)
      if !isPattern then checkPropClash(property, propertyHash, errors)
      properties += property
    finishNode(if isPattern then ObjectPattern(properties) else ObjectExpression(properties), start, startLoc)

  /** Eats the comma between two properties, and the closing brace if it follows. */
  private def isObjectEnd(): Boolean =
    expect(Token.Comma)
    ecmaVersion >= 5 && afterTrailingComma(Token.BraceR)

  private def checkPropClash(node: Node, propertyHash: PropertyHash, errors: Option[DestructuringErrors]): Unit = node match
    case property: Property if ecmaVersion < 6 => checkRedefinition(property, propertyHash)
    case Property("init", false, false, computed, key, _) if PropertyKey(key, computed).isNamed("__proto__") =>
      if propertyHash.proto then
        errors match
          case None => raise(key.start, "Redefinition of __proto__ property")
          case Some(errors) => if errors.doubleProto < 0 then errors.doubleProto = key.start
      propertyHash.proto = true
    case _ =>

  private def checkRedefinition(property: Property, propertyHash: PropertyHash): Unit =
    val name = property.key match
      case Identifier(name) => Some(name)
      case Literal(LiteralValue.Text(value), _) => Some(value)
      case Literal(LiteralValue.Number(value), _) => Some(value.toString)
      case _ => None
    for name <- name do
      val other = propertyHash.names.getOrElseUpdate(name, PropertyHash.Definitions())
      val redefinition = property.kind match
        case "init" => strict && other.init || other.get || other.set
        case "get" => other.init || other.get
        case _ => other.init || other.set
      if redefinition then raise(property.key.start, "Redefinition of property")
      property.kind match
        case "init" => other.init = true
        case "get" => other.get = true
        case _ => other.set = true

  private def parseProperty(isPattern: Boolean, errors: Option[DestructuringErrors]): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    if ecmaVersion >= 9 && eat(Token.Ellipsis) then parseRestOrSpreadProperty(start, startLoc, isPattern, errors)
    else
      // The start of a shorthand value. An object that cannot become a pattern has none.
      val (valueStart, valueStartLoc) = if isPattern || errors.isDefined then (start, startLoc) else (0, None)
      val sawStar = ecmaVersion >= 6 && !isPattern && eat(Token.Star)
      val containsEsc = this.containsEsc
      val first = parsePropertyName()
      val isAsync = !isPattern && !containsEsc && ecmaVersion >= 8 && !sawStar && isAsyncProp(first)
      val isGenerator = sawStar || isAsync && ecmaVersion >= 9 && eat(Token.Star)
      val name = if isAsync then parsePropertyName() else first
      val isSpecial = isGenerator || isAsync
      val property =
        if isSpecial && token == Token.Colon then unexpected()
        else if eat(Token.Colon) then
          val value =
            if isPattern then parseMaybeDefault(this.start, this.startLoc, parseBindingAtom())
            else parseMaybeAssign(ForInit.No, errors)
          Property("init", method = false, shorthand = false, name.computed, name.key, value)
        else if ecmaVersion >= 6 && token == Token.ParenL then
          if isPattern then unexpected()
          Property("init", method = true, shorthand = false, name.computed, name.key, parseMethod(isGenerator, isAsync))
        else
          name match
            case PropertyKey(Identifier(kind @ ("get" | "set")), false)
                if !isPattern && !containsEsc && ecmaVersion >= 5 && !isPropertyEnd =>
              if isSpecial then unexpected()
              parseGetterSetter(kind)
            case PropertyKey(key: Identifier, false) if ecmaVersion >= 6 =>
              if isSpecial then unexpected()
              parseShorthand(key, valueStart, valueStartLoc, isPattern, errors)
            case _ => unexpected()
      finishNode(property, start, startLoc)

  private def isPropertyEnd: Boolean = token == Token.Comma || token == Token.BraceR || token == Token.Eq

  private def parseShorthand(
      key: Identifier,
      start: Int,
      startLoc: Option[Position],
      isPattern: Boolean,
      errors: Option[DestructuringErrors],
  ): Property =
    checkUnreserved(key)
    if key.name == "await" && awaitIdentPos == 0 then awaitIdentPos = start
    val hasDefault = token == Token.Eq && errors.isDefined
    if hasDefault && !isPattern then for errors <- errors if errors.shorthandAssign < 0 do errors.shorthandAssign = this.start
    val value = if isPattern || hasDefault then parseMaybeDefault(start, startLoc, key) else key
    Property("init", method = false, shorthand = true, computed = false, key, value)

  private def parseGetterSetter(kind: String): Property =
    val PropertyKey(key, computed) = parsePropertyName()
    val value = parseMethod(isGenerator = false, isAsync = false)
    checkAccessorParams(kind, value)
    Property(kind, method = false, shorthand = false, computed, key, value)

  private def parseRestOrSpreadProperty(
      start: Int,
      startLoc: Option[Position],
      isPattern: Boolean,
      errors: Option[DestructuringErrors],
  ): Node =
    val property =
      if isPattern then
        val argument = parseIdent(liberal = false)
        if token == Token.Comma then raise(this.start, "Comma is not permitted after the rest element")
        RestElement(argument)
      else
        val argument = parseMaybeAssign(ForInit.No, errors)
        if token == Token.Comma then for errors <- errors if errors.trailingComma < 0 do errors.trailingComma = this.start
        SpreadElement(argument)
    finishNode(property, start, startLoc)

  /** Whether the name just read is the modifier of the name that follows on the same line. */
  private def isAsyncProp(name: PropertyKey): Boolean =
    val isAsync = name match
      case PropertyKey(Identifier("async"), false) => true
      case _ => false
    val startsName = token match
      case Token.Name | Token.Num | Token.String | Token.BracketL => true
      case Token.Star => ecmaVersion >= 9
      case _ => token.keyword.isDefined
    isAsync && startsName && !hasLineBreakBeforeToken

  def parsePropertyName(): PropertyKey =
    if ecmaVersion >= 6 && eat(Token.BracketL) then
      val key = parseMaybeAssign()
      expect(Token.BracketR)
      PropertyKey(key, computed = true)
    else PropertyKey(if token == Token.Num || token == Token.String then parseLiteral() else parseIdent(), computed = false)
