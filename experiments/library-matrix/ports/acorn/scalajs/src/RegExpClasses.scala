// The regular expression validator: character classes, their set notation and class escapes.

package acorn

/** What a class construct can match: nothing was eaten, single characters, or other strings too. */
enum CharSet:
  case None, Ok, Strings

trait RegExpClasses:
  self: RegExpValidator =>

  import RegExpClasses.*

  // Class escapes

  /** Eats `d`, `p{..}` and the like after a backslash. */
  def eatCharacterClassEscape(): CharSet =
    val code = current
    if isOneOf(code, "dDsSwW") then
      eatValue(ClassValue)
      CharSet.Ok
    else if switchU && ecmaVersion >= 9 && isOneOf(code, "pP") then
      eatValue(ClassValue)
      val result = if eat('{') then eatUnicodePropertyValueExpression() else CharSet.None
      val isValid = result != CharSet.None && eat('}') && !(code == 'P' && result == CharSet.Strings)
      if !isValid then raise("Invalid property name")
      result
    else CharSet.None

  /** Eats `name=value`, or a lone name or general category. */
  private def eatUnicodePropertyValueExpression(): CharSet =
    val start = pos
    val name = eatPropertyName(code => isControlLetter(code) || code == '_')
    val value = if name.nonEmpty && eat('=') then eatPropertyValue() else ""
    if value.nonEmpty then
      UnicodeProperties.isValue(name, value, ecmaVersion) match
        case Some(true) => CharSet.Ok
        case Some(false) => raise("Invalid property value")
        case None => raise("Invalid property name")
    else
      pos = start
      val nameOrValue = eatPropertyValue()
      if nameOrValue.isEmpty then CharSet.None
      else if UnicodeProperties.isBinary(nameOrValue, ecmaVersion) then CharSet.Ok
      else if switchV && UnicodeProperties.isOfStrings(nameOrValue, ecmaVersion) then CharSet.Strings
      else raise("Invalid property name")

  private def eatPropertyValue(): String = eatPropertyName(code => isControlLetter(code) || isDecimalDigit(code) || code == '_')

  private def eatPropertyName(isAllowed: Int => Boolean): String =
    val name = StringBuilder()
    while isAllowed(current) do
      name += current.toChar
      advance()
    name.toString

  // Classes

  def eatCharacterClass(): Boolean = eat('[') && {
    val negate = eat('^')
    val result = classContents()
    if !eat(']') then raise("Unterminated character class")
    checkNegation(negate, result)
    true
  }

  private def checkNegation(negate: Boolean, result: CharSet): Unit =
    if negate && result == CharSet.Strings then raise("Negated character class may contain strings")

  private def classContents(): CharSet =
    if current == ']' then CharSet.Ok
    else if switchV then classSetExpression()
    else
      nonEmptyClassRanges()
      CharSet.Ok

  private def nonEmptyClassRanges(): Unit =
    while eatClassAtom() do
      val left = lastIntValue
      if eat('-') && eatClassAtom() then
        val right = lastIntValue
        val hasClass = left == ClassValue || right == ClassValue
        if switchU && hasClass then raise("Invalid character class")
        if !hasClass && left > right then raise("Range out of order in character class")

  private def eatClassAtom(): Boolean = tryEat(eat('\\') && eatClassAtomEscape()) || {
    val code = current
    code != End && code != ']' && eatValue(code)
  }

  private def eatClassAtomEscape(): Boolean =
    val found = eatClassEscape()
    // Make the same message as V8.
    if !found && switchU then raise(if isOneOf(current, "c01234567") then "Invalid class escape" else "Invalid escape")
    found

  private def eatClassEscape(): Boolean =
    if current == 'b' then eatValue('\b')
    else if switchU && current == '-' then eatValue('-')
    // `\c` takes digits and the underscore only in a class.
    else if !switchU && tryEat(eat('c') && (isDecimalDigit(current) || current == '_') && eatValue(current % 0x20)) then true
    else eatCharacterClassEscape() != CharSet.None || eatCharacterEscape()

  // Set notation, with the `v` flag

  private def raiseInvalidCharacter(): Nothing = raise("Invalid character in character class")

  private def classSetExpression(): CharSet =
    if eatClassSetRange() then classUnion(CharSet.Ok)
    else
      val first = eatClassSetOperand()
      if first == CharSet.None then raiseInvalidCharacter()
      if current == '&' && lookahead == '&' then classIntersection(first)
      else if current == '-' && lookahead == '-' then
        while eatChars('-', '-') do if eatClassSetOperand() == CharSet.None then raiseInvalidCharacter()
        first
      else classUnion(first)

  /** Reads `&&` and an operand until there are no more. */
  @annotation.tailrec
  private def classIntersection(result: CharSet): CharSet =
    if !eatChars('&', '&') then result
    else
      val operand = if current == '&' then CharSet.None else eatClassSetOperand()
      if operand == CharSet.None then raiseInvalidCharacter()
      classIntersection(if operand == CharSet.Strings then result else CharSet.Ok)

  @annotation.tailrec
  private def classUnion(result: CharSet): CharSet =
    if eatClassSetRange() then classUnion(result)
    else
      eatClassSetOperand() match
        case CharSet.None => result
        case CharSet.Ok => classUnion(result)
        case CharSet.Strings => classUnion(CharSet.Strings)

  private def eatClassSetRange(): Boolean = tryEat {
    eatClassSetCharacter() && {
      val left = lastIntValue
      val found = eat('-') && eatClassSetCharacter()
      if found && left > lastIntValue then raise("Range out of order in character class")
      found
    }
  }

  private def eatClassSetOperand(): CharSet =
    if eatClassSetCharacter() then CharSet.Ok
    else
      val result = eatClassStringDisjunction()
      if result != CharSet.None then result else eatNestedClass()

  private def eatNestedClass(): CharSet =
    var result = CharSet.None
    val isClass = tryEat {
      eat('[') && {
        val negate = eat('^')
        result = classContents()
        val isClosed = eat(']')
        if isClosed then checkNegation(negate, result)
        isClosed
      }
    }
    if isClass then result
    else
      tryEat {
        result = if eat('\\') then eatCharacterClassEscape() else CharSet.None
        result != CharSet.None
      }
      result

  /** Eats `\q{abc|d}`. */
  private def eatClassStringDisjunction(): CharSet =
    var result = CharSet.None
    val found = tryEat {
      eatChars('\\', 'q') && {
        if !eat('{') then raise("Invalid escape")
        result = classString()
        while eat('|') do if classString() == CharSet.Strings then result = CharSet.Strings
        eat('}')
      }
    }
    if found then result else CharSet.None

  private def classString(): CharSet =
    var count = 0
    while eatClassSetCharacter() do count += 1
    if count == 1 then CharSet.Ok else CharSet.Strings

  private def eatClassSetCharacter(): Boolean =
    val code = current
    if code == '\\' then
      tryEat {
        advance()
        eatCharacterEscape() || isOneOf(current, "!#%&,-:;<=>@`~") && eatValue(current) || current == 'b' && eatValue('\b')
      }
    else
      val isReservedPair = code == lookahead && isOneOf(code, "!#$%&*+,.:;<=>?@^`~")
      code != End && !isReservedPair && !isOneOf(code, "()-/[]{|}") && eatValue(code)

object RegExpClasses:
  /** The value of an atom that stands for more than one character. */
  private final val ClassValue = -1
