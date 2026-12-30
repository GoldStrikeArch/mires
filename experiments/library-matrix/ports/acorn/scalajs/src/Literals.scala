// The tokenizer's number, string, template and regular expression literals.

package acorn

import scala.scalajs.js
import scala.util.control.ControlThrowable

/** Thrown for a malformed escape inside a template, which is only an error if the template is untagged. */
private object InvalidTemplateEscape extends ControlThrowable

trait Literals:
  self: Parser =>

  import options.ecmaVersion

  // Numbers

  /** Reads digits of the radix: `length` of them if given, otherwise as many as there are, with
    * separators. Returns nothing if there are too few.
    */
  private def readInt(radix: Int, length: Option[Int] = None, maybeLegacyOctalNumericLiteral: Boolean = false): Option[Double] =
    val allowSeparators = ecmaVersion >= 12 && length.isEmpty
    val isLegacyOctalNumericLiteral = maybeLegacyOctalNumericLiteral && codeAt(pos) == '0'
    val start = pos
    val limit = length.fold(Int.MaxValue)(start + _)
    var total = 0.0
    var lastCode = 0
    var done = false
    while !done && pos < limit do
      val code = codeAt(pos)
      if allowSeparators && code == '_' then
        if isLegacyOctalNumericLiteral then raise(pos, "Numeric separator is not allowed in legacy octal numeric literals")
        if lastCode == '_' then raise(pos, "Numeric separator must be exactly one underscore")
        if pos == start then raise(pos, "Numeric separator is not allowed at the first of digits")
        lastCode = code
        pos += 1
      else
        val digit =
          if code >= 'a' then code - 'a' + 10
          else if code >= 'A' then code - 'A' + 10
          else if code >= '0' && code <= '9' then code - '0'
          else radix
        if digit >= radix then done = true
        else
          lastCode = code
          total = total * radix + digit
          pos += 1
    if allowSeparators && lastCode == '_' then raise(pos - 1, "Numeric separator is not allowed at the last of digits")
    Option.when(pos != start && length.forall(pos - start == _))(total)

  def readNumericToken(): Unit =
    (if codeAt(pos) == '0' then codeAt(pos + 1) else End) match
      case 'x' | 'X' => readRadixNumber(16)
      case 'o' | 'O' if ecmaVersion >= 6 => readRadixNumber(8)
      case 'b' | 'B' if ecmaVersion >= 6 => readRadixNumber(2)
      case _ => readNumber(startsWithDot = false)

  private def finishNumber(value: LiteralValue): Unit =
    literal = value
    finishToken(Token.Num)

  private def readBigInt(start: Int): LiteralValue =
    val value = js.BigInt(input.substring(start, pos).replace("_", ""))
    pos += 1
    LiteralValue.BigInteger(value.toString)

  private def checkNumberEnd(): Unit =
    if isIdentifierStart(fullCodeAt(pos)) then raise(pos, "Identifier directly after number")

  private def readRadixNumber(radix: Int): Unit =
    val start = pos
    pos += 2
    val number = readInt(radix).getOrElse(raise(this.start + 2, s"Expected number in radix $radix"))
    if ecmaVersion >= 11 && codeAt(pos) == 'n' then finishNumber(readBigInt(start))
    else
      checkNumberEnd()
      finishNumber(LiteralValue.Number(number))

  def readNumber(startsWithDot: Boolean): Unit =
    val start = pos
    if !startsWithDot && readInt(10, maybeLegacyOctalNumericLiteral = true).isEmpty then raise(start, "Invalid number")
    val startsWithZero = pos - start >= 2 && input.charAt(start) == '0'
    if startsWithZero && strict then raise(start, "Invalid number")
    if !startsWithZero && !startsWithDot && ecmaVersion >= 11 && codeAt(pos) == 'n' then
      val value = readBigInt(start)
      checkNumberEnd()
      finishNumber(value)
    else
      val isOctal = startsWithZero && !input.substring(start, pos).exists(digit => digit == '8' || digit == '9')
      if !isOctal then readFraction(start)
      checkNumberEnd()
      val text = input.substring(start, pos)
      finishNumber(LiteralValue.Number(if isOctal then js.Dynamic.global.parseInt(text, 8).asInstanceOf[Double] else text.replace("_", "").toDouble))

  /** Reads what follows the whole part of the number at `start`. */
  private def readFraction(start: Int): Unit =
    if codeAt(pos) == '.' then
      pos += 1
      readInt(10)
    if codeAt(pos) == 'E' || codeAt(pos) == 'e' then
      pos += 1
      if codeAt(pos) == '+' || codeAt(pos) == '-' then pos += 1
      if readInt(10).isEmpty then raise(start, "Invalid number")

  // Strings

  /** Reads the digits of a `\u` escape, with or without braces. */
  def readCodePoint(): Int =
    if codeAt(pos) == '{' then
      if ecmaVersion < 6 then unexpected()
      pos += 1
      val codePos = pos
      val code = readHexChar(input.indexOf('}', pos) - pos)
      pos += 1
      if code > 0x10ffff then invalidStringToken(codePos, "Code point out of bounds")
      code.toInt
    else readHexChar(4).toInt

  def readString(quote: Int): Unit =
    pos += 1
    var out = ""
    var chunkStart = pos
    while codeAt(pos) != quote do
      val code = codeAt(pos)
      if code == '\\' then
        out += input.substring(chunkStart, pos)
        out += readEscapedChar(inTemplate = false)
        chunkStart = pos
      else if ecmaVersion >= 10 && (code == 0x2028 || code == 0x2029) then
        pos += 1
        startLine()
      else
        if code == End || isNewLine(code) then raise(start, "Unterminated string constant")
        pos += 1
    out += input.substring(chunkStart, pos)
    pos += 1
    literal = LiteralValue.Text(out)
    finishToken(Token.String, out)

  /** Raises a syntax error, or in a template a failure that only untagged templates report. */
  def invalidStringToken(position: Int, message: String): Nothing =
    if inTemplateElement && ecmaVersion >= 9 then throw InvalidTemplateEscape
    raise(position, message)

  private def readEscapedChar(inTemplate: Boolean): String =
    pos += 1
    val code = codeAt(pos)
    pos += 1
    code match
      case End => "" // The literal is unterminated.
      case 'n' => "\n"
      case 'r' => "\r"
      case 'x' => readHexChar(2).toChar.toString
      case 'u' => Character.toString(readCodePoint())
      case 't' => "\t"
      case 'b' => "\b"
      case 'v' => "\u000b"
      case 'f' => "\f"
      case '0' | '1' | '2' | '3' | '4' | '5' | '6' | '7' => readOctalEscape(inTemplate)
      case '8' | '9' if strict => invalidStringToken(pos - 1, "Invalid escape sequence")
      case '8' | '9' if inTemplate => invalidStringToken(pos - 1, "Invalid escape sequence in template string")
      case _ if isNewLine(code) =>
        if code == '\r' && codeAt(pos) == '\n' then pos += 1
        startLine()
        ""
      case _ => code.toChar.toString

  /** Reads up to three octal digits, of which the first is already consumed, up to `\377`. */
  private def readOctalEscape(inTemplate: Boolean): String =
    val digits = input.slice(pos - 1, pos + 2).takeWhile(digit => digit >= '0' && digit <= '7')
    val octalStr = if Integer.parseInt(digits, 8) > 255 then digits.dropRight(1) else digits
    pos += octalStr.length - 1
    val next = codeAt(pos)
    if (octalStr != "0" || next == '8' || next == '9') && (strict || inTemplate) then
      invalidStringToken(
        pos - 1 - octalStr.length,
        if inTemplate then "Octal literal in template string" else "Octal literal in strict mode",
      )
    Integer.parseInt(octalStr, 8).toChar.toString

  private def readHexChar(length: Int): Double =
    val codePos = pos
    readInt(16, Some(length)).getOrElse(invalidStringToken(codePos, "Bad character escape sequence"))

  // Templates

  def tryReadTemplateToken(): Unit =
    inTemplateElement = true
    try readTemplateToken()
    catch case InvalidTemplateEscape => readInvalidTemplateToken()
    inTemplateElement = false

  /** Whether a backquote or `${` is at the current position. */
  private def atTemplateDelimiter: Boolean = codeAt(pos) == '`' || codeAt(pos) == '$' && codeAt(pos + 1) == '{'

  private def readTemplateToken(): Unit =
    var out = ""
    var chunkStart = pos
    while !atTemplateDelimiter do
      val code = codeAt(pos)
      if code == End then raise(start, "Unterminated template")
      if code == '\\' then
        out += input.substring(chunkStart, pos)
        out += readEscapedChar(inTemplate = true)
        chunkStart = pos
      else if isNewLine(code) then
        out += input.substring(chunkStart, pos)
        pos += 1
        if code == '\r' && codeAt(pos) == '\n' then pos += 1
        out += (if code == '\r' then "\n" else code.toChar.toString)
        startLine()
        chunkStart = pos
      else pos += 1
    if pos == start && (token == Token.Template || token == Token.InvalidTemplate) then
      val isSubstitution = codeAt(pos) == '$'
      pos += (if isSubstitution then 2 else 1)
      finishToken(if isSubstitution then Token.DollarBraceL else Token.BackQuote)
    else finishToken(Token.Template, out + input.substring(chunkStart, pos))

  /** Skips to the end of a template element with a malformed escape. */
  private def readInvalidTemplateToken(): Unit =
    while pos < input.length && !atTemplateDelimiter do
      val code = codeAt(pos)
      if code == '\\' then pos += 1
      else if isNewLine(code) then
        if code == '\r' && codeAt(pos + 1) == '\n' then pos += 1
        curLine += 1
        lineStart = pos + 1
      pos += 1
    if pos >= input.length then raise(start, "Unterminated template")
    finishToken(Token.InvalidTemplate, input.substring(start, pos))

  // Regular expressions

  /** Reads a regular expression literal after its opening slash. */
  def readRegexp(): Unit =
    var escaped = false
    var inClass = false
    val start = pos
    while codeAt(pos) != '/' || escaped || inClass do
      val code = codeAt(pos)
      if code == End || isNewLine(code) then raise(start, "Unterminated regular expression")
      if escaped then escaped = false
      else
        if code == '[' then inClass = true else if code == ']' then inClass = false
        escaped = code == '\\'
      pos += 1
    val pattern = input.substring(start, pos)
    pos += 1
    val flagsStart = pos
    val flags = readWord1()
    if containsEsc then unexpected(flagsStart)
    try RegExpValidator(pattern, flags, ecmaVersion).validate()
    catch case error: RegExpError => raise(start, error.message)
    literal = LiteralValue.Pattern(pattern, flags, isHostRegExp(pattern, flags))
    finishToken(Token.Regexp)
