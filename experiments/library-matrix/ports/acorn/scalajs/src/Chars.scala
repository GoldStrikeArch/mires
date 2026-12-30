// Character classes. A code is a UTF-16 unit or a code point; End stands for the end of the text.

package acorn

import scala.scalajs.js

final val End = -1

private val nonAsciiIdentifierStart = js.RegExp(s"[$NonAsciiIdentifierStartChars]")
private val nonAsciiIdentifier = js.RegExp(s"[$NonAsciiIdentifierStartChars$NonAsciiIdentifierChars]")
private val nonAsciiWhitespace = js.RegExp("[\\u1680\\u2000-\\u200a\\u202f\\u205f\\u3000\\ufeff]")
private val lineBreak = js.RegExp("\\r\\n?|\\n|\\u2028|\\u2029")

def isNewLine(code: Int): Boolean = code == '\n' || code == '\r' || code == 0x2028 || code == 0x2029

def containsLineBreak(text: String): Boolean = lineBreak.test(text)

def isNonAsciiWhitespace(code: Int): Boolean = code >= 5760 && nonAsciiWhitespace.test(code.toChar.toString)

/** Linear in `code`, like acorn's: astral identifiers are assumed to be rare. */
private def isInAstralSet(code: Int, set: Array[Int]): Boolean =
  var pos = 0x10000
  var i = 0
  var found = false
  while i < set.length && pos <= code && !found do
    pos += set(i)
    if pos <= code then
      pos += set(i + 1)
      found = pos >= code
    i += 2
  found

def isIdentifierStart(code: Int, astral: Boolean = true): Boolean =
  if code < 'A' then code == '$'
  else if code <= 'Z' then true
  else if code < 'a' then code == '_'
  else if code <= 'z' then true
  else if code <= 0xffff then code >= 0xaa && nonAsciiIdentifierStart.test(code.toChar.toString)
  else astral && isInAstralSet(code, AstralIdentifierStartCodes)

def isIdentifierChar(code: Int, astral: Boolean = true): Boolean =
  if code < '0' then code == '$'
  else if code <= '9' then true
  else if code < 'A' then false
  else if code <= 'Z' then true
  else if code < 'a' then code == '_'
  else if code <= 'z' then true
  else if code <= 0xffff then code >= 0xaa && nonAsciiIdentifier.test(code.toChar.toString)
  else astral && (isInAstralSet(code, AstralIdentifierStartCodes) || isInAstralSet(code, AstralIdentifierCodes))

/** How many UTF-16 units a code takes. */
def unitsOf(code: Int): Int = Character.charCount(code)

/** The offset after the first line break in `from until end`, if there is one. CRLF is one break. */
def nextLineBreak(text: String, from: Int, end: Int): Option[Int] =
  var i = from
  while i < end && !isNewLine(text.charAt(i)) do i += 1
  Option.when(i < end)(if i < end - 1 && text.charAt(i) == '\r' && text.charAt(i + 1) == '\n' then i + 2 else i + 1)

def lineInfo(text: String, offset: Int): Position =
  @annotation.tailrec
  def fromLine(line: Int, lineStart: Int): Position = nextLineBreak(text, lineStart, offset) match
    case Some(next) => fromLine(line + 1, next)
    case None => Position(line, offset - lineStart)
  fromLine(1, 0)
