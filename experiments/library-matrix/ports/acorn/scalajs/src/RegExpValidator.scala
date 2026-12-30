// The regular expression validator: disjunctions, terms, groups and escapes. Character classes are
// in RegExpClasses.scala.

package acorn

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

final class RegExpError(val message: String) extends Exception(message)

/** An alternative of a disjunction. Groups of the same name must be in alternatives that exclude each other. */
private final class BranchId(val parent: Option[BranchId]):
  /** The last branch that `isSeparatedFrom` was asked about below this one. */
  private var mark: Option[BranchId] = None

  private def ancestry: Iterator[BranchId] = Iterator.unfold(Option(this))(_.map(branch => (branch, branch.parent)))

  /** Whether the branches are different alternatives of one disjunction, or inside such. */
  def isSeparatedFrom(other: BranchId): Boolean =
    for branch <- ancestry do branch.mark = Some(this)
    other.ancestry.find(_.mark.contains(this)) match
      case Some(shared) => shared != other && shared != this
      case None => other != this

final class RegExpValidator(source: String, flags: String, val ecmaVersion: Int) extends RegExpClasses:
  /** The `v` flag. */
  val switchV: Boolean = flags.contains('v') && ecmaVersion >= 15

  /** Whether the pattern is a sequence of code points, not of UTF-16 units. */
  val switchU: Boolean = switchV || flags.contains('u') && ecmaVersion >= 6

  /** Whether `\k` is always a reference to a named group. */
  private var switchN = switchV || flags.contains('u') && ecmaVersion >= 9

  var pos = 0
  var lastIntValue = 0.0
  var lastStringValue = ""
  private var lastAssertionIsQuantifiable = false
  private var numCapturingParens = 0
  private var maxBackReference = 0.0
  private val groupNames = mutable.HashMap.empty[String, ArrayBuffer[BranchId]]
  private val backReferenceNames = ArrayBuffer.empty[String]
  private var branchId: Option[BranchId] = None

  def validate(): Unit =
    validateFlags()
    pattern()
    // A named group turns `\k` into a reference everywhere in the pattern.
    if !switchN && ecmaVersion >= 9 && groupNames.nonEmpty then
      switchN = true
      pattern()

  private def validateFlags(): Unit =
    val validFlags = "gim" + (if ecmaVersion >= 6 then "uy" else "") + (if ecmaVersion >= 9 then "s" else "")
      + (if ecmaVersion >= 13 then "d" else "") + (if ecmaVersion >= 15 then "v" else "")
    for i <- flags.indices do
      if !validFlags.contains(flags.charAt(i)) then throw RegExpError("Invalid regular expression flag")
      if flags.indexOf(flags.charAt(i), i + 1) > -1 then throw RegExpError("Duplicate regular expression flag")
    if ecmaVersion >= 15 && flags.contains('u') && flags.contains('v') then throw RegExpError("Invalid regular expression flag")

  def raise(message: String): Nothing = throw RegExpError(s"Invalid regular expression: /$source/: $message")

  // Characters. `forceU` reads code points even without the `u` flag.

  private def at(i: Int, forceU: Boolean = false): Int =
    if i >= source.length then End else if forceU || switchU then source.codePointAt(i) else source.charAt(i)

  private def nextIndex(i: Int, forceU: Boolean = false): Int =
    if i >= source.length then source.length else i + unitsOf(at(i, forceU))

  def current: Int = at(pos)

  def lookahead: Int = at(nextIndex(pos))

  def advance(forceU: Boolean = false): Unit = pos = nextIndex(pos, forceU)

  def eat(char: Char): Boolean =
    val found = current == char
    if found then advance()
    found

  def eatChars(first: Char, second: Char): Boolean =
    val next = nextIndex(pos)
    val found = at(pos) == first && at(next) == second
    if found then pos = nextIndex(next)
    found

  /** Runs `attempt` and goes back to where it started if it fails. */
  def tryEat(attempt: => Boolean): Boolean =
    val start = pos
    val found = attempt
    if !found then pos = start
    found

  // Pattern

  private def pattern(): Unit =
    pos = 0
    lastIntValue = 0
    lastStringValue = ""
    lastAssertionIsQuantifiable = false
    numCapturingParens = 0
    maxBackReference = 0
    groupNames.clear()
    backReferenceNames.clear()
    branchId = None

    disjunction()

    if pos != source.length then
      if eat(')') then raise("Unmatched ')'")
      if eat(']') || eat('}') then raise("Lone quantifier brackets")
    if maxBackReference > numCapturingParens then raise("Invalid escape")
    if !backReferenceNames.forall(groupNames.contains) then raise("Invalid named capture referenced")

  private def disjunction(): Unit =
    val parent = branchId
    alternativeOf(parent)
    while eat('|') do alternativeOf(parent)
    branchId = parent
    if eatQuantifier(noError = true) then raise("Nothing to repeat")
    if eat('{') then raise("Lone quantifier brackets")

  private def alternativeOf(parent: Option[BranchId]): Unit =
    if ecmaVersion >= 16 then branchId = Some(BranchId(parent))
    while pos < source.length && eatTerm() do ()

  private def eatTerm(): Boolean =
    if eatAssertion() then
      if lastAssertionIsQuantifiable && eatQuantifier() && switchU then raise("Invalid quantifier")
      true
    else
      val found = if switchU then eatAtom() else eatExtendedAtom()
      if found then eatQuantifier()
      found

  private def eatAssertion(): Boolean =
    lastAssertionIsQuantifiable = false
    eat('^') || eat('$') || tryEat(eat('\\') && (eat('B') || eat('b'))) || tryEat(eat('(') && eat('?') && eatLookaround())

  private def eatLookaround(): Boolean =
    val lookbehind = ecmaVersion >= 9 && eat('<')
    val found = eat('=') || eat('!')
    if found then
      disjunction()
      if !eat(')') then raise("Unterminated group")
      lastAssertionIsQuantifiable = !lookbehind
    found

  // Quantifiers

  private def eatQuantifier(noError: Boolean = false): Boolean =
    val found = eat('*') || eat('+') || eat('?') || eatBracedQuantifier(noError)
    if found then eat('?')
    found

  private def eatBracedQuantifier(noError: Boolean): Boolean = tryEat {
    eat('{') && {
      val found = eatDecimalDigits() && {
        val min = lastIntValue
        val max = Option.when(eat(',') && eatDecimalDigits())(lastIntValue)
        val isClosed = eat('}')
        if isClosed && max.exists(_ < min) && !noError then raise("numbers out of order in {} quantifier")
        isClosed
      }
      if !found && switchU && !noError then raise("Incomplete quantifier")
      found
    }
  }

  // Atoms

  private def eatAtom(): Boolean =
    eatPatternCharacters() || eat('.') || eatReverseSolidusAtomEscape() || eatCharacterClass() || eatUncapturingGroup()
      || eatCapturingGroup()

  private def eatExtendedAtom(): Boolean =
    eat('.') || eatReverseSolidusAtomEscape() || eatCharacterClass() || eatUncapturingGroup() || eatCapturingGroup()
      || eatInvalidBracedQuantifier() || eatExtendedPatternCharacter()

  private def eatInvalidBracedQuantifier(): Boolean =
    if eatBracedQuantifier(noError = true) then raise("Nothing to repeat")
    false

  private def eatPatternCharacters(): Boolean =
    val start = pos
    while current != End && !isSyntaxCharacter(current) do advance()
    pos != start

  private def eatExtendedPatternCharacter(): Boolean =
    val found = current != End && !isOneOf(current, "$()*+.?[^|")
    if found then advance()
    found

  // Groups

  private def eatUncapturingGroup(): Boolean = tryEat {
    eat('(') && eat('?') && {
      if ecmaVersion >= 16 then modifiers()
      eat(':')
    } && {
      disjunction()
      if !eat(')') then raise("Unterminated group")
      true
    }
  }

  private def modifiers(): Unit =
    val added = eatModifiers()
    val hasHyphen = eat('-')
    if hasDuplicate(added) then raise("Duplicate regular expression modifiers")
    if hasHyphen then
      val removed = eatModifiers()
      if added.isEmpty && removed.isEmpty && current == ':' then raise("Invalid regular expression modifiers")
      if hasDuplicate(removed) || removed.exists(added.contains(_)) then raise("Duplicate regular expression modifiers")

  private def hasDuplicate(modifiers: String): Boolean = modifiers.distinct.length != modifiers.length

  private def eatModifiers(): String =
    val start = pos
    while isOneOf(current, "ims") do advance()
    source.substring(start, pos)

  private def eatCapturingGroup(): Boolean = eat('(') && {
    if ecmaVersion >= 9 then groupSpecifier() else if current == '?' then raise("Invalid group")
    disjunction()
    if !eat(')') then raise("Unterminated group")
    numCapturingParens += 1
    true
  }

  private def groupSpecifier(): Unit =
    if eat('?') then
      if !eatGroupName() then raise("Invalid group")
      for known <- groupNames.get(lastStringValue) do
        // Before ES2025 there are no branches, and a name may not be used twice.
        if !branchId.exists(branch => known.forall(_.isSeparatedFrom(branch))) then raise("Duplicate capture group name")
      groupNames.getOrElseUpdate(lastStringValue, ArrayBuffer.empty) ++= branchId

  /** Eats `<name>` into `lastStringValue`. */
  private def eatGroupName(): Boolean =
    lastStringValue = ""
    eat('<') && {
      if !eatIdentifierName() || !eat('>') then raise("Invalid capture group name")
      true
    }

  private def eatIdentifierName(): Boolean =
    lastStringValue = ""
    eatIdentifierCharacter(isIdentifierStart(_)) && {
      while eatIdentifierCharacter(code => isIdentifierChar(code) || code == 0x200c || code == 0x200d) do ()
      true
    }

  /** Eats a character of a name into `lastStringValue`. Names take whole characters even without the
    * `u` flag, since ES2020.
    */
  private def eatIdentifierCharacter(isAllowed: Int => Boolean): Boolean = tryEat {
    val forceU = ecmaVersion >= 11
    val first = at(pos, forceU)
    advance(forceU)
    val code = if first == '\\' && eatUnicodeEscape(forceU) then lastIntValue.toInt else first
    val found = isAllowed(code)
    if found then lastStringValue += Character.toString(code)
    found
  }

  // Escapes

  private def eatReverseSolidusAtomEscape(): Boolean = tryEat(eat('\\') && eatAtomEscape())

  private def eatAtomEscape(): Boolean =
    val found = eatBackReference() || eatCharacterClassEscape() != CharSet.None || eatCharacterEscape()
      || switchN && eatNamedBackReference()
    // Make the same message as V8.
    if !found && switchU then raise(if current == 'c' then "Invalid unicode escape" else "Invalid escape")
    found

  private def eatBackReference(): Boolean = tryEat {
    current >= '1' && current <= '9' && eatDecimalDigits() && {
      // With the `u` flag the groups are counted at the end of the pattern.
      if switchU then maxBackReference = math.max(maxBackReference, lastIntValue)
      switchU || lastIntValue <= numCapturingParens
    }
  }

  private def eatNamedBackReference(): Boolean = eat('k') && {
    if !eatGroupName() then raise("Invalid named reference")
    backReferenceNames += lastStringValue
    true
  }

  /** Eats an escape for one character into `lastIntValue`. */
  def eatCharacterEscape(): Boolean =
    eatControlEscape() || eatControlLetterEscape() || eatZero() || eatHexEscapeSequence() || eatUnicodeEscape(forceU = false)
      || !switchU && eatLegacyOctalEscape() || eatIdentityEscape()

  /** Eats the current character and notes the value it stands for. */
  def eatValue(value: Int): Boolean =
    lastIntValue = value
    advance()
    true

  private def eatControlEscape(): Boolean = current match
    case 't' => eatValue('\t')
    case 'n' => eatValue('\n')
    case 'v' => eatValue(0x0b)
    case 'f' => eatValue('\f')
    case 'r' => eatValue('\r')
    case _ => false

  private def eatControlLetterEscape(): Boolean = tryEat(eat('c') && isControlLetter(current) && eatValue(current % 0x20))

  private def eatZero(): Boolean = current == '0' && !isDecimalDigit(lookahead) && eatValue(0)

  private def eatHexEscapeSequence(): Boolean = tryEat {
    eat('x') && {
      val found = eatFixedHexDigits(2)
      if !found && switchU then raise("Invalid escape")
      found
    }
  }

  private def eatUnicodeEscape(forceU: Boolean): Boolean = tryEat {
    val unicode = forceU || switchU
    eat('u') && {
      if eatFixedHexDigits(4) then
        if unicode then eatTrailSurrogate(lastIntValue.toInt)
        true
      else
        val found = unicode && eat('{') && eatHexDigits() && eat('}') && lastIntValue <= 0x10ffff
        if !found && unicode then raise("Invalid unicode escape")
        found
    }
  }

  /** Joins the lead surrogate just read with an escape for the trail surrogate, if one follows. */
  private def eatTrailSurrogate(lead: Int): Unit =
    if lead >= 0xd800 && lead <= 0xdbff then
      val found = tryEat {
        eat('\\') && eat('u') && eatFixedHexDigits(4) && lastIntValue >= 0xdc00 && lastIntValue <= 0xdfff
      }
      lastIntValue = if found then Character.toCodePoint(lead.toChar, lastIntValue.toInt.toChar) else lead

  private def eatLegacyOctalEscape(): Boolean = eatOctalDigit() && {
    val n1 = lastIntValue
    if eatOctalDigit() then
      val n2 = lastIntValue
      lastIntValue = if n1 <= 3 && eatOctalDigit() then n1 * 64 + n2 * 8 + lastIntValue else n1 * 8 + n2
    true
  }

  private def eatIdentityEscape(): Boolean =
    val code = current
    val allowed =
      if switchU then isSyntaxCharacter(code) || code == '/'
      else code != End && code != 'c' && (!switchN || code != 'k')
    allowed && eatValue(code)

  // Digits. The values are doubles because any number of digits may follow.

  private def digit(radix: Int): Int = if current > 'z' then -1 else Character.digit(current, radix)

  private def eatDigits(radix: Int): Boolean =
    val start = pos
    lastIntValue = 0
    while digit(radix) >= 0 do
      lastIntValue = radix * lastIntValue + digit(radix)
      advance()
    pos != start

  private def eatDecimalDigits(): Boolean = eatDigits(10)

  private def eatHexDigits(): Boolean = eatDigits(16)

  private def eatOctalDigit(): Boolean = digit(8) >= 0 && eatValue(digit(8))

  private def eatFixedHexDigits(length: Int): Boolean = tryEat {
    val end = pos + length
    lastIntValue = 0
    while pos < end && digit(16) >= 0 do
      lastIntValue = 16 * lastIntValue + digit(16)
      advance()
    pos == end
  }

def isOneOf(code: Int, chars: String): Boolean = code != End && chars.indexOf(code) >= 0

private def isSyntaxCharacter(code: Int): Boolean = isOneOf(code, "$()*+.?[\\]^{|}")

def isControlLetter(code: Int): Boolean = code >= 'A' && code <= 'Z' || code >= 'a' && code <= 'z'

def isDecimalDigit(code: Int): Boolean = code >= '0' && code <= '9'
