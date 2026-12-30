package cmdk

import scala.collection.mutable

/** command-score: how well a typed text matches a command. */
object Score:
  private val ContinueMatch = 1.0
  private val SpaceWordJump = 0.9
  private val NonSpaceWordJump = 0.8
  private val CharacterJump = 0.17
  private val Transposition = 0.1
  private val Skipped = 0.999
  private val CaseMismatch = 0.9999
  private val NotComplete = 0.99

  private val gap = """[\\/_+.#"@\[({&]""".r

  /** JavaScript's white space, of which Java's `\s` has only the ASCII part, and the hyphen. */
  private val space =
    """[\s\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff-]""".r

  private def formatInput(text: String) = space.replaceAllIn(text.toLowerCase, " ")

  def commandScore(text: String, query: String, aliases: Seq[String]): Double =
    val full = if aliases.isEmpty then text else s"$text ${aliases.mkString(" ")}"
    Matcher(full, query).score(0, 0)

  private class Matcher(text: String, query: String):
    private val lowerText = formatInput(text)
    private val lowerQuery = formatInput(query)
    private val results = mutable.HashMap.empty[String, Double]

    private def penalty(from: Int, count: Int) = if from > 0 then math.pow(Skipped, count) else 1.0

    /** The score of a match at `index` after a jump from `from`. */
    private def jump(score: Double, from: Int, index: Int): Double =
      def before = text.slice(index - 1, index)
      def between = text.slice(from, index - 1)
      if index == from then score * ContinueMatch
      else if gap.matches(before) then score * NonSpaceWordJump * penalty(from, gap.findAllIn(between).size)
      else if space.matches(before) then score * SpaceWordJump * penalty(from, space.findAllIn(between).size)
      else score * CharacterJump * penalty(from, index - from)

    def score(from: Int, at: Int): Double =
      if at == query.length then if from == text.length then ContinueMatch else NotComplete
      else results.getOrElseUpdate(s"$from,$at", lowerQuery.lift(at).fold(0.0)(best(from, at, _)))

    /** The best score over all places of the character `wanted`. */
    private def best(from: Int, at: Int, wanted: Char): Double =
      val after = lowerQuery.lift(at + 1)
      var highScore = 0.0
      var index = lowerText.indexOf(wanted, from)
      while index >= 0 do
        var found = score(index + 1, at + 1)
        if found > highScore then
          found = jump(found, from, index)
          if text.lift(index) != query.lift(at) then found *= CaseMismatch
        val before = lowerText.lift(index - 1)
        val isSwapped = found < Transposition && before == after
        val isDoubled = after.contains(wanted) && !before.contains(wanted)
        if isSwapped || isDoubled then found = math.max(found, score(index + 1, at + 2) * Transposition)
        highScore = math.max(found, highScore)
        index = lowerText.indexOf(wanted, index + 1)
      highScore
