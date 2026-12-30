/** command-score: how well a typed text matches a command. */
import kotlin.math.min
import kotlin.math.pow

private const val CONTINUE_MATCH = 1.0
private const val SPACE_WORD_JUMP = 0.9
private const val NON_SPACE_WORD_JUMP = 0.8
private const val CHARACTER_JUMP = 0.17
private const val TRANSPOSITION = 0.1
private const val SKIPPED = 0.999
private const val CASE_MISMATCH = 0.9999
private const val NOT_COMPLETE = 0.99

private val gap = Regex("""[\\/_+.#"@\[({&]""")
private val space = Regex("""[\s-]""")

private fun formatInput(text: String) = text.lowercase().replace(space, " ")

fun commandScore(text: String, query: String, aliases: List<String>): Double {
    val full = if (aliases.isEmpty()) text else "$text ${aliases.joinToString(" ")}"
    return Matcher(full, query).score(0, 0)
}

private class Matcher(private val text: String, private val query: String) {
    private val lowerText = formatInput(text)
    private val lowerQuery = formatInput(query)
    private val results = mutableMapOf<String, Double>()

    private fun penalty(from: Int, skipped: Int) = if (from > 0) SKIPPED.pow(skipped) else 1.0

    /** How many characters between [from] and [to] match [pattern]. Lower-case text can be longer. */
    private fun count(from: Int, to: Int, pattern: Regex) =
        if (from >= text.length) 0 else pattern.findAll(text.substring(from, min(to, text.length))).count()

    /** The factor of a match at [index] after a jump from [from]. */
    private fun jump(score: Double, from: Int, index: Int): Double {
        if (index == from) return score * CONTINUE_MATCH
        val before = text.getOrNull(index - 1)?.toString().orEmpty()
        return when {
            gap.containsMatchIn(before) -> score * NON_SPACE_WORD_JUMP * penalty(from, count(from, index - 1, gap))
            space.containsMatchIn(before) -> score * SPACE_WORD_JUMP * penalty(from, count(from, index - 1, space))
            else -> score * CHARACTER_JUMP * penalty(from, index - from)
        }
    }

    fun score(from: Int, at: Int): Double {
        if (at == query.length) return if (from == text.length) CONTINUE_MATCH else NOT_COMPLETE
        val key = "$from,$at"
        results[key]?.let { return it }

        val wanted = lowerQuery.getOrNull(at) ?: return 0.0
        val after = lowerQuery.getOrNull(at + 1)
        var highScore = 0.0
        var index = lowerText.indexOf(wanted, from)
        while (index >= 0) {
            var score = score(index + 1, at + 1)
            if (score > highScore) {
                score = jump(score, from, index)
                if (text.getOrNull(index) != query.getOrNull(at)) score *= CASE_MISMATCH
            }
            val before = lowerText.getOrNull(index - 1)
            if ((score < TRANSPOSITION && before == after) || (after == wanted && before != wanted)) {
                val transposed = score(index + 1, at + 2) * TRANSPOSITION
                if (transposed > score) score = transposed
            }
            if (score > highScore) highScore = score
            index = lowerText.indexOf(wanted, index + 1)
        }
        results[key] = highScore
        return highScore
    }
}
