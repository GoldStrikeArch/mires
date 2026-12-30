package zod

import kotlin.math.floor

/** The hashes of the output. */
object Digest {
    fun mix(hash: Int, word: Int): Int = (hash xor word) * 16777619

    private fun mixText(hash: Int, text: String): Int {
        val length = text.length
        val sized = mix(hash, length)
        if (length == 0) return sized
        return mix(mix(mix(sized, text[0].code), text[length shr 1].code), text[length - 1].code)
    }

    /** A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits. */
    private fun mixNumber(hash: Int, number: Double): Int {
        val low = number - floor(number / 2147483648.0) * 2147483648.0
        val whole = floor(low)
        return mix(mix(hash, whole.toInt()), ((low - whole) * 1024).toInt())
    }

    fun mixValue(hash: Int, value: Any?): Int = when {
        value === undefined -> mix(hash, 1)
        value === null -> mix(hash, 2)
        value is Boolean -> mix(hash, if (value) 4 else 3)
        value is String -> mixText(mix(hash, 6), value)
        value is Double -> mixNumber(mix(hash, 5), value)
        value is Array<*> -> value.fold(mix(mix(hash, 7), value.size), ::mixValue)
        else -> mixFields(hash, value.unsafeCast<Fields>())
    }

    private fun mixFields(hash: Int, fields: Fields): Int {
        val keys = Fields.keys(fields)
        return keys.fold(mix(mix(hash, 8), keys.size)) { mixed, key -> mixValue(mixText(mixed, key), fields[key]) }
    }

    fun mixIssues(hash: Int, issues: List<ZodIssue>): Int = issues.fold(mix(hash, issues.size), ::mixIssue)

    private fun mixIssue(hash: Int, issue: ZodIssue): Int {
        val start = mix(mixText(hash, code(issue.details)), issue.path.size)
        val located = issue.path.fold(start) { mixed, key ->
            when (key) {
                is PathKey.Index -> mix(mixed, key.index.toInt())
                is PathKey.Name -> mixText(mixed, key.name)
            }
        }
        val described = mixText(located, issue.message)
        return when (val details = issue.details) {
            is Details.InvalidUnion -> details.errors.fold(described, ::mixIssues)
            is Details.InvalidKey -> mixIssues(described, details.issues)
            else -> described
        }
    }

    fun code(details: Details): String = when (details) {
        is Details.InvalidType -> "invalid_type"
        is Details.InvalidValue -> "invalid_value"
        is Details.TooBig -> "too_big"
        is Details.TooSmall -> "too_small"
        is Details.InvalidFormat -> "invalid_format"
        is Details.NotMultipleOf -> "not_multiple_of"
        is Details.UnrecognizedKeys -> "unrecognized_keys"
        is Details.InvalidKey -> "invalid_key"
        is Details.InvalidUnion, is Details.NoMatchingDiscriminator -> "invalid_union"
        Details.Custom -> "custom"
    }
}
