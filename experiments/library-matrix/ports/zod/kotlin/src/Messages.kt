package zod

/** Zod's English locale. */
object Messages {
    fun english(issue: Issue): String = when (val details = issue.details) {
        is Details.InvalidType -> "Invalid input: expected ${details.expected}, received ${received(issue.input)}"
        is Details.InvalidValue ->
            if (details.values.size == 1) "Invalid input: expected ${quoted(details.values[0])}"
            else "Invalid option: expected one of ${details.values.joinToString("|", transform = ::quoted)}"
        is Details.TooBig -> "Too big: expected ${size(details.bound, "<")}"
        is Details.TooSmall -> "Too small: expected ${size(details.bound, ">")}"
        is Details.InvalidFormat -> invalidFormat(details.format)
        is Details.NotMultipleOf -> "Invalid number: must be a multiple of ${details.divisor}"
        is Details.UnrecognizedKeys ->
            "Unrecognized key${if (details.keys.size > 1) "s" else ""}: ${details.keys.joinToString(", ", transform = ::quoted)}"
        is Details.InvalidKey -> "Invalid key in record"
        is Details.NoMatchingDiscriminator ->
            if (details.options.isEmpty()) "Invalid input"
            else "Invalid discriminator value. Expected ${details.options.joinToString(" | ") { "'${textOf(it)}'" }}"
        is Details.InvalidUnion, Details.Custom -> "Invalid input"
    }

    private fun invalidFormat(format: Format): String = when (format) {
        is Format.Named -> "Invalid ${format.label}"
        is Format.Regex -> "Invalid string: must match pattern ${format.pattern}"
        is Format.Includes -> "Invalid string: must include \"${format.part}\""
        is Format.StartsWith -> "Invalid string: must start with \"${format.prefix}\""
        is Format.EndsWith -> "Invalid string: must end with \"${format.suffix}\""
    }

    /** Zod's `stringifyPrimitive`. */
    private fun quoted(value: Any?): String = if (value is String) "\"$value\"" else textOf(value)

    /** Zod's `parsedType`, with the locale's names for the numbers that are not finite. */
    private fun received(input: Any?): String = when (val type = typeOf(input)) {
        "number" -> input.unsafeCast<Double>().let { if (it.isFinite()) type else it.toString() }
        "object" -> when (input) {
            null -> "null"
            is Array<*> -> "array"
            else -> input.unsafeCast<Fields>().className() ?: type
        }
        else -> type
    }

    private fun size(bound: Bound, sign: String): String {
        val prefix = if (bound.exact) "exactly " else if (bound.inclusive) "$sign=" else sign
        val amount = "$prefix${bound.limit}"
        return when (bound.origin) {
            "string" -> "string to have $amount characters"
            "array" -> "array to have $amount items"
            else -> "${bound.origin} to be $amount"
        }
    }
}
