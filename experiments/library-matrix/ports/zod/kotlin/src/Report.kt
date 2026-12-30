package zod

/** The full results for `detail`. */
object Report {
    fun success(value: Any?): Fields = record("success" to true, "data" to value)

    fun failure(issues: List<ZodIssue>): Fields =
        record("success" to false, "issues" to showAll(issues), "flat" to flatten(issues))

    fun record(vararg entries: Pair<String, Any?>): Fields {
        val fields = Fields()
        for ((key, value) in entries) fields[key] = value
        return fields
    }

    private fun showAll(issues: List<ZodIssue>): Array<Fields> = issues.map(::show).toTypedArray()

    private fun key(key: PathKey): Any = when (key) {
        is PathKey.Index -> key.index
        is PathKey.Name -> key.name
    }

    /** An issue with its fields in the order of libraries/zod/program.mjs. */
    private fun show(issue: ZodIssue): Fields {
        val shown = record("code" to Digest.code(issue.details))
        when (val details = issue.details) {
            is Details.InvalidType -> {
                shown["expected"] = details.expected
                details.received?.let { shown["received"] = it }
                details.format?.let { shown["format"] = it }
            }
            is Details.InvalidValue -> shown["values"] = details.values.toTypedArray()
            is Details.TooBig -> showBound(shown, "maximum", details.bound)
            is Details.TooSmall -> showBound(shown, "minimum", details.bound)
            is Details.InvalidFormat -> showFormat(shown, details.format)
            is Details.NotMultipleOf -> {
                shown["origin"] = "number"
                shown["divisor"] = details.divisor
            }
            is Details.UnrecognizedKeys -> shown["keys"] = details.keys.toTypedArray()
            is Details.InvalidKey -> {
                shown["origin"] = "record"
                shown["issues"] = showAll(details.issues)
            }
            is Details.InvalidUnion -> shown["errors"] = details.errors.map(::showAll).toTypedArray()
            is Details.NoMatchingDiscriminator -> {
                shown["discriminator"] = details.discriminator
                shown["options"] = details.options.toTypedArray()
                shown["note"] = "No matching discriminator"
                shown["errors"] = emptyArray<Any?>()
            }
            Details.Custom -> {}
        }
        shown["path"] = issue.path.map(::key).toTypedArray()
        shown["message"] = issue.message
        return shown
    }

    private fun showBound(shown: Fields, limitKey: String, bound: Bound) {
        shown["origin"] = bound.origin
        shown[limitKey] = bound.limit
        shown["inclusive"] = bound.inclusive
        if (bound.exact) shown["exact"] = true
        bound.note?.let { shown["note"] = it }
    }

    private fun showFormat(shown: Fields, format: Format) {
        val (name, key, text) = when (format) {
            is Format.Named -> Triple(format.format, "pattern", format.pattern)
            is Format.Regex -> Triple("regex", "pattern", format.pattern)
            is Format.Includes -> Triple("includes", "includes", format.part)
            is Format.StartsWith -> Triple("starts_with", "prefix", format.prefix)
            is Format.EndsWith -> Triple("ends_with", "suffix", format.suffix)
        }
        shown["format"] = name
        if (text == null) return
        shown["origin"] = "string"
        shown[key] = text
    }

    /** Zod's `flattenError`. */
    private fun flatten(issues: List<ZodIssue>): Fields {
        val formErrors = emptyArray<Any?>()
        val fieldErrors = Fields()
        for (issue in issues) {
            val name = issue.path.firstOrNull()?.let { textOf(key(it)) }
            if (name != null && !fieldErrors.hasOwn(name)) fieldErrors[name] = emptyArray<Any?>()
            val messages = if (name == null) formErrors else itemsOf(fieldErrors[name])
            messages?.push(issue.message)
        }
        return record("formErrors" to formErrors, "fieldErrors" to fieldErrors)
    }
}
