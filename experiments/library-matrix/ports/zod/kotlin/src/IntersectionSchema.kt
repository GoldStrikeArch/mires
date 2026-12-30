// Zod's intersection, with `mergeValues`.

package zod

private sealed interface Merge {
    class Merged(val value: Any?) : Merge

    /** The path at which the two sides differ. */
    class Conflict(val path: List<Any>) : Merge
}

private fun mergeValues(a: Any?, b: Any?): Merge {
    if (a === b) return Merge.Merged(a)
    val aFields = fieldsOf(a)
    val bFields = fieldsOf(b)
    if (aFields != null && bFields != null && aFields.isPlain() && bFields.isPlain()) return mergeFields(aFields, bFields)
    val aItems = itemsOf(a)
    val bItems = itemsOf(b)
    if (aItems != null && bItems != null && aItems.size == bItems.size) return mergeItems(aItems, bItems)
    return Merge.Conflict(emptyList())
}

private fun mergeFields(a: Fields, b: Fields): Merge {
    fun keys(fields: Fields) = Fields.keys(fields).filter { it != "__proto__" }
    val bKeys = keys(b)
    val shared = keys(a).filter { it in bKeys }
    val merged = Fields()
    for (key in keys(a)) merged[key] = a[key]
    for (key in bKeys) merged[key] = b[key]
    for (key in shared) {
        when (val merge = mergeValues(a[key], b[key])) {
            is Merge.Merged -> merged[key] = merge.value
            is Merge.Conflict -> return Merge.Conflict(listOf(key) + merge.path)
        }
    }
    return Merge.Merged(merged)
}

private fun mergeItems(a: Array<Any?>, b: Array<Any?>): Merge {
    val merged = emptyArray<Any?>()
    for (index in a.indices) {
        when (val merge = mergeValues(a[index], b[index])) {
            is Merge.Merged -> merged.push(merge.value)
            is Merge.Conflict -> return Merge.Conflict(listOf(index) + merge.path)
        }
    }
    return Merge.Merged(merged)
}

/** Which sides rejected a key. It counts as rejected only when both did. */
private class Rejected {
    var left = false
    var right = false
}

class IntersectionSchema(private val left: Schema, private val right: Schema, checks: List<Check>) :
    Schema(checks = checks) {
    override val parts get() = listOf(left, right)

    override fun parse(payload: Payload, context: Context): Payload {
        val input = payload.value
        val leftResult = left.run(Payload(input), context)
        val rightResult = right.run(Payload(input), context)
        return handleResults(payload, leftResult, rightResult)
    }

    private fun handleResults(payload: Payload, left: Payload, right: Payload): Payload {
        reconcileKeys(payload, left, right)
        when (val merge = mergeValues(left.value, right.value)) {
            is Merge.Merged -> payload.value = merge.value
            is Merge.Conflict -> if (!payload.isAborted()) {
                error("Unmergable intersection. Error path: ${JSON.stringify(merge.path.toTypedArray())}")
            }
        }
        return payload
    }

    private fun reconcileKeys(payload: Payload, left: Payload, right: Payload) {
        val rejections = LinkedHashMap<String, Rejected>()
        val keyIssues = HashMap<String, Issue>()
        var unrecognized: Issue? = null
        var unrecognizedKeys = emptyList<String>()

        fun collect(issue: Issue, reject: Rejected.() -> Unit) {
            val details = issue.details
            val path = issue.path.orEmpty()
            if (details is Details.UnrecognizedKeys && path.isEmpty()) {
                if (unrecognized == null) {
                    unrecognized = issue
                    unrecognizedKeys = details.keys
                }
                for (key in details.keys) rejections.getOrPut(key) { Rejected() }.reject()
            } else if (details is Details.InvalidKey && path.size == 1) {
                val key = when (val key = path[0]) {
                    is PathKey.Name -> key.name
                    is PathKey.Index -> key.index.toString()
                }
                keyIssues.getOrPut(key) { issue }
                rejections.getOrPut(key) { Rejected() }.reject()
            } else {
                payload.fail(issue)
            }
        }
        for (issue in left.issues) collect(issue) { this.left = true }
        for (issue in right.issues) collect(issue) { this.right = true }

        val both = rejections.filterValues { it.left && it.right }.keys
        val aggregated = both.filter { it in unrecognizedKeys }
        if (aggregated.isNotEmpty()) unrecognized?.let {
            payload.fail(it.copy(details = Details.UnrecognizedKeys(aggregated)))
        }
        for (key in both) {
            if (key !in aggregated) keyIssues[key]?.let(payload::fail)
        }
    }
}
