// Issues and payloads.

package zod

sealed interface PathKey {
    data class Index(val index: Double) : PathKey
    data class Name(val name: String) : PathKey
}

class Bound(
    val origin: String,
    val limit: Double,
    val inclusive: Boolean = true,
    val exact: Boolean = false,
    val note: String? = null,
)

sealed interface Format {
    /** A format with a name in the messages; `url` has no pattern. */
    class Named(val format: String, val label: String, val pattern: String?) : Format
    class Regex(val pattern: String) : Format
    class Includes(val part: String) : Format
    class StartsWith(val prefix: String) : Format
    class EndsWith(val suffix: String) : Format
}

sealed interface Details {
    class InvalidType(val expected: String, val received: String? = null, val format: String? = null) : Details
    class InvalidValue(val values: List<Any?>) : Details
    class TooBig(val bound: Bound) : Details
    class TooSmall(val bound: Bound) : Details
    class InvalidFormat(val format: Format) : Details
    class NotMultipleOf(val divisor: Double) : Details
    class UnrecognizedKeys(val keys: List<String>) : Details
    class InvalidKey(val issues: List<ZodIssue>) : Details
    class InvalidUnion(val errors: List<List<ZodIssue>>) : Details
    class NoMatchingDiscriminator(val discriminator: String, val options: List<Any?>) : Details
    data object Custom : Details
}

/** An issue as `safeParse` reports it. */
class ZodIssue(val details: Details, val path: List<PathKey>, val message: String)

/** What the user passed to a schema or a check. */
class Params(val error: String? = null, val abort: Boolean = false)

/**
 * An issue on its way out of the parsers. [inst] is the schema or check that raised it, and [schema] the schema that
 * check belongs to. [resume] is Zod's `continue`: a missing one aborts too, but only `false` stops the length checks.
 */
data class Issue(
    val details: Details,
    val input: Any?,
    val inst: Params? = null,
    var path: MutableList<PathKey>? = null,
    val message: String? = null,
    var resume: Boolean? = null,
    var schema: Params? = null,
) {
    fun clone(): Issue = copy(path = path?.toMutableList())

    /** Zod's `finalizeIssue`. */
    fun finish(): ZodIssue {
        val given = message?.ifEmpty { null } ?: inst?.error ?: schema?.error
        return ZodIssue(details, path ?: emptyList(), given ?: Messages.english(this))
    }
}

class Payload(var value: Any?, val issues: MutableList<Issue> = mutableListOf()) {
    var aborted = false

    /** The value is a container that is still being parsed further up. */
    var memo = false

    val hasIssues: Boolean get() = issues.isNotEmpty()

    fun isAborted(start: Int = 0): Boolean =
        aborted || (start until issues.size).any { issues[it].resume != true }

    fun isExplicitlyAborted(): Boolean = aborted || issues.any { it.resume == false }

    fun fail(issue: Issue): Payload {
        issues += issue
        return this
    }

    /** Takes over the issues of a child at [key]: `push(...prefixIssues(key, issues))`. */
    fun adopt(key: PathKey, others: List<Issue>) {
        for (issue in others) {
            val path = issue.path ?: mutableListOf<PathKey>().also { issue.path = it }
            path.add(0, key)
            issues += issue
        }
    }

    fun attachSchema(start: Int, params: Params) {
        for (index in start until issues.size) {
            val issue = issues[index]
            if (issue.schema == null) issue.schema = params
        }
    }

    fun finish(): List<ZodIssue> = issues.map { it.finish() }
}
