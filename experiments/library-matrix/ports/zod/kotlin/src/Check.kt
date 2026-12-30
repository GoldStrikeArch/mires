// Zod's checks: refinements that run on a value after its schema accepted the type.

package zod

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max

@JsName("Math.round")
external fun jsRound(value: Double): Double

private val highSurrogate = NativeRegExp("[\\uD800-\\uDBFF]")
private val lineBreaks = NativeRegExp("[\\t\\n\\r]", "g")

abstract class Check(val params: Params) {
    abstract fun run(payload: Payload)

    protected fun push(payload: Payload, details: Details, resume: Boolean = !params.abort) {
        payload.fail(Issue(details, payload.value, params, resume = resume))
    }
}

/** A check is only attached to schemas whose values it accepts, so other values never arrive. */
abstract class NumberCheck(params: Params) : Check(params) {
    protected abstract fun test(payload: Payload, number: Double)

    final override fun run(payload: Payload) {
        val value = payload.value
        if (value is Double) test(payload, value)
    }
}

abstract class TextCheck(params: Params) : Check(params) {
    protected abstract fun test(payload: Payload, text: String)

    final override fun run(payload: Payload) {
        val value = payload.value
        if (value is String) test(payload, value)
    }
}

class LessThan(private val limit: Double, private val inclusive: Boolean, params: Params) : NumberCheck(params) {
    override fun test(payload: Payload, number: Double) {
        if (!(if (inclusive) number <= limit else number < limit)) {
            push(payload, Details.TooBig(Bound("number", limit, inclusive)))
        }
    }
}

class GreaterThan(private val limit: Double, private val inclusive: Boolean, params: Params) : NumberCheck(params) {
    override fun test(payload: Payload, number: Double) {
        if (!(if (inclusive) number >= limit else number > limit)) {
            push(payload, Details.TooSmall(Bound("number", limit, inclusive)))
        }
    }
}

class MultipleOf(private val divisor: Double, params: Params) : NumberCheck(params) {
    override fun test(payload: Payload, number: Double) {
        if (floatSafeRemainder(number, divisor) != 0.0) push(payload, Details.NotMultipleOf(divisor))
    }

    private fun floatSafeRemainder(value: Double, step: Double): Double {
        val ratio = value / step
        val rounded = jsRound(ratio)
        val tolerance = 4 * DOUBLE_EPSILON * max(abs(ratio), 1.0)
        return if (abs(ratio - rounded) < tolerance) 0.0 else ratio - rounded
    }

    private companion object {
        const val DOUBLE_EPSILON = 2.220446049250313E-16
    }
}

class SafeInteger(params: Params) : NumberCheck(params) {
    private fun bound(limit: Double) =
        Bound("int", limit, note = "Integers must be within the safe integer range.")

    override fun test(payload: Payload, number: Double) {
        if (!number.isFinite() || floor(number) != number) {
            push(payload, Details.InvalidType("int", format = "safeint"), resume = false)
        } else if (number > MAX_SAFE_INTEGER) {
            push(payload, Details.TooBig(bound(MAX_SAFE_INTEGER)))
        } else if (number < -MAX_SAFE_INTEGER) {
            push(payload, Details.TooSmall(bound(-MAX_SAFE_INTEGER)))
        }
    }

    private companion object {
        const val MAX_SAFE_INTEGER = 9007199254740991.0
    }
}

/** The length checks run even after an issue, on any value that has a length. */
abstract class LengthCheck(params: Params) : Check(params) {
    /** The length a container may have at most, if this check says so. */
    open val cap: Double? get() = null

    /** Whether the code points of a text with this many UTF-16 units have to be counted. */
    protected abstract fun mustCount(units: Int): Boolean
    protected abstract fun test(payload: Payload, origin: String, length: Double)

    fun applies(payload: Payload): Boolean = lengthOf(payload.value) !== undefined

    final override fun run(payload: Payload) {
        when (val value = payload.value) {
            is String -> {
                val length = if (mustCount(value.length)) codePointLength(value) else value.length
                test(payload, "string", length.toDouble())
            }
            is Array<*> -> test(payload, "array", value.size.toDouble())
            else -> test(payload, "unknown", numberOf(lengthOf(value)))
        }
    }

    /** Zod's `codePointLength`: UTF-16 units, with each surrogate pair counted once. */
    private fun codePointLength(text: String): Int {
        var count = text.length
        if (!highSurrogate.test(text)) return count
        var index = 0
        while (index < text.length - 1) {
            if (text[index].isHighSurrogate() && text[index + 1].isLowSurrogate()) {
                count--
                index++
            }
            index++
        }
        return count
    }
}

class MaxLength(private val limit: Double, params: Params) : LengthCheck(params) {
    override val cap get() = limit
    override fun mustCount(units: Int) = units > limit
    override fun test(payload: Payload, origin: String, length: Double) {
        if (!(length <= limit)) push(payload, Details.TooBig(Bound(origin, limit)))
    }
}

class MinLength(private val limit: Double, params: Params) : LengthCheck(params) {
    override fun mustCount(units: Int) = units >= limit && units < limit * 2
    override fun test(payload: Payload, origin: String, length: Double) {
        if (!(length >= limit)) push(payload, Details.TooSmall(Bound(origin, limit)))
    }
}

class ExactLength(private val limit: Double, params: Params) : LengthCheck(params) {
    override val cap get() = limit
    override fun mustCount(units: Int) = units >= limit && units <= limit * 2
    override fun test(payload: Payload, origin: String, length: Double) {
        val bound = Bound(origin, limit, exact = true)
        if (length > limit) push(payload, Details.TooBig(bound))
        else if (length != limit || lengthOf(payload.value) !is Double) push(payload, Details.TooSmall(bound))
    }
}

private fun NativeRegExp.matches(text: String): Boolean {
    lastIndex = 0
    return test(text)
}

class NamedFormat(
    private val format: String,
    private val label: String,
    private val pattern: NativeRegExp,
    params: Params,
) : TextCheck(params) {
    override fun test(payload: Payload, text: String) {
        if (!pattern.matches(text)) {
            push(payload, Details.InvalidFormat(Format.Named(format, label, pattern.toString())))
        }
    }
}

class UrlFormat(params: Params) : TextCheck(params) {
    override fun test(payload: Payload, text: String) {
        val trimmed = text.jsTrim()
        if (URL.canParse(trimmed)) payload.value = trimmed.replaceAll(lineBreaks, "")
        else push(payload, Details.InvalidFormat(Format.Named("url", "URL", null)))
    }
}

class RegexFormat(private val pattern: NativeRegExp, params: Params) : TextCheck(params) {
    override fun test(payload: Payload, text: String) {
        if (!pattern.matches(text)) push(payload, Details.InvalidFormat(Format.Regex(pattern.toString())))
    }
}

class Includes(private val part: String, params: Params) : TextCheck(params) {
    override fun test(payload: Payload, text: String) {
        if (part !in text) push(payload, Details.InvalidFormat(Format.Includes(part)))
    }
}

class StartsWith(private val prefix: String, params: Params) : TextCheck(params) {
    override fun test(payload: Payload, text: String) {
        if (!text.startsWith(prefix)) push(payload, Details.InvalidFormat(Format.StartsWith(prefix)))
    }
}

class EndsWith(private val suffix: String, params: Params) : TextCheck(params) {
    override fun test(payload: Payload, text: String) {
        if (!text.endsWith(suffix)) push(payload, Details.InvalidFormat(Format.EndsWith(suffix)))
    }
}

class Overwrite(private val change: (String) -> String) : TextCheck(Params()) {
    override fun test(payload: Payload, text: String) {
        payload.value = change(text)
    }
}

class Refine(private val holds: (Any?) -> Boolean, private val path: List<PathKey>, params: Params) : Check(params) {
    override fun run(payload: Payload) {
        if (holds(payload.value)) return
        payload.fail(Issue(Details.Custom, payload.value, params, path.toMutableList(), resume = !params.abort))
    }
}

typealias AddIssue = (key: PathKey, message: String) -> Unit

class SuperRefine(private val refinement: (Any?, AddIssue) -> Unit) : Check(Params()) {
    override fun run(payload: Payload) = refinement(payload.value) { key, message ->
        payload.fail(Issue(Details.Custom, payload.value, null, mutableListOf(key), message, resume = true))
    }
}
