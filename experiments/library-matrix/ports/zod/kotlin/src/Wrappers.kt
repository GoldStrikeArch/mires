// Schemas around another schema.

package zod

private fun atLeastOptional(inner: Schema): OptIn =
    if (inner.optin == OptIn.DEFAULTED) OptIn.DEFAULTED else OptIn.OPTIONAL

private fun withValue(inner: Schema, extra: Any?): Values? = inner.values?.let { LinkedHashSet(it).apply { add(keyOf(extra)) } }

class OptionalSchema(private val inner: Schema, checks: List<Check>) : Schema(checks = checks) {
    override val parts get() = listOf(inner)
    override fun findOptin() = atLeastOptional(inner)
    override fun findOptionalOut() = true
    override fun findValues() = withValue(inner, undefined)

    override fun parse(payload: Payload, context: Context): Payload {
        if (payload.value !== undefined) return inner.run(payload, context)
        if (inner.optin == OptIn.DEFAULTED) {
            val result = inner.run(Payload(payload.value), context)
            payload.value = if (result.hasIssues) undefined else result.value
        }
        return payload
    }
}

class NullableSchema(private val inner: Schema, checks: List<Check>) : Schema(checks = checks) {
    override val parts get() = listOf(inner)
    override fun findOptin() = inner.optin
    override fun findOptionalOut() = inner.isOptionalOut
    override fun findValues() = withValue(inner, null)

    override fun parse(payload: Payload, context: Context): Payload =
        if (payload.value === null) payload else inner.run(payload, context)
}

class DefaultSchema(private val inner: Schema, private val value: Any?, checks: List<Check>) : Schema(checks = checks) {
    override val parts get() = listOf(inner)
    override fun findOptin() = OptIn.DEFAULTED
    override fun findValues() = inner.values

    override fun parse(payload: Payload, context: Context): Payload {
        val result = if (payload.value === undefined) payload else inner.run(payload, context)
        if (result.value === undefined) result.value = shallowClone(value)
        return result
    }
}

/** [catchValue] gets the finished issues, as in Zod. */
class CatchSchema(private val inner: Schema, private val catchValue: (List<ZodIssue>) -> Any?, checks: List<Check>) :
    Schema(checks = checks) {
    override val parts get() = listOf(inner)
    override fun findOptin() = atLeastOptional(inner)
    override fun findOptionalOut() = inner.isOptionalOut
    override fun findValues() = inner.values

    override fun parse(payload: Payload, context: Context): Payload {
        val result = inner.run(Payload(payload.value), context)
        if (result.hasIssues) {
            payload.value = catchValue(result.finish())
        } else {
            payload.value = result.value
            if (result.memo) payload.memo = true
        }
        return payload
    }
}

class TransformSchema(private val change: (Any?, Payload) -> Any?, checks: List<Check>) : Schema(checks = checks) {
    override fun findOptin() = OptIn.OPTIONAL

    override fun parse(payload: Payload, context: Context): Payload {
        context.guard(payload.value)
        payload.value = change(payload.value, payload)
        return payload
    }
}

class PipeSchema(private val from: Schema, private val to: Schema, checks: List<Check>) : Schema(checks = checks) {
    override val parts get() = listOf(from, to)
    override fun findOptin() = from.optin
    override fun findOptionalOut() = to.isOptionalOut
    override fun findValues() = from.values
    override fun findPropValues() = from.propValues

    override fun parse(payload: Payload, context: Context): Payload {
        val left = from.run(payload, context)
        if (left.issues.any { it.details !is Details.UnrecognizedKeys }) {
            left.aborted = true
            return left
        }
        return to.run(Payload(left.value, left.issues), context)
    }
}

class LazySchema(private val getter: () -> Schema, checks: List<Check>) : Schema(checks = checks) {
    private var cached: Schema? = null

    private fun inner(): Schema = cached ?: getter().also { cached = it }

    override val parts get() = cached?.let(::listOf)
    override fun findOptin() = inner().optin
    override fun findOptionalOut() = inner().isOptionalOut
    override fun findPropValues() = inner().propValues

    override fun parse(payload: Payload, context: Context): Payload = inner().run(payload, context)
}
