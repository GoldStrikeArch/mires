// Schemas without parts.

package zod

/** An object without a primitive value makes [convert] throw, and stays as it is. */
private inline fun coerced(value: Any?, convert: (Any?) -> Any): Any? =
    try {
        convert(value)
    } catch (_: Throwable) {
        value
    }

class StringSchema(private val coerce: Boolean, params: Params, checks: List<Check>) : Schema(params, checks) {
    override fun parse(payload: Payload, context: Context): Payload {
        if (coerce) payload.value = coerced(payload.value, ::textOf)
        return if (payload.value is String) payload else invalidType(payload, "string")
    }
}

class NumberSchema(private val coerce: Boolean, params: Params, checks: List<Check>) : Schema(params, checks) {
    override fun parse(payload: Payload, context: Context): Payload {
        if (coerce) payload.value = coerced(payload.value, ::numberOf)
        val value = payload.value
        if (value !is Double) return invalidType(payload, "number")
        return if (value.isFinite()) payload
        else fail(payload, Details.InvalidType("number", received = value.toString()))
    }
}

class BooleanSchema(private val coerce: Boolean, params: Params, checks: List<Check>) : Schema(params, checks) {
    override fun parse(payload: Payload, context: Context): Payload {
        if (coerce) payload.value = booleanOf(payload.value)
        return if (payload.value is Boolean) payload else invalidType(payload, "boolean")
    }
}

/** A format is a schema and a check at once: its own check runs before the others. */
object Formats {
    private const val EMAIL =
        "^(?:[A-Za-z0-9_'+\\-]+\\.)*[A-Za-z0-9_'+\\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$"
    private const val UUID =
        "^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}" +
            "|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$"

    fun int(params: Params, checks: List<Check>) = NumberSchema(false, params, listOf(SafeInteger(params)) + checks)

    fun email(params: Params, checks: List<Check>) =
        text(NamedFormat("email", "email address", NativeRegExp(EMAIL), params), checks)

    fun uuid(params: Params, checks: List<Check>) = text(NamedFormat("uuid", "UUID", NativeRegExp(UUID), params), checks)
    fun url(params: Params, checks: List<Check>) = text(UrlFormat(params), checks)

    private fun text(own: Check, checks: List<Check>) = StringSchema(false, own.params, listOf(own) + checks)
}

/** `null` or `undefined`. */
class NothingSchema(private val expected: Any?, private val name: String, params: Params, checks: List<Check>) :
    Schema(params, checks) {
    override fun findValues(): Values = linkedSetOf(keyOf(expected))

    override fun parse(payload: Payload, context: Context): Payload =
        if (payload.value === expected) payload else invalidType(payload, name)
}

/** Both `any` and `unknown`. */
class AnySchema(checks: List<Check> = emptyList()) : Schema(checks = checks) {
    override fun parse(payload: Payload, context: Context): Payload = payload
}

class NeverSchema(params: Params = Params(), checks: List<Check> = emptyList()) : Schema(params, checks) {
    override fun parse(payload: Payload, context: Context): Payload = invalidType(payload, "never")
}

class LiteralSchema(private val literals: List<Any?>, params: Params, checks: List<Check>) : Schema(params, checks) {
    private val set = literals.mapTo(Values(), ::keyOf)

    override fun findValues(): Values = set

    override fun parse(payload: Payload, context: Context): Payload =
        if (keyOf(payload.value) in set) payload else fail(payload, Details.InvalidValue(literals))

    companion object {
        /** `z.enum` makes an object from the list, whose order puts integer names first. */
        fun enumeration(names: List<String>, params: Params, checks: List<Check>): LiteralSchema {
            val entries = Fields()
            for (name in names) entries[name] = name
            return LiteralSchema(Fields.keys(entries).map { entries[it] }, params, checks)
        }
    }
}
