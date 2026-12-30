// Unions, plain and discriminated.

package zod

abstract class Alternatives(protected val options: List<Schema>, params: Params, checks: List<Check>) :
    Schema(params, checks) {
    override val parts get() = options

    override fun findOptin(): OptIn = when {
        options.any { it.optin == OptIn.DEFAULTED } -> OptIn.DEFAULTED
        options.any { it.optin != OptIn.REQUIRED } -> OptIn.OPTIONAL
        else -> OptIn.REQUIRED
    }

    override fun findOptionalOut(): Boolean = options.any { it.isOptionalOut }

    override fun findValues(): Values? {
        val sets = options.mapNotNull { it.values }
        return if (sets.size == options.size) sets.flatMapTo(Values()) { it } else null
    }
}

class UnionSchema(options: List<Schema>, params: Params, checks: List<Check>) : Alternatives(options, params, checks) {
    override fun parse(payload: Payload, context: Context): Payload {
        options.singleOrNull()?.let { return it.run(payload, context) }
        val results = mutableListOf<Payload>()
        for (option in options) {
            val result = option.run(Payload(payload.value), context)
            if (!result.hasIssues) return result
            results += result
        }
        return handleResults(payload, results)
    }

    /** No option matched. One that only failed checks which do not abort still gives the result. */
    private fun handleResults(payload: Payload, results: List<Payload>): Payload =
        results.filter { !it.isAborted() }.singleOrNull()
            ?: fail(payload, Details.InvalidUnion(results.map { it.finish() }))
}

class DiscriminatedUnion(
    private val discriminator: String,
    options: List<Schema>,
    params: Params,
    checks: List<Check>,
) : Alternatives(options, params, checks) {
    /** Zod's `discriminatorMap`. `null` marks a value that more than one option claims. */
    private val optionsByValue by lazy(LazyThreadSafetyMode.NONE) {
        val map = LinkedHashMap<Any?, Schema?>()
        options.forEachIndexed { index, option ->
            val values = option.propValues?.get(discriminator)
            if (values.isNullOrEmpty()) invalidOption(index)
            for (value in values) {
                if (value !in map) map[value] = option
                else if (value == keyOf(undefined)) map[value] = null
                else error("Duplicate discriminator value \"${textOf(valueOf(value))}\"")
            }
        }
        map
    }

    init {
        options.forEachIndexed { index, option ->
            if (option is ObjectSchema && discriminator !in option.shape) invalidOption(index)
        }
    }

    override fun findPropValues(): PropValues {
        val props = PropValues()
        var omittable = 0
        options.forEachIndexed { index, option ->
            val own = option.propValues
            if (own.isNullOrEmpty()) invalidOption(index)
            if (own[discriminator]?.contains(keyOf(undefined)) == true) omittable++
            for ((key, values) in own) props.getOrPut(key) { Values() }.addAll(values)
        }
        if (omittable > 1) props[discriminator]?.remove(keyOf(undefined))
        return props
    }

    override fun parse(payload: Payload, context: Context): Payload {
        val input = fieldsOf(payload.value) ?: return invalidType(payload, "object")
        optionsByValue[keyOf(input[discriminator])]?.let { return it.run(payload, context) }
        val known = optionsByValue.filterValues { it != null }.keys.map(::valueOf)
        val details = Details.NoMatchingDiscriminator(discriminator, known)
        return payload.fail(Issue(details, input, params, mutableListOf(PathKey.Name(discriminator))))
    }

    private fun invalidOption(index: Int): Nothing = error("Invalid discriminated union option at index \"$index\"")
}
