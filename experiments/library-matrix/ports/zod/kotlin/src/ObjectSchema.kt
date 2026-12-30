package zod

/** Zod's interpreted object parser. */
class ObjectSchema(
    val shape: LinkedHashMap<String, Schema>,
    private val catchall: Schema?,
    params: Params,
    checks: List<Check>,
) : Container(params, checks) {
    private class Field(val key: String, val schema: Schema)

    private val fields by lazy(LazyThreadSafetyMode.NONE) { shape.map { (key, schema) -> Field(key, schema) } }
    private val keySet by lazy(LazyThreadSafetyMode.NONE) { HashSet(shape.keys) }

    override val parts get() = shape.values + listOfNotNull(catchall)

    override fun findPropValues(): PropValues {
        val props = PropValues()
        for ((key, field) in shape) {
            val known = LinkedHashSet(field.values ?: continue)
            if (field.optin != OptIn.REQUIRED) known += keyOf(undefined)
            props[key] = known
        }
        return props
    }

    override fun parseParts(payload: Payload, context: Context): Payload {
        val input = fieldsOf(payload.value) ?: return invalidType(payload, "object")
        val output = Fields()
        payload.value = context.alloc(input, output)
        for (field in fields) {
            val key = field.key
            if (key == "__proto__") continue
            val optin = field.schema.optin
            val isOptionalOut = field.schema.isOptionalOut
            val result = field.schema.run(Payload(input[key]), context)
            handleProperty(payload, output, key, input, optin, isOptionalOut, result)
        }
        if (catchall != null) handleCatchall(payload, output, input, context, catchall)
        return payload
    }

    private fun handleProperty(
        payload: Payload,
        output: Fields,
        key: String,
        input: Fields,
        optin: OptIn,
        isOptionalOut: Boolean,
        result: Payload,
    ) {
        val present = input.has(key)
        val failed = result.hasIssues
        if (!present && isOptionalOut && (optin == OptIn.OPTIONAL || (failed && optin != OptIn.REQUIRED))) return
        if (failed) payload.adopt(PathKey.Name(key), result.issues)
        if (!present && optin == OptIn.REQUIRED) {
            if (!failed) {
                val path = mutableListOf<PathKey>(PathKey.Name(key))
                payload.fail(Issue(Details.InvalidType("nonoptional"), undefined, path = path))
            }
        } else if (result.value !== undefined || present || (optin == OptIn.DEFAULTED && !isOptionalOut)) {
            output[key] = result.value
        }
    }

    private fun handleCatchall(payload: Payload, output: Fields, input: Fields, context: Context, catchall: Schema) {
        val unrecognized = mutableListOf<String>()
        val optin = catchall.optin
        val isOptionalOut = catchall.isOptionalOut
        for (key in Fields.keys(input)) {
            if (key in keySet) continue
            if (catchall is NeverSchema) {
                unrecognized += key
            } else if (key != "__proto__") {
                val result = catchall.run(Payload(input[key]), context)
                handleProperty(payload, output, key, input, optin, isOptionalOut, result)
            }
        }
        if (unrecognized.isNotEmpty()) {
            payload.fail(Issue(Details.UnrecognizedKeys(unrecognized), input, params, resume = true))
        }
    }
}
