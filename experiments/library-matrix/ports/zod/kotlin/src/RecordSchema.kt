package zod

/** Zod's record parser. */
class RecordSchema(
    private val keySchema: Schema,
    private val valueSchema: Schema,
    params: Params,
    checks: List<Check>,
) : Container(params, checks) {
    override val parts get() = listOf(keySchema, valueSchema)

    override fun parseParts(payload: Payload, context: Context): Payload {
        val input = fieldsOf(payload.value)
        if (input == null || !input.isPlain()) return invalidType(payload, "record")
        val values = keySchema.values
        val output = Fields()
        payload.value = context.alloc(input, output)
        if (values != null) parseListed(payload, output, input, context, values)
        else parseOpen(payload, output, input, context)
        return payload
    }

    /** The key schema lists its keys, so each must be there and no other may. */
    private fun parseListed(payload: Payload, output: Fields, input: Fields, context: Context, values: Values) {
        val known = HashSet<String>()
        for (key in values) {
            val path = when (key) {
                is String -> PathKey.Name(key)
                is Double -> PathKey.Index(key)
                else -> continue
            }
            val name = textOf(key)
            known += name
            if (name == "__proto__") continue
            val result = keySchema.run(Payload(key), context)
            if (result.hasIssues) invalidKey(payload, result, path, key)
            else store(payload, output, input, context, result.value, name, path)
        }
        val unrecognized = Fields.keys(input).filter { it !in known }
        if (unrecognized.isNotEmpty()) {
            payload.fail(Issue(Details.UnrecognizedKeys(unrecognized), input, params, resume = true))
        }
    }

    private fun parseOpen(payload: Payload, output: Fields, input: Fields, context: Context) {
        for (key in Reflect.ownKeys(input)) {
            if (key == "__proto__" || !input.isEnumerable(key)) continue
            var result = keySchema.run(Payload(key), context)
            if (numeric.test(key) && result.hasIssues) {
                val retry = keySchema.run(Payload(numberOf(key)), context)
                if (!retry.hasIssues) result = retry
            }
            if (result.hasIssues) invalidKey(payload, result, PathKey.Name(key), key)
            else store(payload, output, input, context, result.value, key, PathKey.Name(key))
        }
    }

    private fun invalidKey(payload: Payload, result: Payload, key: PathKey, input: Any) {
        payload.fail(Issue(Details.InvalidKey(result.finish()), input, params, mutableListOf(key)))
    }

    /** Parses the value of [name] and stores it under the key the key schema gave. */
    private fun store(
        payload: Payload,
        output: Fields,
        input: Fields,
        context: Context,
        outputKey: Any?,
        name: String,
        path: PathKey,
    ) {
        val key = textOf(outputKey)
        if (key == "__proto__") return
        val result = valueSchema.run(Payload(input[name]), context)
        if (result.hasIssues) payload.adopt(path, result.issues)
        output[key] = result.value
    }

    private companion object {
        val numeric = NativeRegExp("^-?\\d+(?:\\.\\d+)?$")
    }
}
