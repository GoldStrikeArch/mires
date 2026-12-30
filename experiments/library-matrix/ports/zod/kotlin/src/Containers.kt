// Arrays and tuples.

package zod

private fun storeItem(payload: Payload, output: Array<Any?>, index: Int, result: Payload) {
    if (result.hasIssues) payload.adopt(PathKey.Index(index.toDouble()), result.issues)
    output[index] = result.value
}

class ArraySchema(private val element: Schema, params: Params, checks: List<Check>) : Container(params, checks) {
    private val cap = sizeCaps().minOfOrNull { (cap) -> cap } ?: Double.POSITIVE_INFINITY

    override val parts get() = listOf(element)

    /** Zod's `sizeCaps`: the leading length checks. A later check may rewrite the value. */
    private fun sizeCaps(): List<Pair<Double, Check>> =
        checks.takeWhile { it is LengthCheck }.mapNotNull { check -> (check as LengthCheck).cap?.let { it to check } }

    override fun parseParts(payload: Payload, context: Context): Payload {
        val items = itemsOf(payload.value) ?: return invalidType(payload, "array")
        failedCap(items.size)?.let { return failSize(payload, it) }
        val output = arrayOfLength(items.size)
        payload.value = context.alloc(items, output)
        for (index in items.indices) {
            storeItem(payload, output, index, element.run(Payload(items[index]), context))
        }
        return payload
    }

    /** Zod's `capSize`: an oversized array fails its size check before any element is parsed. */
    private fun failedCap(length: Int): Check? =
        if (length > cap) sizeCaps().find { (cap) -> length > cap }?.second else null

    private fun failSize(payload: Payload, check: Check): Payload {
        val start = payload.issues.size
        check.run(payload)
        if (payload.issues.size > start) payload.issues[start].resume = false
        payload.attachSchema(start, params)
        return payload
    }
}

class TupleSchema(private val items: List<Schema>, private val rest: Schema?, params: Params, checks: List<Check>) :
    Container(params, checks) {
    override val parts get() = items + listOfNotNull(rest)

    /** The first index from which every item may be absent. */
    private inline fun optionalStart(omittable: (Schema) -> Boolean): Int = items.indexOfLast { !omittable(it) } + 1

    override fun parseParts(payload: Payload, context: Context): Payload {
        val input = itemsOf(payload.value) ?: return invalidType(payload, "tuple")
        val output = emptyArray<Any?>()
        payload.value = context.alloc(input, output)
        val optinStart = optionalStart { it.optin != OptIn.REQUIRED }
        val optoutStart = optionalStart { it.isOptionalOut }
        if (rest == null && input.size < optinStart) {
            return payload.fail(Issue(Details.TooSmall(Bound("array", optinStart.toDouble())), input, params))
        }
        if (rest == null && input.size > items.size) {
            payload.fail(Issue(Details.TooBig(Bound("array", items.size.toDouble())), input, params))
        }
        val results = items.mapIndexed { index, item ->
            item.run(Payload(if (index < input.size) input[index] else undefined), context)
        }
        if (rest != null) {
            for (index in items.size until input.size) {
                storeItem(payload, output, index, rest.run(Payload(input[index]), context))
            }
        }
        return finish(payload, output, results, input.size, optoutStart)
    }

    /** Zod's `handleTupleResults`: an absent optional tail is cut off instead of filled. */
    private fun finish(
        payload: Payload,
        output: Array<Any?>,
        results: List<Payload>,
        length: Int,
        optoutStart: Int,
    ): Payload {
        for ((index, result) in results.withIndex()) {
            val absentTail = index >= length && index >= optoutStart
            if (absentTail && (items[index].optin == OptIn.OPTIONAL || result.hasIssues)) {
                output.setLength(index)
                break
            }
            storeItem(payload, output, index, result)
        }
        var last = output.size - 1
        while (last >= length && items[last].isOptionalOut && output[last] === undefined) {
            output.setLength(last)
            last--
        }
        return payload
    }
}
