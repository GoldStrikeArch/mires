// Zod's memoizer: a recursive container parses each input object once per call, which is what lets cyclic input end.
// A container that is not recursive takes its memo out on the first parse.

package zod

/** The output of an input object. [issues] is `null` until the container is finished. */
class MemoEntry(val output: Any) {
    var issues: List<Issue>? = null
}

private typealias Bucket = WeakMap<Any, MemoEntry>

/** What one `safeParse` call shares: Zod's `ctx` with the memoizer's state on it. */
class Context {
    private val buckets by lazy(LazyThreadSafetyMode.NONE) { HashMap<Schema, Bucket>() }
    private var backEdges: WeakSet<Any?>? = null

    /** Set right before a container parses and cleared right after, so that [alloc] registers only for the visit in progress. */
    private var handoff: Bucket? = null
    private val open = mutableListOf<MemoEntry>()

    /** Registers the empty output of the container that is being parsed. */
    fun alloc(input: Any, output: Any): Any {
        handoff?.let { bucket ->
            handoff = null
            val entry = MemoEntry(output)
            bucket[input] = entry
            open += entry
        }
        return output
    }

    fun bucket(schema: Schema): WeakMap<Any, MemoEntry> = buckets.getOrPut(schema) { WeakMap() }

    fun visit(
        bucket: WeakMap<Any, MemoEntry>,
        input: Any,
        payload: Payload,
        parse: (Payload, Context) -> Payload,
    ): Payload {
        bucket[input]?.let { return recall(payload, it) }
        handoff = bucket
        val depth = open.size
        val result = parse(payload, this)
        handoff = null
        // A container that rejected its input outright allocated nothing.
        if (open.size > depth) open.removeLast().issues = result.issues.map { it.clone() }
        return result
    }

    private fun recall(payload: Payload, entry: MemoEntry): Payload {
        payload.value = entry.output
        val issues = entry.issues
        if (issues != null) {
            payload.issues += issues.map { it.clone() }
        } else {
            payload.memo = true
            val edges = backEdges ?: WeakSet<Any?>().also { backEdges = it }
            edges.add(entry.output)
        }
        return payload
    }

    /** Stops a transform that would read a container before it is finished. */
    fun guard(value: Any?) {
        check(backEdges?.has(value) != true) { "Cannot parse a reference cycle that closes through a transform" }
    }
}

/** How sure the walk is that a schema contains itself; the surest answer of the parts wins. */
enum class Recursion { NOT, ASSUMED, PROVEN }

/** A schema whose values have parts. */
abstract class Container(params: Params, checks: List<Check>) : Schema(params, checks) {
    private enum class State { UNKNOWN, RECHECKED, RECURSIVE, DETACHED }

    private var state = State.UNKNOWN
    private var lastContext: Context? = null
    private var lastBucket: WeakMap<Any, MemoEntry>? = null

    protected abstract fun parseParts(payload: Payload, context: Context): Payload

    final override fun parse(payload: Payload, context: Context): Payload {
        if (state == State.UNKNOWN || state == State.RECHECKED) {
            state = when (recursion(HashSet())) {
                Recursion.NOT -> State.DETACHED
                Recursion.ASSUMED -> if (state == State.UNKNOWN) State.RECHECKED else State.RECURSIVE
                Recursion.PROVEN -> State.RECURSIVE
            }
        }
        val input = payload.value
        if (state == State.DETACHED || input == null || typeOf(input) != "object") return parseParts(payload, context)
        return context.visit(bucket(context), input, payload, ::parseParts)
    }

    private fun bucket(context: Context): WeakMap<Any, MemoEntry> {
        lastBucket?.let { if (lastContext === context) return it }
        return context.bucket(this).also {
            lastContext = context
            lastBucket = it
        }
    }
}
