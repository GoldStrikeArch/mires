package zod

/** What a schema makes of an absent key. */
enum class OptIn { REQUIRED, OPTIONAL, DEFAULTED }

/** The [keyOf] of each value, in the order they were added, and the lists of values of an object's fields. */
typealias Values = LinkedHashSet<Any?>
typealias PropValues = LinkedHashMap<String, LinkedHashSet<Any?>>

/** What all schemas share: facts about them, [run] with its checks, and [safeParse]. */
abstract class Schema(val params: Params = Params(), val checks: List<Check> = emptyList()) {
    private val optinProp = LazyProp(OptIn.REQUIRED) { findOptin() }
    private val optionalOutProp = LazyProp(false) { findOptionalOut() }
    private val valuesProp = LazyProp<Values?>(null) { findValues() }
    private val propValuesProp = LazyProp<PropValues?>(null) { findPropValues() }
    private var isRecursive: Boolean? = null

    protected open fun findOptin(): OptIn = OptIn.REQUIRED
    protected open fun findOptionalOut(): Boolean = false
    protected open fun findValues(): Values? = null
    protected open fun findPropValues(): PropValues? = null

    val optin: OptIn get() = optinProp.get()

    /** `optout === "optional"`: the output may lack the key. */
    val isOptionalOut: Boolean get() = optionalOutProp.get()

    /** Every value the schema accepts, when that is a finite list. */
    val values: Values? get() = valuesProp.get()

    /** The finite lists of values of an object's fields, for discriminators. */
    val propValues: PropValues? get() = propValuesProp.get()

    /** The schemas inside this one; `null` when it is not resolved yet. */
    open val parts: List<Schema>? get() = emptyList()

    abstract fun parse(payload: Payload, context: Context): Payload

    fun run(payload: Payload, context: Context): Payload {
        val result = parse(payload, context)
        return if (checks.isEmpty() || result.memo) result else runChecks(result)
    }

    private fun runChecks(payload: Payload): Payload {
        var aborted = payload.isAborted()
        for (check in checks) {
            val runs = if (check is LengthCheck) !payload.isExplicitlyAborted() && check.applies(payload) else !aborted
            if (!runs) continue
            val start = payload.issues.size
            check.run(payload)
            if (payload.issues.size == start) continue
            payload.attachSchema(start, params)
            aborted = aborted || payload.isAborted(start)
        }
        return payload
    }

    protected fun invalidType(payload: Payload, expected: String): Payload =
        fail(payload, Details.InvalidType(expected))

    protected fun fail(payload: Payload, details: Details): Payload =
        payload.fail(Issue(details, payload.value, params))

    /** Zod's `isRecursive`: whether the schema's parts lead back to it. */
    fun recursion(stack: HashSet<Schema>): Recursion {
        isRecursive?.let { return if (it) Recursion.PROVEN else Recursion.NOT }
        if (!stack.add(this)) return Recursion.PROVEN
        val parts = parts
        var result = if (parts == null) Recursion.ASSUMED else Recursion.NOT
        for (part in parts.orEmpty()) {
            if (result == Recursion.PROVEN) break
            result = maxOf(result, part.recursion(stack))
        }
        stack.remove(this)
        // An assumed answer must not outlive the resolution that settles it.
        if (result != Recursion.ASSUMED) isRecursive = result == Recursion.PROVEN
        return result
    }

    fun safeParse(value: Any?): Payload = run(Payload(value), Context())
}
