// Typed state and refs over React's hooks.

/** A state value and the function that updates it. */
internal class State<T>(val value: T, val update: (transform: (T) -> T) -> Unit) {
    operator fun component1(): T = value
    operator fun component2(): (transform: (T) -> T) -> Unit = update
}

internal fun <T> useValue(initial: () -> T): State<T> {
    val pair = useState(initial)
    return State(pair[0].unsafeCast<T>(), pair[1].unsafeCast<(transform: (T) -> T) -> Unit>())
}

/** A ref that holds the value of the latest render. */
internal fun <T> useLatest(value: T): Ref<T> = useRef(value).also { it.current = value }
