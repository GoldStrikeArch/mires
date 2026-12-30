// The functions of preact/hooks. Hooks are called in the same order in every render, so each finds
// the state it created, with its types.

@Suppress("UNCHECKED_CAST")
internal fun <S, A> useReducer(initialState: S, reduce: (S, A) -> S): Pair<S, (A) -> Unit> {
    val component = CurrentHooks.component()
    val hook = CurrentHooks.next { ReducerHook(component, reduce, initialState) } as ReducerHook<S, A>
    component.hooks?.hasState = true
    hook.reduce = reduce
    return hook.value to hook.dispatch
}

internal fun <S> useState(initialState: S): Pair<S, ((S) -> S) -> Unit> =
    useReducer(initialState) { state, update -> update(state) }

private fun useEffectHook(isPassive: Boolean, keys: List<Any?>, run: () -> Cleanup?): EffectHook? {
    val hook = CurrentHooks.next { EffectHook(isPassive) } as EffectHook
    if (hook.keys == keys) return null
    hook.run = run
    hook.pendingKeys = keys
    return hook
}

internal fun useEffect(vararg keys: Any?, run: () -> Cleanup?) {
    useEffectHook(isPassive = true, keys.asList(), run)?.let { CurrentHooks.component().hooks?.pendingEffects?.add(it) }
}

internal fun useLayoutEffect(vararg keys: Any?, run: () -> Cleanup?) {
    useEffectHook(isPassive = false, keys.asList(), run)?.let(CurrentHooks.component().renderCallbacks::add)
}

@Suppress("UNCHECKED_CAST")
internal fun <T> useMemo(vararg keys: Any?, factory: () -> T): T {
    val slot = CurrentHooks.next { MemoSlot<T>() } as MemoSlot<T>
    val memo = slot.memo?.takeIf { it.keys == keys.asList() }
    return (memo ?: MemoHook(keys.asList(), factory()).also { slot.memo = it }).value
}

internal fun <T> useCallback(vararg keys: Any?, callback: T): T = useMemo(*keys) { callback }

internal fun <T> useRef(initialValue: T): RefObject<T> = useMemo { RefObject(initialValue) }

internal fun <T> useContext(context: Context<T>): T {
    val component = CurrentHooks.component()
    val hook = CurrentHooks.next { ContextHook() } as ContextHook
    val provider = context.providerIn(component.context) ?: return context.default
    if (!hook.isSubscribed) {
        hook.isSubscribed = true
        provider.subscribe(component)
    }
    return provider.props.value
}
