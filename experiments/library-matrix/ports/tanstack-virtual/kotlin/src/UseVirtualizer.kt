// `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default.
private class DirectUpdates(var enabled: Boolean)

private fun applyDirectStyles(direct: Ref<DirectUpdates>) =
    check(!direct.current.enabled) { "direct DOM updates are outside this port" }

internal fun useVirtualizer(
    config: Config, useFlushSync: Boolean = true, directDomUpdates: Boolean = false,
): Virtualizer {
    val dispatch = useReducer({ renders -> renders + 1 }, 0)[1].unsafeCast<() -> Unit>()
    val rerender = useRef(dispatch).current
    val direct = useRef(DirectUpdates(directDomUpdates))
    direct.current.enabled = directDomUpdates
    val measuringFromRef = useRef(false)
    val onChange = config.onChange
    val resolved = Config(
        config.count, config.getScrollElement, config.estimateSize, config.overscan, config.initialOffset,
    ) { instance, sync ->
        applyDirectStyles(direct)
        if (useFlushSync && sync && !measuringFromRef.current) flushSync(rerender) else rerender()
        if (onChange != null) onChange(instance, sync)
    }
    val instance = useState { Virtualizer(resolved) }[0].unsafeCast<Virtualizer>()
    instance.setOptions(resolved)
    useLayoutEffect({ instance.didMount() }, emptyArray<Any>())
    useLayoutEffect {
        applyDirectStyles(direct)
        instance.willUpdate()
        undefined
    }
    useLayoutEffect {
        applyDirectStyles(direct)
        undefined
    }
    return instance
}
