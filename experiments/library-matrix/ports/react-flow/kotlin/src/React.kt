// The React 19 declarations the port uses.
@file:JsModule("react")
@file:JsNonModule

internal external interface Ref<T> {
    var current: T
}

internal external interface Context<T> {
    val Provider: Any
}

internal external fun <T> createContext(initial: T): Context<T>
internal external fun <P> memo(component: (P) -> dynamic): (P) -> dynamic
internal external fun <F> useCallback(f: F, deps: Array<out Any?>): F
internal external fun <T> useContext(context: Context<T>): T
/** The effect must return `undefined` (React would call anything else as a cleanup, `Unit` included). */
internal external fun useEffect(effect: () -> dynamic, deps: Array<out Any?>)
internal external fun useLayoutEffect(effect: () -> (() -> Unit), deps: Array<out Any?>)
internal external fun <T> useMemo(compute: () -> T, deps: Array<out Any?>): T
internal external fun <T> useRef(initial: T): Ref<T>
internal external fun useState(initial: Any): Array<dynamic>
internal external fun <S> useSyncExternalStore(
    subscribe: (listener: () -> Unit) -> (() -> Unit), snapshot: () -> S, server: () -> S,
): S
