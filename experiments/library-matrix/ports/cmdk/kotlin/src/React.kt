/** The React 19 declarations the port uses. */
@file:JsModule("react")
@file:JsNonModule

internal external interface ReactElement

internal external interface Ref<T> {
    var current: T
}

internal external interface Context<T> {
    val Provider: Any
}

internal external fun <T> createContext(): Context<T>
internal external fun <T> useContext(context: Context<T>): T?
internal external fun <F> useCallback(f: F, deps: Array<out Any?>): F

/** An effect must return a cleanup function or `undefined`: React would call `Unit` or `null`. */
internal external fun useEffect(effect: () -> dynamic, deps: Array<out Any?>)
internal external fun useLayoutEffect(effect: () -> dynamic, deps: Array<out Any?> = definedExternally)
internal external fun useId(): String
internal external fun <T> useMemo(compute: () -> T, deps: Array<out Any?>): T
internal external fun <T> useRef(initial: T): Ref<T>
internal external fun useState(initial: () -> Any?): Array<dynamic>
internal external fun <T> useSyncExternalStore(
    subscribe: (() -> Unit) -> (() -> Unit),
    snapshot: () -> T,
    serverSnapshot: () -> T,
): T
