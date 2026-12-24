// The React 19 and DOM declarations the port uses.
@file:JsModule("react")
@file:JsNonModule

internal external interface Ref<T> {
    var current: T
}

internal external fun <P> memo(component: (P) -> dynamic): (P) -> dynamic
internal external fun <S> useState(initial: S): Array<dynamic>
internal external fun <F> useCallback(f: F, deps: Array<out Any?>): F
internal external fun <T> useRef(initial: T): Ref<T>
/** The effect must return `undefined` (React would call anything else as a cleanup, `Unit` included). */
internal external fun useEffect(effect: () -> dynamic, deps: Array<out Any?>)
