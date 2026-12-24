// The React 19 declarations the port uses.
@file:JsModule("react")
@file:JsNonModule

internal external interface Ref<T> {
    var current: T
}

internal external fun useReducer(reducer: (Int) -> Int, initial: Int): Array<dynamic>
internal external fun <S> useState(initial: () -> S): Array<dynamic>
internal external fun <T> useRef(initial: T): Ref<T>
/** The effect must return `undefined` or a cleanup (React would call `Unit` as a cleanup). */
internal external fun useLayoutEffect(effect: () -> dynamic)
internal external fun useLayoutEffect(effect: () -> dynamic, deps: Array<out Any?>)
