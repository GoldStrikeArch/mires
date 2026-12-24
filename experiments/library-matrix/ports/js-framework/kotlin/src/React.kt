// The React 19 declarations the port uses.
@file:JsModule("react")
@file:JsNonModule

internal external fun <P> memo(component: (P) -> dynamic, equal: (P, P) -> Boolean): (P) -> dynamic
internal external fun <S, A> useReducer(reducer: (S, A) -> S, initial: S): Array<dynamic>
