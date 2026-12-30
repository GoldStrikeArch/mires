// The React 19 declarations the port uses.
@file:JsModule("react")
@file:JsNonModule

internal external interface ReactElement {
    val key: String?
    val props: ChildProps
}

internal external interface Ref<T> {
    var current: T
}

internal external object Children {
    fun forEach(children: Any?, visit: (Any?) -> Unit)
    fun map(children: Any?, transform: (Any?) -> Any?): Any?
    fun only(child: Any?): ReactElement
    fun toArray(children: Any?): Array<Any?>
}

internal external fun <P> memo(component: (P) -> Any?, isSame: (P, P) -> Boolean): (P) -> Any?
internal external fun isValidElement(value: Any?): Boolean
internal external fun cloneElement(element: ReactElement, props: Any): ReactElement
internal external fun <T> createRef(): Ref<T?>
internal external fun <F> useCallback(f: F, deps: Array<out Any?>): F
/** An effect must return a cleanup function or `undefined`: React would call `Unit`. */
internal external fun useEffect(effect: () -> dynamic, deps: Array<out Any?>)
internal external fun useLayoutEffect(effect: () -> dynamic, deps: Array<out Any?> = definedExternally)
internal external fun <T> useMemo(compute: () -> T, deps: Array<out Any?>): T
internal external fun <T> useRef(initial: T): Ref<T>
internal external fun useState(initial: () -> Any?): Array<dynamic>
