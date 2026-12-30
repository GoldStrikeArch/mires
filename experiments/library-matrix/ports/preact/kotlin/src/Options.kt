/** options.js: the hooks through which `Hooks.kt` and the driver extend the renderer. */
internal object Options {
    var vnode: ((VNode) -> Unit)? = null
    var root: ((Child?, DomNode) -> Unit)? = null
    var diff: ((VNode) -> Unit)? = null
    var render: ((VNode) -> Unit)? = null
    var diffed: ((VNode) -> Unit)? = null
    var commit: ((VNode, List<Component<*, *>>) -> Unit)? = null
    var unmount: ((VNode) -> Unit)? = null
    var flushEffects: (() -> Unit)? = null
    var event: ((Event) -> Event)? = null
    var catchError: (Throwable, VNode?) -> Unit = ::catchError
    var debounceRendering: (() -> Unit) -> Unit = { it() }
    var requestAnimationFrame: (() -> Unit) -> Unit = { it() }
}
