// component.js

internal sealed interface RenderCallback
internal class Call(val run: () -> Unit) : RenderCallback

/** The lifecycle methods that a component may define. */
internal interface ShouldUpdate<P, S> {
    fun shouldComponentUpdate(nextProps: P, nextState: S): Boolean
}

internal interface DidMount {
    fun componentDidMount()
}

internal interface DidUpdate<P, S> {
    fun componentDidUpdate(oldProps: P, oldState: S)
}

internal interface WillUnmount {
    fun componentWillUnmount()
}

internal interface DerivesStateFromError<S> {
    fun getDerivedStateFromError(state: S, error: Throwable): S
}

internal interface DidCatch {
    fun componentDidCatch(error: Throwable)
}

internal abstract class Component<P, S>(var props: P, initialState: S) {
    var state = initialState
        private set
    private var nextState = initialState
    var context: ContextMap = emptyMap()

    /** The context of the first render, from which the component renders on its own. */
    var globalContext: ContextMap = emptyMap()
    var vnode: VNode? = null
    var parentDom: DomNode? = null
    var isProcessingException = false
    var hasPendingError = false
    var isForced = false
    var isDirty = true
    var renderCallbacks = ArrayList<RenderCallback>()
    private var stateCallbacks = ArrayList<() -> Unit>()

    /** Set by the hooks of the component. */
    var hooks: Hooks? = null

    /** `componentWillUnmount`, which contexts wrap. */
    var willUnmount: (() -> Unit)? = (this as? WillUnmount)?.let { it::componentWillUnmount }

    /** How often a render may repeat because it set the state. */
    open val maxRenders get() = 1

    abstract fun render(): Child?

    fun setState(callback: (() -> Unit)? = null, update: (S) -> S) {
        nextState = update(nextState)
        if (vnode != null) {
            callback?.let(stateCallbacks::add)
            enqueueRender(this)
        }
    }

    fun forceUpdate(callback: () -> Unit) {
        if (vnode != null) {
            isForced = true
            renderCallbacks.add(Call(callback))
            enqueueRender(this)
        }
    }

    fun applyState() {
        state = nextState
    }

    fun flushStateCallbacks() {
        stateCallbacks.mapTo(renderCallbacks, ::Call)
        stateCallbacks = ArrayList()
    }

    @Suppress("UNCHECKED_CAST")
    fun allowsUpdate(nextProps: P): Boolean {
        hooks?.takeIf { it.hasState }?.let { return it.allowsUpdate(props !== nextProps) }
        return (this as? ShouldUpdate<P, S>)?.shouldComponentUpdate(nextProps, nextState) ?: true
    }

    fun queueDidMount() {
        if (this is DidMount) renderCallbacks.add(Call(::componentDidMount))
    }

    @Suppress("UNCHECKED_CAST")
    fun queueDidUpdate() {
        val updated = this as? DidUpdate<P, S> ?: return
        val oldProps = props
        val oldState = state
        renderCallbacks.add(Call { updated.componentDidUpdate(oldProps, oldState) })
    }

    /** Offers the error to the component; true when it took it and is going to render again. */
    @Suppress("UNCHECKED_CAST")
    fun handleError(error: Throwable): Boolean {
        isForced = true
        val deriving = this as? DerivesStateFromError<S>
        val catching = this as? DidCatch
        deriving?.let { setState { state -> it.getDerivedStateFromError(state, error) } }
        catching?.componentDidCatch(error)
        return (deriving != null || catching != null) && isDirty
    }
}

/** diff/catch-error.js */
internal fun catchError(thrown: Throwable, parent: VNode?) {
    var error = thrown
    var vnode = parent
    while (vnode != null) {
        val component = vnode.component
        vnode = component?.vnode ?: vnode
        if (component != null && !component.isProcessingException) {
            try {
                if (component.handleError(error)) {
                    component.hasPendingError = true
                    return
                }
            } catch (next: Throwable) {
                error = next
            }
        }
        vnode = vnode.parent
    }
    resetRenderCount()
    throw error
}
