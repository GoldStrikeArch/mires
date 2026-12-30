// create-context.js

internal typealias ContextMap = Map<Context<*>, ContextProvider<*>>

internal class ProviderProps<T>(val value: T, val children: Child?)

internal class Context<T>(val default: T) {
    private val type = ComponentType<ProviderProps<T>> { ContextProvider(it, this) }

    fun provider(value: T, child: Child?) = type(ProviderProps(value, child))

    /** The provider that a component's context holds for this context has its type. */
    @Suppress("UNCHECKED_CAST")
    fun providerIn(context: ContextMap) = context[this] as ContextProvider<T>?
}

/** Hands itself to the subtree and forces its subscribers when `value` changes. */
internal class ContextProvider<T>(props: ProviderProps<T>, val source: Context<T>) :
    Component<ProviderProps<T>, Unit>(props, Unit), ShouldUpdate<ProviderProps<T>, Unit> {
    private val subscribers = LinkedHashSet<Component<*, *>>()

    override fun render() = props.children

    override fun shouldComponentUpdate(nextProps: ProviderProps<T>, nextState: Unit): Boolean {
        if (props.value !== nextProps.value) {
            for (subscriber in subscribers) {
                subscriber.isForced = true
                enqueueRender(subscriber)
            }
        }
        return true
    }

    fun subscribe(component: Component<*, *>) {
        subscribers.add(component)
        val old = component.willUnmount
        component.willUnmount = {
            subscribers.remove(component)
            old?.invoke()
        }
    }
}
