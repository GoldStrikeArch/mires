// createElement, with a builder that keeps the key and the ref apart from the props.

private var vnodeId = 0

internal fun createVNode(kind: Kind, key: Key? = null, ref: Ref? = null): VNode {
    val vnode = VNode(kind, key, ref, ++vnodeId)
    Options.vnode?.invoke(vnode)
    return vnode
}

/** A copy for a vnode that is already in use, with its own DOM and component. */
internal fun VNode.duplicate() =
    if (original == 0) createVNode(kind, key, ref) else VNode(kind, key, ref, original)

internal class Attributes {
    var key: Key? = null
    var ref: Ref? = null
        private set
    val list = ArrayList<Attribute>()

    fun attr(name: String, value: Value?) {
        list.add(Attribute(name, value))
    }

    fun attr(name: String, value: String?) = attr(name, value?.let(Value::Text))
    fun attr(name: String, value: Int) = attr(name, Value.Number(value))
    fun attr(name: String, value: Boolean) = attr(name, Value.Flag(value))
    fun ref(target: RefObject<DomNode?>) {
        ref = ObjectRef(target)
    }

    fun ref(attach: (DomNode?) -> Cleanup?) {
        ref = CallbackRef(attach)
    }

    fun on(name: String, handler: Handler) = attr(name, Value.Listener(handler))
}

internal fun h(tag: String, attributes: Attributes.() -> Unit, vararg children: Child?): VNode {
    val props = Attributes().apply(attributes)
    return createVNode(Element(tag, props.list, children.asChild()), props.key, props.ref)
}

internal fun h(tag: String, vararg children: Child?): VNode = createVNode(Element(tag, emptyList(), children.asChild()))

internal val Fragment = component<Child?> { it }

internal fun fragment(key: Key?, vararg children: Child?): VNode =
    createVNode(FragmentElement(children.asChild()), key)

/** A single child stands for itself, as in Preact's `props.children`. */
private fun Array<out Child?>.asChild(): Child? =
    when (size) {
        0 -> null
        1 -> this[0]
        else -> Children(asList())
    }

/** The constructor of a component, whose identity is its type. */
internal class ComponentType<P>(val create: (P) -> Component<P, *>) {
    operator fun invoke(props: P, key: Key? = null): VNode = createVNode(ComponentElement(this, props), key)
}

/** A function component. */
internal fun <P> component(render: (P) -> Child?) = ComponentType<P> { FunctionComponent(it, render) }

internal class FunctionComponent<P>(props: P, private val body: (P) -> Child?) : Component<P, Unit>(props, Unit) {
    override val maxRenders get() = 25

    override fun render() = body(props)
}
