// diff/index.js

/** What is left to do once the whole tree is in place. */
internal class Commit {
    private class RefUpdate(val ref: Ref, val dom: DomNode?, val vnode: VNode)

    private val components = ArrayList<Component<*, *>>()
    private val refs = ArrayList<RefUpdate>()

    val size get() = components.size

    fun truncate(size: Int) = components.subList(size, components.size).clear()

    fun add(component: Component<*, *>) {
        if (component.renderCallbacks.isNotEmpty()) components.add(component)
    }

    fun addRef(vnode: VNode) {
        vnode.ref?.let { refs.add(RefUpdate(it, vnode.dom, vnode)) }
    }

    fun run(root: VNode) {
        for (update in refs) applyRef(update.ref, update.dom, update.vnode)
        Options.commit?.invoke(root, components)
        for (component in components) {
            try {
                val callbacks = component.renderCallbacks
                component.renderCallbacks = ArrayList()
                for (callback in callbacks) if (callback is Call) callback.run()
            } catch (error: Throwable) {
                Options.catchError(error, component.vnode?.parent)
            }
        }
    }
}

/** Returns the DOM node after those of the vnode, where its next sibling belongs. */
internal fun diff(
    parentDom: DomNode, vnode: VNode, old: VNode?, context: ContextMap, namespace: Namespace, commit: Commit,
    oldDom: DomNode?,
): DomNode? {
    Options.diff?.invoke(vnode)
    val next = when (val kind = vnode.kind) {
        is ComponentElement<*> -> {
            val commitSize = commit.size
            try {
                diffComponent(kind, parentDom, vnode, old, context, namespace, commit, oldDom)
            } catch (error: Throwable) {
                commit.truncate(commitSize)
                recover(vnode, old)
                Options.catchError(error, vnode.parent)
                oldDom
            }
        }
        is TextNode -> diffText(kind, parentDom, old).also { vnode.dom = it }
        is Element -> diffElement(kind, parentDom, vnode, old, context, namespace, commit).also { vnode.dom = it }
    }
    Options.diffed?.invoke(vnode)
    return next
}

private fun <P> diffComponent(
    kind: ComponentElement<P>, parentDom: DomNode, vnode: VNode, old: VNode?, context: ContextMap,
    namespace: Namespace, commit: Commit, oldDom: DomNode?,
): DomNode? {
    // A matched vnode has the same type, so its component takes the same props.
    @Suppress("UNCHECKED_CAST")
    val oldComponent = old?.component as Component<P, *>?
    val component = oldComponent ?: kind.type.create(kind.props).also { it.globalContext = context }
    vnode.component = component
    if (component.hasPendingError) component.isProcessingException = true
    component.vnode = vnode

    if (old == null || oldComponent == null) {
        component.queueDidMount()
    } else {
        val isSame = vnode.original == old.original
        if (isSame && !component.isDirty || !component.isForced && !component.allowsUpdate(kind.props)) {
            if (!isSame) {
                component.props = kind.props
                component.applyState()
                component.isDirty = false
            }
            vnode.dom = old.dom
            vnode.adoptChildren(old.children)
            component.flushStateCallbacks()
            commit.add(component)
            return old.domSibling()
        }
        component.queueDidUpdate()
    }

    component.context = context
    component.props = kind.props
    component.parentDom = parentDom
    component.isForced = false
    var remaining = component.maxRenders
    var result: Child?
    do {
        component.isDirty = false
        Options.render?.invoke(vnode)
        component.applyState()
        result = component.render()
    } while (component.isDirty && --remaining > 0)
    component.flushStateCallbacks()
    component.applyState()

    val childContext = if (component is ContextProvider<*>) context + (component.source to component) else context
    val next = diffChildren(parentDom, result.unwrapped(), vnode, old, childContext, namespace, commit, oldDom)
    commit.add(component)
    if (component.isProcessingException) {
        component.isProcessingException = false
        component.hasPendingError = false
    }
    return next
}

/** The children of an unkeyed fragment at the root of a component. */
private fun Child?.unwrapped(): Child? {
    val kind = (this as? VNode)?.takeIf { it.key == null }?.kind
    return if (kind is FragmentElement) kind.children else this
}

private fun VNode.adoptChildren(adopted: MutableList<VNode?>?) {
    children = adopted
    adopted?.forEach { it?.parent = this }
}

/** After an error the vnode keeps the old DOM and children, and renders in full the next time. */
private fun recover(vnode: VNode, old: VNode?) {
    vnode.original = 0
    vnode.dom = old?.dom
    vnode.adoptChildren(vnode.children ?: old?.children ?: ArrayList())
    markAsForced(vnode)
    val component = old?.component
    if (component != null && component.vnode !== vnode) {
        vnode.component = component
        component.vnode = vnode
    }
}

private fun markAsForced(vnode: VNode) {
    vnode.component?.isForced = true
    vnode.children?.forEach { if (it != null) markAsForced(it) }
}

private fun diffText(kind: TextNode, parentDom: DomNode, old: VNode?): DomNode {
    val dom = old?.dom ?: return parentDom.createText(kind.text)
    val oldText = (old.kind as? TextNode)?.text
    // Preact takes an empty old text for a missing one and writes the new text again.
    if (oldText != kind.text || oldText.isEmpty()) dom.data = kind.text
    return dom
}

private fun diffElement(
    kind: Element, parentDom: DomNode, vnode: VNode, old: VNode?, context: ContextMap, parentNamespace: Namespace,
    commit: Commit,
): DomNode {
    val namespace = if (kind.tag == "svg") Namespace.SVG else parentNamespace
    val dom = old?.dom ?: parentDom.createElement(namespace, kind.tag)
    val oldAttributes = (old?.kind as? Element)?.attributes.orEmpty()
    for (attribute in oldAttributes) {
        if (kind.attributes.none { it.name == attribute.name }) {
            setProperty(dom, attribute.name, null, attribute.value, namespace)
        }
    }

    var value: Value? = null
    var checked: Value? = null
    for (attribute in kind.attributes) {
        when (attribute.name) {
            "value" -> value = attribute.value
            "checked" -> checked = attribute.value
            else -> {
                val oldAttribute = oldAttributes.find { it.name == attribute.name }
                if (oldAttribute == null || oldAttribute.value != attribute.value) {
                    setProperty(dom, attribute.name, attribute.value, oldAttribute?.value, namespace)
                }
            }
        }
    }

    diffChildren(dom, kind.children, vnode, old, context, namespace, commit, old?.takeIf { it.children != null }?.firstDom(0))

    // The user may have changed these since the last render.
    if (value is Value.Text && value.text != dom.value) setProperty(dom, "value", value, null, namespace)
    if (checked is Value.Flag && checked.flag != dom.checked) setProperty(dom, "checked", checked, null, namespace)
    return dom
}

/** Attaches a ref to `dom`, or detaches it from the element of its old `owner`. */
internal fun applyRef(ref: Ref, dom: DomNode?, vnode: VNode, owner: VNode? = null) {
    try {
        when (ref) {
            is ObjectRef -> ref.target.current = dom
            is CallbackRef ->
                if (dom != null) {
                    dom.stateOrDefault().attachment = Attachment(ref.attach(dom))
                } else {
                    val state = owner?.dom?.state
                    val attachment = state?.attachment ?: return
                    state.attachment = null
                    if (attachment.cleanup != null) attachment.cleanup.invoke() else ref.attach(null)
                }
        }
    } catch (error: Throwable) {
        Options.catchError(error, vnode.parent)
    }
}

/** Errors go to the components above `parent`; the DOM stays where an ancestor has removed its own. */
internal fun unmount(vnode: VNode, parent: VNode, skipRemove: Boolean = false) {
    Options.unmount?.invoke(vnode)
    val ref = vnode.ref
    if (ref != null) {
        val current = (ref as? ObjectRef)?.target?.current
        if (current == null || current === vnode.dom) applyRef(ref, null, parent, vnode)
    }
    vnode.component?.let { component ->
        try {
            component.willUnmount?.invoke()
        } catch (error: Throwable) {
            Options.catchError(error, parent.parent)
        }
        component.parentDom = null
    }
    vnode.children?.forEach { if (it != null) unmount(it, parent, vnode.isDom || skipRemove) }
    if (!skipRemove) vnode.dom?.takeIf { it.parentNode != null }?.remove()
    vnode.dom = null
    vnode.component = null
    vnode.parent = null
}
