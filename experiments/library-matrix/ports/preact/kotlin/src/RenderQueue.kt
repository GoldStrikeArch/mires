// The render queue of component.js.

private val queue = ArrayDeque<Component<*, *>>()
private var renderCount = 0

internal fun resetRenderCount() {
    renderCount = 0
}

internal fun enqueueRender(component: Component<*, *>) {
    if (!component.isDirty) {
        component.isDirty = true
        queue.add(component)
        if (renderCount++ == 0) Options.debounceRendering(::process)
    }
}

/** Flushes the queue in the order of depth, then of insertion. */
private fun process() {
    try {
        var length = 1
        while (queue.isNotEmpty()) {
            Options.flushEffects?.invoke()
            if (queue.size > length) queue.sortBy { it.vnode?.depth ?: 0 }
            val component = queue.removeFirst()
            length = queue.size
            if (component.isDirty) renderComponent(component)
        }
    } finally {
        renderCount = queue.size
        if (renderCount > 0) Options.debounceRendering(::process)
    }
}

private fun renderComponent(component: Component<*, *>) {
    val old = component.vnode ?: return
    val parentDom = component.parentDom ?: return
    val oldDom = old.dom
    val commit = Commit()
    val vnode = old.next()
    Options.vnode?.invoke(vnode)

    diff(parentDom, vnode, old, component.globalContext, parentDom.namespace, commit, oldDom ?: old.domSibling())
    vnode.original = old.original
    vnode.parent?.children?.set(vnode.index, vnode)
    commit.run(vnode)
    old.parent = null
    old.dom = null
    if (vnode.dom !== oldDom) updateParentDom(vnode)
}

/** The first DOM node of a component is also that of the components around it. */
private fun updateParentDom(vnode: VNode) {
    var parent = vnode.parent
    while (parent != null && parent.component != null) {
        parent.dom = parent.children.orEmpty().firstNotNullOfOrNull { it?.dom }
        parent = parent.parent
    }
}
