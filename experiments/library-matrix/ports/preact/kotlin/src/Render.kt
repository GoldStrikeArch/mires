/** render.js: a container and what was rendered into it last. */
internal class Root(private val container: DomNode) {
    private var vnode: VNode? = null

    fun render(child: Child?) {
        Options.root?.invoke(child, container)
        val old = vnode
        val root = createVNode(FragmentElement(Children(listOf(child))))
        vnode = root
        val commit = Commit()
        diff(container, root, old, emptyMap(), container.namespace, commit, if (old != null) old.dom else container.firstChild)
        commit.run(root)
    }
}
