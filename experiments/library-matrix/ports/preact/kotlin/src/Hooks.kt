// The state of preact/hooks, and its side of the renderer's options.

internal sealed class Hook

internal class Next<S>(val value: S)

internal class ReducerHook<S, A>(component: Component<*, *>, var reduce: (S, A) -> S, initialState: S) : Hook() {
    var value = initialState
        private set
    var next: Next<S>? = null
        private set

    val dispatch: (A) -> Unit = { action ->
        val pending = next
        val current = if (pending != null) pending.value else value
        val result = reduce(current, action)
        if (current !== result) {
            next = Next(result)
            component.touch()
        }
    }

    fun applyNext() {
        next?.let { value = it.value }
        next = null
    }

    fun changesValue() = next.let { it != null && it.value !== value }
}

/** `setState({})` */
private fun <S> Component<*, S>.touch() = setState { it }

internal class EffectHook(val isPassive: Boolean) : Hook(), RenderCallback {
    var run: (() -> Cleanup?)? = null
    var cleanup: Cleanup? = null
    var keys: List<Any?>? = null
    var pendingKeys: List<Any?>? = null

    /** The mounted component that gets the errors of a passive cleanup after the unmount. */
    var survivor: Component<*, *>? = null

    fun cleanUp() {
        val cleanup = cleanup
        this.cleanup = null
        cleanup?.invoke()
    }

    fun invoke() {
        cleanup = run?.invoke()
    }
}

internal class MemoHook<T>(val keys: List<Any?>, val value: T)
internal class MemoSlot<T>(var memo: MemoHook<T>? = null) : Hook()
internal class ContextHook(var isSubscribed: Boolean = false) : Hook()

internal class Hooks {
    val list = ArrayList<Hook>()
    var pendingEffects = ArrayList<EffectHook>()
    var hasState = false

    /** Batched updates can restore the original value, and then need no render. */
    fun allowsUpdate(hasNewProps: Boolean): Boolean {
        val updated = list.filter { it is ReducerHook<*, *> && it.next != null }
        return updated.isEmpty() || hasNewProps || updated.any { it is ReducerHook<*, *> && it.changesValue() }
    }
}

private fun List<EffectHook>.runAll() {
    forEach(EffectHook::cleanUp)
    forEach(EffectHook::invoke)
}

internal object CurrentHooks {
    private var index = 0
    private var component: Component<*, *>? = null
    private val afterPaintEffects = ArrayDeque<Component<*, *>>()
    private var unmountCleanups = ArrayDeque<EffectHook>()

    fun install() {
        Options.flushEffects = { flushUnmountCleanups(isPaint = false) }
        Options.render = ::beforeRender
        Options.diffed = ::afterDiff
        Options.commit = { _, components -> components.forEach(::runLayoutEffects) }
        Options.unmount = ::beforeUnmount
    }

    fun component() = checkNotNull(component) { "Hooks are called while rendering" }

    /** The next hook of the component; the first render creates it. */
    fun next(create: () -> Hook): Hook {
        val component = component()
        val list = (component.hooks ?: Hooks().also { component.hooks = it }).list
        if (index == list.size) list.add(create())
        return list[index++]
    }

    private fun beforeRender(vnode: VNode) {
        val next = vnode.component
        next?.hooks?.let { hooks ->
            if (next === component) next.renderCallbacks = ArrayList() else hooks.pendingEffects.runAll()
            hooks.pendingEffects = ArrayList()
            for (hook in hooks.list) {
                when (hook) {
                    is ReducerHook<*, *> -> hook.applyNext()
                    is EffectHook -> hook.pendingKeys = null
                    else -> {}
                }
            }
        }
        // Set last: an effect flushed above can render another root.
        component = next
        index = 0
    }

    private fun afterDiff(vnode: VNode) {
        val current = vnode.component
        current?.hooks?.let { hooks ->
            if (hooks.pendingEffects.isNotEmpty()) {
                afterPaintEffects.add(current)
                afterPaint(afterPaintEffects.size)
            }
            for (hook in hooks.list) {
                if (hook is EffectHook) hook.keys = hook.pendingKeys ?: hook.keys
            }
        }
        component = null
    }

    private fun runLayoutEffects(component: Component<*, *>) {
        val callbacks = component.renderCallbacks.toList()
        try {
            callbacks.filterIsInstance<EffectHook>().runAll()
            component.renderCallbacks = callbacks.filterTo(ArrayList()) { it is Call }
        } catch (error: Throwable) {
            // Only this component skips its other effects; the commit rethrows to its boundary.
            component.renderCallbacks = arrayListOf(Call { throw error })
        }
    }

    private fun beforeUnmount(vnode: VNode) {
        val component = vnode.component ?: return
        val hooks = component.hooks ?: return
        var failure: Throwable? = null
        for (hook in hooks.list) {
            if (hook !is EffectHook) continue
            if (hook.isPassive && hook.cleanup != null) {
                hook.survivor = generateSequence(vnode.parent, VNode::parent)
                    .firstNotNullOfOrNull { it.component?.takeIf { parent -> parent.parentDom != null } }
                unmountCleanups.add(hook)
                afterPaint(unmountCleanups.size)
            } else {
                try {
                    hook.cleanUp()
                } catch (error: Throwable) {
                    failure = error
                }
            }
        }
        component.hooks = null
        failure?.let { Options.catchError(it, component.vnode?.parent) }
    }

    /**
     * The paint flush reports errors to the surviving component above. The render queue keeps them
     * for that flush.
     */
    private fun flushUnmountCleanups(isPaint: Boolean) {
        val deferred = ArrayDeque<EffectHook>()
        while (unmountCleanups.isNotEmpty()) {
            val hook = unmountCleanups.removeFirst()
            try {
                hook.cleanUp()
            } catch (error: Throwable) {
                if (isPaint) {
                    Options.catchError(error, hook.survivor?.vnode)
                } else {
                    hook.cleanup = { throw error }
                    deferred.add(hook)
                }
            }
        }
        unmountCleanups = deferred
    }

    private fun flushAfterPaintEffects() {
        do {
            flushUnmountCleanups(isPaint = true)
            while (afterPaintEffects.isNotEmpty()) {
                val component = afterPaintEffects.removeFirst()
                val hooks = component.hooks
                if (component.parentDom == null || hooks == null) continue
                try {
                    hooks.pendingEffects.runAll()
                    hooks.pendingEffects = ArrayList()
                } catch (error: Throwable) {
                    hooks.pendingEffects = ArrayList()
                    Options.catchError(error, component.vnode?.parent)
                }
            }
        } while (unmountCleanups.isNotEmpty())
    }

    private fun afterPaint(queueLength: Int) {
        if (queueLength == 1) Options.requestAnimationFrame(::flushAfterPaintEffects)
    }
}
