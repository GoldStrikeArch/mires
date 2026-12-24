// alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
// `unlink` and `checkDirty` of `system.ts`, which call back into it.

/** npm's one bound function with an optional argument is a typed pair here. */
internal class Signal(val read: () -> Int, val write: (Int) -> Unit)

internal fun signal(initialValue: Int): Signal {
    val node = SignalNode(initialValue)
    return Signal({ readSignal(node) }, { writeSignal(node, it) })
}

internal fun computed(getter: () -> Int): () -> Int {
    val node = ComputedNode(getter)
    return { readComputed(node) }
}

internal fun effect(fn: () -> (() -> Unit)?): () -> Unit {
    val e = EffectNode(fn)
    val prevSub = activeSub
    activeSub = e
    if (prevSub != null) {
        link(e, prevSub, 0)
        prevSub.flags = prevSub.flags or HAS_CHILD_EFFECT
    }
    try {
        ++runDepth
        e.cleanup = e.fn()
    } finally {
        --runDepth
        activeSub = prevSub
        e.flags = e.flags and RECURSED_CHECK.inv()
    }
    return { disposeEffect(e) }
}

internal fun effectScope(fn: () -> Unit): () -> Unit {
    val e = EffectScopeNode()
    val prevSub = activeSub
    activeSub = e
    if (prevSub != null) {
        link(e, prevSub, 0)
        prevSub.flags = prevSub.flags or HAS_CHILD_EFFECT
    }
    try {
        fn()
    } finally {
        activeSub = prevSub
    }
    return { disposeScope(e) }
}

internal fun startBatch() {
    ++batchDepth
}

internal fun endBatch() {
    if (--batchDepth == 0) flush()
}

private fun unlink(link: Link, sub: ReactiveNode): Link? {
    val dep = link.dep
    val prevDep = link.prevDep
    val nextDep = link.nextDep
    val nextSub = link.nextSub
    val prevSub = link.prevSub
    if (nextDep != null) nextDep.prevDep = prevDep else sub.depsTail = prevDep
    if (prevDep != null) prevDep.nextDep = nextDep else sub.deps = nextDep
    if (nextSub != null) nextSub.prevSub = prevSub else dep.subsTail = prevSub
    if (prevSub != null) {
        prevSub.nextSub = nextSub
    } else {
        dep.subs = nextSub
        if (nextSub == null) unwatched(dep)
    }
    return nextDep
}

private fun unwatched(node: ReactiveNode) {
    when (node) {
        is ComputedNode -> if (node.depsTail != null) {
            node.flags = MUTABLE or DIRTY
            disposeAllDepsInReverse(node)
        }
        is SignalNode -> {}
        is EffectNode -> disposeEffect(node)
        is EffectScopeNode -> disposeScope(node)
    }
}

private fun update(node: ReactiveNode): Boolean = when (node) {
    is ComputedNode -> updateComputed(node)
    is SignalNode -> updateSignal(node)
    is EffectNode, is EffectScopeNode -> {
        node.flags = MUTABLE
        true
    }
}

private fun checkDirty(firstLink: Link, firstSub: ReactiveNode): Boolean {
    var link = firstLink
    var sub = firstSub
    var stack: Stack? = null
    var checkDepth = 0
    var dirty = false

    top@ while (true) {
        val dep = link.dep
        val flags = dep.flags

        if (sub.flags and DIRTY != 0) {
            dirty = true
        } else if (flags and (MUTABLE or DIRTY) == MUTABLE or DIRTY) {
            val subs = dep.subs!!
            if (update(dep)) {
                if (subs.nextSub != null) shallowPropagate(subs)
                dirty = true
            }
        } else if (flags and (MUTABLE or PENDING) == MUTABLE or PENDING) {
            stack = Stack(link, stack)
            link = dep.deps!!
            sub = dep
            ++checkDepth
            continue
        }

        if (!dirty) {
            val nextDep = link.nextDep
            if (nextDep != null) {
                link = nextDep
                continue
            }
        }

        while (checkDepth-- > 0) {
            val top = stack!!
            link = top.value!!
            stack = top.prev
            if (dirty) {
                val subs = sub.subs!!
                if (update(sub)) {
                    if (subs.nextSub != null) shallowPropagate(subs)
                    sub = link.sub
                    continue
                }
                dirty = false
            } else {
                sub.flags = sub.flags and PENDING.inv()
            }
            sub = link.sub
            val nextDep = link.nextDep
            if (nextDep != null) {
                link = nextDep
                continue@top
            }
        }

        return dirty && sub.flags != 0
    }
}

/** The dispose-children-first walk that `updateComputed` and `run` share. */
private fun disposeChildEffects(node: ReactiveNode) {
    var link = node.depsTail
    while (link != null) {
        val prev = link.prevDep
        val dep = link.dep
        if (dep !is ComputedNode && dep !is SignalNode) unlink(link, node)
        link = prev
    }
}

private fun updateComputed(c: ComputedNode): Boolean {
    if (c.flags and HAS_CHILD_EFFECT != 0) disposeChildEffects(c)
    c.depsTail = null
    c.flags = MUTABLE or RECURSED_CHECK
    val prevSub = activeSub
    activeSub = c
    try {
        ++cycle
        val oldValue = c.value
        c.value = c.getter()
        return oldValue != c.value
    } finally {
        activeSub = prevSub
        c.flags = c.flags and RECURSED_CHECK.inv()
        purgeDeps(c)
    }
}

private fun updateSignal(s: SignalNode): Boolean {
    s.flags = MUTABLE
    val oldValue = s.currentValue
    s.currentValue = s.pendingValue
    return oldValue != s.currentValue
}

private fun run(e: EffectNode) {
    val flags = e.flags
    if (flags and DIRTY != 0 || (flags and PENDING != 0 && checkDirty(e.deps!!, e))) {
        if (flags and HAS_CHILD_EFFECT != 0) disposeChildEffects(e)
        val cleanup = e.cleanup
        if (cleanup != null) {
            runCleanup(e, cleanup)
            if (e.flags == 0) return
        }
        e.depsTail = null
        e.flags = WATCHING or RECURSED_CHECK
        val prevSub = activeSub
        activeSub = e
        try {
            ++cycle
            ++runDepth
            e.cleanup = e.fn()
        } finally {
            --runDepth
            activeSub = prevSub
            e.flags = e.flags and RECURSED_CHECK.inv()
            purgeDeps(e)
        }
    } else if (e.deps != null) {
        e.flags = WATCHING or (flags and HAS_CHILD_EFFECT)
    }
}

private fun dequeue(): EffectNode {
    val effect = queued[notifyIndex]!!
    queued[notifyIndex++] = null
    return effect
}

private fun flush() {
    try {
        while (notifyIndex < queuedLength) run(dequeue())
    } finally {
        while (notifyIndex < queuedLength) {
            val effect = dequeue()
            effect.flags = effect.flags or (WATCHING or RECURSED)
        }
        notifyIndex = 0
        queuedLength = 0
    }
}

private fun readComputed(c: ComputedNode): Int {
    val flags = c.flags
    if (flags and DIRTY != 0 || (flags and PENDING != 0 && checkDirty(c.deps!!, c))) {
        if (updateComputed(c)) {
            val subs = c.subs
            if (subs != null) shallowPropagate(subs)
        }
    } else if (flags and PENDING != 0) {
        c.flags = flags and PENDING.inv()
    } else if (flags == 0) {
        c.flags = MUTABLE or RECURSED_CHECK
        val prevSub = activeSub
        activeSub = c
        try {
            c.value = c.getter()
        } finally {
            activeSub = prevSub
            c.flags = c.flags and RECURSED_CHECK.inv()
        }
    }
    val sub = activeSub
    if (sub != null) link(c, sub, cycle)
    return c.value
}

private fun readSignal(s: SignalNode): Int {
    if (s.flags and DIRTY != 0 && updateSignal(s)) {
        val subs = s.subs
        if (subs != null) shallowPropagate(subs)
    }
    val sub = activeSub
    if (sub != null) link(s, sub, cycle)
    return s.currentValue
}

private fun writeSignal(s: SignalNode, value: Int) {
    if (s.pendingValue != value) {
        s.pendingValue = value
        s.flags = MUTABLE or DIRTY
        val subs = s.subs
        if (subs != null) {
            propagate(subs, runDepth != 0)
            if (batchDepth == 0) flush()
        }
    }
}

private fun runCleanup(e: EffectNode, cleanup: () -> Unit) {
    e.cleanup = null
    val prevSub = activeSub
    activeSub = null
    try {
        cleanup()
    } finally {
        activeSub = prevSub
    }
}

private fun disposeEffect(e: EffectNode) {
    disposeScope(e)
    val cleanup = e.cleanup
    if (cleanup != null) runCleanup(e, cleanup)
}

private fun disposeScope(node: ReactiveNode) {
    node.flags = 0
    disposeAllDepsInReverse(node)
    val sub = node.subs
    if (sub != null) unlink(sub, sub.sub)
}

private fun disposeAllDepsInReverse(sub: ReactiveNode) {
    var link = sub.depsTail
    while (link != null) {
        val prev = link.prevDep
        unlink(link, sub)
        link = prev
    }
}

private fun purgeDeps(sub: ReactiveNode) {
    val depsTail = sub.depsTail
    var dep = if (depsTail != null) depsTail.nextDep else sub.deps
    while (dep != null) dep = unlink(dep, sub)
}
