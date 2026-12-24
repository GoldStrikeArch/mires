// alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code.
// `unlink` and `checkDirty` live in Signals.kt, with the callbacks they recurse into.

internal sealed class ReactiveNode(var flags: Int) {
    var deps: Link? = null
    var depsTail: Link? = null
    var subs: Link? = null
    var subsTail: Link? = null
}

internal class SignalNode(var currentValue: Int) : ReactiveNode(MUTABLE) {
    var pendingValue: Int = currentValue
}

internal class ComputedNode(val getter: () -> Int) : ReactiveNode(0) {
    var value: Int = 0
}

internal class EffectNode(val fn: () -> (() -> Unit)?) : ReactiveNode(WATCHING or RECURSED_CHECK) {
    var cleanup: (() -> Unit)? = null
}

internal class EffectScopeNode : ReactiveNode(MUTABLE)

internal class Link(
    var version: Int,
    val dep: ReactiveNode,
    val sub: ReactiveNode,
    var prevDep: Link?,
    var nextDep: Link?,
    var prevSub: Link?,
) {
    var nextSub: Link? = null
}

/** A cell of the explicit stacks of `propagate` and `checkDirty`. */
internal class Stack(val value: Link?, val prev: Stack?)

internal const val MUTABLE = 1
internal const val WATCHING = 2
internal const val RECURSED_CHECK = 4
internal const val RECURSED = 8
internal const val DIRTY = 16
internal const val PENDING = 32
internal const val HAS_CHILD_EFFECT = 64

// The module state of `index.ts`. `queued` is lateinit because an initializer that is not a constant
// makes Kotlin/JS call a lazy file initializer at the start of every function of this file.
internal var cycle = 0
internal var runDepth = 0
internal var batchDepth = 0
internal var notifyIndex = 0
internal var queuedLength = 0
internal var activeSub: ReactiveNode? = null
internal lateinit var queued: ArrayList<EffectNode?>

internal fun reset() {
    cycle = 0
    runDepth = 0
    batchDepth = 0
    notifyIndex = 0
    queuedLength = 0
    activeSub = null
    queued = ArrayList()
}

internal fun notify(first: EffectNode) {
    val queue = queued
    var effect = first
    var insertIndex = queuedLength
    var firstInsertedIndex = insertIndex
    while (true) {
        if (insertIndex == queue.size) queue.add(effect) else queue[insertIndex] = effect
        insertIndex++
        effect.flags = effect.flags and WATCHING.inv()
        // Only effects carry the watching flag.
        val parent = effect.subs?.sub
        if (parent !is EffectNode || parent.flags and WATCHING == 0) break
        effect = parent
    }
    queuedLength = insertIndex
    while (firstInsertedIndex < --insertIndex) {
        val left = queue[firstInsertedIndex]
        queue[firstInsertedIndex++] = queue[insertIndex]
        queue[insertIndex] = left
    }
}

internal fun link(dep: ReactiveNode, sub: ReactiveNode, version: Int) {
    val prevDep = sub.depsTail
    if (prevDep != null && prevDep.dep === dep) return
    val nextDep = if (prevDep != null) prevDep.nextDep else sub.deps
    if (nextDep != null && nextDep.dep === dep) {
        nextDep.version = version
        sub.depsTail = nextDep
        return
    }
    val prevSub = dep.subsTail
    if (prevSub != null && prevSub.version == version && prevSub.sub === sub) return
    val newLink = Link(version, dep, sub, prevDep, nextDep, prevSub)
    sub.depsTail = newLink
    dep.subsTail = newLink
    if (nextDep != null) nextDep.prevDep = newLink
    if (prevDep != null) prevDep.nextDep = newLink else sub.deps = newLink
    if (prevSub != null) prevSub.nextSub = newLink else dep.subs = newLink
}

internal fun propagate(first: Link, innerWrite: Boolean) {
    var link = first
    var next = first.nextSub
    var stack: Stack? = null

    top@ while (true) {
        val sub = link.sub
        var flags = sub.flags

        if (flags and (RECURSED_CHECK or RECURSED or DIRTY or PENDING) == 0) {
            sub.flags = if (innerWrite) flags or PENDING or RECURSED else flags or PENDING
        } else if (flags and (RECURSED_CHECK or RECURSED) == 0) {
            flags = 0
        } else if (flags and RECURSED_CHECK == 0) {
            sub.flags = (flags and RECURSED.inv()) or PENDING
        } else if (flags and (DIRTY or PENDING) == 0 && isValidLink(link, sub)) {
            sub.flags = flags or (RECURSED or PENDING)
            flags = flags and MUTABLE
        } else {
            flags = 0
        }

        if (flags and WATCHING != 0) notify(sub as EffectNode)

        if (flags and MUTABLE != 0) {
            val subSubs = sub.subs
            if (subSubs != null) {
                link = subSubs
                val nextSub = subSubs.nextSub
                if (nextSub != null) {
                    stack = Stack(next, stack)
                    next = nextSub
                }
                continue
            }
        }

        val sibling = next
        if (sibling != null) {
            link = sibling
            next = sibling.nextSub
            continue
        }

        while (stack != null) {
            val value = stack.value
            stack = stack.prev
            if (value != null) {
                link = value
                next = value.nextSub
                continue@top
            }
        }

        break
    }
}

internal fun shallowPropagate(first: Link) {
    var link: Link? = first
    while (link != null) {
        val sub = link.sub
        val flags = sub.flags
        if (flags and (PENDING or DIRTY) == PENDING) {
            sub.flags = flags or DIRTY
            if (flags and (WATCHING or RECURSED_CHECK) == WATCHING) notify(sub as EffectNode)
        }
        link = link.nextSub
    }
}

private fun isValidLink(checkLink: Link, sub: ReactiveNode): Boolean {
    var link = sub.depsTail
    while (link != null) {
        if (link === checkLink) return true
        link = link.prevDep
    }
    return false
}
