package aliensignals

import scala.scalajs.js
import Flags._

/** npm's one bound function with an optional argument is a typed pair here. */
final class Signal(val read: js.Function0[Int], val write: js.Function1[Int, Unit])

// alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
// `unlink` and `checkDirty` of `system.ts`, which call back into it.
// Callbacks are js.Functions: a scala.Function0 is a wrapper object around the same JS closure whose
// one shared `apply` would sit between every node and its getter.
final class Signals extends ReactiveSystem {
  def signal(initialValue: Int): Signal = {
    val node = new SignalNode(initialValue)
    new Signal(() => readSignal(node), value => writeSignal(node, value))
  }

  def computed(getter: js.Function0[Int]): js.Function0[Int] = {
    val node = new ComputedNode(getter)
    () => readComputed(node)
  }

  def effect(fn: js.Function0[js.Function0[Unit]]): js.Function0[Unit] = {
    val e = new EffectNode(fn)
    val prevSub = activeSub
    activeSub = e
    adopt(e, prevSub)
    try {
      runDepth += 1
      e.cleanup = e.fn()
    } finally {
      runDepth -= 1
      activeSub = prevSub
      e.flags &= ~RecursedCheck
    }
    () => disposeEffect(e)
  }

  def effectScope(fn: js.Function0[Unit]): js.Function0[Unit] = {
    val e = new EffectScopeNode
    val prevSub = activeSub
    activeSub = e
    adopt(e, prevSub)
    try fn()
    finally activeSub = prevSub
    () => disposeScope(e)
  }

  def startBatch(): Unit = batchDepth += 1

  def endBatch(): Unit = {
    batchDepth -= 1
    if (batchDepth == 0) flush()
  }

  private def adopt(child: ReactiveNode, parent: ReactiveNode): Unit =
    if (parent != null) {
      link(child, parent, 0)
      parent.flags |= HasChildEffect
    }

  private def unlink(link: Link, sub: ReactiveNode): Link = {
    val dep = link.dep
    val prevDep = link.prevDep
    val nextDep = link.nextDep
    val nextSub = link.nextSub
    val prevSub = link.prevSub
    if (nextDep != null) nextDep.prevDep = prevDep else sub.depsTail = prevDep
    if (prevDep != null) prevDep.nextDep = nextDep else sub.deps = nextDep
    if (nextSub != null) nextSub.prevSub = prevSub else dep.subsTail = prevSub
    if (prevSub != null) prevSub.nextSub = nextSub
    else {
      dep.subs = nextSub
      if (nextSub == null) unwatched(dep)
    }
    nextDep
  }

  private def unwatched(node: ReactiveNode): Unit = node match {
    case c: ComputedNode =>
      if (c.depsTail != null) {
        c.flags = Mutable | Dirty
        disposeAllDepsInReverse(c)
      }
    case _: SignalNode      => ()
    case e: EffectNode      => disposeEffect(e)
    case s: EffectScopeNode => disposeScope(s)
  }

  private def update(node: ReactiveNode): Boolean = node match {
    case c: ComputedNode => updateComputed(c)
    case s: SignalNode   => updateSignal(s)
    case _ =>
      node.flags = Mutable
      true
  }

  private def updateAndShallowPropagate(node: ReactiveNode): Boolean = {
    val subs = node.subs
    val changed = update(node)
    if (changed && subs.nextSub != null) shallowPropagate(subs)
    changed
  }

  private def checkDirty(firstLink: Link, firstSub: ReactiveNode): Boolean = {
    var link = firstLink
    var sub = firstSub
    var stack: Stack = null
    var checkDepth = 0
    var dirty = false
    var running = true

    while (running) {
      val dep = link.dep
      val flags = dep.flags
      var descend = false

      if ((sub.flags & Dirty) != 0) dirty = true
      else if ((flags & (Mutable | Dirty)) == (Mutable | Dirty)) {
        if (updateAndShallowPropagate(dep)) dirty = true
      } else descend = (flags & (Mutable | Pending)) == (Mutable | Pending)

      if (descend) {
        stack = new Stack(link, stack)
        link = dep.deps
        sub = dep
        checkDepth += 1
      } else {
        val nextDep = if (dirty) null else link.nextDep
        if (nextDep != null) link = nextDep
        else {
          var unwinding = true
          while (unwinding) {
            if (checkDepth == 0) {
              unwinding = false
              running = false
            } else {
              checkDepth -= 1
              link = stack.value
              stack = stack.prev
              if (dirty && updateAndShallowPropagate(sub)) sub = link.sub
              else {
                if (dirty) dirty = false else sub.flags &= ~Pending
                sub = link.sub
                val nextDep = link.nextDep
                if (nextDep != null) {
                  link = nextDep
                  unwinding = false
                }
              }
            }
          }
        }
      }
    }
    dirty && sub.flags != 0
  }

  /** The dispose-children-first walk that `updateComputed` and `run` share. */
  private def disposeChildEffects(node: ReactiveNode): Unit = {
    var link = node.depsTail
    while (link != null) {
      val prev = link.prevDep
      link.dep match {
        case _: ComputedNode | _: SignalNode => ()
        case _                               => unlink(link, node)
      }
      link = prev
    }
  }

  private def updateComputed(c: ComputedNode): Boolean = {
    if ((c.flags & HasChildEffect) != 0) disposeChildEffects(c)
    c.depsTail = null
    c.flags = Mutable | RecursedCheck
    val prevSub = activeSub
    activeSub = c
    try {
      cycle += 1
      val oldValue = c.value
      c.value = c.getter()
      oldValue != c.value
    } finally {
      activeSub = prevSub
      c.flags &= ~RecursedCheck
      purgeDeps(c)
    }
  }

  private def updateSignal(s: SignalNode): Boolean = {
    s.flags = Mutable
    val oldValue = s.currentValue
    s.currentValue = s.pendingValue
    oldValue != s.currentValue
  }

  private def run(e: EffectNode): Unit = {
    val flags = e.flags
    if ((flags & Dirty) != 0 || ((flags & Pending) != 0 && checkDirty(e.deps, e))) {
      if ((flags & HasChildEffect) != 0) disposeChildEffects(e)
      val cleanup = e.cleanup
      if (cleanup != null) runCleanup(e, cleanup)
      if (cleanup == null || e.flags != 0) execute(e)
    } else if (e.deps != null) {
      e.flags = Watching | (flags & HasChildEffect)
    }
  }

  private def execute(e: EffectNode): Unit = {
    e.depsTail = null
    e.flags = Watching | RecursedCheck
    val prevSub = activeSub
    activeSub = e
    try {
      cycle += 1
      runDepth += 1
      e.cleanup = e.fn()
    } finally {
      runDepth -= 1
      activeSub = prevSub
      e.flags &= ~RecursedCheck
      purgeDeps(e)
    }
  }

  private def dequeue(): EffectNode = {
    val effect = queued(notifyIndex)
    queued(notifyIndex) = null
    notifyIndex += 1
    effect
  }

  private def flush(): Unit =
    try {
      while (notifyIndex < queuedLength) run(dequeue())
    } finally {
      while (notifyIndex < queuedLength) dequeue().flags |= Watching | Recursed
      notifyIndex = 0
      queuedLength = 0
    }

  private def readComputed(c: ComputedNode): Int = {
    val flags = c.flags
    if ((flags & Dirty) != 0 || ((flags & Pending) != 0 && checkDirty(c.deps, c))) {
      if (updateComputed(c)) shallowPropagate(c.subs)
    } else if ((flags & Pending) != 0) {
      c.flags = flags & ~Pending
    } else if (flags == 0) {
      c.flags = Mutable | RecursedCheck
      val prevSub = activeSub
      activeSub = c
      try c.value = c.getter()
      finally {
        activeSub = prevSub
        c.flags &= ~RecursedCheck
      }
    }
    val sub = activeSub
    if (sub != null) link(c, sub, cycle)
    c.value
  }

  private def readSignal(s: SignalNode): Int = {
    if ((s.flags & Dirty) != 0 && updateSignal(s)) shallowPropagate(s.subs)
    val sub = activeSub
    if (sub != null) link(s, sub, cycle)
    s.currentValue
  }

  private def writeSignal(s: SignalNode, value: Int): Unit =
    if (s.pendingValue != value) {
      s.pendingValue = value
      s.flags = Mutable | Dirty
      val subs = s.subs
      if (subs != null) {
        propagate(subs, runDepth != 0)
        if (batchDepth == 0) flush()
      }
    }

  private def runCleanup(e: EffectNode, cleanup: js.Function0[Unit]): Unit = {
    e.cleanup = null
    val prevSub = activeSub
    activeSub = null
    try cleanup()
    finally activeSub = prevSub
  }

  private def disposeEffect(e: EffectNode): Unit = {
    disposeScope(e)
    val cleanup = e.cleanup
    if (cleanup != null) runCleanup(e, cleanup)
  }

  private def disposeScope(node: ReactiveNode): Unit = {
    node.flags = 0
    disposeAllDepsInReverse(node)
    val sub = node.subs
    if (sub != null) unlink(sub, sub.sub)
  }

  private def disposeAllDepsInReverse(sub: ReactiveNode): Unit = {
    var link = sub.depsTail
    while (link != null) {
      val prev = link.prevDep
      unlink(link, sub)
      link = prev
    }
  }

  private def purgeDeps(sub: ReactiveNode): Unit = {
    val depsTail = sub.depsTail
    var dep = if (depsTail != null) depsTail.nextDep else sub.deps
    while (dep != null) dep = unlink(dep, sub)
  }
}
