package aliensignals

import scala.scalajs.js

// alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code.
// `unlink` and `checkDirty` live in Signals.scala, with the callbacks they recurse into.
// Absent links and nodes are null, as undefined is in the original: an Option would allocate.

sealed abstract class ReactiveNode(var flags: Int) {
  var deps: Link = null
  var depsTail: Link = null
  var subs: Link = null
  var subsTail: Link = null
}

final class SignalNode(var currentValue: Int) extends ReactiveNode(Flags.Mutable) {
  var pendingValue: Int = currentValue
}

final class ComputedNode(val getter: js.Function0[Int]) extends ReactiveNode(0) {
  var value: Int = 0
}

final class EffectNode(val fn: js.Function0[js.Function0[Unit]])
    extends ReactiveNode(Flags.Watching | Flags.RecursedCheck) {
  var cleanup: js.Function0[Unit] = null
}

final class EffectScopeNode extends ReactiveNode(Flags.Mutable)

final class Link(
    var version: Int,
    val dep: ReactiveNode,
    val sub: ReactiveNode,
    var prevDep: Link,
    var nextDep: Link,
    var prevSub: Link
) {
  var nextSub: Link = null
}

/** A cell of the explicit stacks of `propagate` and `checkDirty`. */
final class Stack(val value: Link, val prev: Stack)

object Flags {
  final val Mutable = 1
  final val Watching = 2
  final val RecursedCheck = 4
  final val Recursed = 8
  final val Dirty = 16
  final val Pending = 32
  final val HasChildEffect = 64
}

import Flags._

/** The module state of `index.ts`, one instance per run: a Scala `object` would add a lazy accessor
  * call to every use of it.
  */
abstract class ReactiveSystem {
  protected var cycle = 0
  protected var runDepth = 0
  protected var batchDepth = 0
  protected var notifyIndex = 0
  protected var queuedLength = 0
  protected var activeSub: ReactiveNode = null
  protected val queued: js.Array[EffectNode] = new js.Array[EffectNode]()

  protected final def notify(first: EffectNode): Unit = {
    val queue = queued
    var effect = first
    var insertIndex = queuedLength
    var firstInsertedIndex = insertIndex
    while (effect != null) {
      queue(insertIndex) = effect
      insertIndex += 1
      effect.flags &= ~Watching
      val link = effect.subs
      effect =
        if (link == null) null
        else
          link.sub match {
            // Only effects carry the watching flag.
            case parent: EffectNode if (parent.flags & Watching) != 0 => parent
            case _                                                    => null
          }
    }
    queuedLength = insertIndex
    insertIndex -= 1
    while (firstInsertedIndex < insertIndex) {
      val left = queue(firstInsertedIndex)
      queue(firstInsertedIndex) = queue(insertIndex)
      queue(insertIndex) = left
      firstInsertedIndex += 1
      insertIndex -= 1
    }
  }

  protected final def link(dep: ReactiveNode, sub: ReactiveNode, version: Int): Unit = {
    val prevDep = sub.depsTail
    if (prevDep == null || (prevDep.dep ne dep)) {
      val nextDep = if (prevDep != null) prevDep.nextDep else sub.deps
      if (nextDep != null && (nextDep.dep eq dep)) {
        nextDep.version = version
        sub.depsTail = nextDep
      } else {
        val prevSub = dep.subsTail
        if (prevSub == null || prevSub.version != version || (prevSub.sub ne sub)) {
          val newLink = new Link(version, dep, sub, prevDep, nextDep, prevSub)
          sub.depsTail = newLink
          dep.subsTail = newLink
          if (nextDep != null) nextDep.prevDep = newLink
          if (prevDep != null) prevDep.nextDep = newLink else sub.deps = newLink
          if (prevSub != null) prevSub.nextSub = newLink else dep.subs = newLink
        }
      }
    }
  }

  protected final def propagate(first: Link, innerWrite: Boolean): Unit = {
    var link = first
    var next = first.nextSub
    var stack: Stack = null

    while (link != null) {
      val sub = link.sub
      var flags = sub.flags

      if ((flags & (RecursedCheck | Recursed | Dirty | Pending)) == 0) {
        sub.flags = if (innerWrite) flags | Pending | Recursed else flags | Pending
      } else if ((flags & (RecursedCheck | Recursed)) == 0) {
        flags = 0
      } else if ((flags & RecursedCheck) == 0) {
        sub.flags = (flags & ~Recursed) | Pending
      } else if ((flags & (Dirty | Pending)) == 0 && isValidLink(link, sub)) {
        sub.flags = flags | (Recursed | Pending)
        flags &= Mutable
      } else {
        flags = 0
      }

      if ((flags & Watching) != 0) notify(sub.asInstanceOf[EffectNode])

      val subSubs = if ((flags & Mutable) != 0) sub.subs else null
      if (subSubs != null) {
        link = subSubs
        val nextSub = subSubs.nextSub
        if (nextSub != null) {
          stack = new Stack(next, stack)
          next = nextSub
        }
      } else {
        link = next
        while (link == null && stack != null) {
          link = stack.value
          stack = stack.prev
        }
        if (link != null) next = link.nextSub
      }
    }
  }

  protected final def shallowPropagate(first: Link): Unit = {
    var link = first
    while (link != null) {
      val sub = link.sub
      val flags = sub.flags
      if ((flags & (Pending | Dirty)) == Pending) {
        sub.flags = flags | Dirty
        if ((flags & (Watching | RecursedCheck)) == Watching) notify(sub.asInstanceOf[EffectNode])
      }
      link = link.nextSub
    }
  }

  private def isValidLink(checkLink: Link, sub: ReactiveNode): Boolean = {
    var link = sub.depsTail
    while (link != null && (link ne checkLink)) link = link.prevDep
    link != null
  }
}
