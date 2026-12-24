/// alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code.
/// `unlink` and `checkDirty` live in signals.dart, with the callbacks they recurse into.
library;

sealed class ReactiveNode {
  Link? deps;
  Link? depsTail;
  Link? subs;
  Link? subsTail;
  int flags;

  ReactiveNode(this.flags);
}

final class SignalNode extends ReactiveNode {
  int currentValue;
  int pendingValue;

  SignalNode(int value) : currentValue = value, pendingValue = value, super(mutable);
}

final class ComputedNode extends ReactiveNode {
  int value = 0;
  final int Function() getter;

  ComputedNode(this.getter) : super(0);
}

final class EffectNode extends ReactiveNode {
  final void Function()? Function() fn;
  void Function()? cleanup;

  EffectNode(this.fn) : super(watching | recursedCheck);
}

final class EffectScopeNode extends ReactiveNode {
  EffectScopeNode() : super(mutable);
}

final class Link {
  int version;
  final ReactiveNode dep;
  final ReactiveNode sub;
  Link? prevSub;
  Link? nextSub;
  Link? prevDep;
  Link? nextDep;

  Link(this.version, this.dep, this.sub, this.prevDep, this.nextDep, this.prevSub);
}

/// A cell of the explicit stacks of `propagate` and `checkDirty`.
final class Stack {
  final Link? value;
  final Stack? prev;

  Stack(this.value, this.prev);
}

const mutable = 1;
const watching = 2;
const recursedCheck = 4;
const recursed = 8;
const dirty = 16;
const pending = 32;
const hasChildEffect = 64;

// `~bit` is an unsigned 32-bit number on the web, so flags are cleared with 7-bit masks.
const notWatching = 127 ^ watching;
const notRecursedCheck = 127 ^ recursedCheck;
const notRecursed = 127 ^ recursed;
const notPending = 127 ^ pending;

// The module state of `index.ts`.
int cycle = 0;
int runDepth = 0;
int batchDepth = 0;
int notifyIndex = 0;
int queuedLength = 0;
ReactiveNode? activeSub;
List<EffectNode?> queued = [];

void reset() {
  cycle = 0;
  runDepth = 0;
  batchDepth = 0;
  notifyIndex = 0;
  queuedLength = 0;
  activeSub = null;
  queued = [];
}

void notify(EffectNode effect) {
  final queue = queued;
  var insertIndex = queuedLength;
  var firstInsertedIndex = insertIndex;
  while (true) {
    if (insertIndex == queue.length) {
      queue.add(effect);
    } else {
      queue[insertIndex] = effect;
    }
    insertIndex++;
    effect.flags &= notWatching;
    // Only effects carry the watching flag.
    final parent = effect.subs?.sub;
    if (parent is! EffectNode || parent.flags & watching == 0) break;
    effect = parent;
  }
  queuedLength = insertIndex;
  while (firstInsertedIndex < --insertIndex) {
    final left = queue[firstInsertedIndex];
    queue[firstInsertedIndex++] = queue[insertIndex];
    queue[insertIndex] = left;
  }
}

void link(ReactiveNode dep, ReactiveNode sub, int version) {
  final prevDep = sub.depsTail;
  if (prevDep != null && identical(prevDep.dep, dep)) return;
  final nextDep = prevDep != null ? prevDep.nextDep : sub.deps;
  if (nextDep != null && identical(nextDep.dep, dep)) {
    nextDep.version = version;
    sub.depsTail = nextDep;
    return;
  }
  final prevSub = dep.subsTail;
  if (prevSub != null && prevSub.version == version && identical(prevSub.sub, sub)) return;
  final newLink = Link(version, dep, sub, prevDep, nextDep, prevSub);
  sub.depsTail = newLink;
  dep.subsTail = newLink;
  if (nextDep != null) nextDep.prevDep = newLink;
  if (prevDep != null) {
    prevDep.nextDep = newLink;
  } else {
    sub.deps = newLink;
  }
  if (prevSub != null) {
    prevSub.nextSub = newLink;
  } else {
    dep.subs = newLink;
  }
}

void propagate(Link link, bool innerWrite) {
  var next = link.nextSub;
  Stack? stack;

  top:
  while (true) {
    final sub = link.sub;
    var flags = sub.flags;

    if (flags & (recursedCheck | recursed | dirty | pending) == 0) {
      sub.flags = innerWrite ? flags | pending | recursed : flags | pending;
    } else if (flags & (recursedCheck | recursed) == 0) {
      flags = 0;
    } else if (flags & recursedCheck == 0) {
      sub.flags = (flags & notRecursed) | pending;
    } else if (flags & (dirty | pending) == 0 && _isValidLink(link, sub)) {
      sub.flags = flags | (recursed | pending);
      flags &= mutable;
    } else {
      flags = 0;
    }

    if (flags & watching != 0) notify(sub as EffectNode);

    if (flags & mutable != 0) {
      final subSubs = sub.subs;
      if (subSubs != null) {
        link = subSubs;
        final nextSub = subSubs.nextSub;
        if (nextSub != null) {
          stack = Stack(next, stack);
          next = nextSub;
        }
        continue;
      }
    }

    if (next != null) {
      link = next;
      next = link.nextSub;
      continue;
    }

    while (stack != null) {
      final value = stack.value;
      stack = stack.prev;
      if (value != null) {
        link = value;
        next = value.nextSub;
        continue top;
      }
    }
    break;
  }
}

void shallowPropagate(Link first) {
  Link? link = first;
  while (link != null) {
    final sub = link.sub;
    final flags = sub.flags;
    if (flags & (pending | dirty) == pending) {
      sub.flags = flags | dirty;
      if (flags & (watching | recursedCheck) == watching) notify(sub as EffectNode);
    }
    link = link.nextSub;
  }
}

bool _isValidLink(Link checkLink, ReactiveNode sub) {
  var link = sub.depsTail;
  while (link != null) {
    if (identical(link, checkLink)) return true;
    link = link.prevDep;
  }
  return false;
}
