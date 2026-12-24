/// alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
/// `unlink` and `checkDirty` of `system.ts`, which call back into it.
library;

import 'system.dart';

typedef Getter = int Function();
typedef Cleanup = void Function();

/// npm's one bound function with an optional argument is a typed pair here.
final class Signal {
  final Getter read;
  final void Function(int) write;

  Signal(this.read, this.write);
}

Signal signal(int initialValue) {
  final node = SignalNode(initialValue);
  return Signal(() => _readSignal(node), (value) => _writeSignal(node, value));
}

Getter computed(Getter getter) {
  final node = ComputedNode(getter);
  return () => _readComputed(node);
}

Cleanup effect(Cleanup? Function() fn) {
  final e = EffectNode(fn);
  final prevSub = activeSub;
  activeSub = e;
  if (prevSub != null) {
    link(e, prevSub, 0);
    prevSub.flags |= hasChildEffect;
  }
  try {
    ++runDepth;
    e.cleanup = e.fn();
  } finally {
    --runDepth;
    activeSub = prevSub;
    e.flags &= notRecursedCheck;
  }
  return () => _disposeEffect(e);
}

Cleanup effectScope(void Function() fn) {
  final e = EffectScopeNode();
  final prevSub = activeSub;
  activeSub = e;
  if (prevSub != null) {
    link(e, prevSub, 0);
    prevSub.flags |= hasChildEffect;
  }
  try {
    fn();
  } finally {
    activeSub = prevSub;
  }
  return () => _disposeScope(e);
}

void startBatch() {
  ++batchDepth;
}

void endBatch() {
  if (--batchDepth == 0) _flush();
}

Link? _unlink(Link link, ReactiveNode sub) {
  final dep = link.dep;
  final prevDep = link.prevDep;
  final nextDep = link.nextDep;
  final nextSub = link.nextSub;
  final prevSub = link.prevSub;
  if (nextDep != null) {
    nextDep.prevDep = prevDep;
  } else {
    sub.depsTail = prevDep;
  }
  if (prevDep != null) {
    prevDep.nextDep = nextDep;
  } else {
    sub.deps = nextDep;
  }
  if (nextSub != null) {
    nextSub.prevSub = prevSub;
  } else {
    dep.subsTail = prevSub;
  }
  if (prevSub != null) {
    prevSub.nextSub = nextSub;
  } else {
    dep.subs = nextSub;
    if (nextSub == null) _unwatched(dep);
  }
  return nextDep;
}

void _unwatched(ReactiveNode node) {
  if (node is ComputedNode) {
    if (node.depsTail != null) {
      node.flags = mutable | dirty;
      _disposeAllDepsInReverse(node);
    }
  } else if (node is SignalNode) {
    // Nothing to do for signals.
  } else if (node is EffectNode) {
    _disposeEffect(node);
  } else {
    _disposeScope(node);
  }
}

bool _update(ReactiveNode node) {
  if (node is ComputedNode) return _updateComputed(node);
  if (node is SignalNode) return _updateSignal(node);
  node.flags = mutable;
  return true;
}

bool _checkDirty(Link link, ReactiveNode sub) {
  Stack? stack;
  var checkDepth = 0;
  var isDirty = false;

  top:
  while (true) {
    final dep = link.dep;
    final flags = dep.flags;

    if (sub.flags & dirty != 0) {
      isDirty = true;
    } else if (flags & (mutable | dirty) == mutable | dirty) {
      final subs = dep.subs!;
      if (_update(dep)) {
        if (subs.nextSub != null) shallowPropagate(subs);
        isDirty = true;
      }
    } else if (flags & (mutable | pending) == mutable | pending) {
      stack = Stack(link, stack);
      link = dep.deps!;
      sub = dep;
      ++checkDepth;
      continue;
    }

    if (!isDirty) {
      final nextDep = link.nextDep;
      if (nextDep != null) {
        link = nextDep;
        continue;
      }
    }

    while (checkDepth-- > 0) {
      link = stack!.value!;
      stack = stack.prev;
      if (isDirty) {
        final subs = sub.subs!;
        if (_update(sub)) {
          if (subs.nextSub != null) shallowPropagate(subs);
          sub = link.sub;
          continue;
        }
        isDirty = false;
      } else {
        sub.flags &= notPending;
      }
      sub = link.sub;
      final nextDep = link.nextDep;
      if (nextDep != null) {
        link = nextDep;
        continue top;
      }
    }

    return isDirty && sub.flags != 0;
  }
}

/// The dispose-children-first walk that `updateComputed` and `run` share.
void _disposeChildEffects(ReactiveNode node) {
  var link = node.depsTail;
  while (link != null) {
    final prev = link.prevDep;
    final dep = link.dep;
    if (dep is! ComputedNode && dep is! SignalNode) _unlink(link, node);
    link = prev;
  }
}

bool _updateComputed(ComputedNode c) {
  if (c.flags & hasChildEffect != 0) _disposeChildEffects(c);
  c.depsTail = null;
  c.flags = mutable | recursedCheck;
  final prevSub = activeSub;
  activeSub = c;
  try {
    ++cycle;
    final oldValue = c.value;
    // `identical` is `!==` here, as in the original; `!=` on a closure's result is a dynamic call.
    return !identical(oldValue, c.value = c.getter());
  } finally {
    activeSub = prevSub;
    c.flags &= notRecursedCheck;
    _purgeDeps(c);
  }
}

bool _updateSignal(SignalNode s) {
  s.flags = mutable;
  return s.currentValue != (s.currentValue = s.pendingValue);
}

void _run(EffectNode e) {
  final flags = e.flags;
  if (flags & dirty != 0 || (flags & pending != 0 && _checkDirty(e.deps!, e))) {
    if (flags & hasChildEffect != 0) _disposeChildEffects(e);
    final cleanup = e.cleanup;
    if (cleanup != null) {
      _runCleanup(e, cleanup);
      if (e.flags == 0) return;
    }
    e.depsTail = null;
    e.flags = watching | recursedCheck;
    final prevSub = activeSub;
    activeSub = e;
    try {
      ++cycle;
      ++runDepth;
      e.cleanup = e.fn();
    } finally {
      --runDepth;
      activeSub = prevSub;
      e.flags &= notRecursedCheck;
      _purgeDeps(e);
    }
  } else if (e.deps != null) {
    e.flags = watching | (flags & hasChildEffect);
  }
}

EffectNode _dequeue() {
  final effect = queued[notifyIndex]!;
  queued[notifyIndex++] = null;
  return effect;
}

void _flush() {
  try {
    while (notifyIndex < queuedLength) {
      _run(_dequeue());
    }
  } finally {
    while (notifyIndex < queuedLength) {
      _dequeue().flags |= watching | recursed;
    }
    notifyIndex = 0;
    queuedLength = 0;
  }
}

int _readComputed(ComputedNode c) {
  final flags = c.flags;
  if (flags & dirty != 0 || (flags & pending != 0 && _checkDirty(c.deps!, c))) {
    if (_updateComputed(c)) {
      final subs = c.subs;
      if (subs != null) shallowPropagate(subs);
    }
  } else if (flags & pending != 0) {
    c.flags = flags & notPending;
  } else if (flags == 0) {
    c.flags = mutable | recursedCheck;
    final prevSub = activeSub;
    activeSub = c;
    try {
      c.value = c.getter();
    } finally {
      activeSub = prevSub;
      c.flags &= notRecursedCheck;
    }
  }
  final sub = activeSub;
  if (sub != null) link(c, sub, cycle);
  return c.value;
}

int _readSignal(SignalNode s) {
  if (s.flags & dirty != 0) {
    if (_updateSignal(s)) {
      final subs = s.subs;
      if (subs != null) shallowPropagate(subs);
    }
  }
  final sub = activeSub;
  if (sub != null) link(s, sub, cycle);
  return s.currentValue;
}

void _writeSignal(SignalNode s, int value) {
  if (s.pendingValue != value) {
    s.pendingValue = value;
    s.flags = mutable | dirty;
    final subs = s.subs;
    if (subs != null) {
      propagate(subs, runDepth != 0);
      if (batchDepth == 0) _flush();
    }
  }
}

void _runCleanup(EffectNode e, Cleanup cleanup) {
  e.cleanup = null;
  final prevSub = activeSub;
  activeSub = null;
  try {
    cleanup();
  } finally {
    activeSub = prevSub;
  }
}

void _disposeEffect(EffectNode e) {
  _disposeScope(e);
  final cleanup = e.cleanup;
  if (cleanup != null) _runCleanup(e, cleanup);
}

void _disposeScope(ReactiveNode node) {
  node.flags = 0;
  _disposeAllDepsInReverse(node);
  final sub = node.subs;
  if (sub != null) _unlink(sub, sub.sub);
}

void _disposeAllDepsInReverse(ReactiveNode sub) {
  var link = sub.depsTail;
  while (link != null) {
    final prev = link.prevDep;
    _unlink(link, sub);
    link = prev;
  }
}

void _purgeDeps(ReactiveNode sub) {
  final depsTail = sub.depsTail;
  var dep = depsTail != null ? depsTail.nextDep : sub.deps;
  while (dep != null) {
    dep = _unlink(dep, sub);
  }
}
