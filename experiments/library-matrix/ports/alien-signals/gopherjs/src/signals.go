package main

// alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
// `unlink` and `checkDirty` of `system.ts`, which call back into it.
//
// The original restores its state in `finally`. Callbacks do not panic here, and `defer` makes a
// GopherJS function much slower, so the restoring code just follows the call.

// signal is npm's one bound function with an optional argument, as a typed pair.
type signal struct {
	read  func() int32
	write func(int32)
}

func newSignal(initialValue int32) *signal {
	s := &node{kind: signalNode, flags: mutable, value: initialValue, pending: initialValue}
	return &signal{
		read:  func() int32 { return readSignal(s) },
		write: func(value int32) { writeSignal(s, value) },
	}
}

func computed(getter func() int32) func() int32 {
	c := &node{kind: computedNode, getter: getter}
	return func() int32 { return readComputed(c) }
}

func effect(fn func() func()) func() {
	e := &node{kind: effectNode, flags: watching | recursedCheck, fn: fn}
	prevSub := adopt(e)
	runDepth++
	e.cleanup = e.fn()
	runDepth--
	activeSub = prevSub
	e.flags &^= recursedCheck
	return func() { disposeEffect(e) }
}

func effectScope(fn func()) func() {
	e := &node{kind: scopeNode, flags: mutable}
	prevSub := adopt(e)
	fn()
	activeSub = prevSub
	return func() { disposeScope(e) }
}

// adopt makes child the active subscriber, links it to the previous one and returns that.
func adopt(child *node) *node {
	parent := activeSub
	activeSub = child
	if parent != nil {
		connect(child, parent, 0)
		parent.flags |= hasChildEffect
	}
	return parent
}

func startBatch() { batchDepth++ }

func endBatch() {
	batchDepth--
	if batchDepth == 0 {
		flush()
	}
}

func unlink(l *link, sub *node) *link {
	dep, prevDep, nextDep, nextSub, prevSub := l.dep, l.prevDep, l.nextDep, l.nextSub, l.prevSub
	if nextDep != nil {
		nextDep.prevDep = prevDep
	} else {
		sub.depsTail = prevDep
	}
	if prevDep != nil {
		prevDep.nextDep = nextDep
	} else {
		sub.deps = nextDep
	}
	if nextSub != nil {
		nextSub.prevSub = prevSub
	} else {
		dep.subsTail = prevSub
	}
	if prevSub != nil {
		prevSub.nextSub = nextSub
	} else {
		dep.subs = nextSub
		if nextSub == nil {
			unwatched(dep)
		}
	}
	return nextDep
}

func unwatched(n *node) {
	switch n.kind {
	case computedNode:
		if n.depsTail != nil {
			n.flags = mutable | dirty
			disposeAllDepsInReverse(n)
		}
	case signalNode:
		// Nothing to do for signals.
	case effectNode:
		disposeEffect(n)
	case scopeNode:
		disposeScope(n)
	}
}

func update(n *node) bool {
	switch n.kind {
	case computedNode:
		return updateComputed(n)
	case signalNode:
		return updateSignal(n)
	default:
		n.flags = mutable
		return true
	}
}

func checkDirty(l *link, sub *node) bool {
	var links *stack
	checkDepth := 0
	isDirty := false

top:
	for {
		dep := l.dep
		flags := dep.flags

		if sub.flags&dirty != 0 {
			isDirty = true
		} else if flags&(mutable|dirty) == mutable|dirty {
			subs := dep.subs
			if update(dep) {
				if subs.nextSub != nil {
					shallowPropagate(subs)
				}
				isDirty = true
			}
		} else if flags&(mutable|pending) == mutable|pending {
			links = &stack{l, links}
			l = dep.deps
			sub = dep
			checkDepth++
			continue
		}

		if !isDirty && l.nextDep != nil {
			l = l.nextDep
			continue
		}

		for checkDepth > 0 {
			checkDepth--
			l = links.value
			links = links.prev
			if isDirty {
				subs := sub.subs
				if update(sub) {
					if subs.nextSub != nil {
						shallowPropagate(subs)
					}
					sub = l.sub
					continue
				}
				isDirty = false
			} else {
				sub.flags &^= pending
			}
			sub = l.sub
			if l.nextDep != nil {
				l = l.nextDep
				continue top
			}
		}

		return isDirty && sub.flags != 0
	}
}

// disposeChildEffects is the dispose-children-first walk that updateComputed and run share.
func disposeChildEffects(n *node) {
	l := n.depsTail
	for l != nil {
		prev := l.prevDep
		if l.dep.kind == effectNode || l.dep.kind == scopeNode {
			unlink(l, n)
		}
		l = prev
	}
}

func updateComputed(c *node) bool {
	if c.flags&hasChildEffect != 0 {
		disposeChildEffects(c)
	}
	c.depsTail = nil
	c.flags = mutable | recursedCheck
	prevSub := activeSub
	activeSub = c
	cycle++
	oldValue := c.value
	c.value = c.getter()
	activeSub = prevSub
	c.flags &^= recursedCheck
	changed := oldValue != c.value
	purgeDeps(c)
	return changed
}

func updateSignal(s *node) bool {
	s.flags = mutable
	oldValue := s.value
	s.value = s.pending
	return oldValue != s.value
}

func runEffect(e *node) {
	flags := e.flags
	if flags&dirty != 0 || flags&pending != 0 && checkDirty(e.deps, e) {
		if flags&hasChildEffect != 0 {
			disposeChildEffects(e)
		}
		if e.cleanup != nil {
			runCleanup(e)
			if e.flags == 0 {
				return
			}
		}
		e.depsTail = nil
		e.flags = watching | recursedCheck
		prevSub := activeSub
		activeSub = e
		cycle++
		runDepth++
		e.cleanup = e.fn()
		runDepth--
		activeSub = prevSub
		e.flags &^= recursedCheck
		purgeDeps(e)
	} else if e.deps != nil {
		e.flags = watching | flags&hasChildEffect
	}
}

func flush() {
	for notifyIndex < queuedLength {
		e := queued[notifyIndex]
		queued[notifyIndex] = nil
		notifyIndex++
		runEffect(e)
	}
	notifyIndex = 0
	queuedLength = 0
}

func readComputed(c *node) int32 {
	flags := c.flags
	if flags&dirty != 0 || flags&pending != 0 && checkDirty(c.deps, c) {
		if updateComputed(c) {
			shallowPropagate(c.subs)
		}
	} else if flags&pending != 0 {
		c.flags = flags &^ pending
	} else if flags == 0 {
		c.flags = mutable | recursedCheck
		prevSub := activeSub
		activeSub = c
		c.value = c.getter()
		activeSub = prevSub
		c.flags &^= recursedCheck
	}
	if activeSub != nil {
		connect(c, activeSub, cycle)
	}
	return c.value
}

func readSignal(s *node) int32 {
	if s.flags&dirty != 0 && updateSignal(s) {
		shallowPropagate(s.subs)
	}
	if activeSub != nil {
		connect(s, activeSub, cycle)
	}
	return s.value
}

func writeSignal(s *node, value int32) {
	if s.pending != value {
		s.pending = value
		s.flags = mutable | dirty
		if s.subs != nil {
			propagate(s.subs, runDepth != 0)
			if batchDepth == 0 {
				flush()
			}
		}
	}
}

func runCleanup(e *node) {
	cleanup := e.cleanup
	e.cleanup = nil
	prevSub := activeSub
	activeSub = nil
	cleanup()
	activeSub = prevSub
}

func disposeEffect(e *node) {
	disposeScope(e)
	if e.cleanup != nil {
		runCleanup(e)
	}
}

func disposeScope(n *node) {
	n.flags = 0
	disposeAllDepsInReverse(n)
	if n.subs != nil {
		unlink(n.subs, n.subs.sub)
	}
}

func disposeAllDepsInReverse(sub *node) {
	l := sub.depsTail
	for l != nil {
		prev := l.prevDep
		unlink(l, sub)
		l = prev
	}
}

func purgeDeps(sub *node) {
	dep := sub.deps
	if sub.depsTail != nil {
		dep = sub.depsTail.nextDep
	}
	for dep != nil {
		dep = unlink(dep, sub)
	}
}
