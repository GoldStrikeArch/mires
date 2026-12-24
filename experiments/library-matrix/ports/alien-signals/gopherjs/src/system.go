package main

// alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code. They stay in
// functions of their own because GopherJS compiles every function that may call a func value into
// a resumable (slower) form. `unlink` and `checkDirty` are in signals.go for that reason.

type nodeKind uint8

const (
	signalNode nodeKind = iota
	computedNode
	effectNode
	scopeNode
)

// node is the four node shapes of `index.ts` in one struct; fields of other kinds stay unused.
type node struct {
	kind     nodeKind
	flags    int
	deps     *link
	depsTail *link
	subs     *link
	subsTail *link
	value    int32 // `currentValue` of a signal, `value` of a computed
	pending  int32
	getter   func() int32
	fn       func() func()
	cleanup  func()
}

type link struct {
	version int
	dep     *node
	sub     *node
	prevSub *link
	nextSub *link
	prevDep *link
	nextDep *link
}

// stack is a cell of the explicit stacks of `propagate` and `checkDirty`.
type stack struct {
	value *link
	prev  *stack
}

const (
	mutable        = 1
	watching       = 2
	recursedCheck  = 4
	recursed       = 8
	dirty          = 16
	pending        = 32
	hasChildEffect = 64
)

// The module state of `index.ts`.
var (
	cycle        int
	runDepth     int
	batchDepth   int
	notifyIndex  int
	queuedLength int
	activeSub    *node
	queued       []*node
)

func reset() {
	cycle, runDepth, batchDepth, notifyIndex, queuedLength = 0, 0, 0, 0, 0
	activeSub = nil
	queued = nil
}

func notify(effect *node) {
	insertIndex := queuedLength
	firstInsertedIndex := insertIndex
	for {
		if insertIndex == len(queued) {
			queued = append(queued, effect)
		} else {
			queued[insertIndex] = effect
		}
		insertIndex++
		effect.flags &^= watching
		if effect.subs == nil {
			break
		}
		effect = effect.subs.sub
		if effect.flags&watching == 0 {
			break
		}
	}
	queuedLength = insertIndex
	insertIndex--
	for firstInsertedIndex < insertIndex {
		left := queued[firstInsertedIndex]
		queued[firstInsertedIndex] = queued[insertIndex]
		queued[insertIndex] = left
		firstInsertedIndex++
		insertIndex--
	}
}

func connect(dep, sub *node, version int) {
	prevDep := sub.depsTail
	if prevDep != nil && prevDep.dep == dep {
		return
	}
	nextDep := sub.deps
	if prevDep != nil {
		nextDep = prevDep.nextDep
	}
	if nextDep != nil && nextDep.dep == dep {
		nextDep.version = version
		sub.depsTail = nextDep
		return
	}
	prevSub := dep.subsTail
	if prevSub != nil && prevSub.version == version && prevSub.sub == sub {
		return
	}
	newLink := &link{version: version, dep: dep, sub: sub, prevDep: prevDep, nextDep: nextDep, prevSub: prevSub}
	sub.depsTail = newLink
	dep.subsTail = newLink
	if nextDep != nil {
		nextDep.prevDep = newLink
	}
	if prevDep != nil {
		prevDep.nextDep = newLink
	} else {
		sub.deps = newLink
	}
	if prevSub != nil {
		prevSub.nextSub = newLink
	} else {
		dep.subs = newLink
	}
}

func propagate(l *link, innerWrite bool) {
	next := l.nextSub
	var pendingLinks *stack

top:
	for {
		sub := l.sub
		flags := sub.flags

		if flags&(recursedCheck|recursed|dirty|pending) == 0 {
			sub.flags = flags | pending
			if innerWrite {
				sub.flags |= recursed
			}
		} else if flags&(recursedCheck|recursed) == 0 {
			flags = 0
		} else if flags&recursedCheck == 0 {
			sub.flags = flags&^recursed | pending
		} else if flags&(dirty|pending) == 0 && isValidLink(l, sub) {
			sub.flags = flags | recursed | pending
			flags &= mutable
		} else {
			flags = 0
		}

		if flags&watching != 0 {
			notify(sub)
		}

		if flags&mutable != 0 && sub.subs != nil {
			l = sub.subs
			if l.nextSub != nil {
				pendingLinks = &stack{next, pendingLinks}
				next = l.nextSub
			}
			continue
		}

		if next != nil {
			l = next
			next = l.nextSub
			continue
		}

		for pendingLinks != nil {
			l = pendingLinks.value
			pendingLinks = pendingLinks.prev
			if l != nil {
				next = l.nextSub
				continue top
			}
		}

		return
	}
}

func shallowPropagate(l *link) {
	for l != nil {
		sub := l.sub
		flags := sub.flags
		if flags&(pending|dirty) == pending {
			sub.flags = flags | dirty
			if flags&(watching|recursedCheck) == watching {
				notify(sub)
			}
		}
		l = l.nextSub
	}
}

func isValidLink(checkLink *link, sub *node) bool {
	for l := sub.depsTail; l != nil; l = l.prevDep {
		if l == checkLink {
			return true
		}
	}
	return false
}
