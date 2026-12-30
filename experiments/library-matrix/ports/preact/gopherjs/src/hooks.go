package main

import (
	"errors"
	"slices"
)

// The state of preact/hooks, and its side of the renderer's options.

type hook interface{ isHook() }

type (
	reducerHook[S comparable, A any] struct {
		component component
		reduce    func(state S, action A) S
		value     S
		next      *S
	}

	// A stateHook is a *reducerHook of any type.
	stateHook interface {
		applyNext()
		isUpdated() bool
		isChanged() bool
	}

	effectHook struct {
		isPassive         bool
		run               func() (cleanup, error)
		cleanup           cleanup
		deps, pendingDeps []any

		// survivor is the mounted component that gets the errors of a passive cleanup after the unmount.
		survivor component
	}

	memoHook[T any] struct {
		deps  []any
		value T
	}

	contextHook struct{ isSubscribed bool }
)

func (*reducerHook[S, A]) isHook()           {}
func (*effectHook) isHook()                  {}
func (*effectHook) isRenderCallback()        {}
func (*memoHook[T]) isHook()                 {}
func (*contextHook) isHook()                 {}
func (h *reducerHook[S, A]) isUpdated() bool { return h.next != nil }
func (h *reducerHook[S, A]) isChanged() bool { return h.next != nil && *h.next != h.value }

func (h *reducerHook[S, A]) applyNext() {
	if h.next != nil {
		h.value, h.next = *h.next, nil
	}
}

func (h *reducerHook[S, A]) dispatch(action A) {
	current := h.value
	if h.next != nil {
		current = *h.next
	}
	if next := h.reduce(current, action); next != current {
		h.next = &next
		h.component.touch()
	}
}

func (h *effectHook) cleanUp() error {
	cleanup := h.cleanup
	h.cleanup = nil
	if cleanup == nil {
		return nil
	}
	return cleanup()
}

func (h *effectHook) invoke() (err error) {
	h.cleanup, err = h.run()
	return err
}

func runAll(effects []*effectHook) error {
	for _, effect := range effects {
		if err := effect.cleanUp(); err != nil {
			return err
		}
	}
	for _, effect := range effects {
		if err := effect.invoke(); err != nil {
			return err
		}
	}
	return nil
}

type hooks struct {
	list           []hook
	pendingEffects []*effectHook
	hasState       bool
}

// allowsUpdate: batched updates can restore the original value, and then need no render.
func (h *hooks) allowsUpdate(hasNewProps bool) bool {
	isUpdated, isChanged := false, hasNewProps
	for _, hook := range h.list {
		if state, ok := hook.(stateHook); ok && state.isUpdated() {
			isUpdated = true
			isChanged = isChanged || state.isChanged()
		}
	}
	return !isUpdated || isChanged
}

var (
	currentComponent  component
	currentIndex      int
	afterPaintEffects []component
	unmountCleanups   []*effectHook
)

func installHooks() {
	options.flushEffects = func() error { return flushUnmountCleanups(false) }
	options.beforeRender = beforeRender
	options.diffed = afterDiff
	options.commit = func(_ *vnode, components []component) {
		for _, component := range components {
			runLayoutEffects(component.core())
		}
	}
	options.unmount = beforeUnmount
}

// nextHook returns the next hook of the component; the first render creates it. Hooks are called in
// the same order in every render, so each finds the state it created.
func nextHook[H hook](create func() H) H {
	if currentComponent == nil {
		panic(errors.New("hooks are called while rendering"))
	}
	hooks := currentHooks()
	if currentIndex == len(hooks.list) {
		hooks.list = append(hooks.list, create())
	}
	currentIndex++
	return hooks.list[currentIndex-1].(H)
}

func currentHooks() *hooks {
	core := currentComponent.core()
	if core.hooks == nil {
		core.hooks = &hooks{}
	}
	return core.hooks
}

func beforeRender(vnode *vnode) error {
	component := vnode.component
	core := component.core()
	if hooks := core.hooks; hooks != nil {
		if currentComponent == component {
			core.renderCallbacks = nil
		} else if err := runAll(hooks.pendingEffects); err != nil {
			return err
		}
		hooks.pendingEffects = nil
		for _, hook := range hooks.list {
			switch hook := hook.(type) {
			case stateHook:
				hook.applyNext()
			case *effectHook:
				hook.pendingDeps = nil
			}
		}
	}
	// Set last: an effect run above can render another root.
	currentComponent, currentIndex = component, 0
	return nil
}

func afterDiff(vnode *vnode) {
	if component := vnode.component; component != nil && component.core().hooks != nil {
		hooks := component.core().hooks
		if len(hooks.pendingEffects) > 0 {
			afterPaintEffects = append(afterPaintEffects, component)
			afterPaint(len(afterPaintEffects))
		}
		for _, hook := range hooks.list {
			if effect, ok := hook.(*effectHook); ok && effect.pendingDeps != nil {
				effect.deps = effect.pendingDeps
			}
		}
	}
	currentComponent = nil
}

func runLayoutEffects(core *instance) {
	var effects []*effectHook
	var calls []renderCallback
	for _, callback := range core.renderCallbacks {
		if effect, ok := callback.(*effectHook); ok {
			effects = append(effects, effect)
		} else {
			calls = append(calls, callback)
		}
	}
	if err := runAll(effects); err != nil {
		// Only this component skips its other effects; the commit hands the error to its boundary.
		calls = []renderCallback{call(func() error { return err })}
	}
	core.renderCallbacks = calls
}

func beforeUnmount(vnode *vnode) error {
	if vnode.component == nil || vnode.component.core().hooks == nil {
		return nil
	}
	core := vnode.component.core()
	var failure error
	for _, hook := range core.hooks.list {
		effect, ok := hook.(*effectHook)
		if !ok {
			continue
		}
		if effect.isPassive && effect.cleanup != nil {
			effect.survivor = mountedAbove(vnode)
			unmountCleanups = append(unmountCleanups, effect)
			afterPaint(len(unmountCleanups))
		} else if err := effect.cleanUp(); err != nil {
			failure = err
		}
	}
	core.hooks = nil
	if failure != nil {
		return options.catchError(failure, core.vnode.parent)
	}
	return nil
}

func mountedAbove(vnode *vnode) component {
	for parent := vnode.parent; parent != nil; parent = parent.parent {
		if parent.component != nil && parent.component.core().parentDOM != nil {
			return parent.component
		}
	}
	return nil
}

// flushUnmountCleanups reports errors to the surviving component above in the paint flush. The render
// queue keeps them for that flush.
func flushUnmountCleanups(isPaint bool) error {
	var deferred []*effectHook
	for len(unmountCleanups) > 0 {
		effect := unmountCleanups[0]
		unmountCleanups = unmountCleanups[1:]
		err := effect.cleanUp()
		if err == nil {
			continue
		}
		if !isPaint {
			effect.cleanup = func() error { return err }
			deferred = append(deferred, effect)
			continue
		}
		var parent *vnode
		if effect.survivor != nil {
			parent = effect.survivor.core().vnode
		}
		if err := options.catchError(err, parent); err != nil {
			return err
		}
	}
	unmountCleanups = deferred
	return nil
}

func flushAfterPaintEffects() error {
	for {
		if err := flushUnmountCleanups(true); err != nil {
			return err
		}
		for len(afterPaintEffects) > 0 {
			core := afterPaintEffects[0].core()
			afterPaintEffects = afterPaintEffects[1:]
			hooks := core.hooks
			if core.parentDOM == nil || hooks == nil {
				continue
			}
			err := runAll(hooks.pendingEffects)
			hooks.pendingEffects = nil
			if err == nil {
				continue
			}
			if err := options.catchError(err, core.vnode.parent); err != nil {
				return err
			}
		}
		if len(unmountCleanups) == 0 {
			return nil
		}
	}
}

func afterPaint(queueLength int) {
	if queueLength == 1 {
		options.requestAnimationFrame(flushAfterPaintEffects)
	}
}

func sameDeps(a, b []any) bool { return a != nil && slices.Equal(a, b) }
