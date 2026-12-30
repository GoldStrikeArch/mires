package main

// The functions of preact/hooks.

func useReducer[S comparable, A any](reduce func(state S, action A) S, initial S) (S, func(action A)) {
	component := currentComponent
	hook := nextHook(func() *reducerHook[S, A] {
		return &reducerHook[S, A]{component: component, value: initial}
	})
	currentHooks().hasState = true
	hook.reduce = reduce
	return hook.value, hook.dispatch
}

func useState[S comparable](initial S) (S, func(update func(state S) S)) {
	return useReducer(func(state S, update func(S) S) S { return update(state) }, initial)
}

func useEffectHook(isPassive bool, deps []any, run func() (cleanup, error)) *effectHook {
	hook := nextHook(func() *effectHook { return &effectHook{isPassive: isPassive} })
	if sameDeps(hook.deps, deps) {
		return nil
	}
	hook.run, hook.pendingDeps = run, deps
	return hook
}

func useEffect(run func() (cleanup, error), deps ...any) {
	if hook := useEffectHook(true, deps, run); hook != nil {
		hooks := currentHooks()
		hooks.pendingEffects = append(hooks.pendingEffects, hook)
	}
}

func useLayoutEffect(run func() (cleanup, error), deps ...any) {
	if hook := useEffectHook(false, deps, run); hook != nil {
		core := currentComponent.core()
		core.renderCallbacks = append(core.renderCallbacks, hook)
	}
}

func useMemo[T any](compute func() T, deps ...any) T {
	hook := nextHook(func() *memoHook[T] { return &memoHook[T]{} })
	if deps == nil {
		deps = []any{}
	}
	if !sameDeps(hook.deps, deps) {
		hook.value, hook.deps = compute(), deps
	}
	return hook.value
}

func useCallback[T any](callback T, deps ...any) T {
	return useMemo(func() T { return callback }, deps...)
}

func useRef() *objectRef {
	return useMemo(func() *objectRef { return &objectRef{} })
}

func useContext[T comparable](context *context[T]) T {
	component := currentComponent
	hook := nextHook(func() *contextHook { return &contextHook{} })
	provider, ok := component.core().context[context].(*contextProvider[T])
	if !ok {
		return context.fallback
	}
	if !hook.isSubscribed {
		hook.isSubscribed = true
		provider.subscribe(component)
	}
	return provider.props.value
}
