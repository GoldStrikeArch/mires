import { options as _options } from './index.mjs';

const ObjectIs = Object.is;

let currentIndex;

let currentComponent;

let currentHook = 0;

let afterPaintEffects = [];

let unmountCleanups = [];

const options = (_options);

let oldBeforeRender = options._render;
let oldAfterDiff = options.diffed;
let oldCommit = options._commit;
let oldBeforeUnmount = options.unmount;

const RAF_TIMEOUT = 35;
let prevRaf;

options._flushEffects = flushUnmountCleanups;

options._render = vnode => {
	if (oldBeforeRender) oldBeforeRender(vnode);

	const component = vnode._component;
	const hooks = component.__hooks;
	if (hooks) {
		if (currentComponent == component) {
			component._renderCallbacks = [];
		} else {
			hooks._pendingEffects.some(invokeCleanup);
			hooks._pendingEffects.some(invokeEffect);
		}
		hooks._pendingEffects = [];

		hooks._list.some(hookItem => {
			if (hookItem._nextValue) {
				hookItem._value = hookItem._nextValue;
			}
			hookItem._pendingArgs = hookItem._nextValue = undefined;
		});
	}

	currentComponent = component;
	currentIndex = 0;
};

options.diffed = vnode => {
	if (oldAfterDiff) oldAfterDiff(vnode);

	const c = vnode._component;
	if (c && c.__hooks) {
		if (c.__hooks._pendingEffects.length) afterPaint(afterPaintEffects.push(c));
		c.__hooks._list.some(hookItem => {
			if (hookItem._pendingArgs) hookItem._args = hookItem._pendingArgs;
		});
	}
	currentComponent = null;
};

options._commit = (vnode, commitQueue) => {
	commitQueue.some(component => {
		try {
			component._renderCallbacks.some(invokeCleanup);
			component._renderCallbacks = component._renderCallbacks.filter(cb =>
				cb._value ? invokeEffect(cb) : true
			);
		} catch (e) {
			component._renderCallbacks = [
				() => {
					throw e;
				}
			];
		}
	});

	if (oldCommit) oldCommit(vnode, commitQueue);
};

options.unmount = vnode => {
	if (oldBeforeUnmount) oldBeforeUnmount(vnode);

	const c = vnode._component;
	if (c && c.__hooks) {
		let hasErrored, errorParent;
		c.__hooks._list.some(s => {
			try {
				if (s._passive && s._cleanup) {
					if (errorParent === undefined) {
						errorParent = vnode._parent;
						while (
							errorParent &&
							!(errorParent._component && errorParent._component._parentDom)
						) {
							errorParent = errorParent._parent;
						}
						errorParent = errorParent && errorParent._component;
					}
					s._passive = errorParent;
					afterPaint(unmountCleanups.push(s));
				} else {
					invokeCleanup(s);
				}
			} catch (e) {
				hasErrored = e;
			}
		});
		c.__hooks = undefined;
		if (hasErrored) options._catchError(hasErrored, c._vnode);
	}
};

function getHookState(type) {
	const index = currentIndex++;
	if (options._hook) {
		options._hook(currentComponent, index, currentHook || type);
	}
	currentHook = 0;

	const hooks =
		currentComponent.__hooks ||
		(currentComponent.__hooks = {
			_list: [],
			_pendingEffects: []
		});

	return hooks._list[index] || (hooks._list[index] = {});
}

export function useState(initialState) {
	currentHook = 1;
	return useReducer(invokeOrReturn, initialState);
}

export function useReducer(reducer, initialState, init) {
	const hookState = getHookState(2);
	hookState._reducer = reducer;
	if (!hookState._component) {
		hookState._value = [
			!init ? invokeOrReturn(undefined, initialState) : init(initialState),

			action => {
				const currentValue = (hookState._nextValue || hookState._value)[0];
				const nextValue = hookState._reducer(currentValue, action);

				if (!ObjectIs(currentValue, nextValue)) {
					hookState._nextValue = [nextValue, hookState._value[1]];
					hookState._component.setState({});
				}
			}
		];

		hookState._component = currentComponent;

		if (!currentComponent._hasScuFromHooks) {
			currentComponent._hasScuFromHooks = true;
			const prevScu = currentComponent.shouldComponentUpdate;
			currentComponent.shouldComponentUpdate = createHookScu(prevScu);
		}
	}

	return hookState._value;
}

function createHookScu(prevScu) {
	return function (p, s, c) {
		const hooks = this.__hooks;
		if (!hooks) return true;

		let updatedHook = false;
		let shouldUpdate = this.props != p;
		hooks._list.some(hookItem => {
			if (hookItem._nextValue) {
				updatedHook = true;
				if (!ObjectIs(hookItem._value[0], hookItem._nextValue[0])) {
					shouldUpdate = true;
				}
			}
		});

		if (prevScu) {
			const result = prevScu.call(this, p, s, c);
			return updatedHook ? result || shouldUpdate : result;
		}

		return !updatedHook || shouldUpdate;
	};
}

export function useEffect(callback, args) {
	const state = getHookState(3);
	if (!options._skipEffects && argsChanged(state._args, args)) {
		state._passive = true;
		state._value = callback;
		state._pendingArgs = args;

		currentComponent.__hooks._pendingEffects.push(state);
	}
}

export function useLayoutEffect(callback, args) {
	const state = getHookState(4);
	if (!options._skipEffects && argsChanged(state._args, args)) {
		state._passive = false;
		state._value = callback;
		state._pendingArgs = args;

		currentComponent._renderCallbacks.push(state);
	}
}

export function useRef(initialValue) {
	currentHook = 5;
	return useMemo(() => ({ current: initialValue }), []);
}

export function useMemo(factory, args) {
	const state = getHookState(7);
	if (argsChanged(state._args, args)) {
		state._value = factory();
		state._args = args;
	}

	return state._value;
}

export function useCallback(callback, args) {
	currentHook = 8;
	return useMemo(() => callback, args);
}

export function useContext(context) {
	const provider = currentComponent.context[context._id];
	const state = getHookState(9);
	state._context = context;
	if (!provider) return context._defaultValue;
	if (state._value == null) {
		state._value = true;
		provider.sub(currentComponent);
	}
	return provider.props.value;
}

function flushUnmountCleanups(isPaint) {
	let state,
		deferred = [];
	while ((state = unmountCleanups.shift())) {
		try {
			invokeCleanup(state);
		} catch (e) {
			if (isPaint) {
				state = (state._passive);
				options._catchError(e, { _parent: state && state._vnode });
			} else {
				state._cleanup = () => {
					throw e;
				};
				deferred.push(state);
			}
		}
	}
	unmountCleanups = deferred;
}

function flushAfterPaintEffects() {
	let component;
	do {
		flushUnmountCleanups(1);

		while ((component = afterPaintEffects.shift())) {
			const hooks = component.__hooks;
			if (!component._parentDom || !hooks) continue;
			try {
				hooks._pendingEffects.some(invokeCleanup);
				hooks._pendingEffects.some(invokeEffect);
				hooks._pendingEffects = [];
			} catch (e) {
				hooks._pendingEffects = [];
				options._catchError(e, component._vnode);
			}
		}
	} while (unmountCleanups.length);
}

let HAS_RAF = typeof requestAnimationFrame == 'function';

function afterNextFrame(callback) {
	const done = () => {
		clearTimeout(timeout);
		if (HAS_RAF) cancelAnimationFrame(raf);
		setTimeout(callback);
	};
	const timeout = setTimeout(done, RAF_TIMEOUT);
	var raf = HAS_RAF && requestAnimationFrame(done);
}

function afterPaint(newQueueLength) {
	if (newQueueLength == 1 || prevRaf != options.requestAnimationFrame) {
		prevRaf = options.requestAnimationFrame;
		(prevRaf || afterNextFrame)(flushAfterPaintEffects);
	}
}

function invokeCleanup(hook) {
	let cleanup = hook._cleanup;
	if (typeof cleanup == 'function') {
		hook._cleanup = undefined;
		cleanup();
	}
}

function invokeEffect(hook) {
	hook._cleanup = hook._value();
}

function argsChanged(oldArgs, newArgs) {
	return (
		!oldArgs ||
		oldArgs.length != newArgs.length ||
		newArgs.some((arg, index) => !ObjectIs(arg, oldArgs[index]))
	);
}

function invokeOrReturn(arg, f) {
	return typeof f == 'function' ? f(arg) : f;
}
