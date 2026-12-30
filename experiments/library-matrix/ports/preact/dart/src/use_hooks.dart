/// The functions of preact/hooks.
library;

import 'context.dart';
import 'hooks.dart';
import 'vnode.dart';

(S, void Function(A)) useReducer<S, A>(S Function(S state, A action) reduce, S initialState) {
  final component = CurrentHooks.component;
  final hook = CurrentHooks.next(() => ReducerHook<S, A>(component, reduce, initialState));
  CurrentHooks.hooks.hasState = true;
  hook.reduce = reduce;
  return (hook.value, hook.dispatch);
}

(S, void Function(S Function(S))) useState<S>(S initialState) =>
    useReducer((state, update) => update(state), initialState);

EffectHook? _useEffectHook(Cleanup? Function() run, Deps deps, {required bool isPassive}) {
  final hook = CurrentHooks.next(() => EffectHook(isPassive: isPassive));
  if (sameDeps(hook.deps, deps)) return null;
  return hook
    ..run = run
    ..pendingDeps = deps;
}

void useEffect(Cleanup? Function() run, Deps deps) {
  if (_useEffectHook(run, deps, isPassive: true) case final hook?)
    CurrentHooks.hooks.pendingEffects.add(hook);
}

void useLayoutEffect(Cleanup? Function() run, Deps deps) {
  if (_useEffectHook(run, deps, isPassive: false) case final hook?)
    CurrentHooks.component.renderCallbacks.add(hook);
}

T useMemo<T>(T Function() compute, Deps deps) {
  final hook = CurrentHooks.next(MemoHook<T>.new);
  if (hook.memo case (final old, final value) when sameDeps(old, deps)) return value;
  final value = compute();
  hook.memo = (deps, value);
  return value;
}

T useCallback<T extends Function>(T callback, Deps deps) => useMemo(() => callback, deps);

RefObject<T> useRef<T>(T initialValue) => useMemo(() => RefObject(initialValue), const []);

T useContext<T>(Context<T> context) {
  final component = CurrentHooks.component;
  final hook = CurrentHooks.next(ContextHook.new);
  final provider = context.providerIn(component.context);
  if (provider == null) return context.defaultValue;
  if (!hook.isSubscribed) {
    hook.isSubscribed = true;
    provider.subscribe(component);
  }
  return provider.props.value;
}
