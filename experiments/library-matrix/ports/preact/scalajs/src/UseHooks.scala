// The functions of preact/hooks. Hooks are called in the same order in every render, so each finds the
// state it created, with its types.
package preact

def useReducer[S, A](reduce: (S, A) => S, initialState: S): (S, A => Unit) =
  val component = CurrentHooks.component
  val hook = CurrentHooks.next(ReducerHook(component, reduce, initialState)).asInstanceOf[ReducerHook[S, A]]
  CurrentHooks.hooks.hasState = true
  hook.reduce = reduce
  (hook.value, hook.dispatch)

def useState[S](initialState: S): (S, (S => S) => Unit) =
  useReducer((state, update: S => S) => update(state), initialState)

private def useEffectHook(isPassive: Boolean, deps: Seq[Any], run: () => Option[Cleanup]): Option[EffectHook] =
  val hook = CurrentHooks.next(EffectHook(isPassive)).asInstanceOf[EffectHook]
  Option.unless(hook.deps.contains(deps)):
    hook.update(deps, run)
    hook

def useEffect(deps: Any*)(run: => Option[Cleanup]): Unit =
  CurrentHooks.hooks.pendingEffects ++= useEffectHook(isPassive = true, deps, () => run)

def useLayoutEffect(deps: Any*)(run: => Option[Cleanup]): Unit =
  CurrentHooks.component.renderCallbacks ++= useEffectHook(isPassive = false, deps, () => run)

def useMemo[A](deps: Any*)(compute: => A): A =
  CurrentHooks.next(MemoHook[A]()).asInstanceOf[MemoHook[A]].get(deps, compute)

def useCallback[A](deps: Any*)(callback: A): A = useMemo(deps*)(callback)

def useRef[A](initialValue: A): RefObject[A] = useMemo()(RefObject(initialValue))

def useContext[A](context: Context[A]): A =
  val component = CurrentHooks.component
  val hook = CurrentHooks.next(ContextHook()).asInstanceOf[ContextHook]
  context.providerIn(component.context) match
    case None => context.default
    case Some(provider) =>
      if !hook.isSubscribed then
        hook.isSubscribed = true
        provider.subscribe(component)
      provider.props.value
