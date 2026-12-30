// preact/hooks
open Vnode

let currentIndex = ref(0)
let currentComponent: ref<option<component>> = ref(None)
let afterPaintEffects: array<component> = []
let unmountCleanups: ref<array<effect>> = ref([])
let prevRaf = ref(None)

let invokeCleanup = effect =>
  switch effect.cleanup {
  | Some(cleanup) =>
    effect.cleanup = None
    cleanup()
  | None => ()
  }

let invokeEffect = effect => effect.cleanup = effect.run()

// The paint flush reports errors to the surviving component above. The render queue keeps them for
// that flush.
let flushUnmountCleanups = (~isPaint) => {
  let deferred = []
  let rec flush = () =>
    switch unmountCleanups.contents->Array.shift {
    | Some(effect) =>
      try invokeCleanup(effect) catch {
      | error =>
        if isPaint {
          let parent = switch effect.phase {
          | Unmounted(Some({vnode})) => vnode
          | _ => None
          }
          options.catchError(error, parent)
        } else {
          effect.cleanup = Some(() => throw(error))
          deferred->Array.push(effect)
        }
      }
      flush()
    | None => ()
    }
  flush()
  unmountCleanups := deferred
}

let rec flushAfterPaintEffects = () => {
  flushUnmountCleanups(~isPaint=true)
  let rec flush = () =>
    switch afterPaintEffects->Array.shift {
    | Some({parentDom: Some(_), hooks: Some(hooks)} as component) =>
      let effects = hooks.pendingEffects
      try {
        effects->Array.forEach(invokeCleanup)
        effects->Array.forEach(invokeEffect)
        hooks.pendingEffects = []
      } catch {
      | error =>
        hooks.pendingEffects = []
        options.catchError(error, component.vnode->Option.flatMap(vnode => vnode.parent))
      }
      flush()
    | Some(_) => flush()
    | None => ()
    }
  flush()
  if unmountCleanups.contents->Array.length > 0 {
    flushAfterPaintEffects()
  }
}

let afterPaint = queueLength =>
  if queueLength === 1 || prevRaf.contents !== Some(options.requestAnimationFrame) {
    prevRaf := Some(options.requestAnimationFrame)
    options.requestAnimationFrame(flushAfterPaintEffects)
  }

let isCurrent = component => currentComponent.contents === Some(component)

options.flushEffects = Some(() => flushUnmountCleanups(~isPaint=false))

options.render = Some(
  vnode => {
    switch vnode.component {
    | Some({hooks: Some(hooks)} as component) =>
      if isCurrent(component) {
        component.renderCallbacks = []
      } else {
        hooks.pendingEffects->Array.forEach(invokeCleanup)
        hooks.pendingEffects->Array.forEach(invokeEffect)
      }
      hooks.pendingEffects = []
      hooks.list->Array.forEach(hook =>
        switch hook {
        | Reducer({applyNext}) => applyNext()
        | Effect(effect) => effect.pendingArgs = None
        | Memo(_) | Context(_) => ()
        }
      )
    | _ => ()
    }
    // Set last: an effect flushed above can render another root.
    currentComponent := vnode.component
    currentIndex := 0
  },
)

options.diffed = Some(
  vnode => {
    switch vnode.component {
    | Some({hooks: Some(hooks)} as component) =>
      if hooks.pendingEffects->Array.length > 0 {
        afterPaintEffects->Array.push(component)
        afterPaint(afterPaintEffects->Array.length)
      }
      hooks.list->Array.forEach(hook =>
        switch hook {
        | Effect({pendingArgs: Some(_) as args} as effect) => effect.args = args
        | _ => ()
        }
      )
    | _ => ()
    }
    currentComponent := None
  },
)

options.commit = Some(
  (_, commitQueue) =>
    commitQueue->Array.forEach(component =>
      try {
        component.renderCallbacks->Array.forEach(callback =>
          switch callback {
          | LayoutEffect(effect) => invokeCleanup(effect)
          | Call(_) => ()
          }
        )
        component.renderCallbacks = component.renderCallbacks->Array.filter(callback =>
          switch callback {
          | LayoutEffect(effect) =>
            invokeEffect(effect)
            false
          | Call(_) => true
          }
        )
      } catch {
      // Only this component skips its other effects; commitRoot rethrows to its boundary.
      | error => component.renderCallbacks = [Call(() => throw(error))]
      }
    ),
)

// The closest mounted component that errors of a deferred cleanup go to.
let rec survivingParent = parent =>
  switch parent {
  | Some({component: Some({parentDom: Some(_)} as component)}) => Some(component)
  | Some({parent}) => survivingParent(parent)
  | None => None
  }

options.unmount = Some(
  vnode =>
    switch vnode.component {
    | Some({hooks: Some(hooks)} as component) =>
      let failure = ref(None)
      hooks.list->Array.forEach(hook =>
        switch hook {
        | Effect({phase: Passive, cleanup: Some(_)} as effect) =>
          effect.phase = Unmounted(survivingParent(vnode.parent))
          unmountCleanups.contents->Array.push(effect)
          afterPaint(unmountCleanups.contents->Array.length)
        | Effect(effect) =>
          try invokeCleanup(effect) catch {
          | error => failure := Some(error)
          }
        | _ => ()
        }
      )
      component.hooks = None
      switch failure.contents {
      | Some(error) => options.catchError(error, component.vnode->Option.flatMap(vnode => vnode.parent))
      | None => ()
      }
    | _ => ()
    },
)

exception OutsideRender
exception HookOrderChanged

let getComponent = () =>
  switch currentComponent.contents {
  | Some(component) => component
  | None => throw(OutsideRender)
  }

let getHook = (component, create) => {
  let index = currentIndex.contents
  currentIndex := index + 1
  let {list} = switch component.hooks {
  | Some(hooks) => hooks
  | None =>
    let hooks = {list: [], pendingEffects: []}
    component.hooks = Some(hooks)
    hooks
  }
  if index < list->Array.length {
    list->Array.getUnsafe(index)
  } else {
    let hook = create()
    list->Array.push(hook)
    hook
  }
}

let argsChanged = (oldArgs, newArgs) =>
  switch oldArgs {
  | None => true
  | Some(oldArgs) =>
    oldArgs->Array.length !== newArgs->Array.length ||
      newArgs->Array.someWithIndex((arg, index) => arg !== oldArgs->Array.getUnsafe(index))
  }

// `shouldComponentUpdate` of a component with state hooks: batched updates can restore the original
// value.
let shouldUpdate = (this: component, nextProps, _) =>
  switch this.hooks {
  | None => true
  | Some({list}) =>
    let updatedHook = ref(false)
    let shouldUpdate = ref(this.props !== nextProps)
    list->Array.forEach(hook =>
      switch hook {
      | Reducer({pending}) =>
        switch pending() {
        | NoUpdate => ()
        | SameValue => updatedHook := true
        | NewValue =>
          updatedHook := true
          shouldUpdate := true
        }
      | _ => ()
      }
    )
    !updatedHook.contents || shouldUpdate.contents
  }

// Each hook call that keeps a typed value names its slot, a witness of that type.
type reducerState<'state, 'action> = {
  mutable reduce: ('state, 'action) => 'state,
  mutable value: ('state, 'action => unit),
  mutable nextValue: option<('state, 'action => unit)>,
}
type reducerSlot<'state, 'action> = Witness.t<reducerState<'state, 'action>>
type memoState<'a> = {mutable memoArgs: option<array<dep>>, mutable memo: option<'a>}
type memoSlot<'a> = Witness.t<memoState<'a>>

let slot = Witness.make

let useReducer = (slot: reducerSlot<'state, 'action>, reduce, initialState) => {
  let component = getComponent()
  let hook = getHook(component, () => {
    let rec state = {reduce, value: (initialState, dispatch), nextValue: None}
    and dispatch = action => {
      let (current, _) = state.nextValue->Option.getOr(state.value)
      let next = state.reduce(current, action)
      if current !== next {
        let (_, dispatch) = state.value
        state.nextValue = Some((next, dispatch))
        component->Component.setState(state => state)
      }
    }
    component.shouldUpdate = Some(shouldUpdate)
    Reducer({
      cell: slot.inject(state),
      applyNext: () => {
        switch state.nextValue {
        | Some(next) => state.value = next
        | None => ()
        }
        state.nextValue = None
      },
      pending: () =>
        switch state.nextValue {
        | None => NoUpdate
        | Some((next, _)) =>
          let (current, _) = state.value
          current === next ? SameValue : NewValue
        },
    })
  })
  switch hook {
  | Reducer({cell}) =>
    let state = slot.project(cell)
    state.reduce = reduce
    state.value
  | _ => throw(HookOrderChanged)
  }
}

let useState = (slot, initialState) => useReducer(slot, (state, update) => update(state), initialState)

let newEffect = phase => Effect({
  phase,
  run: () => None,
  cleanup: None,
  args: None,
  pendingArgs: None,
})

let useEffect = (run, args) => {
  let component = getComponent()
  switch (getHook(component, () => newEffect(Passive)), component.hooks) {
  | (Effect(effect), Some(hooks)) =>
    if argsChanged(effect.args, args) {
      effect.run = run
      effect.pendingArgs = Some(args)
      hooks.pendingEffects->Array.push(effect)
    }
  | _ => throw(HookOrderChanged)
  }
}

let useLayoutEffect = (run, args) => {
  let component = getComponent()
  switch getHook(component, () => newEffect(Layout)) {
  | Effect(effect) =>
    if argsChanged(effect.args, args) {
      effect.run = run
      effect.pendingArgs = Some(args)
      component.renderCallbacks->Array.push(LayoutEffect(effect))
    }
  | _ => throw(HookOrderChanged)
  }
}

let useMemo = (slot: memoSlot<'a>, factory, args) =>
  switch getHook(getComponent(), () => Memo({cell: slot.inject({memoArgs: None, memo: None})})) {
  | Memo({cell}) =>
    let state = slot.project(cell)
    switch state.memo {
    | Some(value) if !argsChanged(state.memoArgs, args) => value
    | _ =>
      let value = factory()
      state.memo = Some(value)
      state.memoArgs = Some(args)
      value
    }
  | _ => throw(HookOrderChanged)
  }

let useCallback = (slot, callback, args) => useMemo(slot, () => callback, args)

let useRef = (slot, initialValue) => useMemo(slot, () => ref(initialValue), [])

let useContext = (context: Context.t<'a>) => {
  let component = getComponent()
  let provider = component.context->Dict.get(context.id)
  let hook = getHook(component, () => Context({subscribed: false}))
  switch (provider, hook) {
  | (None, _) => context.default
  | (Some(provider), Context(state)) =>
    if !state.subscribed {
      state.subscribed = true
      provider.subscribe->Option.forEach(subscribe => subscribe(component))
    }
    context->Context.valueOf(provider)
  | (Some(_), _) => throw(HookOrderChanged)
  }
}
