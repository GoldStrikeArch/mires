// alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
// `unlink` and `checkDirty` of `system.ts`, which call back into it.
// ReScript has no `finally`; `switch f() { | exception e => ... }` restores the state on both paths.
open System

let noGetter = () => 0
let noFn = () => None

let runCleanup = (e: node, cleanup: unit => unit) => {
  e.cleanup = None
  let prevSub = state.activeSub
  state.activeSub = None
  switch cleanup() {
  | () => state.activeSub = prevSub
  | exception exn =>
    state.activeSub = prevSub
    throw(exn)
  }
}

let rec unlink = (link: link, sub: node): option<link> => {
  let {dep, prevDep, nextDep, nextSub, prevSub} = link
  switch nextDep {
  | Some(next) => next.prevDep = prevDep
  | None => sub.depsTail = prevDep
  }
  switch prevDep {
  | Some(prev) => prev.nextDep = nextDep
  | None => sub.deps = nextDep
  }
  switch nextSub {
  | Some(next) => next.prevSub = prevSub
  | None => dep.subsTail = prevSub
  }
  switch prevSub {
  | Some(prev) => prev.nextSub = nextSub
  | None =>
    dep.subs = nextSub
    if nextSub === None {
      unwatched(dep)
    }
  }
  nextDep
}

and unwatched = (node: node) =>
  switch node.kind {
  | Computed =>
    if node.depsTail !== None {
      node.flags = mutable_ ||| dirty
      disposeAllDepsInReverse(node)
    }
  | Signal => ()
  | Effect => disposeEffect(node)
  | Scope => disposeScope(node)
  }

and disposeAllDepsInReverse = (sub: node) => {
  let link = ref(sub.depsTail)
  while link.contents !== None {
    switch link.contents {
    | Some(l) =>
      let prev = l.prevDep
      unlink(l, sub)->ignore
      link := prev
    | None => ()
    }
  }
}

and disposeScope = (node: node) => {
  node.flags = 0
  disposeAllDepsInReverse(node)
  switch node.subs {
  | Some(link) => unlink(link, link.sub)->ignore
  | None => ()
  }
}

and disposeEffect = (e: node) => {
  disposeScope(e)
  switch e.cleanup {
  | Some(cleanup) => runCleanup(e, cleanup)
  | None => ()
  }
}

let purgeDeps = (sub: node) => {
  let dep = ref(
    switch sub.depsTail {
    | Some(tail) => tail.nextDep
    | None => sub.deps
    },
  )
  while dep.contents !== None {
    switch dep.contents {
    | Some(l) => dep := unlink(l, sub)
    | None => ()
    }
  }
}

// The dispose-children-first walk that updateComputed and run share.
let disposeChildEffects = (node: node) => {
  let link = ref(node.depsTail)
  while link.contents !== None {
    switch link.contents {
    | Some(l) =>
      let prev = l.prevDep
      switch l.dep.kind {
      | Effect | Scope => unlink(l, node)->ignore
      | Signal | Computed => ()
      }
      link := prev
    | None => ()
    }
  }
}

let finishTracking = (sub: node, prevSub) => {
  state.activeSub = prevSub
  sub.flags = sub.flags &&& ~~~recursedCheck
}

let updateComputed = (c: node): bool => {
  if (c.flags &&& hasChildEffect) !== 0 {
    disposeChildEffects(c)
  }
  c.depsTail = None
  c.flags = mutable_ ||| recursedCheck
  let prevSub = state.activeSub
  state.activeSub = Some(c)
  state.cycle = state.cycle + 1
  let oldValue = c.value
  switch c.getter() {
  | value =>
    c.value = value
    finishTracking(c, prevSub)
    purgeDeps(c)
    oldValue !== value
  | exception exn =>
    finishTracking(c, prevSub)
    purgeDeps(c)
    throw(exn)
  }
}

let updateSignal = (s: node): bool => {
  s.flags = mutable_
  let oldValue = s.value
  s.value = s.pendingValue
  oldValue !== s.value
}

let update = (node: node): bool =>
  switch node.kind {
  | Computed => updateComputed(node)
  | Signal => updateSignal(node)
  | Effect | Scope =>
    node.flags = mutable_
    true
  }

let updateAndShallowPropagate = (node: node): bool => {
  let subs = node.subs
  if update(node) {
    switch subs {
    | Some(link) if link.nextSub !== None => shallowPropagate(link)
    | _ => ()
    }
    true
  } else {
    false
  }
}

let checkDirty = (start: link, startSub: node): bool => {
  let link = ref(start)
  let sub = ref(startSub)
  let stack: ref<list<link>> = ref(list{})
  let checkDepth = ref(0)
  let isDirty = ref(false)
  let running = ref(true)
  while running.contents {
    let dep = link.contents.dep
    let flags = dep.flags
    let descend = if (sub.contents.flags &&& dirty) !== 0 {
      isDirty := true
      None
    } else if (flags &&& (mutable_ ||| dirty)) === (mutable_ ||| dirty) {
      if updateAndShallowPropagate(dep) {
        isDirty := true
      }
      None
    } else if (flags &&& (mutable_ ||| pending)) === (mutable_ ||| pending) {
      dep.deps
    } else {
      None
    }
    switch descend {
    | Some(deps) =>
      stack := list{link.contents, ...stack.contents}
      link := deps
      sub := dep
      checkDepth := checkDepth.contents + 1
    | None =>
      switch isDirty.contents ? None : link.contents.nextDep {
      | Some(nextDep) => link := nextDep
      | None =>
        let unwinding = ref(true)
        while unwinding.contents {
          switch stack.contents {
          | list{value, ...prev} if checkDepth.contents > 0 =>
            checkDepth := checkDepth.contents - 1
            link := value
            stack := prev
            if isDirty.contents && updateAndShallowPropagate(sub.contents) {
              sub := value.sub
            } else {
              if isDirty.contents {
                isDirty := false
              } else {
                sub.contents.flags = sub.contents.flags &&& ~~~pending
              }
              sub := value.sub
              switch value.nextDep {
              | Some(nextDep) =>
                link := nextDep
                unwinding := false
              | None => ()
              }
            }
          | _ =>
            unwinding := false
            running := false
          }
        }
      }
    }
  }
  isDirty.contents && sub.contents.flags !== 0
}

let isStale = (node: node, flags) =>
  (flags &&& dirty) !== 0 ||
    ((flags &&& pending) !== 0 &&
      switch node.deps {
      | Some(deps) => checkDirty(deps, node)
      | None => false
      })

let execute = (e: node) => {
  e.depsTail = None
  e.flags = watching ||| recursedCheck
  let prevSub = state.activeSub
  state.activeSub = Some(e)
  state.cycle = state.cycle + 1
  state.runDepth = state.runDepth + 1
  switch e.fn() {
  | cleanup =>
    e.cleanup = cleanup
    state.runDepth = state.runDepth - 1
    finishTracking(e, prevSub)
    purgeDeps(e)
  | exception exn =>
    state.runDepth = state.runDepth - 1
    finishTracking(e, prevSub)
    purgeDeps(e)
    throw(exn)
  }
}

let run = (e: node) => {
  let flags = e.flags
  if isStale(e, flags) {
    if (flags &&& hasChildEffect) !== 0 {
      disposeChildEffects(e)
    }
    switch e.cleanup {
    | Some(cleanup) =>
      runCleanup(e, cleanup)
      if e.flags !== 0 {
        execute(e)
      }
    | None => execute(e)
    }
  } else if e.deps !== None {
    e.flags = watching ||| (flags &&& hasChildEffect)
  }
}

let dequeue = () => {
  let effect = state.queued->Array.getUnsafe(state.notifyIndex)
  state.queued->Array.setUnsafe(state.notifyIndex, None)
  state.notifyIndex = state.notifyIndex + 1
  effect
}

let finishFlush = () => {
  while state.notifyIndex < state.queuedLength {
    switch dequeue() {
    | Some(effect) => effect.flags = effect.flags ||| (watching ||| recursed)
    | None => ()
    }
  }
  state.notifyIndex = 0
  state.queuedLength = 0
}

let flush = () => {
  let drain = () =>
    while state.notifyIndex < state.queuedLength {
      switch dequeue() {
      | Some(effect) => run(effect)
      | None => ()
      }
    }
  switch drain() {
  | () => finishFlush()
  | exception exn =>
    finishFlush()
    throw(exn)
  }
}

let startBatch = () => state.batchDepth = state.batchDepth + 1

let endBatch = () => {
  state.batchDepth = state.batchDepth - 1
  if state.batchDepth === 0 {
    flush()
  }
}

let track = (node: node) =>
  switch state.activeSub {
  | Some(sub) => link(node, sub, state.cycle)
  | None => ()
  }

let readComputed = (c: node): int => {
  let flags = c.flags
  if isStale(c, flags) {
    if updateComputed(c) {
      switch c.subs {
      | Some(subs) => shallowPropagate(subs)
      | None => ()
      }
    }
  } else if (flags &&& pending) !== 0 {
    c.flags = flags &&& ~~~pending
  } else if flags === 0 {
    c.flags = mutable_ ||| recursedCheck
    let prevSub = state.activeSub
    state.activeSub = Some(c)
    switch c.getter() {
    | value =>
      c.value = value
      finishTracking(c, prevSub)
    | exception exn =>
      finishTracking(c, prevSub)
      throw(exn)
    }
  }
  track(c)
  c.value
}

let readSignal = (s: node): int => {
  if (s.flags &&& dirty) !== 0 && updateSignal(s) {
    switch s.subs {
    | Some(subs) => shallowPropagate(subs)
    | None => ()
    }
  }
  track(s)
  s.value
}

let writeSignal = (s: node, value: int) =>
  if s.pendingValue !== value {
    s.pendingValue = value
    s.flags = mutable_ ||| dirty
    switch s.subs {
    | Some(subs) =>
      propagate(subs, state.runDepth !== 0)
      if state.batchDepth === 0 {
        flush()
      }
    | None => ()
    }
  }

let makeNode = (~kind, ~flags, ~value=0, ~getter=noGetter, ~fn=noFn) => {
  kind,
  deps: None,
  depsTail: None,
  subs: None,
  subsTail: None,
  flags,
  value,
  pendingValue: value,
  getter,
  fn,
  cleanup: None,
}

// npm's one bound function with an optional argument is a typed pair here.
type signal = {read: unit => int, write: int => unit}

let signal = (value: int): signal => {
  let s = makeNode(~kind=Signal, ~flags=mutable_, ~value)
  {read: () => readSignal(s), write: value => writeSignal(s, value)}
}

let computed = (getter: unit => int): (unit => int) => {
  let c = makeNode(~kind=Computed, ~flags=0, ~getter)
  () => readComputed(c)
}

let adopt = (child: node, parent) =>
  switch parent {
  | Some(parent) =>
    link(child, parent, 0)
    parent.flags = parent.flags ||| hasChildEffect
  | None => ()
  }

let effect = (fn: unit => option<unit => unit>): (unit => unit) => {
  let e = makeNode(~kind=Effect, ~flags=watching ||| recursedCheck, ~fn)
  let prevSub = state.activeSub
  state.activeSub = Some(e)
  adopt(e, prevSub)
  state.runDepth = state.runDepth + 1
  switch e.fn() {
  | cleanup =>
    e.cleanup = cleanup
    state.runDepth = state.runDepth - 1
    finishTracking(e, prevSub)
  | exception exn =>
    state.runDepth = state.runDepth - 1
    finishTracking(e, prevSub)
    throw(exn)
  }
  () => disposeEffect(e)
}

let effectScope = (fn: unit => unit): (unit => unit) => {
  let e = makeNode(~kind=Scope, ~flags=mutable_)
  let prevSub = state.activeSub
  state.activeSub = Some(e)
  adopt(e, prevSub)
  switch fn() {
  | () => state.activeSub = prevSub
  | exception exn =>
    state.activeSub = prevSub
    throw(exn)
  }
  () => disposeScope(e)
}
