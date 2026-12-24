// alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code.
// `unlink` and `checkDirty` live in Signals.res, with the callbacks they recurse into.

type kind = | @as(0) Signal | @as(1) Computed | @as(2) Effect | @as(3) Scope

// One record per node and one per link, as in the original. The four node shapes of `index.ts` are
// one record with a `kind`, so every access is monomorphic; fields of other kinds stay unused.
type rec node = {
  kind: kind,
  mutable deps: option<link>,
  mutable depsTail: option<link>,
  mutable subs: option<link>,
  mutable subsTail: option<link>,
  mutable flags: int,
  // `currentValue` of a signal, `value` of a computed
  mutable value: int,
  mutable pendingValue: int,
  getter: unit => int,
  fn: unit => option<unit => unit>,
  mutable cleanup: option<unit => unit>,
}
and link = {
  mutable version: int,
  dep: node,
  sub: node,
  mutable prevSub: option<link>,
  mutable nextSub: option<link>,
  mutable prevDep: option<link>,
  mutable nextDep: option<link>,
}

@inline let mutable_ = 1
@inline let watching = 2
@inline let recursedCheck = 4
@inline let recursed = 8
@inline let dirty = 16
@inline let pending = 32
@inline let hasChildEffect = 64

// The module state of `index.ts`.
type state = {
  mutable cycle: int,
  mutable runDepth: int,
  mutable batchDepth: int,
  mutable notifyIndex: int,
  mutable queuedLength: int,
  mutable activeSub: option<node>,
  mutable queued: array<option<node>>,
}

let state = {
  cycle: 0,
  runDepth: 0,
  batchDepth: 0,
  notifyIndex: 0,
  queuedLength: 0,
  activeSub: None,
  queued: [],
}

let reset = () => {
  state.cycle = 0
  state.runDepth = 0
  state.batchDepth = 0
  state.notifyIndex = 0
  state.queuedLength = 0
  state.activeSub = None
  state.queued = []
}

let notify = (effect: node) => {
  let insertIndex = ref(state.queuedLength)
  let firstInsertedIndex = ref(insertIndex.contents)
  let effect = ref(Some(effect))
  let climbing = ref(true)
  while climbing.contents {
    switch effect.contents {
    | Some(e) if insertIndex.contents === firstInsertedIndex.contents || (e.flags &&& watching) !== 0 =>
      state.queued->Array.setUnsafe(insertIndex.contents, Some(e))
      insertIndex := insertIndex.contents + 1
      e.flags = e.flags &&& ~~~watching
      effect :=
        switch e.subs {
        | Some(link) => Some(link.sub)
        | None => None
        }
    | _ => climbing := false
    }
  }
  state.queuedLength = insertIndex.contents
  insertIndex := insertIndex.contents - 1
  while firstInsertedIndex.contents < insertIndex.contents {
    let left = state.queued->Array.getUnsafe(firstInsertedIndex.contents)
    state.queued->Array.setUnsafe(
      firstInsertedIndex.contents,
      state.queued->Array.getUnsafe(insertIndex.contents),
    )
    state.queued->Array.setUnsafe(insertIndex.contents, left)
    firstInsertedIndex := firstInsertedIndex.contents + 1
    insertIndex := insertIndex.contents - 1
  }
}

let insertLink = (dep, sub, version, prevDep, nextDep) => {
  let prevSub = dep.subsTail
  let newLink = Some({version, dep, sub, prevDep, nextDep, prevSub, nextSub: None})
  sub.depsTail = newLink
  dep.subsTail = newLink
  switch nextDep {
  | Some(next) => next.prevDep = newLink
  | None => ()
  }
  switch prevDep {
  | Some(prev) => prev.nextDep = newLink
  | None => sub.deps = newLink
  }
  switch prevSub {
  | Some(prev) => prev.nextSub = newLink
  | None => dep.subs = newLink
  }
}

let link = (dep: node, sub: node, version: int) => {
  let prevDep = sub.depsTail
  switch prevDep {
  | Some(prev) if prev.dep === dep => ()
  | _ =>
    let nextDep = switch prevDep {
    | Some(prev) => prev.nextDep
    | None => sub.deps
    }
    switch nextDep {
    | Some(next) if next.dep === dep =>
      next.version = version
      sub.depsTail = nextDep
    | _ =>
      switch dep.subsTail {
      | Some(prevSub) if prevSub.version === version && prevSub.sub === sub => ()
      | _ => insertLink(dep, sub, version, prevDep, nextDep)
      }
    }
  }
}

let isValidLink = (checkLink: link, sub: node) => {
  let link = ref(sub.depsTail)
  let found = ref(false)
  while !found.contents && link.contents !== None {
    switch link.contents {
    | Some(l) if l === checkLink => found := true
    | Some(l) => link := l.prevDep
    | None => ()
    }
  }
  found.contents
}

let propagate = (start: link, innerWrite: bool) => {
  let link = ref(start)
  let next = ref(start.nextSub)
  let stack: ref<list<option<link>>> = ref(list{})
  let running = ref(true)
  while running.contents {
    let sub = link.contents.sub
    let flags = sub.flags
    let flags = if (flags &&& (recursedCheck ||| recursed ||| dirty ||| pending)) === 0 {
      sub.flags = innerWrite ? flags ||| pending ||| recursed : flags ||| pending
      flags
    } else if (flags &&& (recursedCheck ||| recursed)) === 0 {
      0
    } else if (flags &&& recursedCheck) === 0 {
      sub.flags = (flags &&& ~~~recursed) ||| pending
      flags
    } else if (flags &&& (dirty ||| pending)) === 0 && isValidLink(link.contents, sub) {
      sub.flags = flags ||| (recursed ||| pending)
      flags &&& mutable_
    } else {
      0
    }
    if (flags &&& watching) !== 0 {
      notify(sub)
    }
    switch (flags &&& mutable_) !== 0 ? sub.subs : None {
    | Some(subSubs) =>
      link := subSubs
      let nextSub = subSubs.nextSub
      if nextSub !== None {
        stack := list{next.contents, ...stack.contents}
        next := nextSub
      }
    | None =>
      switch next.contents {
      | Some(l) =>
        link := l
        next := l.nextSub
      | None =>
        let popping = ref(true)
        while popping.contents {
          switch stack.contents {
          | list{} =>
            popping := false
            running := false
          | list{value, ...prev} =>
            stack := prev
            switch value {
            | Some(l) =>
              link := l
              next := l.nextSub
              popping := false
            | None => ()
            }
          }
        }
      }
    }
  }
}

let shallowPropagate = (start: link) => {
  let link = ref(Some(start))
  while link.contents !== None {
    switch link.contents {
    | Some(l) =>
      let sub = l.sub
      let flags = sub.flags
      if (flags &&& (pending ||| dirty)) === pending {
        sub.flags = flags ||| dirty
        if (flags &&& (watching ||| recursedCheck)) === watching {
          notify(sub)
        }
      }
      link := l.nextSub
    | None => ()
    }
  }
}
