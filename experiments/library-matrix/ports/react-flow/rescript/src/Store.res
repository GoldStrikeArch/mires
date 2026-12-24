// zustand's vanilla store, and store/pubsub.ts of @xyflow/react.
type t<'state> = {
  getState: unit => 'state,
  setState: 'state => unit,
  subscribe: (unit => unit) => unit => unit,
}

let make = (initial: 'state): t<'state> => {
  let state = ref(initial)
  let listeners = Set.make()
  {
    getState: () => state.contents,
    setState: next => {
      state := next
      listeners->Set.forEach(listener => listener())
    },
    subscribe: listener => {
      listeners->Set.add(listener)
      () => listeners->Set.delete(listener)->ignore
    },
  }
}

// Listeners by element id.
type subscribers = Map.t<string, Set.t<unit => unit>>

let subscribeTo = (listeners: subscribers, id, listener) => {
  let set = switch listeners->Map.get(id) {
  | Some(set) => set
  | None =>
    let set = Set.make()
    listeners->Map.set(id, set)
    set
  }
  set->Set.add(listener)
  () => {
    set->Set.delete(listener)->ignore
    if set->Set.size === 0 {
      listeners->Map.delete(id)->ignore
    }
  }
}

let publish = (listeners: subscribers, ids) =>
  ids->Set.forEach(id =>
    switch listeners->Map.get(id) {
    | Some(set) => set->Set.forEach(listener => listener())
    | None => ()
    }
  )
