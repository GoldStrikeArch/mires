// `memo` of virtual-core: the result stays until one of the dependencies changes identity.
type t<'deps, 'result> = {
  same: ('deps, 'deps) => bool,
  mutable deps: Null.t<'deps>,
  mutable result: 'result,
}

let make = (~same, ~deps=Null.null, result) => {same, deps, result}

// Stores the dependencies; `true` when the result has to be computed again.
let changed = (memo, deps) =>
  switch memo.deps {
  | Null.Value(previous) if memo.same(previous, deps) => false
  | _ =>
    memo.deps = Null.make(deps)
    true
  }
