(* `memo` of virtual-core: the result stays until one of the dependencies changes identity. *)
type ('deps, 'result) t = {
  same : ('deps -> 'deps -> bool[@u]);
  mutable deps : 'deps Js.null;
  mutable result : 'result;
}

let make ?(deps = Js.null) same result = { same; deps; result }

(* Stores the dependencies; [true] when the result has to be computed again. *)
let changed memo deps =
  let previous = memo.deps in
  if previous != Js.null && (memo.same (Js.Null.getUnsafe previous) deps [@u]) then false
  else begin
    memo.deps <- Js.Null.return deps;
    true
  end
