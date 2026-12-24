(* `memo` of virtual-core: the result stays until one of the dependencies changes identity. *)
type ('deps, 'result) t = {
  same : 'deps -> 'deps -> bool;
  mutable deps : 'deps option;
  mutable result : 'result;
}

let make ?deps same result = { same; deps; result }

(* Stores the dependencies; [true] when the result has to be computed again. *)
let changed memo deps =
  match memo.deps with
  | Some previous when memo.same previous deps -> false
  | _ ->
      memo.deps <- Some deps;
      true
