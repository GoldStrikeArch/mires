(* Attaches data to values by identity. The keys are records, which are objects to JS. *)

open Js_of_ocaml

class type ['k, 'v] weak_map = object
  method get : 'k -> 'v Js.optdef Js.meth
  method set : 'k -> 'v -> unit Js.meth
end

type ('k, 'v) t = ('k, 'v) weak_map Js.t

let create () : ('k, 'v) t =
  let constructor : ('k, 'v) t Js.constr = Js.Unsafe.global##._WeakMap in
  new%js constructor

let find_opt (map : ('k, 'v) t) key = Js.Optdef.to_option (map##get key)
let set (map : ('k, 'v) t) key value = map##set key value
