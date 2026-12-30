(* Collections keyed by the identity of a value. OCaml has no hash by identity, so these are
   JavaScript's [Map] and [WeakSet], as in the original. *)
open Js_of_ocaml

class type ['k, 'v] map = object
  method has : 'k -> bool Js.t Js.meth
  method get : 'k -> 'v Js.optdef Js.meth
  method set : 'k -> 'v -> unit Js.meth
  method delete : 'k -> unit Js.meth
end

type ('k, 'v) t = ('k, 'v) map Js.t

let create () : ('k, 'v) t =
  let map : ('k, 'v) t Js.constr = Js.Unsafe.global##._Map in
  new%js map

let mem (map : ('k, 'v) t) key = Js.to_bool (map##has key)
let find_opt (map : ('k, 'v) t) key = Js.Optdef.to_option (map##get key)
let replace (map : ('k, 'v) t) key value = map##set key value
let remove (map : ('k, 'v) t) key = map##delete key

module Weak_set = struct
  class type ['a] set = object
    method has : 'a -> bool Js.t Js.meth
    method add : 'a -> unit Js.meth
  end

  type 'a t = 'a set Js.t

  let create () : 'a t =
    let weak_set : 'a t Js.constr = Js.Unsafe.global##._WeakSet in
    new%js weak_set

  let add (set : 'a t) value = set##add value
  let mem (set : 'a t) value = Js.to_bool (set##has value)
end
