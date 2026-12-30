(* JavaScript's weak collections, which js_of_ocaml does not bind. *)

open Js_of_ocaml

module Map = struct
  class type ['key, 'value] weak_map = object
    method get : 'key -> 'value Js.optdef Js.meth
    method set : 'key -> 'value -> unit Js.meth
  end

  type ('key, 'value) t = ('key, 'value) weak_map Js.t

  let make () : ('key, 'value) t =
    let constructor = Js.Unsafe.global##._WeakMap in
    new%js constructor

  let get (map : ('key, 'value) t) key = Js.Optdef.to_option (map##get key)
  let set (map : ('key, 'value) t) key value = map##set key value
end

module Set = struct
  class type ['value] weak_set = object
    method has : 'value -> bool Js.t Js.meth
    method add : 'value -> unit Js.meth
  end

  type 'value t = 'value weak_set Js.t

  let make () : 'value t =
    let constructor = Js.Unsafe.global##._WeakSet in
    new%js constructor

  let has (set : 'value t) value = Js.to_bool (set##has value)
  let add (set : 'value t) value = set##add value
end
