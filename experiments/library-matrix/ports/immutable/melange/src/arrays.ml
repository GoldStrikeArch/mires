(* The arrays of the trie nodes. Melange's arrays are JavaScript arrays, so [put], [drop_last] and
   [truncate] change the length in place, as the original does. The jsoo port has the version of
   this file for fixed-length OCaml arrays. *)

external copy : 'a array -> 'a array = "slice" [@@mel.send]
external push : 'a array -> 'a -> unit = "push" [@@mel.send]
external pop : 'a array -> 'a Js.undefined = "pop" [@@mel.send]
external splice : 'a array -> int -> unit = "splice" [@@mel.send]

(* [a.(i) <- x], where [i] may be past the end: the slots in between become [hole]. *)
let put a i x ~hole =
  if i < Array.length a then Array.unsafe_set a i x
  else begin
    for _ = Array.length a to i - 1 do
      push a hole
    done;
    push a x
  end;
  a

(* [put] on a copy of [a]. *)
let put_copy a i x ~hole = put (copy a) i x ~hole

let truncate a length =
  splice a length;
  a

let drop_last a =
  ignore (pop a);
  a

(* A growable array for the entries of array-map and collision nodes. *)
module Vec = struct
  type 'a t = 'a array

  external of_array : 'a array -> 'a t = "%identity"
  external length : 'a t -> int = "%array_length"
  external get : 'a t -> int -> 'a = "%array_unsafe_get"
  external set : 'a t -> int -> 'a -> unit = "%array_unsafe_set"
  external copy : 'a t -> 'a t = "slice" [@@mel.send]
  external push : 'a t -> 'a -> unit = "push" [@@mel.send]

  let drop_last v = ignore (pop v)
end
