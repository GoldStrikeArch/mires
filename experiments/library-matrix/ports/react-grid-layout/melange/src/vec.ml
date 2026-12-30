(* A growable array: JavaScript's own. *)
type 'a t = 'a array

let create () : 'a t = [||]
let of_array values : 'a t = Js.Array.copy values
let to_array (v : 'a t) = Js.Array.copy v
let length (v : 'a t) = Array.length v

(* Unchecked: every caller's index is bounded by [length]. *)
let get (v : 'a t) i = Array.unsafe_get v i
let push (v : 'a t) value = ignore (Js.Array.push ~value v)
let insert (v : 'a t) start value = ignore (Js.Array.spliceInPlace ~start ~remove:0 ~add:[| value |] v)
let remove_at (v : 'a t) start = ignore (Js.Array.spliceInPlace ~start ~remove:1 ~add:[||] v)
let iteri f (v : 'a t) = Array.iteri f v
let fold_left f init (v : 'a t) = Array.fold_left f init v
let find_opt f (v : 'a t) = Js.Array.find ~f v
let stable_sort f (v : 'a t) = ignore (Js.Array.sortInPlaceWith ~f v)
let filter f values = Js.Array.filter ~f values
