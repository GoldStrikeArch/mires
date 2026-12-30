(* Maps with string and with integer keys. *)
module Make (Key : sig
  type t
end) =
struct
  type 'v t = (Key.t, 'v) Js.Map.t

  let create _ : 'v t = Js.Map.make ()
  let mem (map : 'v t) key = Js.Map.has ~key map
  let find_opt (map : 'v t) key = Js.Map.get ~key map
  let replace (map : 'v t) key value = ignore (Js.Map.set ~key ~value map)
  let iter f (map : 'v t) = Js.Map.forEach ~f:(fun value key _ -> f key value) map
end

module Names = Make (String)
module Units = Make (Int)
