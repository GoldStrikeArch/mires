(* A map with string keys: JavaScript's [Map]. *)
type 'v t = (string, 'v) Js.Map.t

let create _ : 'v t = Js.Map.make ()
let length (table : 'v t) = Js.Map.size table
let mem (table : 'v t) key = Js.Map.has ~key table
let find_opt (table : 'v t) key = Js.Map.get ~key table
let replace (table : 'v t) key value = ignore (Js.Map.set ~key ~value table)
let remove (table : 'v t) key = ignore (Js.Map.delete ~key table)
let iter f (table : 'v t) = Js.Map.forEach ~f:(fun value key _ -> f key value) table
