(* A set of ids: JavaScript's [Set]. *)
type t = string Js.Set.t

let create () : t = Js.Set.make ()
let length (set : t) = Js.Set.size set
let mem (set : t) value = Js.Set.has ~value set
let add (set : t) value = ignore (Js.Set.add ~value set)
let remove (set : t) value = ignore (Js.Set.delete ~value set)
let iter f (set : t) = Js.Set.forEach ~f set

let map_to_array f (set : t) =
  let values = [||] in
  iter (fun value -> ignore (Js.Array.push ~value:(f value) values)) set;
  values

(* Stops at the first member that passes. *)
let exists test (set : t) =
  let values = Js.Set.values set in
  let rec search () =
    match (Js.Iterator.next values).value with None -> false | Some value -> test value || search ()
  in
  search ()
