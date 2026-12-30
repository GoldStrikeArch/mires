(* Values by name, in the order they were added. The maps of OCaml are sorted, so the names are kept beside one. *)

module Names = Map.Make (String)

type 'a t = { names : string array; values : 'a Names.t }

let empty = { names = [||]; values = Names.empty }
let is_empty map = Array.length map.names = 0
let mem name map = Names.mem name map.values
let find name map = Names.find_opt name map.values

(* Replaces a value in its place, or adds it at the end. *)
let set name value map =
  let names = if mem name map then map.names else Array.append map.names [| name |] in
  { names; values = Names.add name value map.values }

let of_list fields = List.fold_left (fun map (name, value) -> set name value map) empty fields
let fold f initial map = Array.fold_left (fun result name -> f result name (Names.find name map.values)) initial map.names
let iter f map = fold (fun () name value -> f name value) () map
let map f map = fold (fun mapped name value -> set name (f name value) mapped) empty map
let to_array map = Array.map (fun name -> (name, Names.find name map.values)) map.names
let values map = Array.map (fun name -> Names.find name map.values) map.names

(* Whether two maps have equal values for the same names, in any order. *)
let equal equal_values a b =
  let same name =
    match (find name a, find name b) with Some a, Some b -> equal_values a b | _ -> false
  in
  a == b || (Array.length a.names = Array.length b.names && Array.for_all same a.names)
