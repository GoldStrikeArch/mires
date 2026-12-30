(* A hash table by string that keeps the order of insertion, as the JavaScript [Map]s of the package
   do. Nothing is ever removed from one. *)

type 'a t = { positions : int String_table.t; keys : string Dynarray.t; values : 'a Dynarray.t }

let create () = { positions = String_table.create 16; keys = Dynarray.create (); values = Dynarray.create () }
let length map = Dynarray.length map.keys
let is_empty map = length map = 0
let mem map key = String_table.mem map.positions key

let find_opt map key =
  match String_table.find_opt map.positions key with
  | Some position -> Some (Dynarray.get map.values position)
  | None -> None

let set map key value =
  match String_table.find_opt map.positions key with
  | Some position -> Dynarray.set map.values position value
  | None ->
      String_table.add map.positions key (length map);
      Dynarray.add_last map.keys key;
      Dynarray.add_last map.values value

let iter f map = Dynarray.iteri (fun i key -> f key (Dynarray.get map.values i)) map.keys
let iter_values f map = Dynarray.iter f map.values
let values map = Dynarray.to_array map.values

let copy map =
  {
    positions = String_table.copy map.positions;
    keys = Dynarray.copy map.keys;
    values = Dynarray.copy map.values;
  }

let map f map =
  let mapped = create () in
  iter (fun key value -> set mapped key (f value)) map;
  mapped
