(* The usual hash table with string keys. *)

module Table = Hashtbl.Make (String)

type 'a t = 'a Table.t

let create () : 'a t = Table.create 16
let set = Table.replace
let find_opt = Table.find_opt
let is_empty map = Table.length map = 0
