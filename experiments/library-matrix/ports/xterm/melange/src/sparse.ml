(* Values for some of the cells of a line, by column. Most lines have none. *)

module Table = Hashtbl.Make (struct
  type t = int

  let equal = Int.equal
  let hash index = index
end)

type 'a t = { mutable items : 'a Table.t }

let create () = { items = Table.create 1 }
let find_opt t index = Table.find_opt t.items index
let set t index value = Table.replace t.items index value
let clear t = Table.reset t.items
let copy t = { items = Table.copy t.items }
let copy_from t source = t.items <- Table.copy source.items

(** Drops the values from [length] on. *)
let truncate t length =
  Table.filter_map_inplace (fun index value -> if index < length then Some value else None) t.items

(** The columns from [first] on that have a value, in ascending order. *)
let indexes t ~first =
  Table.fold (fun index _ indexes -> if index >= first then index :: indexes else indexes) t.items []
  |> List.sort Int.compare
