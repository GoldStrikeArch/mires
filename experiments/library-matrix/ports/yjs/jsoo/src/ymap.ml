(* YMap.js. *)

open Model

let set map key value =
  match (map.doc, map.kind) with
  | Some doc, _ -> Doc.transact doc (fun transaction -> Item.map_set transaction map key value)
  | None, Map { prelim = Some prelim } -> Table.Name.set prelim key value
  | _ -> raise Value.Unexpected_case

let delete map key =
  Doc.change map (fun transaction ->
      match Table.Name.find map.map key with
      | Entry e -> Item.delete e.value transaction
      | Absent -> ())

let get map key =
  match Table.Name.find map.map key with
  | Entry { value = item; _ } when not (is_deleted item) -> Doc.value_at item.content (item.length - 1)
  | _ -> Plain Undefined

let keys map =
  let keys = Vec.create () in
  Table.iter map.map (fun key item -> if not (is_deleted item) then Vec.push keys key);
  keys
