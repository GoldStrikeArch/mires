(* YMap.js. *)

open Model

let set map key value =
  match (map.doc, map.kind) with
  | Some doc, _ -> Doc.transact doc (fun [@u] transaction -> Item.map_set transaction map key value)
  | None, Map { prelim = Some prelim } -> Table.set prelim key value
  | _ -> raise Value.Unexpected_case

let delete map key =
  Doc.change map (fun [@u] transaction ->
      match Table.find map.map key with Some item -> Item.delete item transaction | None -> ())

let get map key =
  match Table.find map.map key with
  | Some item when not (is_deleted item) -> Doc.value_at item.content (item.length - 1)
  | _ -> Plain Undefined

let keys map =
  let keys = Vec.create () in
  Table.iter map.map (fun item key -> if not (is_deleted item) then Vec.push keys key);
  keys
