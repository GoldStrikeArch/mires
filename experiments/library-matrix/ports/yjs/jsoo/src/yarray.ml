(* YArray.js and the list functions of AbstractType.js. *)

open Model

let insert list index content =
  Doc.change list (fun transaction -> Item.list_insert transaction list index content)

let get list index =
  let marker = Markers.find_marker list index in
  let rec go item index =
    if item == nil then None
    else if is_deleted item || not (is_countable item) then go item.right index
    else if index < item.length then Some (Doc.value_at item.content index)
    else go item.right (index - item.length)
  in
  if marker != Markers.no_marker then go marker.p (index - marker.index) else go list.start index

let delete list index length =
  if length > 0 then
    Doc.change list (fun transaction ->
        let marker = Markers.find_marker list index in
        let found = marker != Markers.no_marker in
        let n = ref (if found then marker.p else list.start) in
        let offset = ref (if found then index - marker.index else index) in
        (* compute the first item to be deleted *)
        while !n != nil && !offset > 0 do
          let item = !n in
          if (not (is_deleted item)) && is_countable item then begin
            if !offset < item.length then Doc.split_at transaction item !offset;
            offset := !offset - item.length
          end;
          n := item.right
        done;
        (* delete all items until done *)
        let rest = ref length in
        while !rest > 0 && !n != nil do
          let item = !n in
          if not (is_deleted item) then begin
            if !rest < item.length then Doc.split_at transaction item !rest;
            Item.delete item transaction;
            rest := !rest - item.length
          end;
          n := item.right
        done;
        if !rest > 0 then raise Value.Unexpected_case;
        Markers.update_of list index (!rest - length))

let map list f =
  let result = Vec.create () and item = ref list.start in
  while !item != nil do
    let { content; length; right; _ } = !item in
    if is_countable !item && not (is_deleted !item) then
      for i = 0 to length - 1 do
        Vec.push result (f (Doc.value_at content i))
      done;
    item := right
  done;
  result
