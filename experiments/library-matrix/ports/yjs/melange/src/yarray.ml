(* YArray.js and the list functions of AbstractType.js. *)

open Model

let insert list index content =
  Doc.change list (fun [@u] transaction -> Item.list_insert transaction list index content)

(* Where to start looking for [index], and the units that are left from there. *)
let start_from list index =
  match Markers.find_marker list index with
  | Some marker -> (Some marker.p, index - marker.index)
  | None -> (list.start, index)

let get list index =
  let rec go link index =
    match link with
    | None -> None
    | Some item when is_deleted item || not (is_countable item) -> go item.right index
    | Some item ->
        if index < item.length then Some (Doc.value_at item.content index)
        else go item.right (index - item.length)
  in
  let link, index = start_from list index in
  go link index

let delete list index length =
  if length > 0 then
    Doc.change list (fun [@u] transaction ->
        (* compute the first item to be deleted *)
        let rec find_first link index =
          match link with
          | Some item when index > 0 ->
              if is_deleted item || not (is_countable item) then find_first item.right index
              else begin
                if index < item.length then Doc.split_at transaction item index;
                find_first item.right (index - item.length)
              end
          | _ -> link
        in
        (* delete all items until done *)
        let rec go link rest =
          match link with
          | Some item when rest > 0 ->
              if is_deleted item then go item.right rest
              else begin
                if rest < item.length then Doc.split_at transaction item rest;
                Item.delete item transaction;
                go item.right (rest - item.length)
              end
          | _ -> rest
        in
        let link, offset = start_from list index in
        let rest = go (find_first link offset) length in
        if rest > 0 then raise Value.Unexpected_case;
        Markers.update_of list index (rest - length))

let map list (f : (value -> 'a)[@u]) =
  let result = Vec.create () in
  let rec go = function
    | Some item ->
        if is_countable item && not (is_deleted item) then
          for i = 0 to item.length - 1 do
            Vec.push result (f (Doc.value_at item.content i) [@u])
          done;
        go item.right
    | None -> ()
  in
  go list.start;
  result
