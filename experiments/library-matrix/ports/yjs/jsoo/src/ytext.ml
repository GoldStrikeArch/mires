(* YText.js without formatting. *)

open Js_of_ocaml
open Model

(* A position between two items, with the number of characters before it. *)
type position = { mutable before : item; mutable next : item; mutable at : int }

let forward pos =
  let item = pos.next in
  if not (is_deleted item) then pos.at <- pos.at + item.length;
  pos.before <- item;
  pos.next <- item.right

let find_position transaction parent index =
  let marker = Markers.find_marker parent index in
  let pos =
    if marker != Markers.no_marker then
      { before = marker.p.left; next = marker.p; at = marker.index }
    else { before = nil; next = parent.start; at = 0 }
  in
  let count = ref (index - pos.at) in
  while pos.next != nil && !count > 0 do
    let item = pos.next in
    if not (is_deleted item) then begin
      if !count < item.length then Doc.split_at transaction item !count;
      count := !count - item.length
    end;
    forward pos
  done;
  pos

(* The walks of [minimizeAttributeChanges] and [insertNegatedAttributes] without attributes: past
   the deleted items. *)
let skip_deleted pos =
  while pos.next != nil && is_deleted pos.next do
    forward pos
  done

let insert text index (string : Value.text) =
  let length = string##.length in
  if length > 0 then
    Doc.change text (fun transaction ->
        let pos = find_position transaction text index in
        skip_deleted pos;
        Markers.update_of text pos.at length;
        pos.next <- Item.insert_item transaction text pos.before pos.next None (Str { str = string });
        forward pos;
        skip_deleted pos)

(* [cleanupFormattingGap]: looks for formats from [start] to the next visible character. This port
   has no format contents, so it walks and finds nothing. *)
let cleanup_formatting_gap start =
  let stop = ref start in
  while !stop != nil && ((not (is_countable !stop)) || is_deleted !stop) do
    stop := !stop.right
  done;
  let item = ref start and formats = ref 0 in
  while !item != !stop do
    if (not (is_deleted !item)) && not (is_countable !item) then incr formats;
    item := !item.right
  done;
  !formats

let delete text index length =
  if length > 0 then
    Doc.change text (fun transaction ->
        let pos = find_position transaction text index in
        let start = pos.next in
        let rest = ref length in
        while !rest > 0 && pos.next != nil do
          let item = pos.next in
          if not (is_deleted item) then begin
            if !rest < item.length then Doc.split_at transaction item !rest;
            rest := !rest - item.length;
            Item.delete item transaction
          end;
          forward pos
        done;
        if start != nil && cleanup_formatting_gap start > 0 then raise Value.Unexpected_case;
        Markers.update_of text pos.at (!rest - length))

let to_string text : Value.text =
  let str = ref (Js.string "") and item = ref text.start in
  while !item != nil do
    (match !item.content with
    | Str { str = part } when (not (is_deleted !item)) && is_countable !item ->
        str := !str##concat part
    | _ -> ());
    item := !item.right
  done;
  !str
