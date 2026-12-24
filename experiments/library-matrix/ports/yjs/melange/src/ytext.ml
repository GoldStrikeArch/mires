(* YText.js without formatting. *)

open Model

(* A position between two items, with the number of characters before it. *)
type position = { mutable before : item option; mutable next : item option; mutable at : int }

let forward pos item =
  if not (is_deleted item) then pos.at <- pos.at + item.length;
  pos.before <- Some item;
  pos.next <- item.right

let find_position transaction parent index =
  let marker = Markers.find_marker parent index in
  let pos =
    match marker with
    | Some { p; index; _ } -> { before = p.left; next = Some p; at = index }
    | None -> { before = None; next = parent.start; at = 0 }
  in
  let rec go count =
    match pos.next with
    | Some item when count > 0 ->
        if is_deleted item then begin
          forward pos item;
          go count
        end
        else begin
          if count < item.length then Doc.split_at transaction item count;
          forward pos item;
          go (count - item.length)
        end
    | _ -> ()
  in
  go (index - pos.at);
  pos

(* The walks of [minimizeAttributeChanges] and [insertNegatedAttributes] without attributes: past
   the deleted items. *)
let rec skip_deleted pos =
  match pos.next with
  | Some item when is_deleted item ->
      forward pos item;
      skip_deleted pos
  | _ -> ()

let insert text index string =
  if String.length string > 0 then
    Doc.change text (fun [@u] transaction ->
        let pos = find_position transaction text index in
        skip_deleted pos;
        Markers.update_of text pos.at (String.length string);
        let item = Item.insert_item transaction text pos.before pos.next None (Str { str = string }) in
        forward pos item;
        skip_deleted pos)

(* [cleanupFormattingGap]: looks for formats from [start] to the next visible character. This port
   has no format contents, so it walks and finds nothing. *)
let cleanup_formatting_gap start =
  let rec find_end = function
    | Some item when (not (is_countable item)) || is_deleted item -> find_end item.right
    | link -> link
  in
  let stop = find_end (Some start) in
  let rec count link formats =
    match link with
    | Some item when link != stop ->
        count item.right (if (not (is_deleted item)) && not (is_countable item) then formats + 1 else formats)
    | _ -> formats
  in
  count (Some start) 0

let delete text index length =
  if length > 0 then
    Doc.change text (fun [@u] transaction ->
        let pos = find_position transaction text index in
        let start = pos.next in
        let rec go rest =
          match pos.next with
          | Some item when rest > 0 ->
              if is_deleted item then begin
                forward pos item;
                go rest
              end
              else begin
                if rest < item.length then Doc.split_at transaction item rest;
                Item.delete item transaction;
                forward pos item;
                go (rest - item.length)
              end
          | _ -> rest
        in
        let rest = go length in
        (match start with
        | Some start when cleanup_formatting_gap start > 0 -> raise Value.Unexpected_case
        | _ -> ());
        Markers.update_of text pos.at (rest - length))

let to_string text =
  let rec go link str =
    match link with
    | None -> str
    | Some item -> (
        match item.content with
        | Str { str = part } when (not (is_deleted item)) && is_countable item -> go item.right (str ^ part)
        | _ -> go item.right str)
  in
  go text.start ""
