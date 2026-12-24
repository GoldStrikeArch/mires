(* The search markers of AbstractType.js: up to 80 remembered positions per list, by which an index
   is found without walking from the start. *)

open Model

let max_search_marker = 80
let abs_int (x : int) = if x < 0 then -x else x

let next_timestamp doc =
  let timestamp = doc.marker_timestamp in
  doc.marker_timestamp <- timestamp + 1;
  timestamp

let overwrite_marker doc marker p index =
  set_marker marker.p false;
  marker.p <- p;
  set_marker p true;
  marker.index <- index;
  marker.timestamp <- next_timestamp doc

let mark_position doc markers p index =
  if Vec.length markers >= max_search_marker then begin
    (* override the oldest marker *)
    let marker = ref (Vec.get markers 0) in
    for i = 1 to Vec.length markers - 1 do
      let b = Vec.get markers i in
      if !marker.timestamp >= b.timestamp then marker := b
    done;
    overwrite_marker doc !marker p index;
    !marker
  end
  else begin
    set_marker p true;
    let marker = { p; index; timestamp = next_timestamp doc } in
    Vec.push markers marker;
    marker
  end

(* The marker that is closest to [index]; there is at least one. *)
let closest_marker markers index =
  let marker = ref (Vec.get markers 0) in
  for i = 1 to Vec.length markers - 1 do
    let b = Vec.get markers i in
    if abs_int (index - !marker.index) >= abs_int (index - b.index) then marker := b
  done;
  !marker

let visible_length item = if (not (is_deleted item)) && is_countable item then item.length else 0

let find_marker list index =
  match (list.start, list.markers, list.doc) with
  | Some start, Some markers, Some doc when index <> 0 -> (
      let marker = if Vec.length markers = 0 then None else Some (closest_marker markers index) in
      let p = ref start and pindex = ref 0 in
      (match marker with
      | Some marker ->
          p := marker.p;
          pindex := marker.index;
          marker.timestamp <- next_timestamp doc
      | None -> ());
      (* iterate to right if possible *)
      let walking = ref true in
      while !walking do
        match !p.right with
        | Some right when !pindex < index ->
            let length = visible_length !p in
            if length > 0 && index < !pindex + length then walking := false
            else begin
              pindex := !pindex + length;
              p := right
            end
        | _ -> walking := false
      done;
      (* iterate to left if necessary (might be that pindex > index) *)
      walking := true;
      while !walking do
        match !p.left with
        | Some left when !pindex > index ->
            p := left;
            pindex := !pindex - visible_length left
        | _ -> walking := false
      done;
      (* make sure that p can't be merged with its left neighbour *)
      walking := true;
      while !walking do
        match !p.left with
        | Some left
          when left.id.client = !p.id.client && left.id.clock + left.length = !p.id.clock ->
            p := left;
            pindex := !pindex - visible_length left
        | _ -> walking := false
      done;
      match marker with
      | Some marker
        when float_of_int (abs_int (marker.index - !pindex))
             < float_of_int list.size /. float_of_int max_search_marker ->
          (* adjust existing marker *)
          overwrite_marker doc marker !p !pindex;
          Some marker
      | _ -> Some (mark_position doc markers !p !pindex))
  | _ -> None

(* Moves the markers after [len] units were inserted (or, when negative, deleted) at [index]. *)
let update_marker_changes markers index len =
  for i = Vec.length markers - 1 downto 0 do
    let m = Vec.get markers i in
    let removed =
      len > 0
      && begin
           set_marker m.p false;
           (* iterate the marker to the previous undeleted countable position *)
           let p = ref (Some m.p) and walking = ref true in
           while !walking do
             match !p with
             | Some item when is_deleted item || not (is_countable item) -> (
                 p := item.left;
                 match item.left with
                 | Some left -> m.index <- m.index - visible_length left
                 | None -> ())
             | _ -> walking := false
           done;
           match !p with
           | Some item when not (is_marked item) ->
               m.p <- item;
               set_marker item true;
               false
           | _ ->
               (* the updated position is gone or is already marked *)
               Vec.remove markers i 1;
               true
         end
    in
    if (not removed) && (index < m.index || (len > 0 && index = m.index)) then
      m.index <- Encoder.max_int index (m.index + len)
  done

(* [update_marker_changes] for the markers of a type, if it has any. *)
let update_of list index len =
  match list.markers with Some markers -> update_marker_changes markers index len | None -> ()
