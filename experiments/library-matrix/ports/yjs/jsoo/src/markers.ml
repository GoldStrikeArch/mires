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

(* Upstream's [null]: the list has no marker for the index. *)
let no_marker = { p = nil; index = 0; timestamp = -1 }

let find_marker list index =
  match (list.markers, list.doc) with
  | Some markers, Some doc when index <> 0 && list.start != nil ->
      let marker = if Vec.length markers = 0 then no_marker else closest_marker markers index in
      let p = ref list.start and pindex = ref 0 in
      if marker != no_marker then begin
        p := marker.p;
        pindex := marker.index;
        marker.timestamp <- next_timestamp doc
      end;
      (* iterate to right if possible *)
      let walking = ref true in
      while !walking && !p.right != nil && !pindex < index do
        let length = visible_length !p in
        if length > 0 && index < !pindex + length then walking := false
        else begin
          pindex := !pindex + length;
          p := !p.right
        end
      done;
      (* iterate to left if necessary (might be that pindex > index) *)
      while !p.left != nil && !pindex > index do
        p := !p.left;
        pindex := !pindex - visible_length !p
      done;
      (* make sure that p can't be merged with its left neighbour *)
      while
        !p.left != nil
        && !p.left.id.client = !p.id.client
        && !p.left.id.clock + !p.left.length = !p.id.clock
      do
        p := !p.left;
        pindex := !pindex - visible_length !p
      done;
      if
        marker != no_marker
        && float_of_int (abs_int (marker.index - !pindex))
           < float_of_int list.size /. float_of_int max_search_marker
      then begin
        (* adjust existing marker *)
        overwrite_marker doc marker !p !pindex;
        marker
      end
      else mark_position doc markers !p !pindex
  | _ -> no_marker

(* Moves the markers after [len] units were inserted (or, when negative, deleted) at [index]. *)
let update_marker_changes markers index len =
  for i = Vec.length markers - 1 downto 0 do
    let m = Vec.get markers i in
    let removed =
      len > 0
      && begin
           set_marker m.p false;
           (* iterate the marker to the previous undeleted countable position *)
           let p = ref m.p in
           while !p != nil && (is_deleted !p || not (is_countable !p)) do
             p := !p.left;
             if !p != nil then m.index <- m.index - visible_length !p
           done;
           if !p == nil || is_marked !p then begin
             (* the updated position is gone or is already marked *)
             Vec.remove markers i 1;
             true
           end
           else begin
             m.p <- !p;
             set_marker !p true;
             false
           end
         end
    in
    if (not removed) && (index < m.index || (len > 0 && index = m.index)) then
      m.index <- Encoder.max_int index (m.index + len)
  done

(* [update_marker_changes] for the markers of a type, if it has any. *)
let update_of list index len =
  match list.markers with Some markers -> update_marker_changes markers index len | None -> ()
