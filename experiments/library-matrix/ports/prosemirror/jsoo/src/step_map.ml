(* The ranges that a step replaced. Positions are mapped through them; with an [assoc] below zero, a position stays
   before inserted content. *)

type range = { start : int; old_size : int; new_size : int }

(* An inverted map shares the ranges, and swaps their sizes. *)
type t = { ranges : range array; inverted : bool }

(* Where a position inside a replaced range was: enough to find it again in the inverse of the map. *)
type recovery = { range : int; offset : int }

(* What was deleted around a position. [side] is the side that the position was associated with. *)
type deletion = { before : bool; after : bool; across : bool; side : bool }
type result = { pos : int; deletion : deletion; recover : recovery option }

let empty = { ranges = [||]; inverted = false }
let of_ranges ranges = { ranges; inverted = false }
let invert map = { map with inverted = not map.inverted }
let sizes map range = if map.inverted then (range.new_size, range.old_size) else (range.old_size, range.new_size)
let nothing_deleted = { before = false; after = false; across = false; side = false }

let merge_deletions a b =
  { before = a.before || b.before; after = a.after || b.after; across = a.across || b.across; side = a.side || b.side }

let deleted_before { before; across; _ } = before || across
let deleted_after { after; across; _ } = after || across

let recover map { range; offset } =
  let rec go i diff =
    if i = range then map.ranges.(i).start + diff + offset
    else
      let { old_size; new_size; _ } = map.ranges.(i) in
      go (i + 1) (if map.inverted then 0 else diff + new_size - old_size)
  in
  go 0 0

let map_in_range pos ~assoc ~start ~stop ~new_size ~diff =
  let side = if start = stop then assoc else if pos = start then -1 else if pos = stop then 1 else assoc in
  start + diff + if side < 0 then 0 else new_size

let map ?(assoc = 1) map pos =
  let rec go i diff =
    if i = Array.length map.ranges then pos + diff
    else
      let range = map.ranges.(i) in
      let start = if map.inverted then range.start - diff else range.start in
      let old_size, new_size = sizes map range in
      let stop = start + old_size in
      if start > pos then pos + diff
      else if pos <= stop then map_in_range pos ~assoc ~start ~stop ~new_size ~diff
      else go (i + 1) (diff + new_size - old_size)
  in
  go 0 0

let map_result ?(assoc = 1) map pos =
  let outside diff = { pos = pos + diff; deletion = nothing_deleted; recover = None } in
  let rec go i diff =
    if i = Array.length map.ranges then outside diff
    else
      let range = map.ranges.(i) in
      let start = if map.inverted then range.start - diff else range.start in
      let old_size, new_size = sizes map range in
      let stop = start + old_size in
      if start > pos then outside diff
      else if pos <= stop then
        let at_kept_edge = pos = if assoc < 0 then start else stop in
        let deletion =
          if old_size = 0 then nothing_deleted
          else
            let before = pos = stop and after = pos = start in
            { before; after; across = not (before || after); side = not at_kept_edge }
        in
        let recover = if at_kept_edge then None else Some { range = i; offset = pos - start } in
        { pos = map_in_range pos ~assoc ~start ~stop ~new_size ~diff; deletion; recover }
      else go (i + 1) (diff + new_size - old_size)
  in
  go 0 0

(* Folds over the ranges with their positions on both sides. *)
let fold f initial map =
  let visit (result, diff) range =
    let old_start = if map.inverted then range.start - diff else range.start in
    let new_start = if map.inverted then range.start else range.start + diff in
    let old_size, new_size = sizes map range in
    let result = f result ~old_start ~old_stop:(old_start + old_size) ~new_start ~new_stop:(new_start + new_size) in
    (result, diff + new_size - old_size)
  in
  fst (Array.fold_left visit (initial, 0) map.ranges)

(* Walks the ranges of a map with their positions in the documents before (a) and after it (b). *)
type cursor = {
  map : t;
  mutable next : int;
  mutable from_a : int;
  mutable from_b : int;
  mutable deleted : int;
  mutable inserted : int;
  mutable offset : int;
}

(* The position of a cursor behind the last range. *)
let at_end = 1_000_000_000

let advance cursor =
  cursor.offset <- cursor.offset + cursor.inserted - cursor.deleted;
  if cursor.next = Array.length cursor.map.ranges then begin
    cursor.from_a <- at_end;
    cursor.from_b <- at_end;
    cursor.deleted <- 0;
    cursor.inserted <- 0
  end
  else begin
    let range = cursor.map.ranges.(cursor.next) in
    let deleted, inserted = sizes cursor.map range in
    cursor.next <- cursor.next + 1;
    cursor.deleted <- deleted;
    cursor.inserted <- inserted;
    cursor.from_a <- (if cursor.map.inverted then range.start - cursor.offset else range.start);
    cursor.from_b <- (if cursor.map.inverted then range.start else range.start + cursor.offset)
  end

let walk map =
  let cursor = { map; next = 0; from_a = 0; from_b = 0; deleted = 0; inserted = 0; offset = 0 } in
  advance cursor;
  cursor

(* One map with the effect of [a] followed by [b]. *)
let compose a b =
  let first = walk a and second = walk b in
  (* Takes in the ranges of both maps that touch the current one, which goes up to [stop] in the middle document. *)
  let rec absorb start ~deleted ~inserted ~stop =
    let take cursor from size =
      let overlap = min (from + size) stop - from in
      let deleted = deleted + cursor.deleted - overlap and inserted = inserted + cursor.inserted - overlap in
      advance cursor;
      absorb start ~deleted ~inserted ~stop:(max stop (from + size))
    in
    if first.from_b < second.from_a && first.from_b < stop then take first first.from_b first.inserted
    else if second.from_a < stop then take second second.from_a second.deleted
    else { start; old_size = deleted; new_size = inserted }
  in
  let begin_range cursor start stop =
    let { deleted; inserted; _ } = cursor in
    advance cursor;
    absorb start ~deleted ~inserted ~stop
  in
  if Array.length a.ranges = 0 then b
  else if Array.length b.ranges = 0 then a
  else begin
    let ranges = Dynarray.create () in
    while first.from_a <> at_end || second.from_a <> at_end do
      Dynarray.add_last ranges
        (if first.from_b < second.from_a then begin_range first first.from_a (first.from_b + first.inserted)
         else begin_range second (second.from_a - first.offset) (second.from_a + second.deleted))
    done;
    of_ranges (Dynarray.to_array ranges)
  end
