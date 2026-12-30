(* Rewrapping of wrapped lines when the width changes. A group is a line and the wrapped lines below it. *)

type range = { start : int; count : int }
type insertion = { start : int; lines : Buffer_line.t array }

(** The length of a line of a group, without the empty last cell that a wide character leaves when it wraps. *)
let wrapped_length group index cols =
  let line = group.(index) in
  if index = Array.length group - 1 then Buffer_line.trimmed_length line
  else
    let ends_empty = (not (Buffer_line.has_content line (cols - 1))) && Buffer_line.width line (cols - 1) = 1 in
    if ends_empty && Buffer_line.width group.(index + 1) 0 = 2 then cols - 1 else cols

(** Returns how many lines at the end of the group are left empty. *)
let unwrap_group group ~old_cols ~new_cols ~empty =
  let into = ref 0 in
  let into_col = ref (wrapped_length group 0 old_cols) in
  let from = ref 1 in
  let from_col = ref 0 in
  while !from < Array.length group do
    let from_length = wrapped_length group !from old_cols in
    let count = min (from_length - !from_col) (new_cols - !into_col) in
    Buffer_line.copy_cells_from group.(!into) group.(!from) ~source_col:!from_col ~col:!into_col ~count;
    into_col := !into_col + count;
    if !into_col = new_cols then begin
      incr into;
      into_col := 0
    end;
    from_col := !from_col + count;
    if !from_col = from_length then begin
      incr from;
      from_col := 0
    end;
    (* A wide character must not be cut at the end of the line above. *)
    if !into_col = 0 && !into <> 0 then begin
      let above = group.(!into - 1) in
      if Buffer_line.width above (new_cols - 1) = 2 then begin
        Buffer_line.copy_cells_from group.(!into) above ~source_col:(new_cols - 1) ~col:0 ~count:1;
        into_col := 1;
        Buffer_line.set_cell above (new_cols - 1) empty
      end
    end
  done;
  Buffer_line.replace_cells group.(!into) !into_col new_cols empty;
  let rec last_used last =
    if last > 0 && (last > !into || Buffer_line.trimmed_length group.(last) = 0) then last_used (last - 1) else last
  in
  let last = Array.length group - 1 in
  last - last_used last

(** Moves cells up within every group and returns the lines that are left empty. *)
let unwrap_lines (lines : Buffer_line.t Circular_list.t) ~old_cols ~new_cols ~cursor_row ~empty ~reflow_cursor_line =
  let rec end_of_group y =
    if y < lines.length && (Circular_list.get lines y).is_wrapped then end_of_group (y + 1) else y
  in
  let rec unwrap y to_remove =
    if y >= lines.length - 1 then List.rev to_remove
    else
      let last = end_of_group (y + 1) in
      let has_cursor = cursor_row >= y && cursor_row < last in
      let count =
        if last - y > 1 && (reflow_cursor_line || not has_cursor) then
          let group = Array.init (last - y) (fun i -> Circular_list.get lines (y + i)) in
          unwrap_group group ~old_cols ~new_cols ~empty
        else 0
      in
      unwrap last (if count > 0 then { start = last - count; count } :: to_remove else to_remove)
  in
  unwrap 0 []

(** Takes the emptied lines out in one pass and returns how many there were. *)
let remove_lines (lines : _ Circular_list.t) ranges =
  let rec remove index removed kept = function
    | ({ start; count } : range) :: ranges when start = index ->
        lines.observer.on_delete ~index:(start - removed) ~amount:count;
        remove (start + count) (removed + count) kept ranges
    | ranges when index < lines.length -> remove (index + 1) removed (Circular_list.get lines index :: kept) ranges
    | _ -> (removed, List.rev kept)
  in
  let removed, kept = remove 0 0 [] ranges in
  List.iteri (Circular_list.set lines) kept;
  lines.length <- List.length kept;
  removed

(** The line lengths of a group at a smaller width. A line is one cell shorter if a wide character would be cut. *)
let narrower_lengths group ~old_cols ~new_cols =
  let needed = Array.mapi (fun i _ -> wrapped_length group i old_cols) group |> Array.fold_left ( + ) 0 in
  (* [col] is where the new line would end, in the old line [line]. *)
  let rec collect lengths available line col =
    if available >= needed then Array.of_list (List.rev lengths)
    else if needed - available < new_cols then collect ((needed - available) :: lengths) needed line col
    else
      let col = col + new_cols in
      let old_length = wrapped_length group line old_cols in
      let line, col = if col > old_length then (line + 1, col - old_length) else (line, col) in
      let cuts_wide = Buffer_line.width group.(line) (col - 1) = 2 in
      let length = if cuts_wide then new_cols - 1 else new_cols in
      collect (length :: lengths) (available + length) line (if cuts_wide then col - 1 else col)
  in
  collect [] 0 0 0

(** Rewraps a group to a smaller width. Returns by how many lines it grows, which is -1 if a line of empty cells needs
    none at all, and those lines. *)
let wrap_group group ~old_cols ~new_cols ~empty =
  let old_count = Array.length group in
  let lengths = narrower_lengths group ~old_cols ~new_cols in
  let lines_to_add = Array.length lengths - old_count in
  let from_col = ref (Buffer_line.trimmed_length group.(old_count - 1)) in
  let added = Array.init (max lines_to_add 0) (fun _ -> Buffer_line.create ~is_wrapped:true new_cols empty) in
  let wrapped = Array.append group added in

  (* Backwards, because the cells move down within the same lines. *)
  let from = ref (old_count - 1) in
  let into = ref (Array.length lengths - 1) in
  let length_at index = if index >= 0 then lengths.(index) else 0 in
  let into_col = ref (length_at !into) in
  while !from >= 0 && !into >= 0 do
    let count = min !from_col !into_col in
    from_col := !from_col - count;
    into_col := !into_col - count;
    Buffer_line.copy_cells_from ~reverse:true wrapped.(!into) group.(!from) ~source_col:!from_col ~col:!into_col ~count;
    if !into_col = 0 then begin
      decr into;
      into_col := length_at !into
    end;
    if !from_col = 0 then begin
      decr from;
      from_col := wrapped_length group (max !from 0) old_cols
    end
  done;

  (* A wide character that moved to the next line leaves an empty cell. *)
  Array.iteri (fun i length -> if length < new_cols then Buffer_line.set_cell wrapped.(i) length empty) lengths;
  (lines_to_add, added)

(** Puts the added lines into the list in one pass, dropping lines at the start that do not fit. [insertions] start with
    the last one. *)
let insert_lines (lines : _ Circular_list.t) insertions inserted =
  let originals = Array.init lines.length (Circular_list.get_opt lines) in
  let original_count = lines.length in
  let max_length = Circular_list.max_length lines in
  lines.length <- min max_length (original_count + inserted);
  let rec place index original inserted_so_far events = function
    | _ when index < 0 -> events
    | insertion :: insertions when insertion.start > original + inserted_so_far ->
        let count = Array.length insertion.lines in
        Array.iteri (fun i line -> Circular_list.set_unchecked lines (index - count + 1 + i) line) insertion.lines;
        let event : range = { start = original + 1; count } in
        place (index - count) original (inserted_so_far + count) (event :: events) insertions
    | insertions ->
        if original >= 0 then Option.iter (Circular_list.set lines index) originals.(original);
        place (index - 1) (original - 1) inserted_so_far events insertions
  in
  let events = place (lines.length - 1) (original_count - 1) 0 [] insertions in
  let emit emitted ({ start; count } : range) =
    lines.observer.on_insert ~index:(start + emitted) ~amount:count;
    emitted + count
  in
  ignore (List.fold_left emit 0 events);
  let overflow = original_count + inserted - max_length in
  if overflow > 0 then lines.observer.on_trim overflow
