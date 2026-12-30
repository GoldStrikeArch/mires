(* One row of cells. Combined text and extended attributes live beside the packed words and are only meaningful where
   a cell's flags say so. *)

open Host
open Attributes

type t = {
  mutable data : I32.t;
  combined : Text.t Sparse.t;
  extended : Extended.t Sparse.t;
  mutable length : int;
  mutable is_wrapped : bool;
}

(* 32-bit words per cell: content, foreground, background. *)
let cell_size = 3
let fg_word = 1
let bg_word = 2

let clone line =
  {
    line with
    data = I32.copy line.data (line.length * cell_size);
    combined = Sparse.copy line.combined;
    extended = Sparse.copy line.extended;
  }

(* Reads outside of the line are 0 and writes outside are dropped: a wide character cut off at the end of a line
   reports a trimmed length one past the line, and the cursor may stand past the last column. *)
let has line index = index >= 0 && index < line.length
let word line index word = if has line index then I32.get line.data ((index * cell_size) + word) else 0

let write line index ~content ~fg ~bg =
  if has line index then begin
    let cell = index * cell_size in
    I32.set line.data cell content;
    I32.set line.data (cell + fg_word) fg;
    I32.set line.data (cell + bg_word) bg
  end

let content line index = word line index 0
let fg line index = word line index fg_word
let bg line index = word line index bg_word
let width line index = content line index lsr Content.width_shift
let has_width line index = content line index land Content.width_mask <> 0
let has_content line index = content line index land Content.has_content <> 0
let is_protected line index = bg line index land Bg.protected <> 0
let combined_text line index = Option.value (Sparse.find_opt line.combined index) ~default:Text.empty
let extended_attributes line index = Option.value (Sparse.find_opt line.extended index) ~default:Extended.none

(** The text of a cell, empty for an empty cell. *)
let text line index =
  let content = content line index in
  if content land Content.is_combined <> 0 then combined_text line index
  else
    match content land Content.codepoint_mask with
    | 0 -> Text.empty
    | codepoint -> Text.of_codepoint codepoint

let load_cell line index (cell : Cell.t) =
  cell.content <- content line index;
  cell.attributes.fg <- fg line index;
  cell.attributes.bg <- bg line index;
  if Cell.is_combined cell then cell.combined <- combined_text line index;
  if has_extended cell.attributes then cell.attributes.extended <- extended_attributes line index

let set_cell line index ({ content; attributes; combined } as cell : Cell.t) =
  if Cell.is_combined cell then Sparse.set line.combined index combined;
  if has_extended attributes then Sparse.set line.extended index attributes.extended;
  write line index ~content ~fg:attributes.fg ~bg:attributes.bg

let set_codepoint line index codepoint ~width attributes =
  if has_extended attributes then Sparse.set line.extended index attributes.extended;
  let content = codepoint lor (width lsl Content.width_shift) in
  write line index ~content ~fg:attributes.fg ~bg:attributes.bg

(** Fills the cells from [first] up to, but not including, [last]. *)
let fill_range line first last fill =
  for index = first to last - 1 do
    set_cell line index fill
  done

let create ?(is_wrapped = false) cols fill =
  let data = I32.create (cols * cell_size) in
  let line = { data; combined = Sparse.create (); extended = Sparse.create (); length = cols; is_wrapped } in
  fill_range line 0 cols fill;
  line

(** Stacks a combining character onto a cell. A width of 0 keeps the cell's width. *)
let add_codepoint line index codepoint ~width =
  let content = content line index in
  let base = content land Content.codepoint_mask in
  let stacked =
    if content land Content.is_combined <> 0 then begin
      Sparse.set line.combined index (Text.append (combined_text line index) (Text.of_codepoint codepoint));
      content
    end
    else if base <> 0 then begin
      Sparse.set line.combined index (Text.append (Text.of_codepoint base) (Text.of_codepoint codepoint));
      content land lnot Content.codepoint_mask lor Content.is_combined
    end
    else codepoint lor (1 lsl Content.width_shift)
  in
  let content =
    if width = 0 then stacked else stacked land lnot Content.width_mask lor (width lsl Content.width_shift)
  in
  write line index ~content ~fg:(fg line index) ~bg:(bg line index)

(** Replaces one half of a wide character by an empty cell. *)
let clear_half line index (fill : Cell.t) = set_codepoint line index 0 ~width:1 fill.attributes

let insert_cells line at count (fill : Cell.t) =
  let at = at mod line.length in
  if at > 0 && width line (at - 1) = 2 then clear_half line (at - 1) fill;
  if count < line.length - at then begin
    let cell = Cell.empty fill.attributes in
    for i = line.length - at - count - 1 downto 0 do
      load_cell line (at + i) cell;
      set_cell line (at + count + i) cell
    done;
    fill_range line at (at + count) fill
  end
  else fill_range line at line.length fill;
  if width line (line.length - 1) = 2 then clear_half line (line.length - 1) fill

let delete_cells line at count (fill : Cell.t) =
  let at = at mod line.length in
  if count < line.length - at then begin
    let cell = Cell.empty fill.attributes in
    for i = 0 to line.length - at - count - 1 do
      load_cell line (at + count + i) cell;
      set_cell line (at + i) cell
    done;
    fill_range line (line.length - count) line.length fill
  end
  else fill_range line at line.length fill;
  if at > 0 && width line (at - 1) = 2 then clear_half line (at - 1) fill;
  if width line at = 0 && not (has_content line at) then clear_half line at fill

let replace_cells ?(respect_protect = false) line first last fill =
  let is_open index = not (respect_protect && is_protected line index) in
  if first > 0 && width line (first - 1) = 2 && is_open (first - 1) then clear_half line (first - 1) fill;
  if last < line.length && width line (last - 1) = 2 && is_open last then clear_half line last fill;
  for index = first to min last line.length - 1 do
    if is_open index then set_cell line index fill
  done

(** Shrinking keeps the array, so growing back is free of copies. *)
let resize line cols fill =
  let old_length = line.length in
  line.length <- cols;
  if cols > old_length then begin
    if I32.length line.data < cols * cell_size then begin
      let grown = I32.create (cols * cell_size) in
      I32.blit line.data grown 0;
      line.data <- grown
    end;
    fill_range line old_length cols fill
  end
  else if cols < old_length then begin
    Sparse.truncate line.combined cols;
    Sparse.truncate line.extended cols
  end

let fill ?(respect_protect = false) line fill =
  if respect_protect then begin
    for index = 0 to line.length - 1 do
      if not (is_protected line index) then set_cell line index fill
    done
  end
  else begin
    Sparse.clear line.combined;
    Sparse.clear line.extended;
    fill_range line 0 line.length fill
  end

let copy_from line source =
  let words = source.length * cell_size in
  if line.length = source.length then I32.blit (I32.view source.data 0 words) line.data 0
  else line.data <- I32.copy source.data words;
  line.length <- source.length;
  Sparse.copy_from line.combined source.combined;
  Sparse.copy_from line.extended source.extended;
  line.is_wrapped <- source.is_wrapped

let trimmed_length line =
  let rec search index =
    if index < 0 then 0 else if has_content line index then index + width line index else search (index - 1)
  in
  search (line.length - 1)

let copy_cell line source ~from ~into =
  let bg = bg source from in
  write line into ~content:(content source from) ~fg:(fg source from) ~bg;
  if bg land Bg.has_extended <> 0 then Sparse.set line.extended into (extended_attributes source from)

(** Copies cells of a line, which may be this one, and all of its combined text from [source_col] on. *)
let copy_cells_from ?(reverse = false) line source ~source_col ~col ~count =
  if reverse then
    for i = count - 1 downto 0 do
      copy_cell line source ~from:(source_col + i) ~into:(col + i)
    done
  else
    for i = 0 to count - 1 do
      copy_cell line source ~from:(source_col + i) ~into:(col + i)
    done;
  (* Within one line, text may be overwritten before it is read. *)
  List.iter
    (fun index -> Sparse.set line.combined (index - source_col + col) (combined_text source index))
    (Sparse.indexes source.combined ~first:source_col)

(** The text of the line up to its last cell with content. *)
let trimmed_text line =
  let last = min line.length (trimmed_length line) in
  let rec collect trimmed col =
    if col >= last then trimmed
    else
      let cell = text line col in
      let cell = if Text.length cell = 0 then Text.of_string " " else cell in
      collect (Text.append trimmed cell) (col + max (width line col) 1)
  in
  collect Text.empty 0
