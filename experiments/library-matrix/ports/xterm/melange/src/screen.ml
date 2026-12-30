(* One screen with its scrollback: the [Buffer] of the original. *)

module Int_set = Set.Make (Int)

type options = { scrollback : int; reflow_cursor_line : bool }

(** What DECSC saves. *)
type saved_cursor = { mutable x : int; mutable y : int; fg : int; bg : int; charset : Charset.t option }

type t = {
  has_scrollback : bool;
  options : options;
  links : Links.t;
  mutable cols : int;
  mutable rows : int;
  mutable markers : Links.Markers.t;
  mutable lines : Buffer_line.t Circular_list.t;
  mutable ydisp : int;  (** First row of the viewport, as an index into [lines]. *)
  mutable ybase : int;  (** First row of the screen. *)
  mutable x : int;  (** Column of the cursor, one past the last before a wrap. *)
  mutable y : int;  (** Row of the cursor, relative to the screen. *)
  mutable scroll_top : int;
  mutable scroll_bottom : int;
  mutable tabs : Int_set.t;
  mutable saved : saved_cursor;
}

let tab_stop_width = 8

let max_lines { scrollback; _ } ~has_scrollback ~rows = if has_scrollback then rows + scrollback else rows

let rec add_tab_stops screen from =
  if from < screen.cols then begin
    screen.tabs <- Int_set.add from screen.tabs;
    add_tab_stops screen (from + tab_stop_width)
  end

let create ~has_scrollback options links ~cols ~rows =
  let markers = Links.Markers.create links in
  let max_length = max_lines options ~has_scrollback ~rows in
  let screen =
    {
      has_scrollback;
      options;
      links;
      cols;
      rows;
      markers;
      lines = Circular_list.create max_length (Links.Markers.observer markers);
      ydisp = 0;
      ybase = 0;
      x = 0;
      y = 0;
      scroll_top = 0;
      scroll_bottom = rows - 1;
      tabs = Int_set.empty;
      saved = { x = 0; y = 0; fg = 0; bg = 0; charset = None };
    }
  in
  add_tab_stops screen 0;
  screen

(** Leaves what DECSC saved. *)
let clear ({ has_scrollback; options; links; rows; _ } as screen) =
  screen.ydisp <- 0;
  screen.ybase <- 0;
  screen.x <- 0;
  screen.y <- 0;
  screen.markers <- Links.Markers.create links;
  screen.lines <-
    Circular_list.create (max_lines options ~has_scrollback ~rows) (Links.Markers.observer screen.markers);
  screen.scroll_top <- 0;
  screen.scroll_bottom <- rows - 1;
  screen.tabs <- Int_set.empty;
  add_tab_stops screen 0

(** Index in [lines] of the cursor's row. *)
let row screen = screen.ybase + screen.y

let cursor_line screen = Circular_list.get screen.lines (row screen)
let blank_line ?is_wrapped screen attributes = Buffer_line.create ?is_wrapped screen.cols (Cell.empty attributes)

let fill_viewport_rows screen attributes =
  if screen.lines.length = 0 then
    for _ = 1 to screen.rows do
      Circular_list.push screen.lines (blank_line screen attributes)
    done

let resize_lines screen cols empty =
  for i = 0 to screen.lines.length - 1 do
    Buffer_line.resize (Circular_list.get screen.lines i) cols empty
  done

(** Adds or removes rows and returns how far the cursor moves down for it. *)
let resize_rows ({ lines; _ } as screen) ~new_cols ~new_rows ~empty =
  let add_to_y = ref 0 in
  for _ = screen.rows + 1 to new_rows do
    if lines.length < new_rows + screen.ybase then
      if screen.ybase > 0 && lines.length <= row screen + !add_to_y + 1 then begin
        (* There is scrollback and nothing below the cursor: scroll up. *)
        screen.ybase <- screen.ybase - 1;
        incr add_to_y;
        if screen.ydisp > 0 then screen.ydisp <- screen.ydisp - 1
      end
      else Circular_list.push lines (Buffer_line.create new_cols empty)
  done;
  for _ = new_rows + 1 to screen.rows do
    if lines.length > new_rows + screen.ybase then
      if lines.length > row screen + 1 then (* A line below the cursor. *) Circular_list.pop lines
      else begin
        screen.ybase <- screen.ybase + 1;
        screen.ydisp <- screen.ydisp + 1
      end
  done;
  !add_to_y

let reflow_larger ({ lines; saved; options = { reflow_cursor_line; _ }; _ } as screen) ~new_cols ~new_rows ~empty =
  let to_remove =
    Reflow.unwrap_lines lines ~old_cols:screen.cols ~new_cols ~cursor_row:(row screen) ~empty ~reflow_cursor_line
  in
  if to_remove <> [] then begin
    let removed = Reflow.remove_lines lines to_remove in
    for _ = 1 to removed do
      if screen.ybase = 0 then begin
        if screen.y > 0 then screen.y <- screen.y - 1;
        if lines.length < new_rows then Circular_list.push lines (Buffer_line.create new_cols empty)
      end
      else begin
        if screen.ydisp = screen.ybase then screen.ydisp <- screen.ydisp - 1;
        screen.ybase <- screen.ybase - 1
      end
    done;
    saved.y <- max (saved.y - removed) 0
  end

(** Makes room on the screen for one of the [inserted] lines. *)
let move_viewport_down ({ lines; _ } as screen) ~new_rows ~inserted =
  if screen.ybase > 0 then begin
    let filled = min (Circular_list.max_length lines) (lines.length + inserted) in
    if screen.ybase < filled - new_rows then begin
      if screen.ybase = screen.ydisp then screen.ydisp <- screen.ydisp + 1;
      screen.ybase <- screen.ybase + 1
    end
  end
  else if screen.y < new_rows - 1 then begin
    screen.y <- screen.y + 1;
    Circular_list.pop lines
  end
  else begin
    screen.ybase <- screen.ybase + 1;
    screen.ydisp <- screen.ydisp + 1
  end

let reflow_smaller ({ lines; saved; options = { reflow_cursor_line; _ }; _ } as screen) ~new_cols ~new_rows ~empty =
  let rec start_of_group y = if y > 0 && (Circular_list.get lines y).is_wrapped then start_of_group (y - 1) else y in
  let needs_wrap y =
    match Circular_list.get_opt lines y with
    | Some line -> line.is_wrapped || Buffer_line.trimmed_length line > new_cols
    | None -> false
  in
  (* Backwards, because lines at the start may be trimmed. *)
  let rec wrap last insertions inserted =
    if last <= 0 then (insertions, inserted)
    else if not (needs_wrap (last - 1)) then wrap (last - 1) insertions inserted
    else
      let start = start_of_group (last - 1) in
      let has_cursor = row screen >= start && row screen < last in
      if has_cursor && not reflow_cursor_line then wrap start insertions inserted
      else begin
        let group = Array.init (last - start) (fun i -> Circular_list.get lines (start + i)) in
        let lines_to_add, added = Reflow.wrap_group group ~old_cols:screen.cols ~new_cols ~empty in
        let filled = if screen.ybase = 0 && screen.y <> lines.length - 1 then screen.y else lines.length in
        let trimmed = max 0 (filled - Circular_list.max_length lines + lines_to_add) in
        let insertion : Reflow.insertion = { start = last + inserted; lines = added } in
        let insertions = if lines_to_add > 0 then insertion :: insertions else insertions in
        let inserted = inserted + Array.length added in
        for _ = 1 to lines_to_add - trimmed do
          move_viewport_down screen ~new_rows ~inserted
        done;
        saved.y <- min (saved.y + lines_to_add) (screen.ybase + new_rows - 1);
        wrap start insertions inserted
      end
  in
  let insertions, inserted = wrap lines.length [] 0 in
  if insertions <> [] then Reflow.insert_lines lines (List.rev insertions) inserted

let resize ({ lines; saved; has_scrollback; options; _ } as screen) new_cols new_rows =
  let empty = Cell.empty (Attributes.create ()) in
  let new_max_length = max_lines options ~has_scrollback ~rows:new_rows in
  if new_max_length > Circular_list.max_length lines then Circular_list.set_max_length lines new_max_length;

  if lines.length > 0 then begin
    if screen.cols < new_cols then resize_lines screen new_cols empty;
    let add_to_y = resize_rows screen ~new_cols ~new_rows ~empty in
    if new_max_length < Circular_list.max_length lines then begin
      let excess = lines.length - new_max_length in
      if excess > 0 then begin
        Circular_list.trim_start lines excess;
        screen.ybase <- max (screen.ybase - excess) 0;
        screen.ydisp <- max (screen.ydisp - excess) 0;
        saved.y <- max (saved.y - excess) 0
      end;
      Circular_list.set_max_length lines new_max_length
    end;
    screen.x <- min screen.x (new_cols - 1);
    screen.y <- min screen.y (new_rows - 1) + add_to_y;
    saved.x <- min saved.x (new_cols - 1);
    screen.scroll_top <- 0
  end;
  screen.scroll_bottom <- new_rows - 1;

  if has_scrollback then
    if new_cols > screen.cols then reflow_larger screen ~new_cols ~new_rows ~empty
    else if new_cols < screen.cols then begin
      reflow_smaller screen ~new_cols ~new_rows ~empty;
      resize_lines screen new_cols empty
    end;
  screen.cols <- new_cols;
  screen.rows <- new_rows

let clamp_col screen col = if col >= screen.cols then screen.cols - 1 else max col 0

let previous_stop screen from =
  let rec search col = if Int_set.mem col screen.tabs || col <= 0 then col else search (col - 1) in
  clamp_col screen (search (from - 1))

let next_stop screen from =
  let rec search col = if Int_set.mem col screen.tabs || col >= screen.cols then col else search (col + 1) in
  clamp_col screen (search (from + 1))

(** Continues the tab stops after a resize from the last one before [col]. *)
let extend_tab_stops screen col =
  add_tab_stops screen (if Int_set.mem col screen.tabs then col else previous_stop screen col)
