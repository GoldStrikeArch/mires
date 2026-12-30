(* Erasing, inserting, deleting and scrolling of cells and lines. *)

open State

(** Erases the cells of a row from [first] up to, but not including, [last]. *)
let erase_cells state y first last ~clear_wrap ~respect_protect =
  let ({ lines; ybase; _ } : Screen.t) = screen state in
  match Circular_list.get_opt lines (ybase + y) with
  | Some line ->
      Buffer_line.replace_cells line first last (erase_cell state) ~respect_protect;
      if clear_wrap then line.is_wrapped <- false
  | None -> ()

let reset_line state y ~respect_protect =
  let ({ lines; ybase; markers; _ } : Screen.t) = screen state in
  match Circular_list.get_opt lines (ybase + y) with
  | Some line ->
      Buffer_line.fill line (erase_cell state) ~respect_protect;
      Links.Markers.clear_line markers (ybase + y);
      line.is_wrapped <- false
  | None -> ()

let erase_scrollback (screen : Screen.t) =
  let scrollback = screen.lines.length - screen.rows in
  if scrollback > 0 then begin
    Circular_list.trim_start screen.lines scrollback;
    screen.ybase <- max (screen.ybase - scrollback) 0;
    screen.ydisp <- max (screen.ydisp - scrollback) 0
  end

let erase_in_display ~respect_protect state params =
  let { dirty_rows; screens = { cols; rows; _ }; _ } = state in
  restrict_cursor state ~max_col:cols;
  let ({ x; y; lines; _ } as screen : Screen.t) = screen state in
  match Params.get params 0 with
  | 0 ->
      Dirty_rows.mark dirty_rows y;
      erase_cells state y x cols ~clear_wrap:(x = 0) ~respect_protect;
      for row = y + 1 to rows - 1 do
        reset_line state row ~respect_protect
      done;
      Dirty_rows.mark dirty_rows rows
  | 1 ->
      Dirty_rows.mark dirty_rows y;
      erase_cells state y 0 (x + 1) ~clear_wrap:true ~respect_protect;
      (* The original leaves out the scrollback here and changes line y + 1 of it. *)
      if x + 1 >= cols then (Circular_list.get lines (y + 1)).is_wrapped <- false;
      for row = y - 1 downto 0 do
        reset_line state row ~respect_protect
      done;
      Dirty_rows.mark dirty_rows 0
  | 2 ->
      Dirty_rows.mark dirty_rows (rows - 1);
      for row = rows - 1 downto 0 do
        reset_line state row ~respect_protect
      done;
      Dirty_rows.mark dirty_rows 0
  | 3 -> erase_scrollback screen
  | _ -> ()

let erase_in_line ~respect_protect state params =
  let cols = state.screens.cols in
  restrict_cursor state ~max_col:cols;
  let ({ x; y; _ } : Screen.t) = screen state in
  (match Params.get params 0 with
  | 0 -> erase_cells state y x cols ~clear_wrap:(x = 0) ~respect_protect
  | 1 -> erase_cells state y 0 (x + 1) ~clear_wrap:false ~respect_protect
  | 2 -> erase_cells state y 0 cols ~clear_wrap:true ~respect_protect
  | _ -> ());
  mark_cursor_row state

(** Changes the cursor's line, starting at the cursor. *)
let edit_line state edit =
  restrict_cursor state;
  let screen = screen state in
  match Circular_list.get_opt screen.lines (Screen.row screen) with
  | Some line ->
      edit line screen.x;
      mark_cursor_row state
  | None -> ()

let insert_chars state params =
  edit_line state (fun line x -> Buffer_line.insert_cells line x (Params.count params) (erase_cell state))

let delete_chars state params =
  edit_line state (fun line x -> Buffer_line.delete_cells line x (Params.count params) (erase_cell state))

let erase_chars state params =
  edit_line state (fun line x -> Buffer_line.replace_cells line x (offset x (Params.count params)) (erase_cell state))

let is_in_scroll_region state =
  let ({ y; scroll_top; scroll_bottom; _ } : Screen.t) = screen state in
  y >= scroll_top && y <= scroll_bottom

(** Repeatedly takes one line out and puts a blank one in elsewhere. *)
let rotate_lines state params ~from ~into attributes =
  let screen = screen state in
  for _ = 1 to Params.count params do
    Circular_list.remove screen.lines (screen.ybase + from);
    Circular_list.insert screen.lines (screen.ybase + into) (Screen.blank_line screen attributes)
  done

let insert_lines state params =
  restrict_cursor state;
  if is_in_scroll_region state then begin
    let ({ y; scroll_bottom; _ } as screen : Screen.t) = screen state in
    rotate_lines state params ~from:scroll_bottom ~into:y (erase_attributes state);
    Dirty_rows.mark_range state.dirty_rows y scroll_bottom;
    screen.x <- 0
  end

let delete_lines state params =
  restrict_cursor state;
  if is_in_scroll_region state then begin
    let ({ y; scroll_bottom; _ } as screen : Screen.t) = screen state in
    rotate_lines state params ~from:y ~into:scroll_bottom (erase_attributes state);
    Dirty_rows.mark_range state.dirty_rows y scroll_bottom;
    screen.x <- 0
  end

let scroll_up state params =
  let ({ scroll_top; scroll_bottom; _ } : Screen.t) = screen state in
  rotate_lines state params ~from:scroll_top ~into:scroll_bottom (erase_attributes state);
  mark_scroll_region state

let scroll_down state params =
  let ({ scroll_top; scroll_bottom; _ } : Screen.t) = screen state in
  rotate_lines state params ~from:scroll_bottom ~into:scroll_top (Attributes.create ());
  mark_scroll_region state

(** Changes every line of the scroll region if the cursor is inside of it. *)
let edit_region state edit =
  if is_in_scroll_region state then begin
    let ({ lines; ybase; scroll_top; scroll_bottom; _ } : Screen.t) = screen state in
    for y = scroll_top to scroll_bottom do
      let line = Circular_list.get lines (ybase + y) in
      edit line;
      line.is_wrapped <- false
    done;
    mark_scroll_region state
  end

let scroll_left state params =
  edit_region state (fun line -> Buffer_line.delete_cells line 0 (Params.count params) (erase_cell state))

let scroll_right state params =
  edit_region state (fun line -> Buffer_line.insert_cells line 0 (Params.count params) (erase_cell state))

let insert_columns state params =
  let x = (screen state).x in
  edit_region state (fun line -> Buffer_line.insert_cells line x (Params.count params) (erase_cell state))

let delete_columns state params =
  let x = (screen state).x in
  edit_region state (fun line -> Buffer_line.delete_cells line x (Params.count params) (erase_cell state))

(** DECSCA. *)
let select_protected { attributes; _ } params =
  match Params.get params 0 with
  | 1 -> attributes.bg <- attributes.bg lor Attributes.Bg.protected
  | 0 | 2 -> attributes.bg <- attributes.bg land lnot Attributes.Bg.protected
  | _ -> ()

(** DECALN: fills the screen with E. *)
let screen_alignment_pattern state =
  let { attributes = { fg; bg; _ }; screens = { rows; _ }; _ } = state in
  let cell = Cell.create (Char.code 'E') (Attributes.create ~fg ~bg ()) in
  set_cursor state 0 0;
  let screen = screen state in
  let row = Screen.row screen in
  for y = 0 to rows - 1 do
    Option.iter
      (fun (line : Buffer_line.t) ->
        Buffer_line.fill line cell;
        line.is_wrapped <- false)
      (Circular_list.get_opt screen.lines (row + y))
  done;
  Dirty_rows.mark_range state.dirty_rows 0 (rows - 1);
  set_cursor state 0 0
