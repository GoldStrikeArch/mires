(* Cursor movement, tab stops, line feeds and what DECSC keeps. *)

open State

let line_feed state =
  let screen = screen state in
  let ({ cols; rows; _ } : Screens.t) = state.screens in
  mark_cursor_row state;
  if state.convert_eol then screen.x <- 0;
  screen.y <- screen.y + 1;
  if screen.y = screen.scroll_bottom + 1 then begin
    screen.y <- screen.y - 1;
    scroll state
  end
  else if screen.y >= rows then screen.y <- rows - 1
  else (Screen.cursor_line screen).is_wrapped <- false;
  if screen.x >= cols then screen.x <- screen.x - 1;
  mark_cursor_row state

let carriage_return state = (screen state).x <- 0

(** Goes back to the end of the row above if the cursor's row continues it. *)
let unwrap_cursor state =
  let screen = screen state in
  if screen.y > screen.scroll_top && screen.y <= screen.scroll_bottom && (Screen.cursor_line screen).is_wrapped then begin
    (Screen.cursor_line screen).is_wrapped <- false;
    screen.y <- screen.y - 1;
    screen.x <- state.screens.cols - 1;
    (* A wide character that did not fit leaves an empty last cell. *)
    let line = Screen.cursor_line screen in
    if Buffer_line.has_width line screen.x && not (Buffer_line.has_content line screen.x) then screen.x <- screen.x - 1
  end

let backspace state =
  let screen = screen state in
  if state.modes.reverse_wraparound then begin
    restrict_cursor state ~max_col:state.screens.cols;
    if screen.x > 0 then screen.x <- screen.x - 1 else unwrap_cursor state;
    restrict_cursor state
  end
  else begin
    restrict_cursor state;
    if screen.x > 0 then screen.x <- screen.x - 1
  end

let tab state =
  let screen = screen state in
  if screen.x < state.screens.cols then screen.x <- Screen.next_stop screen screen.x

let index state =
  let screen = screen state in
  let rows = state.screens.rows in
  restrict_cursor state;
  screen.y <- screen.y + 1;
  if screen.y = screen.scroll_bottom + 1 then begin
    screen.y <- screen.y - 1;
    scroll state
  end
  else if screen.y >= rows then screen.y <- rows - 1;
  restrict_cursor state

let next_line state =
  carriage_return state;
  index state

let reverse_index state =
  let screen = screen state in
  restrict_cursor state;
  if screen.y = screen.scroll_top then begin
    let row = Screen.row screen in
    Circular_list.shift_up screen.lines row (screen.scroll_bottom - screen.scroll_top);
    Circular_list.set screen.lines row (Screen.blank_line screen (erase_attributes state));
    mark_scroll_region state
  end
  else begin
    screen.y <- screen.y - 1;
    restrict_cursor state
  end

let tab_set state =
  let screen = screen state in
  screen.tabs <- Screen.Int_set.add screen.x screen.tabs

let tab_clear state params =
  let screen = screen state in
  match Params.get params 0 with
  | 0 -> screen.tabs <- Screen.Int_set.remove screen.x screen.tabs
  | 3 -> screen.tabs <- Screen.Int_set.empty
  | _ -> ()

let move_to_tab stop state params =
  let screen = screen state in
  if screen.x < state.screens.cols then
    for _ = 1 to Params.count params do
      screen.x <- stop screen screen.x
    done

let cursor_forward_tab = move_to_tab Screen.next_stop
let cursor_backward_tab = move_to_tab Screen.previous_stop

let cursor_up state params =
  let ({ y; scroll_top; _ } : Screen.t) = screen state in
  let count = Params.count params in
  move_cursor state 0 (-if y >= scroll_top then min count (y - scroll_top) else count)

let cursor_down state params =
  let ({ y; scroll_bottom; _ } : Screen.t) = screen state in
  let count = Params.count params in
  move_cursor state 0 (if y <= scroll_bottom then min count (scroll_bottom - y) else count)

let cursor_forward state params = move_cursor state (Params.count params) 0
let cursor_backward state params = move_cursor state (-Params.count params) 0

let cursor_next_line state params =
  cursor_down state params;
  carriage_return state

let cursor_preceding_line state params =
  cursor_up state params;
  carriage_return state

let cursor_char_absolute state params = set_cursor state (Params.count params - 1) (screen state).y

let cursor_position state params =
  set_cursor state (max (Params.get params 1) 1 - 1) (Params.count params - 1)

let line_position_absolute state params = set_cursor state (screen state).x (Params.count params - 1)
let vertical_position_relative state params = move_cursor state 0 (Params.count params)

let set_scroll_region state params =
  let screen = screen state in
  let rows = state.screens.rows in
  let top = Params.count params in
  let bottom = match Params.get params 1 with 0 -> rows | bottom -> min bottom rows in
  if bottom > top then begin
    screen.scroll_top <- top - 1;
    screen.scroll_bottom <- bottom - 1;
    set_cursor state 0 0
  end

let save_cursor state =
  let screen = screen state in
  let { attributes = { fg; bg; _ }; charsets = { charset; _ }; _ } = state in
  screen.saved <- { x = screen.x; y = Screen.row screen; fg; bg; charset }

(** Extended attributes are not saved. *)
let restore_cursor state =
  let ({ saved; ybase; _ } as screen : Screen.t) = screen state in
  screen.x <- saved.x;
  screen.y <- max (saved.y - ybase) 0;
  state.attributes.fg <- saved.fg;
  state.attributes.bg <- saved.bg;
  state.charsets.charset <- saved.charset;
  restrict_cursor state
