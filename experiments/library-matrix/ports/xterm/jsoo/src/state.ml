(* The state that sequences act on, and what the groups of handlers share. *)

open Host

type t = {
  links : Links.t;
  screens : Screens.t;
  charsets : Charset.Slots.t;
  dirty_rows : Dirty_rows.t;
  parser : Escape_parser.t;
  on_reply : string -> unit;
  mutable attributes : Attributes.t;
  mutable modes : Modes.t;
  mutable mouse_protocol : Modes.mouse_protocol;
  mutable mouse_encoding : Modes.mouse_encoding;
  (* These survive a reset. *)
  mutable cursor_hidden : bool;
  mutable convert_eol : bool;
  mutable cursor_blink : bool;
  mutable window_title : Text.t;
  mutable icon_name : Text.t;
}

let create options ~cols ~rows ~on_reply =
  let links = Links.create () in
  {
    links;
    screens = Screens.create options links ~cols ~rows;
    charsets = Charset.Slots.create ();
    dirty_rows = Dirty_rows.create ();
    parser = Escape_parser.create ();
    on_reply;
    attributes = Attributes.create ();
    modes = Modes.create ();
    mouse_protocol = No_mouse;
    mouse_encoding = Default_encoding;
    cursor_hidden = false;
    convert_eol = false;
    cursor_blink = false;
    window_title = Text.empty;
    icon_name = Text.empty;
  }

let screen state = Screens.current state.screens

(** Erased cells keep the background colour and nothing else. *)
let erase_attributes state = Attributes.create ~bg:(state.attributes.bg land Attributes.Color.mask) ()

let erase_cell state = Cell.empty (erase_attributes state)
let mark_cursor_row state = Dirty_rows.mark state.dirty_rows (screen state).y

let mark_scroll_region state =
  let ({ scroll_top; scroll_bottom; _ } : Screen.t) = screen state in
  Dirty_rows.mark_range state.dirty_rows scroll_top scroll_bottom

(** RIS. *)
let full_reset state =
  Escape_parser.reset state.parser;
  state.attributes <- Attributes.create ();
  Screens.reset state.screens;
  mark_scroll_region state;
  Charset.Slots.reset state.charsets;
  state.modes <- Modes.create ();
  state.mouse_protocol <- No_mouse;
  state.mouse_encoding <- Default_encoding

let scroll ?(is_wrapped = false) state =
  Screens.scroll state.screens (erase_attributes state) ~is_wrapped;
  mark_scroll_region state

let clamp value ~low ~high = min (max value low) high

(** Moves the cursor into the screen, or into the scroll region in origin mode. *)
let restrict_cursor ?max_col state =
  let screen = screen state in
  screen.x <- clamp screen.x ~low:0 ~high:(Option.value max_col ~default:(state.screens.cols - 1));
  screen.y <-
    (if state.modes.origin then clamp screen.y ~low:screen.scroll_top ~high:screen.scroll_bottom
     else clamp screen.y ~low:0 ~high:(state.screens.rows - 1));
  mark_cursor_row state

(** A position on the screen, which is not negative, moved by a parameter of any size. *)
let offset position by = if by > Params.max_value - position then Params.max_value else position + by

let set_cursor state x y =
  let screen = screen state in
  mark_cursor_row state;
  screen.x <- x;
  screen.y <- (if state.modes.origin then offset screen.scroll_top y else y);
  restrict_cursor state;
  mark_cursor_row state

let move_cursor state x y =
  let screen = screen state in
  restrict_cursor state;
  set_cursor state (offset screen.x x) (offset screen.y y)
