(* Setting and resetting modes. *)

open State

(** SM and RM. *)
let change_mode enabled state params =
  Params.iter
    (function 4 -> state.modes.insert <- enabled | 20 -> state.convert_eol <- enabled | _ -> ())
    params

(** DECSET. *)
let set_mode_private state params =
  let { modes; screens; charsets; _ } = state in
  let set = function
    | 1 -> modes.application_cursor_keys <- true
    | 2 ->
        for level = 0 to 3 do
          Charset.Slots.designate charsets level None
        done
    | 6 ->
        modes.origin <- true;
        set_cursor state 0 0
    | 7 -> modes.wraparound <- true
    | 9 -> state.mouse_protocol <- X10
    | 12 -> state.cursor_blink <- true
    | 25 -> state.cursor_hidden <- false
    | 45 -> modes.reverse_wraparound <- true
    | 66 -> modes.application_keypad <- true
    | 1000 -> state.mouse_protocol <- Vt200
    | 1002 -> state.mouse_protocol <- Drag
    | 1003 -> state.mouse_protocol <- Any
    | 1004 -> modes.send_focus <- true
    | 1006 -> state.mouse_encoding <- Sgr
    | 1016 -> state.mouse_encoding <- Sgr_pixels
    | 1048 -> Cursor.save_cursor state
    | (47 | 1047 | 1049) as mode ->
        if mode = 1049 then Cursor.save_cursor state;
        if Screens.activate_alternate screens (erase_attributes state) then mark_scroll_region state
    | 2004 -> modes.bracketed_paste <- true
    | 2026 -> modes.synchronized_output <- true
    | _ -> ()
  in
  Params.iter set params

(** DECRST. *)
let reset_mode_private state params =
  let { modes; screens; _ } = state in
  let reset = function
    | 1 -> modes.application_cursor_keys <- false
    | 6 ->
        modes.origin <- false;
        set_cursor state 0 0
    | 7 -> modes.wraparound <- false
    | 12 -> state.cursor_blink <- false
    | 25 -> state.cursor_hidden <- true
    | 45 -> modes.reverse_wraparound <- false
    | 66 -> modes.application_keypad <- false
    | 9 | 1000 | 1002 | 1003 -> state.mouse_protocol <- No_mouse
    | 1004 -> modes.send_focus <- false
    | 1006 | 1016 -> state.mouse_encoding <- Default_encoding
    | 1048 -> Cursor.restore_cursor state
    | (47 | 1047 | 1049) as mode ->
        if Screens.activate_normal screens then mark_scroll_region state;
        if mode = 1049 then Cursor.restore_cursor state
    | 2004 -> modes.bracketed_paste <- false
    | 2026 -> modes.synchronized_output <- false
    | _ -> ()
  in
  Params.iter reset params

(** DECSCUSR. *)
let set_cursor_style { modes; _ } params =
  let style = Params.get params 0 in
  (match style with
  | 0 -> modes.cursor_shape <- Default_shape
  | 1 | 2 -> modes.cursor_shape <- Block
  | 3 | 4 -> modes.cursor_shape <- Underline
  | 5 | 6 -> modes.cursor_shape <- Bar
  | _ -> ());
  modes.cursor_shape_blink <- style mod 2 = 1

(** DECSTR. *)
let soft_reset state _params =
  let screen = screen state in
  state.cursor_hidden <- false;
  screen.scroll_top <- 0;
  screen.scroll_bottom <- state.screens.rows - 1;
  state.attributes <- Attributes.create ();
  state.modes <- Modes.create ();
  Charset.Slots.reset state.charsets;
  screen.saved <- { x = 0; y = screen.ybase; fg = 0; bg = 0; charset = None }
