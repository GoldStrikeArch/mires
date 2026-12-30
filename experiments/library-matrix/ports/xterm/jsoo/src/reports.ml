(* Titles, links and answers to queries. *)

open Host
open State

let device_attributes_primary { on_reply; _ } params = if Params.get params 0 = 0 then on_reply "\x1b[?1;2c"
let device_attributes_secondary { on_reply; _ } params = if Params.get params 0 = 0 then on_reply "\x1b[>0;276;0c"

let cursor_position state =
  let ({ x; y; _ } : Screen.t) = screen state in
  string_of_int (y + 1) ^ ";" ^ string_of_int (x + 1)

let device_status state params =
  match Params.get params 0 with
  | 5 -> state.on_reply "\x1b[0n"
  | 6 -> state.on_reply ("\x1b[" ^ cursor_position state ^ "R")
  | _ -> ()

let device_status_private state params =
  if Params.get params 0 = 6 then state.on_reply ("\x1b[?" ^ cursor_position state ^ "R")

(** What DECRQM answers for a mode. *)
type mode_state = Not_recognized | Set | Reset | Permanently_set | Permanently_reset

let state_code = function
  | Not_recognized -> "0"
  | Set -> "1"
  | Reset -> "2"
  | Permanently_set -> "3"
  | Permanently_reset -> "4"

let state_of value = if value then Set else Reset

let answer_mode { on_reply; _ } prefix mode mode_state =
  on_reply ("\x1b[" ^ prefix ^ string_of_int mode ^ ";" ^ state_code mode_state ^ "$y")

let request_mode state params =
  let mode = Params.get params 0 in
  answer_mode state "" mode
    (match mode with
    | 2 -> Permanently_reset
    | 4 -> state_of state.modes.insert
    | 12 -> Permanently_set
    | 20 -> state_of state.convert_eol
    | _ -> Not_recognized)

let request_mode_private state params =
  let { modes; mouse_protocol; mouse_encoding; _ } = state in
  let mode = Params.get params 0 in
  answer_mode state "?" mode
    (match mode with
    | 1 -> state_of modes.application_cursor_keys
    | 6 -> state_of modes.origin
    | 7 -> state_of modes.wraparound
    | 8 -> Permanently_set
    | 9 -> state_of (mouse_protocol = X10)
    | 12 -> state_of state.cursor_blink
    | 25 -> state_of (not state.cursor_hidden)
    | 45 -> state_of modes.reverse_wraparound
    | 66 -> state_of modes.application_keypad
    | 67 | 1005 | 1015 -> Permanently_reset
    | 1000 -> state_of (mouse_protocol = Vt200)
    | 1002 -> state_of (mouse_protocol = Drag)
    | 1003 -> state_of (mouse_protocol = Any)
    | 1004 -> state_of modes.send_focus
    | 1006 -> state_of (mouse_encoding = Sgr)
    | 1016 -> state_of (mouse_encoding = Sgr_pixels)
    | 1048 -> Set
    | 47 | 1047 | 1049 -> state_of (state.screens.active = Alternate)
    | 2004 -> state_of modes.bracketed_paste
    | 2026 -> state_of modes.synchronized_output
    | _ -> Not_recognized)

(** DECRQSS. *)
let request_status_string state request =
  let status =
    match Text.to_string request with
    | "\"q" -> if Attributes.is_protected state.attributes then "P1$r1\"q" else "P1$r0\"q"
    | "\"p" -> "P1$r61;1\"p"
    | "r" ->
        let ({ scroll_top; scroll_bottom; _ } : Screen.t) = screen state in
        "P1$r" ^ string_of_int (scroll_top + 1) ^ ";" ^ string_of_int (scroll_bottom + 1) ^ "r"
    | "m" -> "P1$r0m"
    (* The style option is a block, 2, or 1 if it blinks. *)
    | " q" -> if state.cursor_blink then "P1$r1 q" else "P1$r2 q"
    | _ -> "P0$r"
  in
  state.on_reply ("\x1b" ^ status ^ "\x1b\\")

let set_url_id { attributes; _ } url_id = Attributes.update_extended attributes { attributes.extended with url_id }

let open_hyperlink state params uri =
  if state.attributes.extended.url_id <> 0 then set_url_id state 0;
  let id =
    match List.find_opt (Text.starts_with ~prefix:"id=") (Text.split_on_char ':' params) with
    | Some param when Text.length param > 3 -> Some (Text.sub param 3 (Text.length param - 3))
    | _ -> None
  in
  let screen = screen state in
  set_url_id state (Links.register state.links screen.markers ~id ~uri ~row:(Screen.row screen))

(** OSC 8: [params;uri] opens a link and [;] closes it. *)
let set_hyperlink state data =
  match Text.index_opt data ';' with
  | None -> true
  | Some separator ->
      let params = Text.trim (Text.sub data 0 separator) in
      let uri = Text.sub data (separator + 1) (Text.length data - separator - 1) in
      if Text.length uri > 0 then begin
        open_hyperlink state params uri;
        true
      end
      else if Text.length params > 0 then false
      else begin
        set_url_id state 0;
        true
      end
