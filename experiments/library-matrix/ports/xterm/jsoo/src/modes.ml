(** Mouse tracking protocols, by the events they report. *)
type mouse_protocol = No_mouse | X10 | Vt200 | Drag | Any

type mouse_encoding = Default_encoding | Sgr | Sgr_pixels
type cursor_shape = Default_shape | Block | Underline | Bar

(** The modes that DECSTR and RIS reset. *)
type t = {
  mutable insert : bool;
  mutable application_cursor_keys : bool;
  mutable application_keypad : bool;
  mutable bracketed_paste : bool;
  mutable origin : bool;
  mutable reverse_wraparound : bool;
  mutable send_focus : bool;
  mutable synchronized_output : bool;
  mutable wraparound : bool;
  mutable cursor_shape : cursor_shape;
  mutable cursor_shape_blink : bool;
}

let create () =
  {
    insert = false;
    application_cursor_keys = false;
    application_keypad = false;
    bracketed_paste = false;
    origin = false;
    reverse_wraparound = false;
    send_focus = false;
    synchronized_output = false;
    wraparound = true;
    cursor_shape = Default_shape;
    cursor_shape_blink = false;
  }
