(* The terminal core: bytes in, a grid of cells out. *)

open Host

type t = {
  state : State.t;
  utf16 : Utf16_decoder.t;
  utf8 : Utf8_decoder.t;
  mutable parse_buffer : I32.t;
}

(** Code points decoded and parsed at a time. *)
let max_parse_buffer_length = 131072

let minimum_cols = 2
let minimum_rows = 1

let create options ~cols ~rows ~on_reply =
  {
    state = Input_handler.create options ~cols:(max cols minimum_cols) ~rows:(max rows minimum_rows) ~on_reply;
    utf16 = Utf16_decoder.create ();
    utf8 = Utf8_decoder.create ();
    parse_buffer = I32.create 4096;
  }

let parse ({ state; _ } as terminal) length decode =
  let needed = min length max_parse_buffer_length in
  if I32.length terminal.parse_buffer < needed then terminal.parse_buffer <- I32.create needed;
  Dirty_rows.clear state.dirty_rows (State.screen state).y;
  let rec parse_from first =
    if first < length then begin
      let last = min (first + max_parse_buffer_length) length in
      let size = decode first last terminal.parse_buffer in
      Escape_parser.parse state.parser terminal.parse_buffer size;
      parse_from last
    end
  in
  parse_from 0

let write_text terminal data = parse terminal (Text.length data) (Utf16_decoder.decode terminal.utf16 data)
let write_bytes terminal data = parse terminal (U8.length data) (Utf8_decoder.decode terminal.utf8 data)

let resize { state = { screens; _ }; _ } cols rows =
  if cols <> screens.cols || rows <> screens.rows then
    Screens.resize screens (max cols minimum_cols) (max rows minimum_rows)
