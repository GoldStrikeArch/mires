(* The xterm.js 6.0.0 terminal core in OCaml, driven as libraries/xterm/program.mjs drives the npm package. *)

open Host

(** The bytes that the characters of a text stand for. *)
let bytes_of_text text =
  let bytes = U8.create (Text.length text) in
  for i = 0 to Text.length text - 1 do
    U8.set bytes i (Text.unit_at text i)
  done;
  bytes

(** Parts of [size] characters; the whole text if [size] is 0. *)
let split text size =
  let length = Text.length text in
  let size = if size > 0 then size else max length 1 in
  List.init ((length + size - 1) / size) (fun i -> Text.sub text (i * size) (min size (length - (i * size))))

(** Scripted writes: strings as they are (UTF-16), or one byte per character (UTF-8 input). *)
let script session input =
  let write =
    match Input.encoding input with
    | "utf16" -> Session.write_text session
    | _ -> fun part -> Session.write_bytes session (bytes_of_text part)
  in
  for _ = 1 to Input.repeat input do
    Array.iter (fun text -> List.iter write (split text (Input.split input))) (Input.writes input);
    Array.iter (fun (cols, rows) -> Session.resize session cols rows) (Input.sizes input)
  done

let operation = function
  | "log" -> fun generator ~cols:_ ~rows:_ -> Generator.log generator
  | "frame" -> Generator.frame
  | "unicode" -> fun generator ~cols:_ ~rows:_ -> Generator.unicode generator
  | "long" -> fun generator ~cols:_ ~rows:_ -> Generator.long generator
  | "fuzz" -> Fuzz.fuzz
  | name -> invalid_arg name

(** Generated writes: operations in the order of [schedule] until [bytes] are produced, cut into chunks of random size
    that ignore sequence and character boundaries. Resizes fall between chunks, wherever the output happens to be cut. *)
let generate (session : Session.t) input =
  let schedule = Array.map operation (Input.schedule input) in
  let bytes = Input.bytes input in
  let chunk = Input.chunk input in
  let resize_every = Input.resize_every input in
  let screens = session.terminal.state.screens in
  let ({ random; out; _ } as generator : Generator.t) = Generator.create (Input.salt input) in

  (* Writes all whole chunks from [first] on and returns the size of the next one. *)
  let rec write_chunks first size =
    if out.length - first < size then begin
      Output.drop out first;
      size
    end
    else begin
      Session.write_bytes session (Output.view out first (first + size));
      write_chunks (first + size) (1 + Random.below random chunk)
    end
  in
  let resize () =
    let cols, rows = (Input.cols input, Input.rows input) in
    (* Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md). *)
    let new_cols = 4 + (4 * ((cols / 8) + Random.below random (cols / 4))) in
    let new_rows = max (rows / 2) 1 + Random.below random (rows + 1) in
    Session.resize session new_cols new_rows
  in
  let rec go step produced size =
    if produced < bytes then begin
      let before = out.length in
      schedule.(step mod Array.length schedule) generator ~cols:screens.cols ~rows:screens.rows;
      let produced = produced + out.length - before in
      let size = write_chunks 0 size in
      if resize_every > 0 && step mod resize_every = resize_every - 1 then resize ();
      go (step + 1) produced size
    end
  in
  if Array.length schedule > 0 then begin
    go 0 0 (1 + Random.below random chunk);
    if out.length > 0 then Session.write_bytes session (Output.view out 0 out.length)
  end

let cursor_shape_name = function
  | Modes.Default_shape -> "default"
  | Block -> "block"
  | Underline -> "underline"
  | Bar -> "bar"

let mouse_protocol_name = function
  | Modes.No_mouse -> "NONE"
  | X10 -> "X10"
  | Vt200 -> "VT200"
  | Drag -> "DRAG"
  | Any -> "ANY"

let mouse_encoding_name = function
  | Modes.Default_encoding -> "DEFAULT"
  | Sgr -> "SGR"
  | Sgr_pixels -> "SGR_PIXELS"

let string value = Result.text (Text.of_string value)

let modes (state : State.t) =
  let modes = state.modes in
  Result.obj
    [
      ("insert", Result.bool modes.insert);
      ("convertEol", Result.bool state.convert_eol);
      ("applicationCursor", Result.bool modes.application_cursor_keys);
      ("applicationKeypad", Result.bool modes.application_keypad);
      ("bracketedPaste", Result.bool modes.bracketed_paste);
      ("origin", Result.bool modes.origin);
      ("reverseWraparound", Result.bool modes.reverse_wraparound);
      ("sendFocus", Result.bool modes.send_focus);
      ("synchronizedOutput", Result.bool modes.synchronized_output);
      ("wraparound", Result.bool modes.wraparound);
      ("cursorHidden", Result.bool state.cursor_hidden);
      ("cursorBlink", Result.bool state.cursor_blink);
      ("cursorShape", string (cursor_shape_name modes.cursor_shape));
      ("cursorShapeBlink", Result.bool modes.cursor_shape_blink);
      ("mouse", string (mouse_protocol_name state.mouse_protocol));
      ("mouseEncoding", string (mouse_encoding_name state.mouse_encoding));
    ]

let detail (state : State.t) (record : Record.t) =
  let lines = (State.screen state).lines in
  let line_text y = Result.text (Buffer_line.trimmed_text (Circular_list.get lines y)) in
  [
    ("icon", Result.text state.icon_name);
    ("answers", Result.array (List.rev_map string record.replies));
    ("modes", modes state);
    ("text", Result.array (List.init lines.length line_text));
  ]

let result ({ terminal = { state; _ }; record; writes; bytes; resizes; _ } : Session.t) =
  let screens = state.screens in
  let screen = State.screen state in
  let summary =
    [
      ("writes", Result.int writes);
      ("bytes", Result.int bytes);
      ("resizes", Result.int resizes);
      ("cols", Result.int screens.cols);
      ("rows", Result.int screens.rows);
      ("screen", string (match screens.active with Normal -> "normal" | Alternate -> "alt"));
      ("cursor", Result.array [ Result.int screen.x; Result.int screen.y ]);
      ("base", Result.int screen.ybase);
      ("lines", Result.array [ Result.int screens.normal.lines.length; Result.int screens.alternate.lines.length ]);
      ("title", Result.text state.window_title);
      ("links", Result.int (Links.count state.links));
      ("replies", Result.int record.reply_count);
      ("hash", Result.int record.hash);
    ]
  in
  Result.obj (if record.detail then summary @ detail state record else summary)

let run input =
  let options : Screen.options =
    { scrollback = Input.scrollback input; reflow_cursor_line = Input.reflow_cursor_line input }
  in
  let session =
    Session.create options ~cols:(Input.cols input) ~rows:(Input.rows input) ~detail:(Input.detail input)
  in
  script session input;
  generate session input;
  Session.finish session;
  result session
