(* The terminal under test and the running record of what it did. *)

open Host

type t = {
  terminal : Terminal.t;
  record : Record.t;
  cell : Cell.t;
  mutable writes : int;
  mutable bytes : int;
  mutable resizes : int;
}

let create options ~cols ~rows ~detail =
  let record = Record.create ~detail in
  {
    terminal = Terminal.create options ~cols ~rows ~on_reply:(Record.add_reply record);
    record;
    cell = Cell.empty (Attributes.create ());
    writes = 0;
    bytes = 0;
    resizes = 0;
  }

let record_write ({ terminal = { state; _ }; record; _ } as session) length =
  session.writes <- session.writes + 1;
  session.bytes <- session.bytes + length;
  let screen = State.screen state in
  Record.add record screen.x;
  Record.add record screen.y;
  Record.add record screen.ybase;
  Record.add record screen.ydisp;
  Record.add record screen.lines.length;
  Record.add record state.dirty_rows.first;
  Record.add record state.dirty_rows.last

let write_text session text =
  Terminal.write_text session.terminal text;
  record_write session (Text.length text)

let write_bytes session data =
  Terminal.write_bytes session.terminal data;
  record_write session (U8.length data)

let add_line { record; cell; _ } (line : Buffer_line.t) =
  Record.add_bool record line.is_wrapped;
  Record.add record line.length;
  for x = 0 to line.length - 1 do
    Buffer_line.load_cell line x cell;
    Record.add record cell.content;
    Record.add record cell.attributes.fg;
    Record.add record cell.attributes.bg;
    if Cell.is_combined cell then Record.add_text record cell.combined;
    if Attributes.has_extended cell.attributes then begin
      Record.add record (Attributes.Extended.packed cell.attributes.extended);
      Record.add record cell.attributes.extended.url_id
    end
  done

let add_lines session (lines : _ Circular_list.t) ~first ~count =
  for y = first to first + count - 1 do
    (* Some resizes leave fewer lines than the viewport needs (CONTRACT.md). *)
    if y >= lines.length then Record.add session.record (-1) else add_line session (Circular_list.get lines y)
  done

let resize ({ terminal = { state; _ } as terminal; record; _ } as session) cols rows =
  Terminal.resize terminal cols rows;
  session.resizes <- session.resizes + 1;
  let screen = State.screen state in
  Record.add record screen.x;
  Record.add record screen.y;
  add_lines session screen.lines ~first:screen.ybase ~count:state.screens.rows

let add_screen ({ terminal = { state; _ }; record; _ } as session) (screen : Screen.t) =
  let { x; y; ybase; ydisp; scroll_top; scroll_bottom; saved; lines; tabs; markers; _ } : Screen.t = screen in
  List.iter (Record.add record) [ x; y; ybase; ydisp; scroll_top; scroll_bottom; saved.x; saved.y ];
  for x = 0 to state.screens.cols - 1 do
    Record.add_bool record (Screen.Int_set.mem x tabs)
  done;
  Record.add record (Links.Markers.count markers);
  Record.add record lines.length;
  add_lines session lines ~first:0 ~count:lines.length

(** Adds everything that is left to compare. *)
let finish ({ terminal = { state; _ }; record; _ } as session) =
  add_screen session state.screens.normal;
  add_screen session state.screens.alternate;
  Record.add record state.attributes.fg;
  Record.add record state.attributes.bg;
  Links.iter
    (fun link ->
      Record.add record link.id;
      Record.add_text record link.uri;
      List.iter (fun (marker : Links.marker) -> Record.add record marker.line) link.lines)
    state.links
