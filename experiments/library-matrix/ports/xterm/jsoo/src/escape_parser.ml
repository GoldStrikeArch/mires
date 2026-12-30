(* The state machine for escape sequences. *)

open Host
open Transition_table
module Table = String_handlers.Table

type csi_handler = Params.t -> bool

type t = {
  mutable print : I32.t -> int -> int -> unit;
  execute : (unit -> unit) Table.t;
  csi : csi_handler list Table.t;  (** The newest first. *)
  esc : (unit -> unit) Table.t;
  osc : Osc_parser.t;
  dcs : Dcs_parser.t;
  mutable state : state;
  params : Params.t;
  mutable collect : int;
  mutable preceding : Char_properties.t;
      (** The character that a combining character would join, if one was just printed. *)
}

(** Prefix, intermediates and final byte of a sequence, one byte each. *)
let identifier id = String.fold_left (fun identifier byte -> (identifier lsl 8) lor Char.code byte) 0 id

let on_esc parser id handler = Table.replace parser.esc (identifier id) handler

let on_csi parser id handler =
  let id = identifier id in
  Table.replace parser.csi id (handler :: Option.value (Table.find_opt parser.csi id) ~default:[])

let on_execute parser code handler = Table.replace parser.execute code handler
let on_osc parser id handler = Osc_parser.register parser.osc id handler
let on_dcs parser id handler = Dcs_parser.register parser.dcs (identifier id) handler
let set_print_handler parser handler = parser.print <- handler

let create () =
  let params = Params.create () in
  Params.reset params;
  {
    print = (fun _ _ _ -> ());
    execute = Table.create 32;
    csi = Table.create 64;
    esc = Table.create 128;
    osc = Osc_parser.create ();
    dcs = Dcs_parser.create ();
    state = Ground;
    params;
    collect = 0;
    preceding = Char_properties.none;
  }

let clear parser =
  Params.reset parser.params;
  parser.collect <- 0

let reset parser =
  parser.state <- Ground;
  Osc_parser.reset parser.osc;
  Dcs_parser.reset parser.dcs;
  clear parser;
  parser.preceding <- Char_properties.none

(** The identifier of a sequence that ends with a final byte. *)
let collected parser final = (parser.collect lsl 8) lor final

(** Runs the handlers of a control sequence until one handles it. Unknown sequences are ignored. *)
let dispatch_csi parser identifier =
  match Table.find_opt parser.csi identifier with
  | Some handlers -> ignore (List.exists (fun handler -> handler parser.params) handlers)
  | None -> ()

let run handlers id = match Table.find_opt handlers id with Some handler -> handler () | None -> ()

(** Reads parameter characters, which are digits, [:] and [;], from [position] on and returns where they end. *)
let rec read_params parser data position length =
  let code = if position < length then I32.get data position else 0 in
  if code < 0x30 || code > 0x3b then position
  else begin
    (match code with
    | 0x3a -> Params.add_sub_param parser.params (-1)
    | 0x3b -> Params.add_param parser.params 0
    | digit -> Params.add_digit parser.params (digit - 0x30));
    read_params parser data (position + 1) length
  end

let is_c1 code = code >= 0x80 && code < non_ascii_printable
let is_printable code = code >= 0x20 && (code <= 0x7e || code >= non_ascii_printable)
let can = 0x18
let sub = 0x1a
let esc = 0x1b

(* Where a run of characters that starts before [position] ends. Three loops, as in the original: a shared one would
   call a closure for every character. *)

let rec end_of_print data position length =
  if position < length && is_printable (I32.get data position) then end_of_print data (position + 1) length
  else position

let rec end_of_osc data position length =
  let continues code = code >= 0x20 && not (is_c1 code) in
  if position < length && continues (I32.get data position) then end_of_osc data (position + 1) length else position

let rec end_of_dcs data position length =
  let continues code = not (code = can || code = sub || code = esc || is_c1 code) in
  if position < length && continues (I32.get data position) then end_of_dcs data (position + 1) length else position

let finish_string parser code finish =
  finish (code <> can && code <> sub);
  if code = esc then parser.state <- Escape;
  clear parser;
  parser.preceding <- Char_properties.none

(** Handles the character at [start] and returns where to go on. *)
let step parser data start length =
  let code = I32.get data start in
  let { action; next } = lookup vt500 parser.state code in
  parser.state <- next;
  let next_position = start + 1 in
  match action with
  | Print ->
      (* Printable characters are handed over in runs. *)
      let last = end_of_print data next_position length in
      parser.print data start last;
      last
  | Execute ->
      run parser.execute code;
      parser.preceding <- Char_properties.none;
      next_position
  | Ignore | Error -> next_position
  | Csi_dispatch ->
      dispatch_csi parser (collected parser code);
      parser.preceding <- Char_properties.none;
      next_position
  | Param -> read_params parser data start length
  | Collect ->
      parser.collect <- collected parser code;
      next_position
  | Esc_dispatch ->
      run parser.esc (collected parser code);
      parser.preceding <- Char_properties.none;
      next_position
  | Clear ->
      clear parser;
      next_position
  | Dcs_hook ->
      Dcs_parser.hook parser.dcs (collected parser code) parser.params;
      next_position
  | Dcs_put ->
      let last = end_of_dcs data next_position length in
      Dcs_parser.put parser.dcs data start last;
      last
  | Dcs_unhook ->
      finish_string parser code (Dcs_parser.unhook parser.dcs);
      next_position
  | Osc_start ->
      Osc_parser.start parser.osc;
      next_position
  | Osc_put ->
      let last = end_of_osc data next_position length in
      Osc_parser.put parser.osc data start last;
      last
  | Osc_end ->
      finish_string parser code (Osc_parser.finish parser.osc);
      next_position

let parse parser data length =
  let position = ref 0 in
  while !position < length do
    position := step parser data !position length
  done
