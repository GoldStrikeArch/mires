(* The transition table, after https://vt100.net/emu/dec_ansi_parser *)

type state =
  | Ground
  | Escape
  | Escape_intermediate
  | Csi_entry
  | Csi_param
  | Csi_intermediate
  | Csi_ignore
  | Sos_pm_apc_string
  | Osc_string
  | Dcs_entry
  | Dcs_param
  | Dcs_ignore
  | Dcs_intermediate
  | Dcs_passthrough

type action =
  | Ignore
  | Error
  | Print
  | Execute
  | Osc_start
  | Osc_put
  | Osc_end
  | Csi_dispatch
  | Param
  | Collect
  | Esc_dispatch
  | Clear
  | Dcs_hook
  | Dcs_put
  | Dcs_unhook

let states =
  [
    Ground; Escape; Escape_intermediate; Csi_entry; Csi_param; Csi_intermediate; Csi_ignore; Sos_pm_apc_string;
    Osc_string; Dcs_entry; Dcs_param; Dcs_ignore; Dcs_intermediate; Dcs_passthrough
  ]

let row = function
  | Ground -> 0
  | Escape -> 1
  | Escape_intermediate -> 2
  | Csi_entry -> 3
  | Csi_param -> 4
  | Csi_intermediate -> 5
  | Csi_ignore -> 6
  | Sos_pm_apc_string -> 7
  | Osc_string -> 8
  | Dcs_entry -> 9
  | Dcs_param -> 10
  | Dcs_ignore -> 11
  | Dcs_intermediate -> 12
  | Dcs_passthrough -> 13

type transition = { action : action; next : state }

(** Stands for every printable character outside of ASCII. *)
let non_ascii_printable = 0xa0

let row_length = non_ascii_printable + 1

(** A transition for every character up to [non_ascii_printable] in every state. *)
type t = transition array

let lookup (table : t) state code = table.((row state * row_length) + min code non_ascii_printable)

(** Without the end. *)
let range first last = List.init (last - first) (fun i -> first + i)

let vt500 : t =
  let table = Array.make (List.length states * row_length) { action = Error; next = Ground } in
  let add code state action next = table.((row state * row_length) + code) <- { action; next } in
  let add_many codes state action next = List.iter (fun code -> add code state action next) codes in
  let printables = range 0x20 0x7f in
  let digits = range 0x30 0x3c in
  let prefixes = range 0x3c 0x40 in
  let intermediates = range 0x20 0x30 in
  let finals = range 0x40 0x7f in
  let executables = range 0x00 0x18 @ [ 0x19 ] @ range 0x1c 0x20 in

  add_many printables Ground Print Ground;
  List.iter
    (fun state ->
      add_many [ 0x18; 0x1a; 0x99; 0x9a ] state Execute Ground;
      add_many (range 0x80 0x90) state Execute Ground;
      add_many (range 0x90 0x98) state Execute Ground;
      add 0x9c state Ignore Ground;
      add 0x1b state Clear Escape;
      add 0x9d state Osc_start Osc_string;
      add_many [ 0x98; 0x9e; 0x9f ] state Ignore Sos_pm_apc_string;
      add 0x9b state Clear Csi_entry;
      add 0x90 state Clear Dcs_entry)
    states;
  (* Executables and DEL. *)
  add_many executables Ground Execute Ground;
  add_many executables Escape Execute Escape;
  add 0x7f Escape Ignore Escape;
  add_many executables Osc_string Ignore Osc_string;
  add_many executables Csi_entry Execute Csi_entry;
  add 0x7f Csi_entry Ignore Csi_entry;
  add_many executables Csi_param Execute Csi_param;
  add 0x7f Csi_param Ignore Csi_param;
  add_many executables Csi_ignore Execute Csi_ignore;
  add_many executables Csi_intermediate Execute Csi_intermediate;
  add 0x7f Csi_intermediate Ignore Csi_intermediate;
  add_many executables Escape_intermediate Execute Escape_intermediate;
  add 0x7f Escape_intermediate Ignore Escape_intermediate;
  (* OSC. *)
  add 0x5d Escape Osc_start Osc_string;
  add_many printables Osc_string Osc_put Osc_string;
  add 0x7f Osc_string Osc_put Osc_string;
  add_many [ 0x9c; 0x1b; 0x18; 0x1a; 0x07 ] Osc_string Osc_end Ground;
  add_many (range 0x1c 0x20) Osc_string Ignore Osc_string;
  (* SOS, PM and APC do nothing. *)
  add_many [ 0x58; 0x5e; 0x5f ] Escape Ignore Sos_pm_apc_string;
  add_many printables Sos_pm_apc_string Ignore Sos_pm_apc_string;
  add_many executables Sos_pm_apc_string Ignore Sos_pm_apc_string;
  add 0x9c Sos_pm_apc_string Ignore Ground;
  add 0x7f Sos_pm_apc_string Ignore Sos_pm_apc_string;
  (* CSI. *)
  add 0x5b Escape Clear Csi_entry;
  add_many finals Csi_entry Csi_dispatch Ground;
  add_many digits Csi_entry Param Csi_param;
  add_many prefixes Csi_entry Collect Csi_param;
  add_many digits Csi_param Param Csi_param;
  add_many finals Csi_param Csi_dispatch Ground;
  add_many prefixes Csi_param Ignore Csi_ignore;
  add_many (range 0x20 0x40) Csi_ignore Ignore Csi_ignore;
  add 0x7f Csi_ignore Ignore Csi_ignore;
  add_many finals Csi_ignore Ignore Ground;
  add_many intermediates Csi_entry Collect Csi_intermediate;
  add_many intermediates Csi_intermediate Collect Csi_intermediate;
  add_many (range 0x30 0x40) Csi_intermediate Ignore Csi_ignore;
  add_many finals Csi_intermediate Csi_dispatch Ground;
  add_many intermediates Csi_param Collect Csi_intermediate;
  (* ESC. *)
  add_many intermediates Escape Collect Escape_intermediate;
  add_many intermediates Escape_intermediate Collect Escape_intermediate;
  add_many (range 0x30 0x7f) Escape_intermediate Esc_dispatch Ground;
  add_many (range 0x30 0x50) Escape Esc_dispatch Ground;
  add_many (range 0x51 0x58) Escape Esc_dispatch Ground;
  add_many [ 0x59; 0x5a; 0x5c ] Escape Esc_dispatch Ground;
  add_many (range 0x60 0x7f) Escape Esc_dispatch Ground;
  (* DCS. *)
  add 0x50 Escape Clear Dcs_entry;
  add_many executables Dcs_entry Ignore Dcs_entry;
  add 0x7f Dcs_entry Ignore Dcs_entry;
  add_many (range 0x1c 0x20) Dcs_entry Ignore Dcs_entry;
  add_many intermediates Dcs_entry Collect Dcs_intermediate;
  add_many digits Dcs_entry Param Dcs_param;
  add_many prefixes Dcs_entry Collect Dcs_param;
  add_many executables Dcs_ignore Ignore Dcs_ignore;
  add_many (range 0x20 0x80) Dcs_ignore Ignore Dcs_ignore;
  add_many (range 0x1c 0x20) Dcs_ignore Ignore Dcs_ignore;
  add_many executables Dcs_param Ignore Dcs_param;
  add 0x7f Dcs_param Ignore Dcs_param;
  add_many (range 0x1c 0x20) Dcs_param Ignore Dcs_param;
  add_many digits Dcs_param Param Dcs_param;
  add_many prefixes Dcs_param Ignore Dcs_ignore;
  add_many intermediates Dcs_param Collect Dcs_intermediate;
  add_many executables Dcs_intermediate Ignore Dcs_intermediate;
  add 0x7f Dcs_intermediate Ignore Dcs_intermediate;
  add_many (range 0x1c 0x20) Dcs_intermediate Ignore Dcs_intermediate;
  add_many intermediates Dcs_intermediate Collect Dcs_intermediate;
  add_many (range 0x30 0x40) Dcs_intermediate Ignore Dcs_ignore;
  add_many finals Dcs_intermediate Dcs_hook Dcs_passthrough;
  add_many finals Dcs_param Dcs_hook Dcs_passthrough;
  add_many finals Dcs_entry Dcs_hook Dcs_passthrough;
  add_many executables Dcs_passthrough Dcs_put Dcs_passthrough;
  add_many printables Dcs_passthrough Dcs_put Dcs_passthrough;
  add 0x7f Dcs_passthrough Ignore Dcs_passthrough;
  add_many [ 0x1b; 0x9c; 0x18; 0x1a ] Dcs_passthrough Dcs_unhook Ground;
  (* Printable characters outside of ASCII. *)
  add non_ascii_printable Ground Print Ground;
  add non_ascii_printable Osc_string Osc_put Osc_string;
  add non_ascii_printable Csi_ignore Ignore Csi_ignore;
  add non_ascii_printable Dcs_ignore Ignore Dcs_ignore;
  add non_ascii_printable Dcs_passthrough Dcs_put Dcs_passthrough;
  table
