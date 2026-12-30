(* Text. OCaml strings hold UTF-8, so offsets count bytes and a character is a whole code point. A
   lone surrogate, which JavaScript strings may contain, is encoded like any other code point of its
   size. *)

let end_of_text = -1

let[@inline] byte text index = Char.code (String.unsafe_get text index)
let[@inline] tail text index = byte text index land 0x3f

(* The code point at the index, or [end_of_text]. *)
let code_at text index =
  if index >= String.length text then end_of_text
  else
    let first = byte text index in
    if first < 0x80 then first
    else if first < 0xe0 then ((first land 0x1f) lsl 6) lor tail text (index + 1)
    else if first < 0xf0 then
      ((first land 0x0f) lsl 12) lor (tail text (index + 1) lsl 6) lor tail text (index + 2)
    else
      ((first land 0x07) lsl 18)
      lor (tail text (index + 1) lsl 12)
      lor (tail text (index + 2) lsl 6)
      lor tail text (index + 3)

let full_code_at = code_at

(* How many offsets a character takes. The end of the text counts as one. *)
let width code = if code < 0x80 then 1 else if code < 0x800 then 2 else if code < 0x10000 then 3 else 4

let is_at text index char = index < String.length text && Char.equal (String.unsafe_get text index) char
let sub text start stop = String.sub text start (stop - start)

let starts_with prefix text index =
  let length = String.length prefix in
  let rec matches i = i = length || (is_at text (index + i) (String.get prefix i) && matches (i + 1)) in
  matches 0

(* The index of the character from [index] on, or -1. *)
let find text char index = Option.value (String.index_from_opt text index char) ~default:(-1)

(* The index of the end marker of a block comment from [index] on, or -1. *)
let rec find_block_comment_end text index =
  if index > String.length text then -1
  else
    let star = find text '*' index in
    if star = -1 || is_at text (star + 1) '/' then star else find_block_comment_end text (star + 1)

(* Code points *)

let is_lead unit = unit >= 0xd800 && unit <= 0xdbff
let is_trail unit = unit >= 0xdc00 && unit <= 0xdfff

let add_encoded buffer code =
  let add byte = Buffer.add_char buffer (Char.chr byte) in
  let add_tail shift = add (0x80 lor ((code lsr shift) land 0x3f)) in
  if code < 0x80 then add code
  else if code < 0x800 then (
    add (0xc0 lor (code lsr 6));
    add_tail 0)
  else if code < 0x10000 then (
    add (0xe0 lor (code lsr 12));
    add_tail 6;
    add_tail 0)
  else (
    add (0xf0 lor (code lsr 18));
    add_tail 12;
    add_tail 6;
    add_tail 0)

let of_code code =
  let buffer = Buffer.create 4 in
  add_encoded buffer code;
  Buffer.contents buffer

(* Building *)

(* [lead] is a surrogate that was added last, and becomes one character with a trail surrogate that
   follows it, as two halves of a pair do in a JavaScript string. *)
type builder = { buffer : Buffer.t; mutable lead : int option }

let builder () = { buffer = Buffer.create 16; lead = None }

let flush builder =
  Option.iter (add_encoded builder.buffer) builder.lead;
  builder.lead <- None

let add_code builder code =
  match builder.lead with
  | Some lead when is_trail code ->
      builder.lead <- None;
      add_encoded builder.buffer (((lead - 0xd800) lsl 10) + (code - 0xdc00) + 0x10000)
  | _ ->
      flush builder;
      if is_lead code then builder.lead <- Some code else add_encoded builder.buffer code

let contents builder =
  flush builder;
  Buffer.contents builder.buffer

let add_sub builder text start stop =
  if stop > start then
    (* Only a surrogate at either side needs a closer look. *)
    if Option.is_some builder.lead || byte text start = 0xed then
      let rec add index =
        if index < stop then (
          let code = code_at text index in
          add_code builder code;
          add (index + width code))
      in
      add start
    else Buffer.add_substring builder.buffer text start (stop - start)

(* UTF-16 *)

(* Calls [f] with every UTF-16 unit. *)
let iter_units f text =
  let rec iter index =
    let code = code_at text index in
    if code <> end_of_text then (
      if code < 0x10000 then f code
      else (
        f (0xd800 + ((code - 0x10000) lsr 10));
        f (0xdc00 + (code land 0x3ff)));
      iter (index + width code))
  in
  iter 0

type units = int Dynarray.t

let units text =
  let units = Dynarray.create () in
  iter_units (Dynarray.add_last units) text;
  units

let unit_count = Dynarray.length
let unit_at = Dynarray.get

(* A surrogate is encoded as ED A0 80 .. ED BF BF. *)
let has_lone_surrogate text =
  let rec search index =
    match String.index_from_opt text index '\xed' with
    | None -> false
    | Some index -> byte text (index + 1) >= 0xa0 || search (index + 3)
  in
  search 0

(* Replacements *)

let without_underscores text =
  if String.contains text '_' then String.concat "" (String.split_on_char '_' text) else text

(* Turns CR and CRLF into LF. *)
let normalize_line_breaks text =
  if not (String.contains text '\r') then text
  else
    let out = Buffer.create (String.length text) in
    String.iteri
      (fun index char ->
        if char <> '\r' then Buffer.add_char out char
        else if not (is_at text (index + 1) '\n') then Buffer.add_char out '\n')
      text;
    Buffer.contents out
