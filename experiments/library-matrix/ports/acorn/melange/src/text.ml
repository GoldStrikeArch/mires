(* Text. Melange strings are JavaScript's, so offsets count UTF-16 units and [code_at] gives one. *)

let end_of_text = -1
let code_at text index = if index >= String.length text then end_of_text else Char.code (String.unsafe_get text index)
let is_lead unit = unit >= 0xd800 && unit <= 0xdbff
let is_trail unit = unit >= 0xdc00 && unit <= 0xdfff

(* The whole code point at the index. *)
let full_code_at text index =
  let code = code_at text index in
  if not (is_lead code) then code
  else
    let next = code_at text (index + 1) in
    if is_trail next then (code lsl 10) + next - 0x35fdc00 else code

(* How many offsets a character takes. The end of the text counts as one. *)
let width code = if code <= 0xffff then 1 else 2
let is_at text index char = code_at text index = Char.code char
let sub text start stop = Js.String.slice ~start ~end_:stop text
let starts_with prefix text index = Js.String.startsWith ~prefix ~start:index text

(* The index of the character from [index] on, or -1. *)
let find text char index = Js.String.indexOf ~search:(String.make 1 char) ~start:index text

(* The index of the end marker of a block comment from [index] on, or -1. *)
let find_block_comment_end text index = Js.String.indexOf ~search:"*/" ~start:index text

let of_code = Js.String.fromCodePoint

(* Building *)

type builder = { mutable text : string }

let builder () = { text = "" }
let add_code builder code = builder.text <- builder.text ^ of_code code
let add_sub builder text start stop = builder.text <- builder.text ^ sub text start stop
let contents builder = builder.text

(* UTF-16 *)

(* Calls [f] with every UTF-16 unit. *)
let iter_units f text =
  for index = 0 to String.length text - 1 do
    f (Char.code (String.unsafe_get text index))
  done

type units = string

let units text = text
let unit_count = String.length
let unit_at text index = Char.code (String.unsafe_get text index)

let lone_surrogate =
  [%re "/(?:[\\uD800-\\uDBFF](?![\\uDC00-\\uDFFF])|(?:[^\\uD800-\\uDBFF]|^)[\\uDC00-\\uDFFF])/"]

let has_lone_surrogate text = Js.Re.test ~str:text lone_surrogate

(* Replacements *)

let without_underscores text = Js.String.replaceByRe ~regexp:[%re "/_/g"] ~replacement:"" text

(* Turns CR and CRLF into LF. *)
let normalize_line_breaks text = Js.String.replaceByRe ~regexp:[%re "/\\r\\n?/g"] ~replacement:"\n" text
