(* The state of the regular expression validator, and how it reads a pattern. *)

(* An alternative of a disjunction. Groups of the same name must be in alternatives that exclude each
   other. *)
type branch = {
  parent : branch option;
  mutable mark : branch option;
      (** The last branch that [is_separated] was asked about below this one. *)
}

type t = {
  source : string;
  units : Text.units;
  ecma_version : int;
  switch_v : bool;  (** The [v] flag. *)
  switch_u : bool;  (** Whether the pattern is a sequence of code points, not of UTF-16 units. *)
  mutable switch_n : bool;  (** Whether [\k] is always a reference to a named group. *)
  mutable pos : int;
  mutable last_int_value : float;
  mutable last_string_value : string;
  mutable last_assertion_is_quantifiable : bool;
  mutable capturing_parens : int;
  mutable max_back_reference : float;
  group_names : (string, branch option) Hashtbl.t;
  mutable back_references : string list;
  mutable branch : branch option;
}

exception Invalid of string

let create ~ecma_version source flags =
  let has flag = String.contains flags flag in
  let switch_v = has 'v' && ecma_version >= 15 in
  {
    source;
    units = Text.units source;
    ecma_version;
    switch_v;
    switch_u = switch_v || (has 'u' && ecma_version >= 6);
    switch_n = switch_v || (has 'u' && ecma_version >= 9);
    pos = 0;
    last_int_value = 0.;
    last_string_value = "";
    last_assertion_is_quantifiable = false;
    capturing_parens = 0;
    max_back_reference = 0.;
    group_names = Hashtbl.create 8;
    back_references = [];
    branch = None;
  }

let raise_error s message = raise (Invalid ("Invalid regular expression: /" ^ s.source ^ "/: " ^ message))

(* Characters. [force_u] reads code points even without the [u] flag. *)

let end_of_pattern = -1

let at ?(force_u = false) s i =
  let count = Text.unit_count s.units in
  if i >= count then end_of_pattern
  else
    let code = Text.unit_at s.units i in
    if (not (force_u || s.switch_u)) || code <= 0xd7ff || code >= 0xe000 || i + 1 >= count then code
    else
      let next = Text.unit_at s.units (i + 1) in
      if next >= 0xdc00 && next <= 0xdfff then (code lsl 10) + next - 0x35fdc00 else code

let next_index ?force_u s i =
  let count = Text.unit_count s.units in
  if i >= count then count else if at ?force_u s i > 0xffff then i + 2 else i + 1

let current ?force_u s = at ?force_u s s.pos
let lookahead s = at s (next_index s s.pos)
let advance ?force_u s = s.pos <- next_index ?force_u s s.pos
let is_current s char = current s = Char.code char

let eat s char =
  is_current s char
  && (advance s;
      true)

let eat_chars s first second =
  is_current s first
  && lookahead s = Char.code second
  && (advance s;
      advance s;
      true)

(* Eats the current character, which stands for [value]. *)
let eat_value s value =
  s.last_int_value <- float_of_int value;
  advance s;
  true

(* Runs [parse], and moves back if it returns false. *)
let attempt s parse =
  let start = s.pos in
  parse ()
  || (s.pos <- start;
      false)

(* Character classes *)

let is_one_of code chars = code >= 0 && code < 128 && String.contains chars (Char.chr code)
let is_syntax_character code = is_one_of code "$()*+.?[\\]^{|}"
let is_control_letter code = (code >= 65 && code <= 90) || (code >= 97 && code <= 122)
let is_decimal_digit code = code >= 48 && code <= 57

(* The value of a digit, or -1. *)
let digit_value code radix =
  let digit =
    if is_decimal_digit code then code - 48
    else if code >= 97 && code <= 102 then code - 87
    else if code >= 65 && code <= 70 then code - 55
    else -1
  in
  if digit < radix then digit else -1

(* Digits. The values are floats because any number of digits may follow. *)

let eat_digits s radix =
  let start = s.pos in
  let rec eat total =
    let digit = digit_value (current s) radix in
    if digit < 0 then s.last_int_value <- total
    else (
      advance s;
      eat ((total *. float_of_int radix) +. float_of_int digit))
  in
  eat 0.;
  s.pos <> start

let eat_decimal_digits s = eat_digits s 10

let eat_octal_digit s =
  let digit = digit_value (current s) 8 in
  digit >= 0 && eat_value s digit

let eat_fixed_hex_digits s length =
  let start = s.pos in
  let rec eat remaining total =
    let digit = digit_value (current s) 16 in
    if remaining = 0 then (
      s.last_int_value <- total;
      true)
    else if digit < 0 then (
      s.pos <- start;
      false)
    else (
      advance s;
      eat (remaining - 1) ((total *. 16.) +. float_of_int digit))
  in
  eat length 0.
