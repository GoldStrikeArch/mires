(* The regular expression validator: escapes for one character. Each function leaves the character in
   [last_int_value]. *)

open Regexp_state

let eat_control_escape s =
  match current s with
  | 0x74 (* t *) -> eat_value s 0x09
  | 0x6e (* n *) -> eat_value s 0x0a
  | 0x76 (* v *) -> eat_value s 0x0b
  | 0x66 (* f *) -> eat_value s 0x0c
  | 0x72 (* r *) -> eat_value s 0x0d
  | _ -> false

let eat_control_letter_escape s =
  attempt s (fun () ->
      eat s 'c' && is_control_letter (current s) && eat_value s (current s mod 0x20))

let eat_zero s = is_current s '0' && (not (is_decimal_digit (lookahead s))) && eat_value s 0

let eat_hex_escape_sequence s =
  attempt s (fun () ->
      eat s 'x'
      && (eat_fixed_hex_digits s 2 || if s.switch_u then raise_error s "Invalid escape" else false))

(* Eats the second half of a surrogate pair, if it follows. *)
let eat_trail_surrogate s lead =
  attempt s (fun () ->
      eat s '\\' && eat s 'u' && eat_fixed_hex_digits s 4
      &&
      let trail = int_of_float s.last_int_value in
      trail >= 0xdc00 && trail <= 0xdfff
      && (s.last_int_value <- float_of_int (((lead - 0xd800) * 0x400) + (trail - 0xdc00) + 0x10000);
          true))

let eat_unicode_escape ?(force_u = false) s =
  let is_unicode = force_u || s.switch_u in
  attempt s (fun () ->
      eat s 'u'
      &&
      if eat_fixed_hex_digits s 4 then (
        let lead = int_of_float s.last_int_value in
        let is_pair =
          is_unicode && lead >= 0xd800 && lead <= 0xdbff && eat_trail_surrogate s lead
        in
        if not is_pair then s.last_int_value <- float_of_int lead;
        true)
      else
        is_unicode
        && ((eat s '{' && eat_digits s 16 && eat s '}' && s.last_int_value <= 1114111.)
           || raise_error s "Invalid unicode escape"))

let eat_legacy_octal_escape s =
  eat_octal_digit s
  &&
  let first = s.last_int_value in
  (if eat_octal_digit s then
     let two = (first *. 8.) +. s.last_int_value in
     s.last_int_value <-
       (if first <= 3. && eat_octal_digit s then (two *. 8.) +. s.last_int_value else two)
   else s.last_int_value <- first);
  true

let eat_identity_escape s =
  let code = current s in
  let is_allowed =
    if s.switch_u then is_syntax_character code || code = Char.code '/'
    else code <> end_of_pattern && code <> Char.code 'c' && ((not s.switch_n) || code <> Char.code 'k')
  in
  is_allowed && eat_value s code

let eat_character_escape s =
  eat_control_escape s || eat_control_letter_escape s || eat_zero s || eat_hex_escape_sequence s
  || eat_unicode_escape s
  || ((not s.switch_u) && eat_legacy_octal_escape s)
  || eat_identity_escape s
