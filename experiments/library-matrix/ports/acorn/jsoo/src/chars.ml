(* Character classes. A code is a character as [Text.code_at] gives it or a whole code point. *)

let is_new_line code = code = 0x0a || code = 0x0d || code = 0x2028 || code = 0x2029

(* Linear in [code], like acorn's: astral identifiers are assumed to be rare. *)
let is_in_astral_set code set =
  let rec search i pos =
    if i >= Array.length set then false
    else
      let gap_end = pos + set.(i) in
      if gap_end > code then false
      else
        let range_end = gap_end + set.(i + 1) in
        range_end >= code || search (i + 2) range_end
  in
  search 0 0x10000

let is_identifier_start ?(astral = true) code =
  if code < 65 then code = 36
  else if code < 91 then true
  else if code < 97 then code = 95
  else if code < 123 then true
  else if code <= 0xffff then code >= 0xaa && Identifier_class.is_start code
  else astral && is_in_astral_set code Unicode_tables.astral_identifier_start_codes

let is_identifier_char ?(astral = true) code =
  if code < 48 then code = 36
  else if code < 58 then true
  else if code < 65 then false
  else if code < 91 then true
  else if code < 97 then code = 95
  else if code < 123 then true
  else if code <= 0xffff then code >= 0xaa && Identifier_class.is_part code
  else
    astral
    && (is_in_astral_set code Unicode_tables.astral_identifier_start_codes
       || is_in_astral_set code Unicode_tables.astral_identifier_codes)

(* The offset after the first line break in [from] .. [stop - 1], or -1. CRLF is one break. *)
let rec next_line_break text from stop =
  if from >= stop then -1
  else
    let code = Text.code_at text from in
    if not (is_new_line code) then next_line_break text (from + Text.width code) stop
    else if code = 0x0d && from + 1 < stop && Text.is_at text (from + 1) '\n' then from + 2
    else from + Text.width code
