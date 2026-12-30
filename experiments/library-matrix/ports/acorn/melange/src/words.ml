(* The end of every token, and the tokens that are words. *)

open State

let finish_token p ?(value = "") token =
  p.stop <- p.pos;
  if p.options.locations then p.stop_loc <- cur_position p;
  let prev = p.token in
  p.token <- token;
  p.value <- value;
  Context.update p prev

(* Raised for a malformed escape inside a template, which is only an error if the template is
   untagged. *)
exception Invalid_template_escape

let invalid_string_token p pos message =
  if p.in_template_element && p.ecma_version >= 9 then raise Invalid_template_escape
  else raise_at p pos message

(* Reads digits of the radix: [length] of them if given, otherwise as many as there are, with
   separators. Returns None if there are too few. *)
let read_int p ?length ?(maybe_legacy_octal = false) radix =
  let allow_separators = p.ecma_version >= 12 && Option.is_none length in
  let is_legacy_octal = maybe_legacy_octal && is_at p p.pos '0' in
  let start = p.pos in
  let digit code =
    if code >= 97 then code - 97 + 10
    else if code >= 65 then code - 65 + 10
    else if code >= 48 && code <= 57 then code - 48
    else radix
  in
  let is_complete () = match length with Some length -> p.pos - start >= length | None -> false in
  let rec read total ~after_separator =
    let code = if is_complete () then Text.end_of_text else code_at p p.pos in
    if allow_separators && code = Char.code '_' then (
      if is_legacy_octal then
        raise_at p p.pos "Numeric separator is not allowed in legacy octal numeric literals";
      if after_separator then raise_at p p.pos "Numeric separator must be exactly one underscore";
      if p.pos = start then raise_at p p.pos "Numeric separator is not allowed at the first of digits";
      p.pos <- p.pos + 1;
      read total ~after_separator:true)
    else
      let digit = digit code in
      if digit < radix then (
        p.pos <- p.pos + 1;
        read ((total *. float_of_int radix) +. float_of_int digit) ~after_separator:false)
      else (
        if after_separator then
          raise_at p (p.pos - 1) "Numeric separator is not allowed at the last of digits";
        total)
  in
  let total = read 0. ~after_separator:false in
  let is_short = match length with Some length -> p.pos - start <> length | None -> false in
  if p.pos = start || is_short then None else Some total

let read_hex_char p length =
  let code_pos = p.pos in
  match read_int p ~length 16 with
  | Some code -> code
  | None -> invalid_string_token p code_pos "Bad character escape sequence"

(* Reads the digits of a [\u] escape, with or without braces. *)
let read_code_point p =
  if not (is_at p p.pos '{') then int_of_float (read_hex_char p 4)
  else (
    if p.ecma_version < 6 then unexpected p;
    p.pos <- p.pos + 1;
    let code_pos = p.pos in
    let code = read_hex_char p (Text.find p.input '}' p.pos - p.pos) in
    p.pos <- p.pos + 1;
    if code > 1114111. then invalid_string_token p code_pos "Code point out of bounds"
    else int_of_float code)

(* Reads an identifier or the flags of a regular expression, with its escapes resolved. *)
let read_word1 p =
  p.contains_esc <- false;
  let astral = p.ecma_version >= 6 in
  let word = Text.builder () in
  let rec read ~first chunk_start =
    let code = full_code_at p p.pos in
    if Chars.is_identifier_char ~astral code then (
      p.pos <- p.pos + Text.width code;
      read ~first:false chunk_start)
    else (
      Text.add_sub word p.input chunk_start p.pos;
      if code = Char.code '\\' then (
        p.contains_esc <- true;
        let esc_start = p.pos in
        p.pos <- p.pos + 1;
        if not (is_at p p.pos 'u') then
          invalid_string_token p p.pos "Expecting Unicode escape sequence \\uXXXX";
        p.pos <- p.pos + 1;
        let esc = read_code_point p in
        let is_valid = if first then Chars.is_identifier_start else Chars.is_identifier_char in
        if not (is_valid ~astral esc) then invalid_string_token p esc_start "Invalid Unicode escape";
        Text.add_code word esc;
        read ~first:false p.pos))
  in
  read ~first:true p.pos;
  Text.contents word

let read_word p =
  let word = read_word1 p in
  let token = if Word_set.mem word p.keywords then Token.of_keyword word else Name in
  match token with
  (* Escaped, these two are read as names. *)
  | (In | Instanceof) when p.contains_esc -> finish_token p ~value:word Name
  | token -> finish_token p ~value:word token
