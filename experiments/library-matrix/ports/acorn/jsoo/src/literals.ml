(* The tokenizer's number, string, template and regular expression literals. *)

open State
open Words

(* Counts the line break that ends at the current position. *)
let start_line p =
  if p.options.locations then (
    p.cur_line <- p.cur_line + 1;
    p.line_start <- p.pos)

(* Moves behind the character [code] at the current position. *)
let skip p code = p.pos <- p.pos + Text.width code

(* Moves behind the line break [code] at the current position; CRLF is one. *)
let skip_line_break p code =
  skip p code;
  if code = 0x0d && is_at p p.pos '\n' then p.pos <- p.pos + 1;
  start_line p

(* Numbers *)

let finish_number p literal =
  p.literal <- literal;
  finish_token p Num

let read_big_int p start =
  let digits = Text.without_underscores (Text.sub p.input start p.pos) in
  p.pos <- p.pos + 1;
  Ast.Big_int (Host.big_int_digits digits)

let check_number_end p =
  if Chars.is_identifier_start (full_code_at p p.pos) then
    raise_at p p.pos "Identifier directly after number"

let read_radix_number p radix =
  let start = p.pos in
  p.pos <- p.pos + 2;
  match read_int p radix with
  | None -> raise_at p (p.start + 2) ("Expected number in radix " ^ string_of_int radix)
  | Some _ when p.ecma_version >= 11 && is_at p p.pos 'n' -> finish_number p (read_big_int p start)
  | Some number ->
      check_number_end p;
      finish_number p (Number number)

let read_exponent p start =
  if is_at p p.pos 'E' || is_at p p.pos 'e' then (
    p.pos <- p.pos + 1;
    if is_at p p.pos '+' || is_at p p.pos '-' then p.pos <- p.pos + 1;
    if Option.is_none (read_int p 10) then raise_at p start "Invalid number")

let read_number p ~starts_with_dot =
  let start = p.pos in
  if (not starts_with_dot) && Option.is_none (read_int p ~maybe_legacy_octal:true 10) then
    raise_at p start "Invalid number";
  let has_leading_zero = p.pos - start >= 2 && is_at p start '0' in
  if has_leading_zero && p.strict then raise_at p start "Invalid number";
  if (not has_leading_zero) && (not starts_with_dot) && p.ecma_version >= 11 && is_at p p.pos 'n' then (
    let value = read_big_int p start in
    check_number_end p;
    finish_number p value)
  else
    let is_octal =
      has_leading_zero && not (String.exists (fun c -> c = '8' || c = '9') (Text.sub p.input start p.pos))
    in
    if not is_octal then (
      if is_at p p.pos '.' then (
        p.pos <- p.pos + 1;
        ignore (read_int p 10));
      read_exponent p start);
    check_number_end p;
    let text = Text.sub p.input start p.pos in
    finish_number p
      (Number (if is_octal then Host.parse_octal text else Host.parse_float (Text.without_underscores text)))

let read_numeric_token p =
  let next = if is_at p p.pos '0' then code_at p (p.pos + 1) else Text.end_of_text in
  match if next >= 0 && next < 128 then Char.chr next else ' ' with
  | 'x' | 'X' -> read_radix_number p 16
  | ('o' | 'O') when p.ecma_version >= 6 -> read_radix_number p 8
  | ('b' | 'B') when p.ecma_version >= 6 -> read_radix_number p 2
  | _ -> read_number p ~starts_with_dot:false

(* Strings *)

let is_octal_digit code = code >= 48 && code <= 55

(* Reads up to three octal digits, of which the first is already consumed, up to [\377]. *)
let read_octal_escape p ~in_template =
  let start = p.pos - 1 in
  let rec read stop octal =
    let code = code_at p stop in
    if stop < start + 3 && is_octal_digit code && (octal * 8) + code - 48 <= 255 then
      read (stop + 1) ((octal * 8) + code - 48)
    else (stop, octal)
  in
  let stop, octal = read start 0 in
  p.pos <- stop;
  let is_null = stop = start + 1 && octal = 0 && not (is_at p stop '8' || is_at p stop '9') in
  if (not is_null) && (p.strict || in_template) then
    invalid_string_token p (start - 1)
      (if in_template then "Octal literal in template string" else "Octal literal in strict mode");
  octal

(* Reads an escape from its backslash on, and adds what it stands for. *)
let read_escaped_char p out ~in_template =
  p.pos <- p.pos + 1;
  let code = code_at p p.pos in
  skip p code;
  match if code >= 0 && code < 128 then Char.chr code else ' ' with
  | 'n' -> Text.add_code out 0x0a
  | 'r' -> Text.add_code out 0x0d
  | 'x' -> Text.add_code out (int_of_float (read_hex_char p 2))
  | 'u' -> Text.add_code out (read_code_point p)
  | 't' -> Text.add_code out 0x09
  | 'b' -> Text.add_code out 0x08
  | 'v' -> Text.add_code out 0x0b
  | 'f' -> Text.add_code out 0x0c
  | '8' | '9' ->
      if p.strict then invalid_string_token p (p.pos - 1) "Invalid escape sequence";
      if in_template then invalid_string_token p (p.pos - 1) "Invalid escape sequence in template string";
      Text.add_code out code
  | '0' .. '7' -> Text.add_code out (read_octal_escape p ~in_template)
  | _ ->
      if Chars.is_new_line code then (
        if code = 0x0d && is_at p p.pos '\n' then p.pos <- p.pos + 1;
        start_line p)
      else if code <> Text.end_of_text then Text.add_code out code

let read_string p quote =
  let out = Text.builder () in
  let unterminated () = raise_at p p.start "Unterminated string constant" in
  let rec read chunk_start =
    let code = code_at p p.pos in
    if code = quote then Text.add_sub out p.input chunk_start p.pos
    else if code = Text.end_of_text then unterminated ()
    else if code = Char.code '\\' then (
      Text.add_sub out p.input chunk_start p.pos;
      read_escaped_char p out ~in_template:false;
      read p.pos)
    else (
      if Chars.is_new_line code then (
        if p.ecma_version < 10 || code = 0x0a || code = 0x0d then unterminated ();
        skip p code;
        start_line p)
      else skip p code;
      read chunk_start)
  in
  p.pos <- p.pos + 1;
  read p.pos;
  p.pos <- p.pos + 1;
  let value = Text.contents out in
  p.literal <- String value;
  finish_token p ~value String

(* Templates *)

let is_substitution p = is_at p p.pos '$' && is_at p (p.pos + 1) '{'

let read_template_element p =
  let out = Text.builder () in
  let rec read chunk_start =
    let code = code_at p p.pos in
    if code = Text.end_of_text then raise_at p p.start "Unterminated template"
    else if code = Char.code '`' || is_substitution p then Text.add_sub out p.input chunk_start p.pos
    else if code = Char.code '\\' then (
      Text.add_sub out p.input chunk_start p.pos;
      read_escaped_char p out ~in_template:true;
      read p.pos)
    else if Chars.is_new_line code then (
      Text.add_sub out p.input chunk_start p.pos;
      skip_line_break p code;
      Text.add_code out (if code = 0x0d then 0x0a else code);
      read p.pos)
    else (
      skip p code;
      read chunk_start)
  in
  read p.pos;
  finish_token p ~value:(Text.contents out) Template

(* Skips to the end of a template element with a malformed escape. *)
let rec read_invalid_template_element p =
  let code = code_at p p.pos in
  if code = Text.end_of_text then raise_at p p.start "Unterminated template"
  else if code = Char.code '`' || is_substitution p then
    finish_token p ~value:(Text.sub p.input p.start p.pos) Invalid_template
  else (
    if code = Char.code '\\' then (
      (* An escaped line break is not counted. *)
      p.pos <- p.pos + 1;
      skip p (code_at p p.pos))
    else if Chars.is_new_line code then (
      skip p code;
      if code = 0x0d && is_at p p.pos '\n' then p.pos <- p.pos + 1;
      p.cur_line <- p.cur_line + 1;
      p.line_start <- p.pos)
    else skip p code;
    read_invalid_template_element p)

let read_template_token p =
  let is_after_element = p.token = Template || p.token = Invalid_template in
  if is_after_element && is_at p p.pos '`' then (
    p.pos <- p.pos + 1;
    finish_token p Back_quote)
  else if is_after_element && is_substitution p then (
    p.pos <- p.pos + 2;
    finish_token p Dollar_brace_l)
  else (
    p.in_template_element <- true;
    (try read_template_element p with Invalid_template_escape -> read_invalid_template_element p);
    p.in_template_element <- false)

(* Regular expressions *)

(* Reads a regular expression literal after its opening slash. *)
let read_regexp p =
  let start = p.pos in
  let rec read ~escaped ~in_class =
    let code = code_at p p.pos in
    if code = Text.end_of_text || Chars.is_new_line code then
      raise_at p start "Unterminated regular expression";
    if escaped then (
      skip p code;
      read ~escaped:false ~in_class)
    else if code <> Char.code '/' || in_class then (
      let in_class = code = Char.code '[' || (in_class && code <> Char.code ']') in
      skip p code;
      read ~escaped:(code = Char.code '\\') ~in_class)
  in
  read ~escaped:false ~in_class:false;
  let pattern = Text.sub p.input start p.pos in
  p.pos <- p.pos + 1;
  let flags_start = p.pos in
  let flags = read_word1 p in
  if p.contains_esc then unexpected_at p flags_start;
  (try Regexp_validator.validate ~ecma_version:p.ecma_version pattern flags
   with Regexp_state.Invalid message -> raise_at p start message);
  p.literal <- Regexp { pattern; flags; is_valid = Host.is_regexp pattern flags };
  finish_token p Regexp
