(* The tokenizer: white space, comments and punctuation. *)

open State
open Words

(* White space and comments *)

let add_comment p ~is_block text_start text_stop mark =
  if p.options.comments then
    Dynarray.add_last p.comments
      {
        Ast.is_block;
        text = Text.sub p.input text_start text_stop;
        span = span p mark p.pos (cur_position p);
      }

let skip_block_comment p =
  let mark = { at = p.pos; at_loc = cur_position p } in
  let stop = Text.find_block_comment_end p.input (p.pos + 2) in
  p.pos <- p.pos + 2;
  if stop = -1 then raise_at p mark.at "Unterminated comment";
  p.pos <- stop + 2;
  (if p.options.locations then
     let rec count from =
       let next = Chars.next_line_break p.input from p.pos in
       if next > -1 then (
         p.cur_line <- p.cur_line + 1;
         p.line_start <- next;
         count next)
     in
     count mark.at);
  add_comment p ~is_block:true (mark.at + 2) stop mark

let skip_line_comment p start_skip =
  let mark = { at = p.pos; at_loc = cur_position p } in
  let rec skip () =
    let code = code_at p p.pos in
    if code <> Text.end_of_text && not (Chars.is_new_line code) then (
      Literals.skip p code;
      skip ())
  in
  p.pos <- p.pos + start_skip;
  skip ();
  add_comment p ~is_block:false (mark.at + start_skip) p.pos mark

let rec skip_space p =
  let code = code_at p p.pos in
  if code = 32 then (
    p.pos <- p.pos + 1;
    skip_space p)
  else if Chars.is_new_line code then (
    Literals.skip_line_break p code;
    skip_space p)
  else if code = Char.code '/' && is_at p (p.pos + 1) '*' then (
    skip_block_comment p;
    skip_space p)
  else if code = Char.code '/' && is_at p (p.pos + 1) '/' then (
    skip_line_comment p 2;
    skip_space p)
  else if (code > 8 && code < 14) || code = 160 || (code >= 5760 && Identifier_class.is_white_space code)
  then (
    Literals.skip p code;
    skip_space p)

(* Punctuation *)

let finish_op p token size =
  let value = Text.sub p.input p.pos (p.pos + size) in
  p.pos <- p.pos + size;
  finish_token p ~value token

let finish_punctuation p ?(size = 1) token =
  p.pos <- p.pos + size;
  finish_token p token

let unexpected_character p code = raise_at p p.pos ("Unexpected character '" ^ Text.of_code code ^ "'")

let read_token_dot p =
  let next = code_at p (p.pos + 1) in
  if next >= 48 && next <= 57 then Literals.read_number p ~starts_with_dot:true
  else if p.ecma_version >= 6 && is_at p (p.pos + 1) '.' && is_at p (p.pos + 2) '.' then
    finish_punctuation p ~size:3 Ellipsis
  else finish_punctuation p Dot

let read_token_slash p =
  if p.expr_allowed then (
    p.pos <- p.pos + 1;
    Literals.read_regexp p)
  else if is_at p (p.pos + 1) '=' then finish_op p Assign 2
  else finish_op p Slash 1

let read_token_star_or_modulo p char =
  let is_power = p.ecma_version >= 7 && char = '*' && is_at p (p.pos + 1) '*' in
  let size = if is_power then 2 else 1 in
  if is_at p (p.pos + size) '=' then finish_op p Assign (size + 1)
  else finish_op p (if is_power then Star_star else if char = '*' then Star else Modulo) size

let read_token_pipe_or_ampersand p char =
  let is_pipe = char = '|' in
  if is_at p (p.pos + 1) char then
    if p.ecma_version >= 12 && is_at p (p.pos + 2) '=' then finish_op p Assign 3
    else finish_op p (if is_pipe then Logical_or else Logical_and) 2
  else if is_at p (p.pos + 1) '=' then finish_op p Assign 2
  else finish_op p (if is_pipe then Bitwise_or else Bitwise_and) 1

let read_token_caret p =
  if is_at p (p.pos + 1) '=' then finish_op p Assign 2 else finish_op p Bitwise_xor 1

let read_token_equals_or_exclamation p char =
  if is_at p (p.pos + 1) '=' then finish_op p Equality (if is_at p (p.pos + 2) '=' then 3 else 2)
  else if char = '=' && is_at p (p.pos + 1) '>' && p.ecma_version >= 6 then
    finish_punctuation p ~size:2 Arrow
  else finish_op p (if char = '=' then Eq else Prefix) 1

let read_token_question p =
  let next2 = code_at p (p.pos + 2) in
  let is_digit = next2 >= 48 && next2 <= 57 in
  if p.ecma_version >= 11 && is_at p (p.pos + 1) '.' && next2 <> Text.end_of_text && not is_digit then
    finish_op p Question_dot 2
  else if p.ecma_version >= 11 && is_at p (p.pos + 1) '?' then
    if p.ecma_version >= 12 && is_at p (p.pos + 2) '=' then finish_op p Assign 3
    else finish_op p Coalesce 2
  else finish_op p Question 1

let read_token_number_sign p =
  if p.ecma_version >= 13 && p.pos < String.length p.input - 1 then (
    p.pos <- p.pos + 1;
    let code = full_code_at p p.pos in
    if Chars.is_identifier_start code || code = Char.code '\\' then
      finish_token p ~value:(read_word1 p) Private_id
    else unexpected_character p code)
  else unexpected_character p (Char.code '#')

(* These two may find an HTML-like comment, and then read the token after it. *)

let rec read_token_plus_or_minus p char =
  if is_at p (p.pos + 1) char then
    if
      char = '-' && (not p.in_module)
      && is_at p (p.pos + 2) '>'
      && (p.last_tok_stop = 0 || has_line_break_between p p.last_tok_stop p.pos)
    then skip_html_comment p 3
    else finish_op p Inc_dec 2
  else if is_at p (p.pos + 1) '=' then finish_op p Assign 2
  else finish_op p Plus_min 1

and read_token_less_or_greater p char =
  if is_at p (p.pos + 1) char then
    let size = if char = '>' && is_at p (p.pos + 2) '>' then 3 else 2 in
    if is_at p (p.pos + size) '=' then finish_op p Assign (size + 1) else finish_op p Bit_shift size
  else if (not p.in_module) && Text.starts_with "<!--" p.input p.pos then skip_html_comment p 4
  else finish_op p Relational (if is_at p (p.pos + 1) '=' then 2 else 1)

and skip_html_comment p start_skip =
  skip_line_comment p start_skip;
  skip_space p;
  next_token p

and read_token_from_code p code =
  if code > 126 then unexpected_character p code
  else
    match Char.chr code with
    | '.' -> read_token_dot p
    | '(' -> finish_punctuation p Paren_l
    | ')' -> finish_punctuation p Paren_r
    | ';' -> finish_punctuation p Semi
    | ',' -> finish_punctuation p Comma
    | '[' -> finish_punctuation p Bracket_l
    | ']' -> finish_punctuation p Bracket_r
    | '{' -> finish_punctuation p Brace_l
    | '}' -> finish_punctuation p Brace_r
    | ':' -> finish_punctuation p Colon
    | '`' when p.ecma_version >= 6 -> finish_punctuation p Back_quote
    | '0' .. '9' -> Literals.read_numeric_token p
    | '"' | '\'' -> Literals.read_string p code
    | '/' -> read_token_slash p
    | ('%' | '*') as char -> read_token_star_or_modulo p char
    | ('|' | '&') as char -> read_token_pipe_or_ampersand p char
    | '^' -> read_token_caret p
    | ('+' | '-') as char -> read_token_plus_or_minus p char
    | ('<' | '>') as char -> read_token_less_or_greater p char
    | ('=' | '!') as char -> read_token_equals_or_exclamation p char
    | '?' -> read_token_question p
    | '~' -> finish_op p Prefix 1
    | '#' -> read_token_number_sign p
    | _ -> unexpected_character p code

and next_token p =
  let in_template = Context.current p = Template in
  if not in_template then skip_space p;
  p.start <- p.pos;
  if p.options.locations then p.start_loc <- cur_position p;
  let code = full_code_at p p.pos in
  if code = Text.end_of_text then finish_token p Eof
  else if in_template then Literals.read_template_token p
  else if Chars.is_identifier_start ~astral:(p.ecma_version >= 6) code || code = Char.code '\\' then
    read_word p
  else read_token_from_code p code

(* Moving on *)

(* [keyword_is_name] is set where the current keyword is used as a name. *)
let next ?(keyword_is_name = false) p =
  (match Token.keyword p.token with
  | Some keyword when p.contains_esc && not keyword_is_name ->
      raise_at p p.start ("Escape sequence in keyword " ^ keyword)
  | _ -> ());
  p.last_tok_stop <- p.stop;
  p.last_tok_start <- p.start;
  p.last_tok_stop_loc <- p.stop_loc;
  p.last_tok_start_loc <- p.start_loc;
  next_token p

let eat p token =
  p.token = token
  && (next p;
      true)

let expect p token = if not (eat p token) then unexpected p

let eat_contextual p name =
  is_contextual p name
  && (next p;
      true)

let expect_contextual p name = if not (eat_contextual p name) then unexpected p
let semicolon p = if not (eat p Semi || can_insert_semicolon p) then unexpected p

(* Whether a list ends after a trailing comma; also eats the closing token. *)
let after_trailing_comma p close = eat p close
