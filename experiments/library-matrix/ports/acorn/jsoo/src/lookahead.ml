(* The scans that acorn does with regular expressions, to look ahead of the current token. *)

let rec line_end text index =
  let code = Text.code_at text index in
  if code = Text.end_of_text || Chars.is_new_line code then index
  else line_end text (index + Text.width code)

let rec white_space_end text index =
  let code = Text.code_at text index in
  if Identifier_class.is_white_space code then white_space_end text (index + Text.width code) else index

(* The end of the white space and comments at the index. HTML-like comments exist only in scripts. *)
let rec space_end ~in_module text index =
  let continue_at index = space_end ~in_module text index in
  if Text.starts_with "//" text index then continue_at (line_end text (index + 2))
  else if Text.starts_with "/*" text index then
    match Text.find_block_comment_end text (index + 2) with
    | -1 -> index
    | stop -> continue_at (stop + 2)
  else if (not in_module) && Text.starts_with "<!--" text index then
    continue_at (line_end text (index + 4))
  else
    let code = Text.code_at text index in
    if (not in_module) && Chars.is_new_line code then
      let index = white_space_end text index in
      let arrow = if Text.is_at text index ':' then index + 1 else index in
      continue_at (if Text.starts_with "-->" text arrow then line_end text (arrow + 3) else index)
    else if Identifier_class.is_white_space code then continue_at (index + Text.width code)
    else index

let has_line_break text from until = Chars.next_line_break text from until <> -1

(* The end of the string literal at the index, or None. *)
let string_literal_end text index =
  let rec search quote index =
    if index >= String.length text then None
    else
      match String.get text index with
      | '\\' -> search quote (index + 2)
      | char when Char.equal char quote -> Some (index + 1)
      | _ -> search quote (index + 1)
  in
  if Text.is_at text index '"' then search '"' (index + 1)
  else if Text.is_at text index '\'' then search '\'' (index + 1)
  else None
