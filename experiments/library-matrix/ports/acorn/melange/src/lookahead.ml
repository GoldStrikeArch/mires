(* The regular expressions that acorn looks ahead with. *)

let skip_white_space =
  [%re "/(?:[\\n\\r\\u2028\\u2029]\\s*(:?-->.*)?|\\s|\\/\\/.*|<!--.*|\\/\\*[^]*?\\*\\/)*/g"]

let skip_white_space_module = [%re "/(?:\\s|\\/\\/.*|\\/\\*[^]*?\\*\\/)*/g"]

(* The end of the white space and comments at the index. HTML-like comments exist only in scripts. *)
let space_end ~in_module text index =
  let regexp = if in_module then skip_white_space_module else skip_white_space in
  Js.Re.setLastIndex regexp index;
  match Js.Re.exec ~str:text regexp with
  | Some result -> (
      match Js.Nullable.toOption (Js.Re.captures result).(0) with
      | Some space -> Js.Re.index result + String.length space
      | None -> index)
  | None -> index

let line_break = [%re "/\\r\\n?|\\n|\\u2028|\\u2029/"]
let has_line_break text from until = Js.Re.test ~str:(Text.sub text from until) line_break
let literal = [%re "/(?:'((?:\\\\[^]|[^'\\\\])*?)'|\"((?:\\\\[^]|[^\"\\\\])*?)\")/y"]

(* The end of the string literal at the index, or None. *)
let string_literal_end text index =
  Js.Re.setLastIndex literal index;
  if Js.Re.test ~str:text literal then Some (Js.Re.lastIndex literal) else None
