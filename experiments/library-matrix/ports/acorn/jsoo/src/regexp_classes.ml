(* The regular expression validator: character classes, their set notation and class escapes. *)

open Regexp_state

(* What a class construct can match: nothing was eaten, single characters, or other strings too. *)
type char_set = Nothing | Characters | Strings

(* Like [attempt] for constructs that match a set. *)
let attempt_set s parse =
  let start = s.pos in
  let result = parse () in
  if result = Nothing then s.pos <- start;
  result

(* Class escapes *)

let eat_property_name s is_allowed =
  let rec eat name =
    let code = current s in
    if is_allowed code then (
      advance s;
      eat (name ^ Text.of_code code))
    else name
  in
  eat ""

let is_name_character code = is_control_letter code || code = Char.code '_'
let eat_property_value s = eat_property_name s (fun code -> is_name_character code || is_decimal_digit code)

(* Eats a lone name or general category. *)
let eat_lone_property s =
  let { ecma_version; _ } = s in
  match eat_property_value s with
  | "" -> Nothing
  | name when Unicode_properties.is_binary ~ecma_version name -> Characters
  | name when s.switch_v && Unicode_properties.is_of_strings ~ecma_version name -> Strings
  | _ -> raise_error s "Invalid property name"

(* Eats [name=value], or a lone name. *)
let eat_property_expression s =
  let start = s.pos in
  let name = eat_property_name s is_name_character in
  let value = if name <> "" && eat s '=' then eat_property_value s else "" in
  if value <> "" then
    match Unicode_properties.has_value ~ecma_version:s.ecma_version name value with
    | Some true -> Characters
    | Some false -> raise_error s "Invalid property value"
    | None -> raise_error s "Invalid property name"
  else (
    s.pos <- start;
    eat_lone_property s)

(* Eats [d], [p{..}] and the like after a backslash. *)
let eat_character_class_escape s =
  let code = current s in
  if is_one_of code "dDsSwW" then (
    ignore (eat_value s (-1));
    Characters)
  else if s.switch_u && s.ecma_version >= 9 && is_one_of code "pP" then (
    ignore (eat_value s (-1));
    let result = if eat s '{' then eat_property_expression s else Nothing in
    if result = Nothing || (not (eat s '}')) || (code = Char.code 'P' && result = Strings) then
      raise_error s "Invalid property name";
    result)
  else Nothing

(* Ranges *)

(* The value of an atom that stands for more than one character. *)
let class_value = -1.

let eat_class_control_letter s =
  attempt s (fun () ->
      (* [\c] takes digits and the underscore only in a class. *)
      eat s 'c'
      &&
      let code = current s in
      (is_decimal_digit code || code = Char.code '_') && eat_value s (code mod 0x20))

let eat_class_escape s =
  if is_current s 'b' then eat_value s 0x08
  else if s.switch_u && is_current s '-' then eat_value s (Char.code '-')
  else
    ((not s.switch_u) && eat_class_control_letter s)
    || eat_character_class_escape s <> Nothing
    || Regexp_escapes.eat_character_escape s

let eat_class_atom s =
  let eat_escape () =
    eat s '\\'
    && (eat_class_escape s
       || s.switch_u
          (* Make the same message as V8. *)
          && raise_error s
               (if is_one_of (current s) "c01234567" then "Invalid class escape" else "Invalid escape"))
  in
  attempt s eat_escape
  ||
  let code = current s in
  code <> end_of_pattern && code <> Char.code ']' && eat_value s code

let rec eat_class_ranges s =
  if eat_class_atom s then (
    let left = s.last_int_value in
    if eat s '-' && eat_class_atom s then (
      let right = s.last_int_value in
      let has_class = left = class_value || right = class_value in
      if s.switch_u && has_class then raise_error s "Invalid character class";
      if (not has_class) && left > right then raise_error s "Range out of order in character class");
    eat_class_ranges s)

(* Set notation, with the [v] flag *)

let raise_invalid_character s = raise_error s "Invalid character in character class"

let eat_class_set_character s =
  if is_current s '\\' then
    attempt s (fun () ->
        advance s;
        Regexp_escapes.eat_character_escape s
        ||
        let code = current s in
        if is_one_of code "!#%&,-:;<=>@`~" then eat_value s code
        else code = Char.code 'b' && eat_value s 0x08)
  else
    let code = current s in
    let is_doubled = code = lookahead s && is_one_of code "!#$%&*+,.:;<=>?@^`~" in
    (not (code = end_of_pattern || is_doubled || is_one_of code "()-/[\\]{|}")) && eat_value s code

let eat_class_set_range s =
  attempt s (fun () ->
      eat_class_set_character s
      &&
      let left = s.last_int_value in
      eat s '-' && eat_class_set_character s
      && (left <= s.last_int_value || raise_error s "Range out of order in character class"))

let eat_class_string s =
  let rec count n = if eat_class_set_character s then count (n + 1) else n in
  if count 0 = 1 then Characters else Strings

(* Eats the escape [\q], whose braces hold strings separated by bars. *)
let eat_class_string_disjunction s =
  let rec eat_strings result =
    if eat s '|' then eat_strings (if eat_class_string s = Strings then Strings else result) else result
  in
  attempt_set s (fun () ->
      if not (eat_chars s '\\' 'q') then Nothing
      else (
        if not (eat s '{') then raise_error s "Invalid escape";
        let result = eat_strings (eat_class_string s) in
        if eat s '}' then result else Nothing))

let check_negation s ~is_negated result =
  if is_negated && result = Strings then raise_error s "Negated character class may contain strings"

let rec class_contents s =
  if is_current s ']' then Characters
  else if s.switch_v then class_set_expression s
  else (
    eat_class_ranges s;
    Characters)

and class_set_expression s =
  if eat_class_set_range s then class_union s Characters
  else
    let first = eat_class_set_operand s in
    if first = Nothing then raise_invalid_character s;
    let start = s.pos in
    let result = class_intersection s first in
    if s.pos = start then class_subtraction s;
    if s.pos <> start then result else class_union s first

and class_intersection s result =
  if not (eat_chars s '&' '&') then result
  else
    let operand = if is_current s '&' then Nothing else eat_class_set_operand s in
    if operand = Nothing then raise_invalid_character s;
    class_intersection s (if operand = Strings then result else Characters)

and class_subtraction s =
  if eat_chars s '-' '-' then (
    if eat_class_set_operand s = Nothing then raise_invalid_character s;
    class_subtraction s)

and class_union s result =
  if eat_class_set_range s then class_union s result
  else
    match eat_class_set_operand s with
    | Nothing -> result
    | Strings -> class_union s Strings
    | Characters -> class_union s result

and eat_class_set_operand s =
  if eat_class_set_character s then Characters
  else
    let result = eat_class_string_disjunction s in
    if result <> Nothing then result else eat_nested_class s

and eat_nested_class s =
  let eat_brackets () =
    if not (eat s '[') then Nothing
    else
      let is_negated = eat s '^' in
      let result = class_contents s in
      if eat s ']' then (
        check_negation s ~is_negated result;
        result)
      else Nothing
  in
  let result = attempt_set s eat_brackets in
  if result <> Nothing then result
  else attempt_set s (fun () -> if eat s '\\' then eat_character_class_escape s else Nothing)

let eat_character_class s =
  eat s '['
  &&
  let is_negated = eat s '^' in
  let result = class_contents s in
  if not (eat s ']') then raise_error s "Unterminated character class";
  check_negation s ~is_negated result;
  true
