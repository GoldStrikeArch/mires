(* The regular expression validator: disjunctions, terms and groups. *)

open Regexp_state

(* Quantifiers *)

let eat_braced_quantifier s ~no_error =
  attempt s (fun () ->
      eat s '{'
      && ((eat_decimal_digits s
          &&
          let min = s.last_int_value in
          let max = if eat s ',' && eat_decimal_digits s then Some s.last_int_value else None in
          eat s '}'
          &&
          match max with
          | Some max when max < min && not no_error ->
              raise_error s "numbers out of order in {} quantifier"
          | _ -> true)
         || (s.switch_u && (not no_error) && raise_error s "Incomplete quantifier")))

let eat_quantifier ?(no_error = false) s =
  (eat s '*' || eat s '+' || eat s '?' || eat_braced_quantifier s ~no_error)
  && (ignore (eat s '?');
      true)

(* Named groups *)

(* Whether the branches are different alternatives of one disjunction, or inside such. *)
let is_separated branch other =
  let rec mark_ancestors ancestor =
    ancestor.mark <- Some branch;
    Option.iter mark_ancestors ancestor.parent
  in
  let is_marked ancestor = match ancestor.mark with Some mark -> mark == branch | None -> false in
  let rec search ancestor =
    if is_marked ancestor then ancestor != other && ancestor != branch
    else match ancestor.parent with Some parent -> search parent | None -> other != branch
  in
  mark_ancestors branch;
  search other

(* Names take whole characters even without the [u] flag, since ES2020. *)
let eat_identifier_character s is_allowed =
  attempt s (fun () ->
      let force_u = s.ecma_version >= 11 in
      let code = current s ~force_u in
      advance s ~force_u;
      let is_escape = code = Char.code '\\' && Regexp_escapes.eat_unicode_escape s ~force_u in
      let code = if is_escape then int_of_float s.last_int_value else code in
      s.last_int_value <- float_of_int code;
      is_allowed code)

let eat_identifier_name s =
  let is_part code = Chars.is_identifier_char code || code = 0x200c || code = 0x200d in
  let add () = s.last_string_value <- s.last_string_value ^ Text.of_code (int_of_float s.last_int_value) in
  let rec eat_parts () =
    if eat_identifier_character s is_part then (
      add ();
      eat_parts ())
  in
  s.last_string_value <- "";
  eat_identifier_character s Chars.is_identifier_start
  && (add ();
      eat_parts ();
      true)

(* Eats [<name>] into [last_string_value]. *)
let eat_group_name s =
  s.last_string_value <- "";
  eat s '<'
  && ((eat_identifier_name s && eat s '>') || raise_error s "Invalid capture group name")

let group_specifier s =
  if eat s '?' then (
    if not (eat_group_name s) then raise_error s "Invalid group";
    let name = s.last_string_value in
    let excludes_branch other =
      match (other, s.branch) with
      | Some other, Some branch -> is_separated other branch
      (* Before ES2025 there are no branches, and a name may not be used twice. *)
      | _ -> false
    in
    if not (List.for_all excludes_branch (String_table.find_all s.group_names name)) then
      raise_error s "Duplicate capture group name";
    String_table.add s.group_names name s.branch)

let eat_named_back_reference s =
  eat s 'k'
  && (if not (eat_group_name s) then raise_error s "Invalid named reference";
      s.back_references <- s.last_string_value :: s.back_references;
      true)

(* Escapes *)

let eat_back_reference s =
  attempt s (fun () ->
      let is_reference = (not (is_current s '0')) && eat_decimal_digits s in
      is_reference
      &&
      if s.switch_u then (
        (* The groups are counted at the end of the pattern. *)
        s.max_back_reference <- Float.max s.max_back_reference s.last_int_value;
        true)
      else s.last_int_value <= float_of_int s.capturing_parens)

let eat_atom_escape s =
  eat_back_reference s
  || Regexp_classes.eat_character_class_escape s <> Nothing
  || Regexp_escapes.eat_character_escape s
  || (s.switch_n && eat_named_back_reference s)
  || s.switch_u
     (* Make the same message as V8. *)
     && raise_error s (if is_current s 'c' then "Invalid unicode escape" else "Invalid escape")

let eat_reverse_solidus_atom_escape s = attempt s (fun () -> eat s '\\' && eat_atom_escape s)

(* Modifiers *)

let eat_modifiers s =
  let rec eat modifiers =
    let code = current s in
    if is_one_of code "ims" then (
      advance s;
      eat (modifiers ^ Text.of_code code))
    else modifiers
  in
  eat ""

let has_duplicate text =
  let rec search i =
    i < String.length text && (String.contains_from text (i + 1) (String.get text i) || search (i + 1))
  in
  search 0

let modifiers s =
  let added = eat_modifiers s in
  let has_hyphen = eat s '-' in
  let raise_duplicate () = raise_error s "Duplicate regular expression modifiers" in
  if has_duplicate added then raise_duplicate ();
  if has_hyphen then (
    let removed = eat_modifiers s in
    if added = "" && removed = "" && is_current s ':' then
      raise_error s "Invalid regular expression modifiers";
    if has_duplicate removed || String.exists (String.contains added) removed then raise_duplicate ())

(* Disjunctions and terms *)

let eat_pattern_characters s =
  let start = s.pos in
  let rec eat () =
    let code = current s in
    if code <> end_of_pattern && not (is_syntax_character code) then (
      advance s;
      eat ())
  in
  eat ();
  s.pos <> start

let eat_extended_pattern_character s =
  let code = current s in
  code <> end_of_pattern
  && (not (is_one_of code "$()*+.?[^|"))
  && (advance s;
      true)

let eat_invalid_braced_quantifier s =
  eat_braced_quantifier s ~no_error:true && raise_error s "Nothing to repeat"

let rec disjunction s =
  let parent = s.branch in
  let enter_branch () = if s.ecma_version >= 16 then s.branch <- Some { parent; mark = None } in
  let rec alternatives () =
    enter_branch ();
    alternative s;
    if eat s '|' then alternatives ()
  in
  alternatives ();
  s.branch <- parent;
  if eat_quantifier s ~no_error:true then raise_error s "Nothing to repeat";
  if eat s '{' then raise_error s "Lone quantifier brackets"

and alternative s = if s.pos < Text.unit_count s.units && eat_term s then alternative s

and eat_term s =
  if eat_assertion s then (
    if s.last_assertion_is_quantifiable && eat_quantifier s && s.switch_u then
      raise_error s "Invalid quantifier";
    true)
  else
    (if s.switch_u then eat_atom s else eat_extended_atom s)
    && (ignore (eat_quantifier s);
        true)

and eat_assertion s =
  let eat_lookaround () =
    eat s '(' && eat s '?'
    &&
    let is_lookbehind = s.ecma_version >= 9 && eat s '<' in
    (eat s '=' || eat s '!')
    && (group_contents s;
        s.last_assertion_is_quantifiable <- not is_lookbehind;
        true)
  in
  s.last_assertion_is_quantifiable <- false;
  eat s '^' || eat s '$'
  || attempt s (fun () -> eat s '\\' && (eat s 'B' || eat s 'b'))
  || attempt s eat_lookaround

(* Parses the inside of a group and its closing parenthesis. *)
and group_contents s =
  disjunction s;
  if not (eat s ')') then raise_error s "Unterminated group"

and eat_atom s =
  eat_pattern_characters s || eat s '.' || eat_reverse_solidus_atom_escape s
  || Regexp_classes.eat_character_class s || eat_uncapturing_group s || eat_capturing_group s

and eat_extended_atom s =
  eat s '.' || eat_reverse_solidus_atom_escape s || Regexp_classes.eat_character_class s
  || eat_uncapturing_group s || eat_capturing_group s || eat_invalid_braced_quantifier s
  || eat_extended_pattern_character s

and eat_uncapturing_group s =
  attempt s (fun () ->
      eat s '(' && eat s '?'
      && (if s.ecma_version >= 16 then modifiers s;
          eat s ':')
      && (group_contents s;
          true))

and eat_capturing_group s =
  eat s '('
  && (if s.ecma_version >= 9 then group_specifier s
      else if is_current s '?' then raise_error s "Invalid group";
      group_contents s;
      s.capturing_parens <- s.capturing_parens + 1;
      true)

let pattern s =
  s.pos <- 0;
  s.last_int_value <- 0.;
  s.last_string_value <- "";
  s.last_assertion_is_quantifiable <- false;
  s.capturing_parens <- 0;
  s.max_back_reference <- 0.;
  String_table.clear s.group_names;
  s.back_references <- [];
  s.branch <- None;
  disjunction s;
  if s.pos <> Text.unit_count s.units then (
    if eat s ')' then raise_error s "Unmatched ')'";
    if eat s ']' || eat s '}' then raise_error s "Lone quantifier brackets");
  if s.max_back_reference > float_of_int s.capturing_parens then raise_error s "Invalid escape";
  if not (List.for_all (String_table.mem s.group_names) s.back_references) then
    raise_error s "Invalid named capture referenced"

let validate_flags ~ecma_version flags =
  let is_valid = function
    | 'g' | 'i' | 'm' -> true
    | 'u' | 'y' -> ecma_version >= 6
    | 's' -> ecma_version >= 9
    | 'd' -> ecma_version >= 13
    | 'v' -> ecma_version >= 15
    | _ -> false
  in
  let raise_invalid () = raise (Invalid "Invalid regular expression flag") in
  String.iteri
    (fun i flag ->
      if not (is_valid flag) then raise_invalid ();
      if String.contains_from flags (i + 1) flag then
        raise (Invalid "Duplicate regular expression flag"))
    flags;
  if ecma_version >= 15 && String.contains flags 'u' && String.contains flags 'v' then raise_invalid ()

let validate ~ecma_version source flags =
  validate_flags ~ecma_version flags;
  let s = create ~ecma_version source flags in
  pattern s;
  (* A named group turns [\k] into a reference everywhere in the pattern. *)
  if (not s.switch_n) && ecma_version >= 9 && String_table.length s.group_names > 0 then (
    s.switch_n <- true;
    pattern s)
