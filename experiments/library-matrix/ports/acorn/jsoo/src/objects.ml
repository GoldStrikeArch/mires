(* Object literals and patterns. *)

open State
open Tokenizer
open Grammar

(* The name of a property or class element. *)
type key = { key : Ast.node; computed : bool }

let is_named { key; computed } name =
  (not computed)
  &&
  match key.desc with
  | Identifier text | Literal { value = String text; _ } -> String.equal text name
  | _ -> false

let parse_property_name p =
  if p.ecma_version >= 6 && eat p Bracket_l then (
    let key = parse_maybe_assign p in
    expect p Bracket_r;
    { key; computed = true })
  else
    let key = match p.token with Num | String -> parse_literal p | _ -> parse_ident p in
    { key; computed = false }

(* Checks the parameters of a getter or setter. *)
let check_accessor_params p kind (value : Ast.node) =
  match (kind, value.desc) with
  | "get", Function_expression { params = _ :: _; _ } ->
      raise_at p value.span.start "getter should have no params"
  | "set", Function_expression { params = [ { desc = Rest_element _; span } ]; _ } ->
      raise_at p span.start "Setter cannot use rest params"
  | "set", Function_expression { params = [] | _ :: _ :: _; _ } ->
      raise_at p value.span.start "setter should have exactly one param"
  | _ -> ()

(* Properties defined twice *)

type definitions = { mutable init : bool; mutable get : bool; mutable set : bool }

(* What an object literal has defined so far. The names are used before ES2015, where no property may
   be defined twice. *)
type property_hash = { mutable proto : bool; names : definitions String_table.t }

let check_proto p errors hash (key : Ast.node) =
  (if hash.proto then
     match errors with
     | None -> raise_at p key.span.start "Redefinition of __proto__ property"
     | Some errors -> if errors.double_proto < 0 then errors.double_proto <- key.span.start);
  hash.proto <- true

let check_redefinition p hash kind (key : Ast.node) name =
  let other =
    match String_table.find_opt hash.names name with
    | Some definitions -> definitions
    | None ->
        let definitions = { init = false; get = false; set = false } in
        String_table.add hash.names name definitions;
        definitions
  in
  let is_redefinition =
    match kind with
    | "init" -> (p.strict && other.init) || other.get || other.set
    | "get" -> other.init || other.get
    | _ -> other.init || other.set
  in
  if is_redefinition then raise_at p key.span.start "Redefinition of property";
  match kind with
  | "init" -> other.init <- true
  | "get" -> other.get <- true
  | _ -> other.set <- true

let check_prop_clash p errors hash (property : Ast.node) =
  match property.desc with
  | Property { kind; key; _ } when p.ecma_version < 6 -> (
      match key.desc with
      | Identifier name | Literal { value = String name; _ } -> check_redefinition p hash kind key name
      | Literal { value = Number value; _ } ->
          check_redefinition p hash kind key (Host.number_to_string value)
      | _ -> ())
  | Property { kind = "init"; is_method = false; shorthand = false; computed; key; _ }
    when is_named { key; computed } "__proto__" ->
      check_proto p errors hash key
  | _ -> ()

(* Properties *)

let parse_rest_or_spread_property ?errors p mark ~is_pattern =
  if is_pattern then (
    let argument = parse_ident p ~liberal:false in
    if p.token = Comma then raise_at p p.start "Comma is not permitted after the rest element";
    finish_node p mark (Rest_element argument))
  else
    let argument = parse_maybe_assign ?errors p in
    (match errors with
    | Some errors when p.token = Comma && errors.trailing_comma < 0 -> errors.trailing_comma <- p.start
    | _ -> ());
    finish_node p mark (Spread_element argument)

(* Whether the name just read is the modifier of the name that follows on the same line. *)
let is_async_prop p name =
  let starts_name =
    match p.token with
    | Name | Num | String | Bracket_l -> true
    | Star -> p.ecma_version >= 9
    | token -> Token.is_keyword token
  in
  match name with
  | { key = { desc = Identifier "async"; _ }; computed = false } ->
      starts_name && not (has_line_break_before_token p)
  | _ -> false

let parse_getter_setter p kind : Ast.desc =
  let { key; computed } = parse_property_name p in
  let value = Functions.parse_method p ~is_generator:false ~is_async:false in
  check_accessor_params p kind value;
  Property { kind; is_method = false; shorthand = false; computed; key; value }

(* [mark] is the start of the value, which is the name itself. *)
let parse_shorthand ?errors p (mark : mark) (key : Ast.node) name ~is_pattern : Ast.desc =
  check_unreserved p key;
  if name = "await" && p.await_ident_pos = 0 then p.await_ident_pos <- mark.at;
  let value =
    match errors with
    | _ when is_pattern -> Bindings.parse_default p mark key
    | Some errors when p.token = Eq ->
        if errors.shorthand_assign < 0 then errors.shorthand_assign <- p.start;
        Bindings.parse_default p mark key
    | _ -> key
  in
  Property { kind = "init"; is_method = false; shorthand = true; computed = false; key; value }

let parse_property_value ?errors p mark name ~is_pattern ~is_generator ~is_async ~contains_esc : Ast.desc =
  let { key; computed } = name in
  let is_special = is_generator || is_async in
  if is_special && p.token = Colon then unexpected p;
  if eat p Colon then
    let value =
      if is_pattern then Bindings.parse_maybe_default p (State.mark p) else parse_maybe_assign ?errors p
    in
    Property { kind = "init"; is_method = false; shorthand = false; computed; key; value }
  else if p.ecma_version >= 6 && p.token = Paren_l then (
    if is_pattern then unexpected p;
    let value = Functions.parse_method p ~is_generator ~is_async in
    Property { kind = "init"; is_method = true; shorthand = false; computed; key; value })
  else
    let ends_property = match p.token with Comma | Brace_r | Eq -> true | _ -> false in
    match key.desc with
    | Identifier (("get" | "set") as kind)
      when not (computed || is_pattern || contains_esc || p.ecma_version < 5 || ends_property) ->
        if is_special then unexpected p;
        parse_getter_setter p kind
    | Identifier name when p.ecma_version >= 6 && not computed ->
        if is_special then unexpected p;
        parse_shorthand ?errors p mark key name ~is_pattern
    | _ -> unexpected p

let parse_property ?errors p ~is_pattern =
  let mark = mark p in
  if p.ecma_version >= 9 && eat p Ellipsis then parse_rest_or_spread_property ?errors p mark ~is_pattern
  else
    (* The start of a shorthand value. An object that cannot become a pattern has none. *)
    let value_mark = if is_pattern || Option.is_some errors then mark else { at = 0; at_loc = None } in
    let saw_star = p.ecma_version >= 6 && (not is_pattern) && eat p Star in
    let contains_esc = p.contains_esc in
    let name = parse_property_name p in
    let is_async =
      (not (is_pattern || contains_esc || saw_star)) && p.ecma_version >= 8 && is_async_prop p name
    in
    let is_generator = saw_star || (is_async && p.ecma_version >= 9 && eat p Star) in
    let name = if is_async then parse_property_name p else name in
    let property =
      parse_property_value ?errors p value_mark name ~is_pattern ~is_generator ~is_async ~contains_esc
    in
    finish_node p mark property

(* Parses an object, which turns out to be a pattern if an assignment follows. *)
let parse_obj p ~is_pattern errors =
  let mark = mark p in
  let hash = { proto = false; names = String_table.create 8 } in
  let rec parse properties =
    if eat p Brace_r then List.rev properties
    else (
      if not (List.is_empty properties) then expect p Comma;
      if (not (List.is_empty properties)) && p.ecma_version >= 5 && after_trailing_comma p Brace_r then
        List.rev properties
      else
        let property = parse_property ?errors p ~is_pattern in
        if not is_pattern then check_prop_clash p errors hash property;
        parse (property :: properties))
  in
  next p;
  let properties = parse [] in
  finish_node p mark (if is_pattern then Object_pattern properties else Object_expression properties)
