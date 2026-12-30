(* Class declarations and expressions, and private names. *)

open State
open Tokenizer
open Grammar
open Objects

(* Private names *)

let are_accessor_pair first second =
  match (first, second) with
  | Getter, Setter | Setter, Getter | Static_getter, Static_setter | Static_setter, Static_getter -> true
  | _ -> false

let declare_private_name p declared (key : Ast.node) name kind =
  match String_table.find_opt declared name with
  | None -> String_table.replace declared name kind
  | Some current when are_accessor_pair current kind -> String_table.replace declared name Other
  | Some _ -> raise_at p key.span.start ("Identifier '#" ^ name ^ "' has already been declared")

let declare_element p { declared; _ } (element : Ast.node) =
  match element.desc with
  | Method_definition { kind; is_static; key = { desc = Private_identifier name; _ } as key; _ } ->
      let kind =
        match kind with
        | "get" -> if is_static then Static_getter else Getter
        | "set" -> if is_static then Static_setter else Setter
        | _ -> Other
      in
      declare_private_name p declared key name kind
  | Property_definition { key = { desc = Private_identifier name; _ } as key; _ } ->
      declare_private_name p declared key name Other
  | _ -> ()

(* Passes the names this class did not declare on to the class around it. *)
let exit_class_body p =
  let names = Dynarray.pop_last p.private_name_stack in
  let parent = Dynarray.find_last p.private_name_stack in
  Dynarray.iter
    (fun (name, span) ->
      if not (String_table.mem names.declared name) then
        match parent with
        | Some parent -> Dynarray.add_last parent.used (name, span)
        | None -> raise_undeclared p name span)
    names.used

(* Elements *)

let is_class_element_name_start p =
  match p.token with
  | Name | Private_id | Num | String | Bracket_l -> true
  | token -> Token.is_keyword token

let parse_class_element_name p =
  if p.token <> Private_id then parse_property_name p
  else (
    if p.value = "constructor" then
      raise_at p p.start "Classes can't have an element named '#constructor'";
    { key = parse_private_ident p; computed = false })

let parse_class_method p mark name kind ~is_static ~is_generator ~is_async ~constructor_allows_super =
  let raise_here message = raise_at p name.key.span.start message in
  let is_constructor = (not is_static) && is_named name "constructor" in
  if is_constructor then (
    if kind <> "method" then raise_here "Constructor can't have get/set modifier";
    if is_generator then raise_here "Constructor can't be a generator";
    if is_async then raise_here "Constructor can't be an async method")
  else if is_static && is_named name "prototype" then
    raise_here "Classes may not have a static property named prototype";
  let allow_direct_super = is_constructor && constructor_allows_super in
  let value = Functions.parse_method p ~is_generator ~is_async ~allow_direct_super in
  check_accessor_params p kind value;
  let kind = if is_constructor then "constructor" else kind in
  finish_node p mark (Method_definition { kind; is_static; computed = name.computed; key = name.key; value })

let parse_class_field p mark name ~is_static =
  let raise_here message = raise_at p name.key.span.start message in
  if is_named name "constructor" then raise_here "Classes can't have a field named 'constructor'";
  if is_static && is_named name "prototype" then
    raise_here "Classes can't have a static field named 'prototype'";
  let value =
    if eat p Eq then (
      Scopes.enter p (Scope.class_field_init lor Scope.super);
      let value = parse_maybe_assign p in
      Scopes.exit p;
      Some value)
    else None
  in
  semicolon p;
  finish_node p mark (Property_definition { is_static; computed = name.computed; key = name.key; value })

(* Parses [static { .. }] after its opening brace. *)
let parse_class_static_block p mark =
  let body =
    Functions.with_fresh_labels p (fun () ->
        Scopes.enter p (Scope.class_static_block lor Scope.super);
        let body = Functions.parse_statements p [] in
        next p;
        Scopes.exit p;
        body)
  in
  finish_node p mark (Static_block body)

(* Parses an element whose modifiers were read. A modifier that no name follows is itself the name
   [key_name]. *)
let parse_class_member p mark ?key_name kind ~is_static ~is_generator ~is_async ~constructor_allows_super =
  let name =
    match key_name with
    | None -> parse_class_element_name p
    | Some name ->
        (* The name is the token just read. *)
        let mark = { at = p.last_tok_start; at_loc = p.last_tok_start_loc } in
        { key = finish_node p mark (Identifier name); computed = false }
  in
  if p.ecma_version < 13 || p.token = Paren_l || kind <> "method" || is_generator || is_async then
    parse_class_method p mark name kind ~is_static ~is_generator ~is_async ~constructor_allows_super
  else parse_class_field p mark name ~is_static

let parse_class_element p ~constructor_allows_super =
  let mark = mark p in
  let saw_static = eat_contextual p "static" in
  if saw_static && p.ecma_version >= 13 && eat p Brace_l then parse_class_static_block p mark
  else
    let starts_name () = is_class_element_name_start p in
    let is_static = saw_static && (starts_name () || p.token = Star) in
    let parse_member = parse_class_member p mark ~is_static ~constructor_allows_super in
    if saw_static && not is_static then
      parse_member ~key_name:"static" "method" ~is_generator:false ~is_async:false
    else
      let saw_async = p.ecma_version >= 8 && eat_contextual p "async" in
      let is_async = saw_async && (starts_name () || p.token = Star) && not (can_insert_semicolon p) in
      if saw_async && not is_async then
        parse_member ~key_name:"async" "method" ~is_generator:false ~is_async:false
      else
        let is_generator = (p.ecma_version >= 9 || not is_async) && eat p Star in
        let kind = p.value in
        if (not (is_async || is_generator)) && (eat_contextual p "get" || eat_contextual p "set") then
          if starts_name () then parse_member kind ~is_generator ~is_async
          else parse_member ~key_name:kind "method" ~is_generator ~is_async
        else parse_member "method" ~is_generator ~is_async

(* Classes *)

(* Parses a class after its name: the superclass and the body. *)
let parse_class_tail p ~old_strict =
  let super_class = if eat p Extends then Some (parse_expr_subscripts p No) else None in
  let names = { declared = String_table.create 8; used = Dynarray.create () } in
  Dynarray.add_last p.private_name_stack names;
  let mark = mark p in
  let constructor_allows_super = Option.is_some super_class in
  let rec parse elements ~had_constructor =
    if p.token = Brace_r then List.rev elements
    else if eat p Semi then parse elements ~had_constructor
    else
      let element = parse_class_element p ~constructor_allows_super in
      match element.desc with
      | Method_definition { kind = "constructor"; _ } ->
          if had_constructor then raise_at p element.span.start "Duplicate constructor in the same class";
          parse (element :: elements) ~had_constructor:true
      | _ ->
          declare_element p names element;
          parse (element :: elements) ~had_constructor
  in
  expect p Brace_l;
  let elements = parse [] ~had_constructor:false in
  p.strict <- old_strict;
  next p;
  let body = finish_node p mark (Class_body elements) in
  exit_class_body p;
  (super_class, body)

(* Parses the name of a class after its keyword, and begins strict mode. *)
let parse_class_id p binding =
  next p;
  p.strict <- true;
  if p.token = Name then (
    let id = parse_ident p ~liberal:false in
    Assignable.check_lval_simple p ~binding id;
    Some id)
  else None

let parse_class_declaration p mark ~nullable_id =
  let old_strict = p.strict in
  let id = parse_class_id p Lexical in
  if Option.is_none id && not nullable_id then unexpected p;
  let super_class, body = parse_class_tail p ~old_strict in
  finish_node p mark (Class_declaration { id; super_class; body })

let parse_class_expression p mark =
  let old_strict = p.strict in
  let id = parse_class_id p Outside in
  let super_class, body = parse_class_tail p ~old_strict in
  finish_node p mark (Class_expression { id; super_class; body })
