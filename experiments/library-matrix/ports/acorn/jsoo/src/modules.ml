(* Import and export declarations. *)

open State
open Tokenizer
open Grammar

(* The name of an [import] or [export] specifier, or of an attribute. *)
let specifier_name p (node : Ast.node) =
  match node.desc with
  | Identifier name | Literal { value = String name; _ } -> name
  | _ -> unexpected_at p node.span.start

let parse_module_source p = if p.token = String then parse_literal p else unexpected p

let parse_module_export_name p =
  if p.ecma_version < 13 || p.token <> String then parse_ident p
  else
    let literal = parse_literal p in
    if Text.has_lone_surrogate (specifier_name p literal) then
      raise_at p literal.span.start "An export name cannot include a lone surrogate.";
    literal

(* Parses [with { type: "json" }], if it is there. *)
let parse_with_clause p =
  if p.ecma_version < 16 || not (eat p With) then []
  else
    let names = String_table.create 4 in
    parse_braced_list p (fun p ->
        let mark = mark p in
        let key = if p.token = String then parse_literal p else parse_ident p in
        expect p Colon;
        let value = parse_module_source p in
        let attribute = finish_node p mark (Import_attribute { key; value }) in
        let name = specifier_name p key in
        if String_table.mem names name then
          raise_at p key.span.start ("Duplicate attribute key '" ^ name ^ "'");
        String_table.add names name ();
        attribute)

(* Exports *)

let check_export p exports name pos =
  if String_table.mem exports name then raise_at p pos ("Duplicate export '" ^ name ^ "'");
  String_table.add exports name ()

let rec check_pattern_export p exports (pattern : Ast.node) =
  match pattern.desc with
  | Identifier name -> check_export p exports name pattern.span.start
  | Object_pattern properties -> List.iter (check_pattern_export p exports) properties
  | Array_pattern elements -> List.iter (Option.iter (check_pattern_export p exports)) elements
  | Property { value; _ } -> check_pattern_export p exports value
  | Assignment_pattern { left; _ } -> check_pattern_export p exports left
  | Rest_element argument -> check_pattern_export p exports argument
  | _ -> ()

let check_declaration_export p exports (declaration : Ast.node) =
  match declaration.desc with
  | Variable_declaration { declarations; _ } ->
      List.iter
        (fun (declarator : Ast.node) ->
          match declarator.desc with
          | Variable_declarator { id; _ } -> check_pattern_export p exports id
          | _ -> ())
        declarations
  | Function_declaration { id = Some id; _ } | Class_declaration { id = Some id; _ } ->
      check_pattern_export p exports id
  | _ -> ()

let parse_export_all_declaration p mark exports =
  let exported =
    if p.ecma_version >= 11 && eat_contextual p "as" then (
      let name = parse_module_export_name p in
      check_export p exports (specifier_name p name) p.last_tok_start;
      Some name)
    else None
  in
  expect_contextual p "from";
  let source = parse_module_source p in
  let attributes = parse_with_clause p in
  semicolon p;
  finish_node p mark (Export_all_declaration { exported; source; attributes })

let parse_export_default_declaration p =
  let mark = mark p in
  let is_async = Declarations.is_async_function p in
  match p.token with
  | Class -> Classes.parse_class_declaration p mark ~nullable_id:true
  | token when token = Function || is_async ->
      next p;
      if is_async then next p;
      Functions.parse_function p mark Export_default ~is_async
  | _ ->
      let declaration = parse_maybe_assign p in
      semicolon p;
      declaration

let should_parse_export_statement p =
  match p.token with
  | Var | Const | Class | Function -> true
  | _ -> Declarations.is_let p || Declarations.is_async_function p

let parse_export_specifier exports p =
  let mark = mark p in
  let local = parse_module_export_name p in
  let exported = if eat_contextual p "as" then parse_module_export_name p else local in
  check_export p exports (specifier_name p exported) exported.span.start;
  finish_node p mark (Export_specifier { local; exported })

(* Checks a name that is exported from this module itself. *)
let check_local_specifier p (specifier : Ast.node) =
  match specifier.desc with
  | Export_specifier { local = { desc = Identifier name; span } as local; _ } ->
      check_unreserved p local;
      Scopes.check_local_export p name span.start
  | Export_specifier { local; _ } ->
      raise_at p local.span.start
        "A string literal cannot be used as an exported binding without `from`."
  | _ -> ()

let parse_export_specifiers p mark exports =
  let specifiers = parse_braced_list p (parse_export_specifier exports) in
  let source, attributes =
    if eat_contextual p "from" then
      let source = parse_module_source p in
      (Some source, parse_with_clause p)
    else (
      List.iter (check_local_specifier p) specifiers;
      (None, []))
  in
  semicolon p;
  finish_node p mark (Export_named_declaration { declaration = None; specifiers; source; attributes })

let parse_export p mark exports =
  next p;
  if eat p Star then parse_export_all_declaration p mark exports
  else if eat p Default then (
    check_export p exports "default" p.last_tok_start;
    let declaration = parse_export_default_declaration p in
    finish_node p mark (Export_default_declaration declaration))
  else if should_parse_export_statement p then (
    let declaration = parse_statement p Block in
    check_declaration_export p exports declaration;
    finish_node p mark
      (Export_named_declaration
         { declaration = Some declaration; specifiers = []; source = None; attributes = [] }))
  else parse_export_specifiers p mark exports

(* Imports *)

let parse_import_binding p =
  let local = parse_ident p ~liberal:false in
  Assignable.check_lval_simple p local ~binding:Lexical;
  local

let parse_import_default_specifier p =
  let mark = mark p in
  let local = parse_import_binding p in
  finish_node p mark (Import_default_specifier local)

let parse_import_namespace_specifier p =
  let mark = mark p in
  next p;
  expect_contextual p "as";
  let local = parse_import_binding p in
  finish_node p mark (Import_namespace_specifier local)

let parse_import_specifier p =
  let mark = mark p in
  let imported = parse_module_export_name p in
  let local =
    if eat_contextual p "as" then parse_import_binding p
    else (
      check_unreserved p imported;
      Assignable.check_lval_simple p imported ~binding:Lexical;
      imported)
  in
  finish_node p mark (Import_specifier { imported; local })

let parse_import_specifiers p =
  let default = if p.token = Name then [ parse_import_default_specifier p ] else [] in
  if (not (List.is_empty default)) && not (eat p Comma) then default
  else if p.token = Star then default @ [ parse_import_namespace_specifier p ]
  else default @ parse_braced_list p parse_import_specifier

let parse_import p mark =
  next p;
  let specifiers =
    if p.token = String then []
    else
      let specifiers = parse_import_specifiers p in
      expect_contextual p "from";
      specifiers
  in
  let source = parse_module_source p in
  let attributes = parse_with_clause p in
  semicolon p;
  finish_node p mark (Import_declaration { specifiers; source; attributes })
