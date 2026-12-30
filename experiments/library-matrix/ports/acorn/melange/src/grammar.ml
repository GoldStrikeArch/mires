(* What every part of the grammar uses: the entry points behind [State.grammar], names and
   literals. *)

open State
open Tokenizer

(* [errors] collects what is only valid in a pattern. Without it the caller knows that the expression
   is not going to be a pattern, and the errors are reported at once. *)

let parse_statement ?exports p context = p.grammar.statement p context exports
let parse_maybe_assign ?(for_init = No) ?errors p = p.grammar.maybe_assign p for_init errors
let parse_expr_subscripts ?errors p for_init = p.grammar.expr_subscripts p errors for_init
let parse_obj ?errors p ~is_pattern = p.grammar.obj p ~is_pattern errors

let parse_expression ?for_init ?errors p =
  let mark = mark p in
  let expression = parse_maybe_assign ?for_init ?errors p in
  if p.token <> Comma then expression
  else
    let rec parse expressions =
      if eat p Comma then parse (parse_maybe_assign ?for_init ?errors p :: expressions)
      else List.rev expressions
    in
    let expressions = parse [ expression ] in
    finish_node p mark (Sequence_expression expressions)

let parse_paren_expression p =
  expect p Paren_l;
  let expression = parse_expression p in
  expect p Paren_r;
  expression

(* Parses [{ item, item }] with an optional trailing comma. *)
let parse_braced_list p parse_item =
  let rec parse items =
    if eat p Brace_r then List.rev items
    else (
      if not (List.is_empty items) then expect p Comma;
      if (not (List.is_empty items)) && after_trailing_comma p Brace_r then List.rev items
      else
        let item = parse_item p in
        parse (item :: items))
  in
  expect p Brace_l;
  parse []

(* Identifiers *)

(* Checks that a name is not reserved where it is used. *)
let check_unreserved p (node : Ast.node) =
  match node.desc with
  | Identifier name ->
      let raise_here message = raise_at p node.span.start message in
      if Scopes.in_generator p && name = "yield" then
        raise_here "Cannot use 'yield' as identifier inside a generator";
      if Scopes.in_async p && name = "await" then
        raise_here "Cannot use 'await' as identifier inside an async function";
      (* [arguments:] is a label. *)
      let is_label = node.span.start = p.statement_start && p.token = Colon in
      let is_arguments = name = "arguments" && not is_label in
      if Scopes.in_class_field_init p && is_arguments then
        raise_here "Cannot use 'arguments' in class field initializer";
      if Scopes.in_class_static_block p && (is_arguments || name = "await") then
        raise_here ("Cannot use " ^ name ^ " in class static initialization block");
      if Word_set.mem name p.keywords then
        raise_here ("Unexpected keyword '" ^ name ^ "'");
      let is_escaped_in_es5 =
        p.ecma_version < 6 && String.contains (Text.sub p.input node.span.start node.span.stop) '\\'
      in
      if (not is_escaped_in_es5) && Reserved_words.mem p.reserved_words ~strict:p.strict name then
        if (not (Scopes.in_async p)) && name = "await" then
          raise_here "Cannot use keyword 'await' outside an async function"
        else raise_here ("The keyword '" ^ name ^ "' is reserved")
  | _ -> ()

(* The text of the current keyword, which is used as a name. *)
let keyword_as_name p =
  match Token.keyword p.token with
  | None -> unexpected p
  | Some name ->
      (* The tokenizer opened a context for a class or function, unless the last token was a dot. *)
      (match p.token with
      | Class | Function -> (
          match Text.sub p.input p.last_tok_start p.last_tok_stop with
          | "." | "?." -> ()
          | _ -> ignore (Context.pop p))
      | _ -> ());
      p.token <- Name;
      name

(* Parses an identifier. A [liberal] one may be any word, as after a dot. *)
let parse_ident ?(liberal = true) p =
  let mark = mark p in
  let name = if p.token = Name then p.value else keyword_as_name p in
  next p ~keyword_is_name:liberal;
  let id = finish_node p mark (Identifier name) in
  if not liberal then (
    check_unreserved p id;
    if name = "await" && p.await_ident_pos = 0 then p.await_ident_pos <- mark.at);
  id

let raise_undeclared p name (span : Ast.span) =
  raise_at p span.start ("Private field '#" ^ name ^ "' must be declared in an enclosing class")

(* Parses [#name], which a class around it must declare in the end. *)
let parse_private_ident p =
  let mark = mark p in
  if p.token <> Private_id then unexpected p;
  let name = p.value in
  next p;
  let id = finish_node p mark (Private_identifier name) in
  (match Dynarray.find_last p.private_name_stack with
  | Some names -> Dynarray.add_last names.used (name, id.span)
  | None -> raise_undeclared p name id.span);
  id

(* Literals *)

(* Parses the number, string or regular expression that is the current token. *)
let parse_literal p =
  let mark = mark p in
  let desc = Ast.Literal { value = p.literal; raw = Text.sub p.input p.start p.stop } in
  next p;
  finish_node p mark desc
