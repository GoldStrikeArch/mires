(* Functions, methods and arrow functions, with the blocks that are their bodies. *)

open State
open Tokenizer
open Grammar

(* Blocks *)

let rec parse_statements p statements =
  if p.token = Brace_r then List.rev statements
  else
    let statement = parse_statement p Block in
    parse_statements p (statement :: statements)

(* [exit_strict] ends the strict mode of a function body before the token after it is read. *)
let parse_block ?(creates_scope = true) ?(exit_strict = false) p =
  let mark = mark p in
  expect p Brace_l;
  if creates_scope then Scopes.enter p 0;
  let body = parse_statements p [] in
  if exit_strict then p.strict <- false;
  next p;
  if creates_scope then Scopes.exit p;
  (mark, body)

let finish_block p (mark, body) = finish_node p mark (Block_statement body)

(* Runs [parse] without the labels around it. *)
let with_fresh_labels p parse =
  let old_labels = p.labels in
  p.labels <- [];
  let result = parse () in
  p.labels <- old_labels;
  result

(* Directives *)

(* Whether [in] or [instanceof] is at [pos]. *)
let is_keyword_operator_at p pos =
  let rec word_end stop =
    let code = full_code_at p stop in
    if stop < pos + 11 && Chars.is_identifier_char code then word_end (stop + Text.width code) else stop
  in
  let stop = word_end (pos + 1) in
  match Text.sub p.input pos stop with "in" | "instanceof" -> not (is_at p stop '\\') | _ -> false

(* Whether the text after a directive's string cannot continue the expression. *)
let ends_directive p string_stop =
  let stop = skip_space_from p string_stop in
  let on_next_line () = has_line_break_between p string_stop stop in
  if stop = String.length p.input then true
  else
    match String.get p.input stop with
    | ';' | '}' -> true
    | '(' | '`' | '.' | '[' | '/' | '*' | '%' | '<' | '>' | '=' | ',' | '?' | '^' | '&' -> false
    | ('+' | '-') as char -> is_at p (stop + 1) char && on_next_line ()
    | '!' -> (not (is_at p (stop + 1) '=')) && on_next_line ()
    | 'i' -> (not (is_keyword_operator_at p stop)) && on_next_line ()
    | _ -> on_next_line ()

(* Whether a ["use strict"] directive is in the prologue at [from]. *)
let rec strict_directive p from =
  p.ecma_version >= 5
  &&
  let start = skip_space_from p from in
  match Lookahead.string_literal_end p.input start with
  | None -> false
  | Some stop ->
      if Text.sub p.input (start + 1) (stop - 1) = "use strict" then ends_directive p stop
      else
        let next = skip_space_from p stop in
        strict_directive p (if is_at p next ';' then next + 1 else next)

(* Marks the leading string statements of a program or function body as directives. *)
let rec adapt_directive_prologue p (statements : Ast.node list) =
  match statements with
  | ({ desc = Expression_statement { expression = { desc = Literal { value = String _; raw }; span } as expression; _ }; _ }
     as node)
    :: rest
    (* A parenthesized string starts after its statement. *)
    when p.ecma_version >= 5 && span.start = node.span.start ->
      let directive = Some (Text.sub raw 1 (String.length raw - 1)) in
      { node with desc = Expression_statement { expression; directive } } :: adapt_directive_prologue p rest
  | _ -> statements

(* Functions *)

(* Where a function appears. [Hanging] is the body of an [if] or a label, which declares nothing.
   After [export default] the name is optional. *)
type kind = Expression | Declaration | Hanging | Export_default

let is_simple_param_list =
  List.for_all (fun (param : Ast.node) -> match param.desc with Identifier _ -> true | _ -> false)

let check_params p params ~allow_duplicates =
  let names = if allow_duplicates then None else Some (String_table.create 8) in
  List.iter (Assignable.check_lval_inner_pattern p ~binding:Var ?names) params

(* Checks the parameters too: a directive in the body decides the mode they are read in. *)
let parse_function_body ?id ?(is_arrow = false) ?(is_method = false) p start params =
  let old_strict = p.strict in
  let is_simple = is_simple_param_list params in
  let non_simple = p.ecma_version >= 7 && not is_simple in
  let use_strict = ((not old_strict) || non_simple) && strict_directive p p.stop in
  if use_strict && non_simple then
    raise_at p start "Illegal 'use strict' directive in function with non-simple parameter list";
  with_fresh_labels p (fun () ->
      if use_strict then p.strict <- true;
      let is_sloppy_function = not (old_strict || use_strict || is_arrow || is_method) in
      check_params p params ~allow_duplicates:(is_sloppy_function && is_simple);
      if p.strict then Option.iter (Assignable.check_lval_simple p ~binding:Outside) id;
      let mark, body = parse_block p ~creates_scope:false ~exit_strict:(use_strict && not old_strict) in
      let body = finish_block p (mark, adapt_directive_prologue p body) in
      Scopes.exit p;
      body)

(* Runs [parse] with no [yield] or [await] seen so far, and restores what was seen after it. *)
let with_fresh_positions p parse =
  let old_yield_pos = p.yield_pos and old_await_pos = p.await_pos in
  let old_await_ident_pos = p.await_ident_pos in
  p.yield_pos <- 0;
  p.await_pos <- 0;
  p.await_ident_pos <- 0;
  let result = parse () in
  p.yield_pos <- old_yield_pos;
  p.await_pos <- old_await_pos;
  p.await_ident_pos <- old_await_ident_pos;
  result

let parse_function_params p =
  expect p Paren_l;
  let params =
    Bindings.parse_binding_list p Paren_r ~allow_trailing_comma:(p.ecma_version >= 8) ~element:Fun.id
      ~hole:None
  in
  check_yield_await_in_default_params p;
  params

(* Parses a function after its keyword. *)
let parse_function p mark kind ~is_async =
  let allow_generator = p.ecma_version >= 9 || (p.ecma_version >= 6 && not is_async) in
  if allow_generator && p.token = Star && kind = Hanging then unexpected p;
  let is_generator = allow_generator && eat p Star in
  let declared_id =
    if kind = Expression || (kind = Export_default && p.token <> Name) then None
    else
      let id = parse_ident p ~liberal:false in
      let is_special = p.strict || is_generator || is_async in
      let binding = if is_special then Scopes.strict_function_binding p else Function in
      if kind <> Hanging then Assignable.check_lval_simple p ~binding id;
      Some id
  in
  let id, params, body =
    with_fresh_positions p (fun () ->
        Scopes.enter p (Scope.function_flags ~is_async ~is_generator);
        let id =
          if kind = Expression && p.token = Name then Some (parse_ident p ~liberal:false) else declared_id
        in
        let params = parse_function_params p in
        (id, params, parse_function_body p ?id mark.at params))
  in
  let func = { Ast.id; is_generator; is_async; has_expression_body = false; params; body } in
  finish_node p mark (if kind = Expression then Function_expression func else Function_declaration func)

(* Parses the parameters and body of an object or class method. *)
let parse_method ?(allow_direct_super = false) p ~is_generator ~is_async =
  let mark = mark p in
  let params, body =
    with_fresh_positions p (fun () ->
        let flags = Scope.function_flags ~is_async ~is_generator lor Scope.super in
        Scopes.enter p (if allow_direct_super then flags lor Scope.direct_super else flags);
        let params = parse_function_params p in
        (params, parse_function_body p mark.at params ~is_method:true))
  in
  finish_node p mark
    (Function_expression { id = None; is_generator; is_async; has_expression_body = false; params; body })

(* Parses an arrow function after its arrow. The parameters were parsed as expressions. *)
let parse_arrow_expression p mark params ~is_async for_init =
  with_fresh_positions p (fun () ->
      Scopes.enter p (Scope.function_flags ~is_async ~is_generator:false lor Scope.arrow);
      let params = Assignable.to_assignable_params p params in
      let has_expression_body = p.token <> Brace_l in
      let body =
        if has_expression_body then (
          let body = parse_maybe_assign p ~for_init in
          check_params p params ~allow_duplicates:false;
          Scopes.exit p;
          body)
        else parse_function_body p mark.at params ~is_arrow:true
      in
      finish_node p mark
        (Arrow_function_expression
           { id = None; is_generator = false; is_async; has_expression_body; params; body }))
