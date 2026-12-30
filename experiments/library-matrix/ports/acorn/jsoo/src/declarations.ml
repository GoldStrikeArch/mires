(* Variable declarations, and the [for] statements that may start with one. *)

open State
open Tokenizer
open Grammar

(* Looking ahead *)

(* The end of the identifier-like word at [start], whose first character is not checked. *)
let word_end p start =
  let rec search stop =
    let code = full_code_at p stop in
    if stop > start && not (Chars.is_identifier_char code) then stop else search (stop + Text.width code)
  in
  search start

let is_word_part code = Chars.is_identifier_char code || code = Char.code '\\'

(* Whether the word at [next] can be the name that a contextual keyword declares. *)
let is_declared_word ?(is_for_using = false) p next =
  let stop = word_end p next in
  is_at p stop '\\'
  ||
  match Text.sub p.input next stop with
  | "in" | "instanceof" -> false
  | "of" when is_for_using ->
      (* [for (using of = ..] declares the name [of]. *)
      let after_of = skip_space_from p stop in
      is_at p after_of '=' && not (is_at p (after_of + 1) '=' || is_at p (after_of + 1) '>')
  | _ -> true

(* Whether [let] starts a declaration. [is_body] is set in single-statement positions, where only
   [let \[] is certainly not an identifier. *)
let is_let ?(is_body = false) p =
  p.ecma_version >= 6 && is_contextual p "let"
  &&
  let next = skip_space_from p p.pos in
  is_at p next '[' || is_at p next '\\'
  || (not is_body)
     && (is_at p next '{' || (Chars.is_identifier_start (full_code_at p next) && is_declared_word p next))

(* Whether [async] is followed by [function] on the same line. *)
let is_async_function p =
  p.ecma_version >= 8 && is_contextual p "async"
  &&
  let next = skip_space_from p p.pos in
  (not (has_line_break_between p p.pos next))
  && Text.starts_with "function" p.input next
  && not (is_word_part (full_code_at p (next + 8)))

type using = Using | Await_using

let using_keyword = function Using -> "using" | Await_using -> "await using"

(* Whether the [using] that ends at [stop] declares a name. *)
let using_declares p stop ~is_for using =
  let next = skip_space_from p stop in
  let code = full_code_at p next in
  (not (has_line_break_between p stop next))
  && (Chars.is_identifier_start code || code = Char.code '\\')
  && is_declared_word p next ~is_for_using:(is_for && using = Using)

let is_using_keyword p ~is_for using =
  p.ecma_version >= 17
  &&
  match using with
  | Using -> is_contextual p "using" && using_declares p p.pos ~is_for using
  | Await_using ->
      is_contextual p "await"
      &&
      let next = skip_space_from p p.pos in
      let stop = next + 5 in
      (not (has_line_break_between p p.pos next))
      && Text.starts_with "using" p.input next
      && stop <> String.length p.input
      && (not (is_word_part (full_code_at p stop)))
      && using_declares p stop ~is_for using

(* The [using] or [await using] declaration that starts here, if one does. *)
let using_kind p ~is_for = List.find_opt (is_using_keyword p ~is_for) [ Using; Await_using ]

let is_of p = p.ecma_version >= 6 && is_contextual p "of"

(* Declarations *)

type declaration_kind = Var | Let | Const | Resource of using

let kind_name = function
  | Var -> "var"
  | Let -> "let"
  | Const -> "const"
  | Resource using -> using_keyword using

let parse_declarator p ~is_for kind =
  let mark = mark p in
  let id = match kind with Resource _ -> parse_ident p ~liberal:false | _ -> Bindings.parse_binding_atom p in
  Assignable.check_lval_pattern p id ~binding:(if kind = Var then Var else Lexical);
  let is_simple = match id.desc with Identifier _ -> true | _ -> false in
  let needs_init = (not is_simple) || match kind with Var | Let -> false | Const | Resource _ -> true in
  let init =
    if eat p Eq then Some (parse_maybe_assign p ~for_init:(if is_for then Yes else No))
    else (
      if needs_init && not (is_for && (p.token = In || is_of p)) then
        raise_at p p.last_tok_stop
          (if is_simple then "Missing initializer in " ^ kind_name kind ^ " declaration"
           else "Complex binding patterns require an initialization value");
      None)
  in
  finish_node p mark (Variable_declarator { id; init })

(* Parses the declarators after the keyword. *)
let parse_var p ~is_for kind =
  let rec parse declarators =
    let declarators = parse_declarator p ~is_for kind :: declarators in
    if eat p Comma then parse declarators else List.rev declarators
  in
  Ast.Variable_declaration { kind = kind_name kind; declarations = parse [] }

let parse_var_statement p mark kind ~is_body =
  if is_body && kind <> Var then unexpected p;
  next p;
  let declaration = parse_var p ~is_for:false kind in
  semicolon p;
  finish_node p mark declaration

(* Loops *)

let parse_loop_body p =
  let body = parse_statement p Other_body in
  Scopes.exit p;
  p.labels <- List.tl p.labels;
  body

let parse_for p mark init =
  expect p Semi;
  let test = if p.token = Semi then None else Some (parse_expression p) in
  expect p Semi;
  let update = if p.token = Paren_r then None else Some (parse_expression p) in
  expect p Paren_r;
  let body = parse_loop_body p in
  finish_node p mark (For_statement { init; test; update; body })

let parse_for_in p mark (left : Ast.node) ~is_await =
  let is_for_in = p.token = In in
  next p;
  (match left.desc with
  | Variable_declaration { kind; declarations = { desc = Variable_declarator { id; init = Some _ }; _ } :: _ } ->
      let is_simple = match id.desc with Identifier _ -> true | _ -> false in
      (* ES2017 allows [for (var name = value in object)] in sloppy mode. *)
      if not (is_for_in && p.ecma_version >= 8 && (not p.strict) && kind = "var" && is_simple) then
        raise_at p left.span.start
          ((if is_for_in then "for-in" else "for-of")
          ^ " loop variable declaration may not have an initializer")
  | _ -> ());
  let right = if is_for_in then parse_expression p else parse_maybe_assign p in
  expect p Paren_r;
  let body = parse_loop_body p in
  finish_node p mark
    (if is_for_in then For_in_statement { left; right; body }
     else For_of_statement { is_await; left; right; body })

(* [await_at] is the position of the [await] in [for await]. *)
let parse_for_after_declaration p mark init_mark kind await_at =
  let declaration = parse_var p ~is_for:true kind in
  let init = finish_node p init_mark declaration in
  let reject_await () = Option.iter (unexpected_at p) await_at in
  match declaration with
  | Variable_declaration { declarations = [ { desc = Variable_declarator { init = value; _ }; _ } ]; _ }
    when p.token = In || is_of p ->
      if p.token = In then (
        (match (kind, value) with
        | Resource _, None -> raise_at p p.start "Using declaration is not allowed in for-in loops"
        | _ -> ());
        reject_await ());
      parse_for_in p mark init ~is_await:(Option.is_some await_at)
  | _ ->
      reject_await ();
      parse_for p mark (Some init)

let parse_for_after_expression p mark init_mark await_at =
  let starts_with_let = is_contextual p "let" in
  let contains_esc = p.contains_esc in
  let errors = no_errors () in
  let init =
    if Option.is_some await_at then parse_expr_subscripts p ~errors Await
    else parse_expression p ~errors ~for_init:Yes
  in
  let is_for_in = p.token = In in
  if is_for_in || is_of p then (
    let start = init.span.start in
    (match await_at with
    | Some await_at -> if is_for_in then unexpected_at p await_at
    | None ->
        (* [for (async of] could start an arrow function. *)
        let is_async = start = init_mark.at && (not contains_esc) && is_identifier init "async" in
        if (not is_for_in) && p.ecma_version >= 8 && is_async then unexpected p);
    if starts_with_let && not is_for_in then
      raise_at p start "The left-hand side of a for-of loop may not start with 'let'.";
    let left = Assignable.to_assignable p ~errors ~is_binding:false init in
    Assignable.check_lval_pattern p left;
    parse_for_in p mark left ~is_await:(Option.is_some await_at))
  else (
    check_expression_errors p errors;
    Option.iter (unexpected_at p) await_at;
    parse_for p mark (Some init))

(* Tells apart [for (init; test; update)], [for (left in right)] and [for (left of right)]. *)
let parse_for_statement p mark =
  next p;
  let is_await = p.ecma_version >= 9 && Scopes.can_await p && eat_contextual p "await" in
  let await_at = if is_await then Some p.last_tok_start else None in
  p.labels <- { name = None; kind = Some Loop; statement_start = 0 } :: p.labels;
  Scopes.enter p 0;
  expect p Paren_l;
  let init_mark = State.mark p in
  let parse_declared kind = parse_for_after_declaration p mark init_mark kind await_at in
  match p.token with
  | Semi ->
      Option.iter (unexpected_at p) await_at;
      parse_for p mark None
  | Var ->
      next p;
      parse_declared Var
  | Const ->
      next p;
      parse_declared Const
  | _ when is_let p ->
      next p;
      parse_declared Let
  | _ -> (
      match using_kind p ~is_for:true with
      | None -> parse_for_after_expression p mark init_mark await_at
      | Some using ->
          next p;
          if using = Await_using then (
            if not (Scopes.can_await p) then
              raise_at p p.start "Await using cannot appear outside of async function";
            next p);
          parse_declared (Resource using))
