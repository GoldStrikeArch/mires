(* Statements. *)

open State
open Tokenizer
open Grammar

(* Labels *)

(* Runs [parse] inside a statement that [break] or [continue] can target. *)
let with_label p label parse =
  p.labels <- label :: p.labels;
  let result = parse () in
  p.labels <- List.tl p.labels;
  result

let unnamed kind = { name = None; kind = Some kind; statement_start = 0 }

let parse_break_continue_statement p mark =
  let is_break = p.token = Break in
  next p;
  let label =
    if eat p Semi || can_insert_semicolon p then None
    else (
      if p.token <> Name then unexpected p;
      let label = parse_ident p in
      semicolon p;
      Some label)
  in
  let is_target { name; kind; _ } =
    match label with
    | None -> kind = Some Loop || (is_break && Option.is_some kind)
    | Some { desc = Identifier target; _ } -> name = Some target && (is_break || kind = Some Loop)
    | Some _ -> false
  in
  if not (List.exists is_target p.labels) then
    raise_at p mark.at (if is_break then "Unsyntactic break" else "Unsyntactic continue");
  finish_node p mark (if is_break then Break_statement label else Continue_statement label)

let parse_labeled_statement p mark (label : Ast.node) name context =
  if List.exists (fun other -> other.name = Some name) p.labels then
    raise_at p label.span.start ("Label '" ^ name ^ "' is already declared");
  let kind =
    if Token.is_loop p.token then Some Loop else if p.token = Switch then Some Switch else None
  in
  (* Labels in a row all name the statement after the last one. *)
  let rec update : label list -> unit = function
    | outer :: rest when outer.statement_start = mark.at ->
        outer.statement_start <- p.start;
        outer.kind <- kind;
        update rest
    | _ -> ()
  in
  update p.labels;
  let body_context = match context with Block | Label_body -> Label_body | If_body | Other_body -> Other_body in
  let body =
    with_label p { name = Some name; kind; statement_start = p.start } (fun () ->
        parse_statement p body_context)
  in
  finish_node p mark (Labeled_statement { label; body })

(* Statements with a keyword *)

let parse_block p = Functions.finish_block p (Functions.parse_block p)
let parse_loop_body p = with_label p (unnamed Loop) (fun () -> parse_statement p Other_body)

let parse_do_statement p mark =
  next p;
  let body = parse_loop_body p in
  expect p While;
  let test = parse_paren_expression p in
  if p.ecma_version >= 6 then ignore (eat p Semi) else semicolon p;
  finish_node p mark (Do_while_statement { body; test })

let parse_while_statement p mark =
  next p;
  let test = parse_paren_expression p in
  let body = parse_loop_body p in
  finish_node p mark (While_statement { test; body })

let parse_function_statement p mark ~is_async ~is_declaration =
  next p;
  Functions.parse_function p mark (if is_declaration then Declaration else Hanging) ~is_async

let parse_if_statement p mark =
  next p;
  let test = parse_paren_expression p in
  let consequent = parse_statement p If_body in
  let alternate = if eat p Else then Some (parse_statement p If_body) else None in
  finish_node p mark (If_statement { test; consequent; alternate })

let parse_return_statement p mark =
  if not (Scopes.in_function p) then raise_at p mark.at "'return' outside of function";
  next p;
  let argument =
    if eat p Semi || can_insert_semicolon p then None
    else
      let argument = parse_expression p in
      semicolon p;
      Some argument
  in
  finish_node p mark (Return_statement argument)

let rec parse_case_statements p statements =
  match p.token with
  | Brace_r | Case | Default -> List.rev statements
  | _ ->
      let statement = parse_statement p Block in
      parse_case_statements p (statement :: statements)

let rec parse_cases p cases ~saw_default =
  let mark = mark p in
  match p.token with
  | Brace_r -> List.rev cases
  | (Case | Default) as token ->
      let is_default = token = Default in
      next p;
      if is_default && saw_default then raise_at p p.last_tok_start "Multiple default clauses";
      let test = if is_default then None else Some (parse_expression p) in
      expect p Colon;
      let consequent = parse_case_statements p [] in
      let case = finish_node p mark (Switch_case { test; consequent }) in
      parse_cases p (case :: cases) ~saw_default:(saw_default || is_default)
  | _ -> unexpected p

let parse_switch_statement p mark =
  next p;
  let discriminant = parse_paren_expression p in
  expect p Brace_l;
  let cases =
    with_label p (unnamed Switch) (fun () ->
        Scopes.enter p Scope.switch;
        let cases = parse_cases p [] ~saw_default:false in
        Scopes.exit p;
        next p;
        cases)
  in
  finish_node p mark (Switch_statement { discriminant; cases })

let parse_throw_statement p mark =
  next p;
  if has_line_break_before_token p then raise_at p p.last_tok_stop "Illegal newline after throw";
  let argument = parse_expression p in
  semicolon p;
  finish_node p mark (Throw_statement argument)

let parse_catch_param p =
  let param = Bindings.parse_binding_atom p in
  let is_simple = match param.desc with Identifier _ -> true | _ -> false in
  Scopes.enter p (if is_simple then Scope.simple_catch else 0);
  Assignable.check_lval_pattern p param ~binding:(if is_simple then Simple_catch else Lexical);
  expect p Paren_r;
  param

let parse_catch_clause p =
  let mark = mark p in
  next p;
  let param =
    if eat p Paren_l then Some (parse_catch_param p)
    else (
      if p.ecma_version < 10 then unexpected p;
      Scopes.enter p 0;
      None)
  in
  let body = Functions.finish_block p (Functions.parse_block p ~creates_scope:false) in
  Scopes.exit p;
  finish_node p mark (Catch_clause { param; body })

let parse_try_statement p mark =
  next p;
  let block = parse_block p in
  let handler = if p.token = Catch then Some (parse_catch_clause p) else None in
  let finalizer = if eat p Finally then Some (parse_block p) else None in
  if Option.is_none handler && Option.is_none finalizer then
    raise_at p mark.at "Missing catch or finally clause";
  finish_node p mark (Try_statement { block; handler; finalizer })

let parse_with_statement p mark =
  if p.strict then raise_at p mark.at "'with' in strict mode";
  next p;
  let obj = parse_paren_expression p in
  let body = parse_statement p Other_body in
  finish_node p mark (With_statement { obj; body })

(* Statements without one *)

let parse_expression_statement p mark expression =
  semicolon p;
  finish_node p mark (Expression_statement { expression; directive = None })

let parse_module_statement p mark exports =
  let is_expression =
    p.ecma_version > 10 && p.token = Import
    &&
    let next = skip_space_from p p.pos in
    is_at p next '(' || is_at p next '.'
  in
  if is_expression then parse_expression_statement p mark (parse_expression p)
  else
    match exports with
    | None -> raise_at p mark.at "'import' and 'export' may only appear at the top level"
    | Some _ when not p.in_module ->
        raise_at p mark.at "'import' and 'export' may appear only with 'sourceType: module'"
    | Some exports ->
        if p.token = Import then Modules.parse_import p mark else Modules.parse_export p mark exports

let parse_using_statement p mark (using : Declarations.using) ~is_body =
  if not (Scopes.allow_using p) then
    raise_at p mark.at
      "Using declaration cannot appear in the top level when source type is `script` or in the bare \
       case statement";
  if is_body then raise_at p mark.at "Using declaration is not allowed in single-statement positions";
  if using = Await_using then (
    if not (Scopes.can_await p) then
      raise_at p mark.at "Await using cannot appear outside of async function";
    next p);
  Declarations.parse_var_statement p mark (Resource using) ~is_body

(* Parses the statements that start with a name or an expression. *)
let parse_other_statement p mark context =
  let is_body = context <> Block in
  if Declarations.is_async_function p then (
    if is_body then unexpected p;
    next p;
    parse_function_statement p mark ~is_async:true ~is_declaration:true)
  else
    match Declarations.using_kind p ~is_for:false with
    | Some using -> parse_using_statement p mark using ~is_body
    | None -> (
        let starts_with_name = p.token = Name in
        let expression = parse_expression p in
        match expression.desc with
        | Identifier name when starts_with_name && eat p Colon ->
            parse_labeled_statement p mark expression name context
        | _ -> parse_expression_statement p mark expression)

(* [exports] holds the names exported so far, at the top level only. *)
let parse_statement p context exports =
  let mark = mark p in
  let is_body = context <> Block in
  p.statement_start <- mark.at;
  if Declarations.is_let p ~is_body then Declarations.parse_var_statement p mark Let ~is_body
  else
    match p.token with
    | Break | Continue -> parse_break_continue_statement p mark
    | Debugger ->
        next p;
        semicolon p;
        finish_node p mark Debugger_statement
    | Do -> parse_do_statement p mark
    | For -> Declarations.parse_for_statement p mark
    | Function ->
        let is_allowed = (not is_body) || ((not p.strict) && context <> Other_body) in
        if (not is_allowed) && p.ecma_version >= 6 then unexpected p;
        parse_function_statement p mark ~is_async:false ~is_declaration:(not is_body)
    | Class ->
        if is_body then unexpected p;
        Classes.parse_class_declaration p mark ~nullable_id:false
    | If -> parse_if_statement p mark
    | Return -> parse_return_statement p mark
    | Switch -> parse_switch_statement p mark
    | Throw -> parse_throw_statement p mark
    | Try -> parse_try_statement p mark
    | Const -> Declarations.parse_var_statement p mark Const ~is_body
    | Var -> Declarations.parse_var_statement p mark Var ~is_body
    | While -> parse_while_statement p mark
    | With -> parse_with_statement p mark
    | Brace_l -> parse_block p
    | Semi ->
        next p;
        finish_node p mark Empty_statement
    | Export | Import -> parse_module_statement p mark exports
    | _ -> parse_other_statement p mark context
