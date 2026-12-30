(* The token context stack. It decides whether a slash starts a regular expression and whether a
   brace opens a block, without help from the parser. *)

open State

let is_expr = function
  | Brace_expr | Paren_expr | Template | Function_expr | Generator_expr -> true
  | Brace_stat | Brace_template | Paren_stat | Function_stat | Generator_stat -> false

let is_function = function
  | Function_stat | Function_expr | Generator_stat | Generator_expr -> true
  | _ -> false

let current p = Dynarray.get_last p.context
let push p context = Dynarray.add_last p.context context
let pop p = Dynarray.pop_last p.context
let replace p context = Dynarray.set p.context (Dynarray.length p.context - 1) context

let brace_is_block p (prev : Token.t) =
  match (current p, prev) with
  | (Function_expr | Function_stat), _ -> true
  | Brace_stat, Colon -> true
  | Brace_expr, Colon -> false
  | _, Return -> has_line_break_before_token p
  | _, Name when p.expr_allowed -> has_line_break_before_token p
  | _, (Else | Semi | Eof | Paren_r | Arrow) -> true
  | context, Brace_l -> context = Brace_stat
  | _, (Var | Const | Name) -> false
  | _ -> not p.expr_allowed

let in_generator_context p =
  let rec search i =
    i >= 1
    &&
    match Dynarray.get p.context i with
    | Generator_stat | Generator_expr -> true
    | Function_stat | Function_expr -> false
    | _ -> search (i - 1)
  in
  search (Dynarray.length p.context - 1)

let is_function_expression p (prev : Token.t) =
  Token.before_expr prev
  &&
  match prev with
  | Else -> false
  | Semi -> current p = Paren_stat
  | Return -> not (has_line_break_before_token p)
  | Colon | Brace_l -> current p <> Brace_stat
  | _ -> true

let close_bracket p =
  if Dynarray.length p.context = 1 then p.expr_allowed <- true
  else
    let closed = pop p in
    let closed = if closed = Brace_stat && is_function (current p) then pop p else closed in
    p.expr_allowed <- not (is_expr closed)

(* Updates the stack after a token of type [p.token] was read behind one of type [prev]. *)
let update p (prev : Token.t) =
  let after_dot = prev = Dot || prev = Question_dot in
  if after_dot && Token.is_keyword p.token then p.expr_allowed <- false
  else
    match p.token with
    | Paren_r | Brace_r -> close_bracket p
    | Brace_l ->
        push p (if brace_is_block p prev then Brace_stat else Brace_expr);
        p.expr_allowed <- true
    | Dollar_brace_l ->
        push p Brace_template;
        p.expr_allowed <- true
    | Paren_l ->
        push p (match prev with If | For | With | While -> Paren_stat | _ -> Paren_expr);
        p.expr_allowed <- true
    | Inc_dec -> (* Whether an expression may follow stays as it was. *) ()
    | Function | Class ->
        push p (if is_function_expression p prev then Function_expr else Function_stat);
        p.expr_allowed <- false
    | Colon ->
        if is_function (current p) then ignore (pop p);
        p.expr_allowed <- true
    | Back_quote ->
        if current p = Template then ignore (pop p) else push p Template;
        p.expr_allowed <- false
    | Star ->
        if prev = Function then
          replace p (if current p = Function_expr then Generator_expr else Generator_stat);
        p.expr_allowed <- true
    | Name ->
        p.expr_allowed <-
          p.ecma_version >= 6 && (not after_dot)
          && ((String.equal p.value "of" && not p.expr_allowed)
             || (String.equal p.value "yield" && in_generator_context p))
    | token -> p.expr_allowed <- Token.before_expr token
