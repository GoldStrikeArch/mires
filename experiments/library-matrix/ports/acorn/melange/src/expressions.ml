(* Expressions down to unary operators. Everything that binds tighter is in subscripts.ml. *)

open State
open Tokenizer
open Grammar

(* Whether the expression is an arrow function without parentheses around it. *)
let is_bare_arrow (expression : Ast.node) mark =
  match expression.desc with
  | Arrow_function_expression _ -> expression.span.start = mark.at
  | _ -> false

(* Unary operators *)

let rec is_private_field_access (node : Ast.node) =
  match node.desc with
  | Member_expression { property = { desc = Private_identifier _; _ }; _ } -> true
  | Chain_expression expression -> is_private_field_access expression
  | _ -> false

let build_binary p mark left (right : Ast.node) operator ~is_logical =
  (match right.desc with
  | Private_identifier _ ->
      raise_at p right.span.start "Private identifier can only be left side of binary expression"
  | _ -> ());
  finish_node p mark
    (if is_logical then Logical_expression { operator; left; right }
     else Binary_expression { operator; left; right })

let rec parse_postfix p mark argument =
  if p.token = Inc_dec && not (can_insert_semicolon p) then (
    let operator = p.value in
    Assignable.check_lval_simple p argument;
    next p;
    parse_postfix p mark (finish_node p mark (Update_expression { operator; prefix = false; argument })))
  else argument

(* [is_operand] is set below another unary operator, which [**] may not follow, and
   [is_update_operand] directly below [++] or [--]. *)
let rec parse_maybe_unary ?errors ?(is_operand = false) ?(is_update_operand = false) p for_init =
  let mark = mark p in
  if is_contextual p "await" && Scopes.can_await p then
    let expression = parse_await p for_init in
    parse_power p mark expression for_init ~is_update_operand ~saw_unary:true
  else if Token.is_prefix p.token then
    let expression : Ast.node = parse_prefix ?errors p for_init in
    let is_unary = match expression.desc with Unary_expression _ -> true | _ -> false in
    parse_power p mark expression for_init ~is_update_operand ~saw_unary:(is_operand || is_unary)
  else if p.token = Private_id && not is_operand then (
    if for_init <> No || Dynarray.is_empty p.private_name_stack then unexpected p;
    let name = parse_private_ident p in
    (* Only [#name in object] starts with a private name. *)
    if p.token <> In then unexpected p;
    parse_power p mark name for_init ~is_update_operand ~saw_unary:false)
  else
    let expression = parse_expr_subscripts ?errors p for_init in
    match errors with
    | Some errors when has_expression_errors errors -> expression
    | _ ->
        let left = parse_postfix p mark expression in
        parse_power p mark left for_init ~is_update_operand ~saw_unary:is_operand

(* Parses [**] and its right operand after [left], if they are there. *)
and parse_power p mark left for_init ~is_update_operand ~saw_unary =
  if is_update_operand || is_bare_arrow left mark || not (eat p Star_star) then left
  else (
    if saw_unary then unexpected_at p p.last_tok_start;
    let right = parse_maybe_unary p for_init in
    build_binary p mark left right "**" ~is_logical:false)

and parse_prefix ?errors p for_init =
  let mark = mark p in
  let is_update = p.token = Inc_dec in
  let operator = p.value in
  next p;
  let argument = parse_maybe_unary p for_init ~is_operand:true ~is_update_operand:is_update in
  Option.iter (check_expression_errors p) errors;
  if is_update then (
    Assignable.check_lval_simple p argument;
    finish_node p mark (Update_expression { operator; prefix = true; argument }))
  else (
    if operator = "delete" then (
      (match argument.desc with
      | Identifier _ when p.strict -> raise_at p mark.at "Deleting local variable in strict mode"
      | _ -> ());
      if is_private_field_access argument then raise_at p mark.at "Private fields can not be deleted");
    finish_node p mark (Unary_expression { operator; argument }))

and parse_await p for_init =
  let mark = mark p in
  if p.await_pos = 0 then p.await_pos <- mark.at;
  next p;
  let argument = parse_maybe_unary p for_init ~is_operand:true in
  finish_node p mark (Await_expression argument)

(* Binary operators *)

(* Parses the operators after [left] that bind tighter than [min_precedence]. *)
let rec parse_expr_op p mark left min_precedence for_init =
  match Token.binop p.token with
  | Some precedence when precedence > min_precedence && (for_init = No || p.token <> In) ->
      let first = p.token in
      let is_logical = first = Logical_or || first = Logical_and in
      let is_coalesce = first = Coalesce in
      let operator = p.value in
      next p;
      let right_mark = State.mark p in
      let operand = parse_maybe_unary p for_init in
      (* [??] takes operands like [&&], so that a mix of the two is noticed below. *)
      let right_precedence = if is_coalesce then Token.logical_and_precedence else precedence in
      let right = parse_expr_op p right_mark operand right_precedence for_init in
      let node = build_binary p mark left right operator ~is_logical:(is_logical || is_coalesce) in
      let is_mixed =
        (is_logical && p.token = Coalesce)
        || (is_coalesce && (p.token = Logical_or || p.token = Logical_and))
      in
      if is_mixed then
        raise_at p p.start
          "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses";
      parse_expr_op p mark node min_precedence for_init
  | _ -> left

let parse_expr_ops p errors for_init =
  let mark = mark p in
  let expression = parse_maybe_unary p ~errors for_init in
  if has_expression_errors errors || is_bare_arrow expression mark then expression
  else parse_expr_op p mark expression (-1) for_init

let parse_maybe_conditional p errors for_init =
  let mark = mark p in
  let test = parse_expr_ops p errors for_init in
  if has_expression_errors errors || is_bare_arrow test mark || not (eat p Question) then test
  else
    let consequent = parse_maybe_assign p in
    expect p Colon;
    let alternate = parse_maybe_assign p ~for_init in
    finish_node p mark (Conditional_expression { test; consequent; alternate })

(* Assignments *)

let parse_yield p for_init =
  let mark = mark p in
  if p.yield_pos = 0 then p.yield_pos <- mark.at;
  next p;
  if p.token = Semi || can_insert_semicolon p || (p.token <> Star && not (Token.starts_expr p.token)) then
    finish_node p mark (Yield_expression { delegate = false; argument = None })
  else
    let delegate = eat p Star in
    let argument = Some (parse_maybe_assign p ~for_init) in
    finish_node p mark (Yield_expression { delegate; argument })

(* Parses an assignment from its operator on. *)
let parse_assignment p mark errors ~owns_errors (target : Ast.node) for_init =
  let operator = p.value in
  let is_plain = p.token = Eq in
  let left = if is_plain then Assignable.to_assignable p ~errors ~is_binding:false target else target in
  if not owns_errors then (
    errors.parenthesized_assign <- -1;
    errors.trailing_comma <- -1;
    (* What was detected inside this expression is valid now. *)
    if errors.shorthand_assign >= left.span.start then errors.shorthand_assign <- -1;
    if errors.double_proto >= left.span.start then errors.double_proto <- -1);
  if is_plain then Assignable.check_lval_pattern p left else Assignable.check_lval_simple p left;
  next p;
  let right = parse_maybe_assign p ~for_init in
  finish_node p mark (Assignment_expression { operator; left; right })

let parse_assign p for_init outer_errors =
  let owns_errors = Option.is_none outer_errors in
  let errors = match outer_errors with Some errors -> errors | None -> no_errors () in
  let old_paren_assign = errors.parenthesized_assign in
  let old_trailing_comma = errors.trailing_comma in
  let old_double_proto = errors.double_proto in
  errors.parenthesized_assign <- -1;
  errors.trailing_comma <- -1;
  let mark = mark p in
  if p.token = Paren_l || p.token = Name then (
    p.potential_arrow_at <- mark.at;
    p.potential_arrow_in_for_await <- for_init = Await);
  let left = parse_maybe_conditional p errors for_init in
  let expression =
    if Token.is_assign p.token then (
      let assignment = parse_assignment p mark errors ~owns_errors left for_init in
      if old_double_proto > -1 then errors.double_proto <- old_double_proto;
      assignment)
    else (
      if owns_errors then check_expression_errors p errors;
      left)
  in
  if old_trailing_comma > -1 then errors.trailing_comma <- old_trailing_comma;
  if old_paren_assign > -1 then errors.parenthesized_assign <- old_paren_assign;
  expression

let parse_maybe_assign p for_init outer_errors =
  let is_yield = is_contextual p "yield" in
  if is_yield && Scopes.in_generator p then parse_yield p for_init
  else (
    (* The tokenizer takes [yield] for the operator. *)
    if is_yield then p.expr_allowed <- false;
    parse_assign p for_init outer_errors)
