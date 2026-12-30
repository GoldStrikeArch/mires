(* Member accesses, calls and the atoms they apply to. *)

open State
open Tokenizer
open Grammar

(* Parses the elements of an array or the arguments of a call. Only arrays have a [hole]. *)
let parse_expr_list ?errors p close ~allow_trailing_comma ~element ~hole =
  let rec parse elements =
    if eat p close then List.rev elements
    else (
      if not (List.is_empty elements) then expect p Comma;
      if (not (List.is_empty elements)) && allow_trailing_comma && after_trailing_comma p close then
        List.rev elements
      else
        match hole with
        | Some hole when p.token = Comma -> parse (hole :: elements)
        | _ when p.token = Ellipsis ->
            let spread = Bindings.parse_spread ?errors p in
            (match errors with
            | Some errors when p.token = Comma && errors.trailing_comma < 0 ->
                errors.trailing_comma <- p.start
            | _ -> ());
            parse (element spread :: elements)
        | _ ->
            let expression = parse_maybe_assign ?errors p in
            parse (element expression :: elements))
  in
  parse []

let parse_arguments ?errors p =
  parse_expr_list ?errors p Paren_r ~allow_trailing_comma:(p.ecma_version >= 8) ~element:Fun.id ~hole:None

let parse_constant p value =
  let mark = mark p in
  let raw = Option.value (Token.keyword p.token) ~default:"" in
  next p;
  finish_node p mark (Literal { value; raw })

let parse_super p =
  let mark = mark p in
  if not (Scopes.allow_super p) then raise_at p mark.at "'super' keyword outside a method";
  next p;
  (match p.token with
  | Paren_l when not (Scopes.allow_direct_super p) ->
      raise_at p mark.at "super() call outside constructor of a subclass"
  | Dot | Bracket_l | Paren_l -> ()
  (* [super] must be followed by a call or a member access. *)
  | _ -> unexpected p);
  finish_node p mark Super

(* Parses a name, an arrow function with one bare parameter, or an async function. *)
let parse_name_or_arrow p for_init =
  let mark = mark p in
  let can_be_arrow = p.potential_arrow_at = mark.at in
  let contains_esc = p.contains_esc in
  let id = parse_ident p ~liberal:false in
  let is_async = p.ecma_version >= 8 && (not contains_esc) && is_identifier id "async" in
  if is_async && p.token = Function && not (can_insert_semicolon p) then (
    Context.replace p Function_expr;
    next p;
    Functions.parse_function p mark Expression ~is_async:true)
  else if (not can_be_arrow) || can_insert_semicolon p then id
  else if eat p Arrow then Functions.parse_arrow_expression p mark [ id ] ~is_async:false for_init
  else if is_async && p.token = Name && not (p.potential_arrow_in_for_await && is_contextual p "of") then (
    let param = parse_ident p ~liberal:false in
    if can_insert_semicolon p || not (eat p Arrow) then unexpected p;
    Functions.parse_arrow_expression p mark [ param ] ~is_async:true for_init)
  else id

type parenthesized = {
  expressions : Ast.node list;
  ends_with_comma : bool;
  spread_start : int option;
}

(* Parses up to the closing parenthesis, which is left. *)
let parse_parenthesized p errors =
  let rec parse expressions =
    let result = { expressions = List.rev expressions; ends_with_comma = false; spread_start = None } in
    if p.token = Paren_r then result
    else (
      if not (List.is_empty expressions) then expect p Comma;
      if p.ecma_version >= 8 && p.token = Paren_r then { result with ends_with_comma = true }
      else if p.token = Ellipsis then (
        let spread_start = Some p.start in
        let rest = Bindings.parse_rest_binding p in
        if p.token = Comma then raise_at p p.start "Comma is not permitted after the rest element";
        { expressions = List.rev (rest :: expressions); ends_with_comma = false; spread_start })
      else
        let expression = parse_maybe_assign p ~errors in
        parse (expression :: expressions))
  in
  parse []

(* Parses a parenthesized expression or an arrow function with parenthesized parameters. *)
let parse_paren_and_distinguish_expression p ~can_be_arrow for_init =
  if p.ecma_version < 6 then parse_paren_expression p
  else
    let outer = mark p in
    next p;
    let inner = mark p in
    let errors = no_errors () in
    (* The position of the identifier [await] stays as it is, for an async arrow around this. *)
    let old_yield_pos = p.yield_pos and old_await_pos = p.await_pos in
    p.yield_pos <- 0;
    p.await_pos <- 0;
    let { expressions; ends_with_comma; spread_start } = parse_parenthesized p errors in
    let inner_stop = p.last_tok_stop and inner_stop_loc = p.last_tok_stop_loc in
    expect p Paren_r;
    if can_be_arrow && (not (can_insert_semicolon p)) && eat p Arrow then (
      check_pattern_errors p errors ~is_assign:false;
      check_yield_await_in_default_params p;
      p.yield_pos <- old_yield_pos;
      p.await_pos <- old_await_pos;
      Functions.parse_arrow_expression p outer expressions ~is_async:false for_init)
    else (
      if List.is_empty expressions || ends_with_comma then unexpected_at p p.last_tok_start;
      Option.iter (unexpected_at p) spread_start;
      check_expression_errors p errors;
      if old_yield_pos <> 0 then p.yield_pos <- old_yield_pos;
      if old_await_pos <> 0 then p.await_pos <- old_await_pos;
      match expressions with
      | [ expression ] -> expression
      | _ -> { desc = Sequence_expression expressions; span = span p inner inner_stop inner_stop_loc })

(* Templates *)

let parse_template_element p ~is_tagged =
  let mark = mark p in
  let is_invalid = p.token = Invalid_template in
  if is_invalid && not is_tagged then
    raise_at p mark.at "Bad escape sequence in untagged template literal";
  let raw = Text.normalize_line_breaks (if is_invalid then p.value else Text.sub p.input p.start p.stop) in
  let cooked = if is_invalid then None else Some p.value in
  next p;
  let is_tail = p.token = Back_quote in
  (finish_node p mark (Template_element { raw; cooked; is_tail }), is_tail)

let parse_template p ~is_tagged =
  let mark = mark p in
  let rec parse quasis expressions =
    let element, is_tail = parse_template_element p ~is_tagged in
    let quasis = element :: quasis in
    if is_tail then (List.rev quasis, List.rev expressions)
    else (
      if p.token = Eof then raise_at p p.pos "Unterminated template literal";
      expect p Dollar_brace_l;
      let expression = parse_expression p in
      expect p Brace_r;
      parse quasis (expression :: expressions))
  in
  next p;
  let quasis, expressions = parse [] [] in
  next p;
  finish_node p mark (Template_literal { quasis; expressions })

(* [import] *)

(* Parses the name after the dot of [import.meta] or [new.target], and tells if it has an escape. *)
let parse_meta_property p mark keyword name =
  let meta = finish_node p mark (Identifier keyword) in
  next p;
  let contains_esc = p.contains_esc in
  let property = parse_ident p in
  if not (is_identifier property name) then
    raise_at p property.span.start
      ("The only valid meta property for " ^ keyword ^ " is '" ^ keyword ^ "." ^ name ^ "'");
  if contains_esc then
    raise_at p mark.at ("'" ^ keyword ^ "." ^ name ^ "' must not contain escaped characters");
  Ast.Meta_property { meta; property }

let parse_import_options p =
  expect p Comma;
  if after_trailing_comma p Paren_r then None
  else
    let options = parse_maybe_assign p in
    if not (eat p Paren_r) then (
      expect p Comma;
      if not (after_trailing_comma p Paren_r) then unexpected p);
    Some options

let parse_dynamic_import p mark =
  next p;
  let source = parse_maybe_assign p in
  let options =
    if eat p Paren_r then None
    else if p.ecma_version >= 16 then parse_import_options p
    else
      let error_pos = p.start in
      if eat p Comma && eat p Paren_r then
        raise_at p error_pos "Trailing comma is not allowed in import()"
      else unexpected_at p error_pos
  in
  finish_node p mark (Import_expression { source; options })

let parse_expr_import p ~for_new =
  let mark = mark p in
  if p.contains_esc then raise_at p mark.at "Escape sequence in keyword import";
  next p;
  match p.token with
  | Paren_l when not for_new -> parse_dynamic_import p mark
  | Dot ->
      let desc = parse_meta_property p mark "import" "meta" in
      if not p.in_module then raise_at p mark.at "Cannot use 'import.meta' outside a module";
      finish_node p mark desc
  | _ -> unexpected p

(* Atoms and subscripts *)

let rec parse_expr_atom ?errors ?(for_new = false) p for_init =
  (* The tokenizer took the start of a regular expression for a division. *)
  if p.token = Slash then Literals.read_regexp p;
  let mark = mark p in
  match p.token with
  | Super -> parse_super p
  | This ->
      next p;
      finish_node p mark This_expression
  | Name -> parse_name_or_arrow p for_init
  | Regexp | Num | String -> parse_literal p
  | Null -> parse_constant p Null
  | True -> parse_constant p (Bool true)
  | False -> parse_constant p (Bool false)
  | Paren_l ->
      let can_be_arrow = p.potential_arrow_at = mark.at in
      let expression = parse_paren_and_distinguish_expression p ~can_be_arrow for_init in
      Option.iter
        (fun errors ->
          let is_target =
            match expression.desc with Identifier _ | Member_expression _ -> true | _ -> false
          in
          if errors.parenthesized_assign < 0 && not is_target then errors.parenthesized_assign <- mark.at;
          if errors.parenthesized_bind < 0 then errors.parenthesized_bind <- mark.at)
        errors;
      expression
  | Bracket_l ->
      next p;
      let elements =
        parse_expr_list ?errors p Bracket_r ~allow_trailing_comma:true ~element:Option.some ~hole:(Some None)
      in
      finish_node p mark (Array_expression elements)
  | Brace_l ->
      Context.replace p Brace_expr;
      parse_obj ?errors p ~is_pattern:false
  | Function ->
      next p;
      Functions.parse_function p mark Expression ~is_async:false
  | Class -> Classes.parse_class_expression p mark
  | New -> parse_new p
  | Back_quote -> parse_template p ~is_tagged:false
  | Import when p.ecma_version >= 11 -> parse_expr_import p ~for_new
  | _ -> unexpected p

(* Parses [new] with its callee, whose calls belong to the arguments, or [new.target]. *)
and parse_new p =
  let outer = mark p in
  if p.contains_esc then raise_at p outer.at "Escape sequence in keyword new";
  next p;
  if p.ecma_version >= 6 && p.token = Dot then (
    let desc = parse_meta_property p outer "new" "target" in
    if not (Scopes.allow_new_dot_target p) then
      raise_at p outer.at "'new.target' can only be used in functions and class static block";
    finish_node p outer desc)
  else
    let inner = mark p in
    let atom = parse_expr_atom p No ~for_new:true in
    let callee : Ast.node = parse_subscripts p inner atom ~no_calls:true No in
    if is_super callee then raise_at p inner.at "Invalid use of 'super'";
    let args = if eat p Paren_l then parse_arguments p else [] in
    finish_node p outer (New_expression { callee; args })

and parse_subscripts p mark (atom : Ast.node) ~no_calls for_init =
  (* [async(..)] with nothing but the name before the parenthesis may be an arrow function. *)
  let maybe_async_arrow =
    p.ecma_version >= 8
    && (match atom.desc with Identifier "async" -> true | _ -> false)
    && p.last_tok_stop = atom.span.stop
    && atom.span.stop - atom.span.start = 5
    && p.potential_arrow_at = atom.span.start
    && not (can_insert_semicolon p)
  in
  let rec parse base ~maybe_async_arrow ~optional_chained =
    match parse_subscript p mark base ~no_calls ~maybe_async_arrow ~optional_chained for_init with
    | None when optional_chained -> finish_node p mark (Chain_expression base)
    | None -> base
    | Some (element : Ast.node) -> (
        match element.desc with
        | Arrow_function_expression _ -> element
        | Member_expression { optional = true; _ } | Call_expression { optional = true; _ } ->
            parse element ~maybe_async_arrow:false ~optional_chained:true
        | _ -> parse element ~maybe_async_arrow:false ~optional_chained)
  in
  parse atom ~maybe_async_arrow ~optional_chained:false

(* Parses one member access, call or template after [base], if there is one. *)
and parse_subscript p mark (base : Ast.node) ~no_calls ~maybe_async_arrow ~optional_chained for_init =
  let optional = p.ecma_version >= 11 && eat p Question_dot in
  if no_calls && optional then
    raise_at p p.last_tok_start "Optional chaining cannot appear in the callee of new expressions";
  let computed = eat p Bracket_l in
  if computed || (optional && p.token <> Paren_l && p.token <> Back_quote) || eat p Dot then
    let property =
      if computed then (
        let property = parse_expression p in
        expect p Bracket_r;
        property)
      else if p.token = Private_id && not (is_super base) then parse_private_ident p
      else parse_ident p
    in
    Some (finish_node p mark (Member_expression { obj = base; property; computed; optional }))
  else if (not no_calls) && eat p Paren_l then
    let maybe_async_arrow = maybe_async_arrow && not optional in
    Some (parse_call p mark base ~maybe_async_arrow ~optional for_init)
  else if p.token = Back_quote then (
    if optional || optional_chained then
      raise_at p p.start "Optional chaining cannot appear in the tag of tagged template expressions";
    let quasi = parse_template p ~is_tagged:true in
    Some (finish_node p mark (Tagged_template_expression { tag = base; quasi })))
  else None

(* Parses the arguments of a call, or the rest of an async arrow function. *)
and parse_call p mark callee ~maybe_async_arrow ~optional for_init =
  let errors = no_errors () in
  let old_yield_pos = p.yield_pos and old_await_pos = p.await_pos in
  let old_await_ident_pos = p.await_ident_pos in
  p.yield_pos <- 0;
  p.await_pos <- 0;
  p.await_ident_pos <- 0;
  let args = parse_arguments p ~errors in
  if maybe_async_arrow && (not (can_insert_semicolon p)) && eat p Arrow then (
    check_pattern_errors p errors ~is_assign:false;
    check_yield_await_in_default_params p;
    if p.await_ident_pos > 0 then
      raise_at p p.await_ident_pos "Cannot use 'await' as identifier inside an async function";
    p.yield_pos <- old_yield_pos;
    p.await_pos <- old_await_pos;
    p.await_ident_pos <- old_await_ident_pos;
    Functions.parse_arrow_expression p mark args ~is_async:true for_init)
  else (
    check_expression_errors p errors;
    if old_yield_pos <> 0 then p.yield_pos <- old_yield_pos;
    if old_await_pos <> 0 then p.await_pos <- old_await_pos;
    if old_await_ident_pos <> 0 then p.await_ident_pos <- old_await_ident_pos;
    finish_node p mark (Call_expression { callee; args; optional }))

let ends_with_paren p = Text.sub p.input p.last_tok_start p.last_tok_stop = ")"

(* After a complete expression, what was detected inside it is valid or an error. *)
let settle_errors p errors (atom : Ast.node) (result : Ast.node) =
  if result.span.stop > atom.span.stop then (
    let start = result.span.start in
    check_expression_errors p errors;
    if errors.parenthesized_assign >= start then errors.parenthesized_assign <- -1;
    if errors.parenthesized_bind >= start then errors.parenthesized_bind <- -1;
    if errors.trailing_comma >= start then errors.trailing_comma <- -1)

let parse_expr_subscripts p errors for_init =
  let mark = mark p in
  let parse_rest (atom : Ast.node) =
    match atom.desc with
    | Arrow_function_expression _ when not (ends_with_paren p) -> None
    | _ -> Some (parse_subscripts p mark atom ~no_calls:false for_init)
  in
  match errors with
  | None ->
      let atom = parse_expr_atom p for_init in
      Option.value (parse_rest atom) ~default:atom
  | Some errors -> (
      let old_double_proto = errors.double_proto and old_shorthand_assign = errors.shorthand_assign in
      errors.double_proto <- -1;
      errors.shorthand_assign <- -1;
      let atom = parse_expr_atom p ~errors for_init in
      match parse_rest atom with
      | None -> atom
      | Some result ->
          settle_errors p errors atom result;
          if old_double_proto > -1 then errors.double_proto <- old_double_proto;
          if old_shorthand_assign > -1 then errors.shorthand_assign <- old_shorthand_assign;
          result)
