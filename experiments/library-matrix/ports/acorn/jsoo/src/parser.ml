(* The entry of the parser. *)

open State

let grammar =
  {
    statement = Statements.parse_statement;
    maybe_assign = Expressions.parse_maybe_assign;
    expr_subscripts = Subscripts.parse_expr_subscripts;
    obj = Objects.parse_obj;
  }

let create (options : options) input =
  let { ecma_version; in_module; _ } : options = options in
  let start_loc = if options.locations then Some { Ast.line = 1; column = 0 } else None in
  {
    options;
    ecma_version;
    in_module;
    input;
    offsets = Offsets.make input;
    grammar;
    keywords = Reserved_words.keywords ~ecma_version ~in_module;
    reserved_words = Reserved_words.create ~ecma_version ~in_module;
    pos = 0;
    cur_line = 1;
    line_start = 0;
    contains_esc = false;
    token = Eof;
    value = "";
    literal = Null;
    start = 0;
    stop = 0;
    start_loc;
    stop_loc = start_loc;
    last_tok_start = 0;
    last_tok_stop = 0;
    last_tok_start_loc = start_loc;
    last_tok_stop_loc = start_loc;
    context = Dynarray.of_list [ Brace_stat ];
    expr_allowed = true;
    in_template_element = false;
    strict = false;
    potential_arrow_at = -1;
    potential_arrow_in_for_await = false;
    statement_start = 0;
    yield_pos = 0;
    await_pos = 0;
    await_ident_pos = 0;
    labels = [];
    undefined_exports = String_table.create 8;
    scope_stack = Dynarray.create ();
    private_name_stack = Dynarray.create ();
    comments = Dynarray.create ();
  }

let parse_top_level p mark =
  let exports = String_table.create 8 in
  let rec parse statements =
    if p.token = Eof then List.rev statements
    else
      let statement = Grammar.parse_statement p Block ~exports in
      parse (statement :: statements)
  in
  let statements = parse [] in
  Option.iter
    (fun (_, name, pos) -> raise_at p pos ("Export '" ^ name ^ "' is not defined"))
    (Scopes.first_undefined_export p);
  let body = Functions.adapt_directive_prologue p statements in
  Tokenizer.next p;
  finish_node p mark (Program { source_type = (if p.in_module then "module" else "script"); body })

let parse p =
  Scopes.enter p Scope.top;
  p.strict <- p.in_module || Functions.strict_directive p 0;
  if p.ecma_version >= 14 && Text.starts_with "#!" p.input 0 then Tokenizer.skip_line_comment p 2;
  let mark = mark p in
  Tokenizer.next_token p;
  parse_top_level p mark
