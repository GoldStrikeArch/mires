(* The parser state. *)

type options = {
  ecma_version : int;  (** 3, 5, 6 for ES2015 and so on. *)
  in_module : bool;
  locations : bool;
  ranges : bool;
  comments : bool;
}

(* Whether a bracket or function belongs to a statement or an expression. *)
type context =
  | Brace_stat
  | Brace_expr
  | Brace_template
  | Paren_stat
  | Paren_expr
  | Template
  | Function_stat
  | Function_expr
  | Generator_stat
  | Generator_expr

type label_kind = Loop | Switch

type label = {
  name : string option;  (** None for the label a loop or switch statement sets itself. *)
  mutable kind : label_kind option;
  mutable statement_start : int;
}

(* A getter and a setter may share a private name if both or neither are static. *)
type private_element = Getter | Setter | Static_getter | Static_setter | Other

(* The private names a class body declares, and those it uses. *)
type private_names = {
  declared : (string, private_element) Hashtbl.t;
  used : (string * Ast.span) Dynarray.t;
}

(* Positions of what is valid in a pattern or in an expression but not in both, or -1. *)
type destructuring_errors = {
  mutable shorthand_assign : int;
  mutable trailing_comma : int;
  mutable parenthesized_assign : int;
  mutable parenthesized_bind : int;
  mutable double_proto : int;
}

(* Whether [in] ends the expression, as in the head of a [for] loop. *)
type for_init = No | Yes | Await

(* The statement whose single-statement body is being parsed. [Block] is a statement list, where
   declarations are allowed, and [Other_body] a loop, [with], or a label inside one of the others. *)
type statement_context = Block | If_body | Label_body | Other_body

type exports = (string, unit) Hashtbl.t

type t = {
  options : options;
  ecma_version : int;
  in_module : bool;
  input : string;
  offsets : Offsets.t;
  grammar : grammar;
  keywords : Word_set.t;
  reserved_words : Reserved_words.t;
  mutable pos : int;
  mutable cur_line : int;
  mutable line_start : int;
  mutable contains_esc : bool;  (** Whether the last word had an escape in it. *)
  (* The current token. [value] is the text of a word, operator, string or template element, and
     [literal] the value of a number, string or regular expression. *)
  mutable token : Token.t;
  mutable value : string;
  mutable literal : Ast.literal;
  mutable start : int;
  mutable stop : int;
  mutable start_loc : Ast.position option;
  mutable stop_loc : Ast.position option;
  (* The previous token. *)
  mutable last_tok_start : int;
  mutable last_tok_stop : int;
  mutable last_tok_start_loc : Ast.position option;
  mutable last_tok_stop_loc : Ast.position option;
  (* Tell a regular expression from a division, and a block from an object. *)
  context : context Dynarray.t;
  mutable expr_allowed : bool;
  mutable in_template_element : bool;
  mutable strict : bool;
  (* Where a parenthesis or a name could start an arrow function. *)
  mutable potential_arrow_at : int;
  mutable potential_arrow_in_for_await : bool;
  mutable statement_start : int;
  (* Where [yield], [await] and the identifier [await] were seen, or 0, for the functions they turn
     out to be parameters of. *)
  mutable yield_pos : int;
  mutable await_pos : int;
  mutable await_ident_pos : int;
  mutable labels : label list;  (** The innermost first. *)
  (* Exported names without a declaration so far: when each was noted, and its position. *)
  undefined_exports : (string, int * int) Hashtbl.t;
  scope_stack : Scope.t Dynarray.t;
  private_name_stack : private_names Dynarray.t;
  comments : Ast.comment Dynarray.t;
}

(* The entry points of the grammar that modules below them call. OCaml modules cannot be mutually
   recursive across files, so the calls go through the state. *)
and grammar = {
  statement : t -> statement_context -> exports option -> Ast.node;
  maybe_assign : t -> for_init -> destructuring_errors option -> Ast.node;
  expr_subscripts : t -> destructuring_errors option -> for_init -> Ast.node;
  obj : t -> is_pattern:bool -> destructuring_errors option -> Ast.node;
}

exception Syntax_error of { message : string; pos : int; loc : Ast.position; raised_at : int }

(* Characters *)

let code_at p index = Text.code_at p.input index
let full_code_at p index = Text.full_code_at p.input index
let is_at p index char = Text.is_at p.input index char

(* Errors and positions. What leaves the parser counts UTF-16 units. *)

let line_info p offset =
  let rec search line line_start =
    let next = Chars.next_line_break p.input line_start offset in
    if next < 0 then
      { Ast.line; column = Offsets.utf16 p.offsets offset - Offsets.utf16 p.offsets line_start }
    else search (line + 1) next
  in
  search 1 0

let raise_at p pos message =
  let loc = line_info p pos in
  let message = message ^ " (" ^ string_of_int loc.line ^ ":" ^ string_of_int loc.column ^ ")" in
  raise
    (Syntax_error
       { message; pos = Offsets.utf16 p.offsets pos; loc; raised_at = Offsets.utf16 p.offsets p.pos })

let unexpected_at p pos = raise_at p pos "Unexpected token"
let unexpected p = unexpected_at p p.start

let cur_position p =
  if p.options.locations then
    Some
      {
        Ast.line = p.cur_line;
        column = Offsets.utf16 p.offsets p.pos - Offsets.utf16 p.offsets p.line_start;
      }
  else None

(* Nodes *)

(* Where a node starts. *)
type mark = { at : int; at_loc : Ast.position option }

let mark p = { at = p.start; at_loc = p.start_loc }

let span p mark stop stop_loc : Ast.span =
  let loc =
    match (mark.at_loc, stop_loc) with
    | Some start_loc, Some stop_loc -> Some (start_loc, stop_loc)
    | _ -> None
  in
  { start = mark.at; stop; loc; range = (if p.options.ranges then Some (mark.at, stop) else None) }

let finish_node p mark desc : Ast.node = { desc; span = span p mark p.last_tok_stop p.last_tok_stop_loc }

let is_identifier (node : Ast.node) name =
  match node.desc with Identifier text -> String.equal text name | _ -> false

let is_super (node : Ast.node) = match node.desc with Super -> true | _ -> false

(* Lookahead *)

(* The end of the white space and comments at [index]. *)
let skip_space_from p index = Lookahead.space_end ~in_module:p.in_module p.input index
let has_line_break_between p from until = Lookahead.has_line_break p.input from until
let has_line_break_before_token p = has_line_break_between p p.last_tok_stop p.start
let is_contextual p name = p.token = Token.Name && String.equal p.value name && not p.contains_esc

let can_insert_semicolon p =
  p.token = Token.Eof || p.token = Token.Brace_r || has_line_break_before_token p

(* Destructuring errors *)

let no_errors () =
  {
    shorthand_assign = -1;
    trailing_comma = -1;
    parenthesized_assign = -1;
    parenthesized_bind = -1;
    double_proto = -1;
  }

let has_expression_errors errors = errors.shorthand_assign >= 0 || errors.double_proto >= 0

let check_pattern_errors p errors ~is_assign =
  if errors.trailing_comma > -1 then
    raise_at p errors.trailing_comma "Comma is not permitted after the rest element";
  let parens = if is_assign then errors.parenthesized_assign else errors.parenthesized_bind in
  if parens > -1 then raise_at p parens (if is_assign then "Assigning to rvalue" else "Parenthesized pattern")

let check_expression_errors p errors =
  if errors.shorthand_assign >= 0 then
    raise_at p errors.shorthand_assign
      "Shorthand property assignments are valid only in destructuring patterns";
  if errors.double_proto >= 0 then raise_at p errors.double_proto "Redefinition of __proto__ property"

let check_yield_await_in_default_params p =
  if p.yield_pos <> 0 && (p.await_pos = 0 || p.yield_pos < p.await_pos) then
    raise_at p p.yield_pos "Yield expression cannot be a default value";
  if p.await_pos <> 0 then raise_at p p.await_pos "Await expression cannot be a default value"
