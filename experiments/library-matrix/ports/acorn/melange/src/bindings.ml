(* Parsing binding patterns. *)

open State
open Tokenizer
open Grammar

let parse_spread ?errors p =
  let mark = mark p in
  next p;
  let argument = parse_maybe_assign ?errors p in
  finish_node p mark (Spread_element argument)

let rec parse_rest_binding (p : State.t) =
  let mark = mark p in
  next p;
  if p.ecma_version = 6 && p.token <> Name then unexpected p;
  let argument = parse_binding_atom p in
  finish_node p mark (Rest_element argument)

and parse_binding_atom p =
  match p.token with
  | Bracket_l when p.ecma_version >= 6 ->
      let mark = mark p in
      next p;
      let elements =
        parse_binding_list p Bracket_r ~allow_trailing_comma:true ~element:Option.some ~hole:(Some None)
      in
      finish_node p mark (Array_pattern elements)
  | Brace_l when p.ecma_version >= 6 -> parse_obj p ~is_pattern:true
  | _ -> parse_ident p ~liberal:false

(* Only array patterns have a [hole]. *)
and parse_binding_list :
      'a.
      State.t ->
      Token.t ->
      allow_trailing_comma:bool ->
      element:(Ast.node -> 'a) ->
      hole:'a option ->
      'a list =
 fun p close ~allow_trailing_comma ~element ~hole ->
  let rec parse elements =
    if eat p close then List.rev elements
    else (
      if not (List.is_empty elements) then expect p Comma;
      match hole with
      | Some hole when p.token = Comma -> parse (hole :: elements)
      | _ when allow_trailing_comma && after_trailing_comma p close -> List.rev elements
      | _ when p.token = Ellipsis ->
          let rest = parse_rest_binding p in
          if p.token = Comma then raise_at p p.start "Comma is not permitted after the rest element";
          expect p close;
          List.rev (element rest :: elements)
      | _ ->
          let binding = parse_maybe_default p (mark p) in
          parse (element binding :: elements))
  in
  parse []

(* Parses a binding with its default value, if it has one. *)
and parse_maybe_default p mark =
  let left = parse_binding_atom p in
  parse_default p mark left

(* Parses the default value of [left], if there is one. *)
and parse_default p mark left =
  if p.ecma_version >= 6 && eat p Eq then
    let right = parse_maybe_assign p in
    finish_node p mark (Assignment_pattern { left; right })
  else left
