(* Converting expressions to patterns, and checking what patterns assign to. *)

open State
open Ast

(* Conversion *)

let rec last = function [] -> None | [ item ] -> Some item | _ :: items -> last items

(* Turns an expression into the pattern it spells. [is_binding] rules out member expressions. *)
let rec to_assignable ?errors p ~is_binding (node : node) =
  let raise_here message = raise_at p node.span.start message in
  let check_errors () = Option.iter (check_pattern_errors p ~is_assign:true) errors in
  if p.ecma_version < 6 then (
    check_errors ();
    node)
  else
    match node.desc with
    | Identifier name ->
        if Scopes.in_async p && name = "await" then
          raise_here "Cannot use 'await' as identifier inside an async function";
        node
    | Object_pattern _ | Array_pattern _ | Assignment_pattern _ | Rest_element _ -> node
    | Object_expression properties ->
        check_errors ();
        { node with desc = Object_pattern (List.map (to_assignable_property p ~is_binding) properties) }
    | Property ({ kind; key; value; _ } as property) ->
        if kind <> "init" then raise_at p key.span.start "Object pattern can't contain getter or setter";
        { node with desc = Property { property with value = to_assignable p ~is_binding value } }
    | Array_expression elements ->
        check_errors ();
        let patterns = List.map (Option.map (to_assignable p ~is_binding)) elements in
        check_rest_binding p ~is_binding (Option.join (last patterns));
        { node with desc = Array_pattern patterns }
    | Spread_element argument ->
        let argument = to_assignable p ~is_binding argument in
        (match argument.desc with
        | Assignment_pattern _ ->
            raise_at p argument.span.start "Rest elements cannot have a default value"
        | _ -> ());
        { node with desc = Rest_element argument }
    | Assignment_expression { operator; left; right } ->
        if operator <> "=" then
          raise_at p left.span.stop "Only '=' operator can be used for specifying default value.";
        { node with desc = Assignment_pattern { left = to_assignable p ~is_binding left; right } }
    | Chain_expression _ -> raise_here "Optional chaining cannot appear in left-hand side"
    | Member_expression _ when not is_binding -> node
    | _ -> raise_here "Assigning to rvalue"

and to_assignable_property p ~is_binding (node : node) =
  let property = to_assignable p ~is_binding node in
  (match property.desc with
  | Rest_element { desc = Array_pattern _ | Object_pattern _; span } -> unexpected_at p span.start
  | _ -> ());
  property

(* ES2015 allows only a name after the dots of a rest binding. *)
and check_rest_binding p ~is_binding last_pattern =
  match last_pattern with
  | Some { desc = Rest_element { desc; span }; _ } when p.ecma_version = 6 && is_binding -> (
      match desc with Identifier _ -> () | _ -> unexpected_at p span.start)
  | _ -> ()

(* Converts the parameters of an arrow function. *)
let to_assignable_params p params =
  let patterns = List.map (to_assignable p ~is_binding:true) params in
  check_rest_binding p ~is_binding:true (last patterns);
  patterns

(* Checks *)

(* Checks one target of a binding, or of an assignment without [binding]. [names] holds the names of a
   parameter list so far, if duplicates are an error. *)
let check_lval_simple ?binding ?names p (node : node) =
  let raise_here message = raise_at p node.span.start message in
  match (node.desc, binding) with
  | Identifier name, _ -> (
      if p.strict && Word_set.mem name p.reserved_words.strict_bind then
        raise_here
          ((if Option.is_some binding then "Binding " else "Assigning to ") ^ name ^ " in strict mode");
      match binding with
      | None -> ()
      | Some binding ->
          if binding = Scope.Lexical && name = "let" then
            raise_here "let is disallowed as a lexically bound name";
          Option.iter
            (fun names ->
              if String_table.mem names name then raise_here "Argument name clash";
              String_table.add names name ())
            names;
          Scopes.declare p name binding node.span.start)
  | Chain_expression _, _ -> raise_here "Optional chaining cannot appear in left-hand side"
  | Member_expression _, None -> ()
  | Member_expression _, Some _ -> raise_here "Binding member expression"
  | _, None -> raise_here "Assigning to rvalue"
  | _, Some _ -> raise_here "Binding rvalue"

let rec check_lval_pattern ?binding ?names p (node : node) =
  match node.desc with
  | Object_pattern properties -> List.iter (check_lval_inner_pattern ?binding ?names p) properties
  | Array_pattern elements ->
      List.iter (Option.iter (check_lval_inner_pattern ?binding ?names p)) elements
  | _ -> check_lval_simple ?binding ?names p node

and check_lval_inner_pattern ?binding ?names p (node : node) =
  match node.desc with
  | Property { value; _ } -> check_lval_inner_pattern ?binding ?names p value
  | Assignment_pattern { left = target; _ } | Rest_element target ->
      check_lval_pattern ?binding ?names p target
  | _ -> check_lval_pattern ?binding ?names p node
