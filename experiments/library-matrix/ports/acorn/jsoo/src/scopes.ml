(* The scope stack: declarations, and what the scope around the current position permits. *)

open State

let enter p flags = Dynarray.add_last p.scope_stack (Scope.create flags)
let exit p = Dynarray.remove_last p.scope_stack
let current p = Dynarray.get_last p.scope_stack

(* The innermost scope that satisfies [test]. The top scope satisfies all of them. *)
let innermost p test =
  let rec search i =
    let scope = Dynarray.get p.scope_stack i in
    if test scope then scope else search (i - 1)
  in
  search (Dynarray.length p.scope_stack - 1)

let bounds_var scope = Scope.has scope (Scope.var lor Scope.class_field_init)

(* The scope [var] declarations and [await] belong to. *)
let current_var p = innermost p bounds_var

(* The scope [this] and [super] refer to. *)
let current_this p = innermost p (fun scope -> bounds_var scope && not (Scope.has scope Scope.arrow))

let in_function p = Scope.has (current_var p) Scope.func
let in_generator p = Scope.has (current_var p) Scope.generator
let in_async p = Scope.has (current_var p) Scope.async
let in_class_static_block p = Scope.has (current_var p) Scope.class_static_block
let in_class_field_init p = not (Scope.has (current_this p) Scope.var)

let can_await p =
  let rec search i =
    if i < 0 then p.in_module && p.ecma_version >= 13
    else
      let scope = Dynarray.get p.scope_stack i in
      if Scope.has scope (Scope.class_static_block lor Scope.class_field_init) then false
      else if Scope.has scope Scope.func then Scope.has scope Scope.async
      else search (i - 1)
  in
  search (Dynarray.length p.scope_stack - 1)

let allow_super p = Scope.has (current_this p) Scope.super
let allow_direct_super p = Scope.has (current_this p) Scope.direct_super

let allow_new_dot_target p =
  Dynarray.exists
    (fun scope ->
      Scope.has scope (Scope.class_static_block lor Scope.class_field_init)
      || (Scope.has scope Scope.func && not (Scope.has scope Scope.arrow)))
    p.scope_stack

let allow_using p =
  let scope = current p in
  (not (Scope.has scope Scope.switch)) && (p.in_module || not (Scope.has scope Scope.top))

let treat_functions_as_var p scope =
  Scope.has scope Scope.func || ((not p.in_module) && Scope.has scope Scope.top)

(* How a strict, async or generator function declaration binds its name. *)
let strict_function_binding p = if treat_functions_as_var p (current p) then Scope.Var else Scope.Lexical

let forget_undefined_export p scope name =
  if p.in_module && Scope.has scope Scope.top then String_table.remove p.undefined_exports name

(* The functions below return whether the name was declared before. *)

let declare_lexical p name =
  let scope = current p in
  let redeclared =
    Scope.declares scope.lexical name || Scope.declares scope.functions name
    || Scope.declares scope.variables name
  in
  Dynarray.add_last scope.lexical name;
  forget_undefined_export p scope name;
  redeclared

let declare_function p name =
  let scope = current p in
  let redeclared =
    Scope.declares scope.lexical name
    || ((not (treat_functions_as_var p scope)) && Scope.declares scope.variables name)
  in
  Dynarray.add_last scope.functions name;
  redeclared

(* Declares the name in every scope up to the function's. *)
let declare_var p name =
  let rec declare i =
    let scope = Dynarray.get p.scope_stack i in
    let is_catch_param =
      Scope.has scope Scope.simple_catch && String.equal (Dynarray.get scope.lexical 0) name
    in
    if
      (Scope.declares scope.lexical name && not is_catch_param)
      || ((not (treat_functions_as_var p scope)) && Scope.declares scope.functions name)
    then true
    else (
      Dynarray.add_last scope.variables name;
      forget_undefined_export p scope name;
      if Scope.has scope Scope.var then false else declare (i - 1))
  in
  declare (Dynarray.length p.scope_stack - 1)

let declare p name (binding : Scope.binding) pos =
  let redeclared =
    match binding with
    | Lexical -> declare_lexical p name
    | Simple_catch ->
        Dynarray.add_last (current p).lexical name;
        false
    | Function -> declare_function p name
    | Var -> declare_var p name
    | Outside -> false
  in
  if redeclared then raise_at p pos ("Identifier '" ^ name ^ "' has already been declared")

(* Notes an export of a name that the module has not declared so far. Noting it again keeps its place
   in the order. *)
let check_local_export p name pos =
  let top = Dynarray.get p.scope_stack 0 in
  if not (Scope.declares top.lexical name || Scope.declares top.variables name) then
    let order =
      match String_table.find_opt p.undefined_exports name with Some (order, _) -> order | None -> pos
    in
    String_table.replace p.undefined_exports name (order, pos)

(* The export without a declaration that was noted first. *)
let first_undefined_export p =
  String_table.fold
    (fun name (order, pos) first ->
      match first with
      | Some (first_order, _, _) when first_order < order -> first
      | _ -> Some (order, name, pos))
    p.undefined_exports None
