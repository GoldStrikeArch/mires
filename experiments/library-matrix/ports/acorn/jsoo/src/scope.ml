(* A scope: what surrounds it, and the names it declares. *)

type t = {
  flags : int;
  variables : string Dynarray.t;
  lexical : string Dynarray.t;
  functions : string Dynarray.t;
}

let top = 1
let func = 2
let async = 4
let generator = 8
let arrow = 16
let simple_catch = 32
let super = 64
let direct_super = 128
let class_static_block = 256
let class_field_init = 512
let switch = 1024
let var = top lor func lor class_static_block

let function_flags ~is_async ~is_generator =
  func lor (if is_async then async else 0) lor if is_generator then generator else 0

let create flags =
  { flags; variables = Dynarray.create (); lexical = Dynarray.create (); functions = Dynarray.create () }

let has scope flags = scope.flags land flags <> 0
let declares names name = Dynarray.exists (String.equal name) names

(* How a name is bound. [Outside] is a function's name as seen inside the function, which declares
   nothing. *)
type binding = Var | Lexical | Function | Simple_catch | Outside
