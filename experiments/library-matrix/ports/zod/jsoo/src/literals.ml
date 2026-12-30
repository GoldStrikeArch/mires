(* The primitives an enum, a literal or a discriminator can hold, compared as [Set] compares. *)

type literal =
  | Undefined
  | Null
  | Boolean of bool
  | Number of float
  | Text of Value.text

include Ordered.Make (struct
  type t = literal

  let equal a b =
    match (a, b) with
    | Text a, Text b -> a == b
    | Number a, Number b -> Float.equal (a +. 0.0) (b +. 0.0)
    | Boolean a, Boolean b -> Bool.equal a b
    | Undefined, Undefined | Null, Null -> true
    | _ -> false

  let hash = function
    | Undefined -> 1
    | Null -> 2
    | Boolean flag -> if flag then 4 else 3
    | Number number -> Hashtbl.hash (number +. 0.0)
    | Text text -> Hashtbl.hash text
end)

(* [None] for an object or an array, which no set here contains. *)
let read value =
  match Value.view value with
  | Undefined -> Some Undefined
  | Null -> Some Null
  | Boolean flag -> Some (Boolean flag)
  | Number number -> Some (Number number)
  | String text -> Some (Text text)
  | Array _ | Object _ | Function -> None

let value = function
  | Undefined -> Value.undefined
  | Null -> Value.null
  | Boolean flag -> Value.of_bool flag
  | Number number -> Value.of_float number
  | Text text -> Value.of_text text

let set_of_list literals = of_list (List.map (fun literal -> (literal, ())) literals)
let add set literal = replace set literal ()
