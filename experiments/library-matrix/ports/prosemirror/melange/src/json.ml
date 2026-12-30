(* Attribute values, and what documents and steps are serialized to. All numbers are integers. *)

type t =
  | Null
  | Bool of bool
  | Number of int
  | String of Text.t
  | Array of t array
  | Object of fields

and fields = t Name_map.t

let string text = String (Text.of_string text)
let obj fields = Object (Name_map.of_list fields)

(* The name that [validate] specifications use for the type of a value. *)
let type_name = function
  | Null -> "null"
  | Bool _ -> "boolean"
  | Number _ -> "number"
  | String _ -> "string"
  | Array _ | Object _ -> "object"

let find_string name fields =
  match Name_map.find name fields with Some (String text) -> Some (Text.to_string text) | _ -> None

let find_int name fields = match Name_map.find name fields with Some (Number value) -> Some value | _ -> None

let rec equal a b =
  match (a, b) with
  | Null, Null -> true
  | Bool a, Bool b -> Bool.equal a b
  | Number a, Number b -> Int.equal a b
  | String a, String b -> Text.equal a b
  | Array a, Array b -> Array.length a = Array.length b && Array.for_all2 equal a b
  | Object a, Object b -> equal_fields a b
  | (Null | Bool _ | Number _ | String _ | Array _ | Object _), _ -> false

and equal_fields a b = Name_map.equal equal a b
