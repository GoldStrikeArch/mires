(* Zod's English locale. *)
open Js_of_ocaml
open Types

let number_text number = Js.to_string (Value.number_text number)
let plain literal = Js.to_string (Value.as_text (Literals.value literal))

(* Zod's [stringifyPrimitive]. *)
let quoted : Literals.literal -> string = function
  | Text text -> "\"" ^ Js.to_string text ^ "\""
  | literal -> plain literal

let joined values separator = String.concat separator (List.map quoted values)

(* Zod's [parsedType], with the locale's names for the numbers that are not finite. *)
let received input =
  match Value.view input with
  | Undefined -> "undefined"
  | Null -> "null"
  | Boolean _ -> "boolean"
  | Number number -> if Float.is_finite number then "number" else number_text number
  | String _ -> "string"
  | Function -> "function"
  | Array _ -> "array"
  | Object fields -> Option.fold (Value.class_name fields) ~none:"object" ~some:Js.to_string

let size { origin; limit; inclusive; exact; _ } sign =
  let sign = if exact then "exactly " else if inclusive then sign ^ "=" else sign in
  let amount = sign ^ number_text limit in
  match origin with
  | "string" -> "string to have " ^ amount ^ " characters"
  | "array" -> "array to have " ^ amount ^ " items"
  | _ -> origin ^ " to be " ^ amount

let english ({ details; input; _ } : issue) =
  match details with
  | Invalid_type { expected; _ } ->
      "Invalid input: expected " ^ expected ^ ", received " ^ received input
  | Invalid_value [ only ] -> "Invalid input: expected " ^ quoted only
  | Invalid_value values -> "Invalid option: expected one of " ^ joined values "|"
  | Too_big bound -> "Too big: expected " ^ size bound "<"
  | Too_small bound -> "Too small: expected " ^ size bound ">"
  | Invalid_format (Named { label; _ }) -> "Invalid " ^ label
  | Invalid_format (Regex pattern) -> "Invalid string: must match pattern " ^ Js.to_string pattern
  | Invalid_format (Includes part) -> "Invalid string: must include " ^ quoted (Text part)
  | Invalid_format (Starts_with prefix) -> "Invalid string: must start with " ^ quoted (Text prefix)
  | Invalid_format (Ends_with suffix) -> "Invalid string: must end with " ^ quoted (Text suffix)
  | Not_multiple_of divisor -> "Invalid number: must be a multiple of " ^ number_text divisor
  | Unrecognized_keys keys ->
      let plural = match keys with _ :: _ :: _ -> "s" | _ -> "" in
      let names = List.map (fun key : Literals.literal -> Text key) keys in
      "Unrecognized key" ^ plural ^ ": " ^ joined names ", "
  | Invalid_key _ -> "Invalid key in record"
  | No_matching_discriminator { options = _ :: _ as options; _ } ->
      let names = List.map (fun option -> "'" ^ plain option ^ "'") options in
      "Invalid discriminator value. Expected " ^ String.concat " | " names
  | No_matching_discriminator _ | Invalid_union _ | Custom -> "Invalid input"
