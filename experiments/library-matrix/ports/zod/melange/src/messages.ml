(* Zod's English locale. *)
open Types

(* Zod's [stringifyPrimitive]. *)
let quoted value =
  match Value.view value with String text -> {j|"$text"|j} | _ -> Value.as_text value

let joined values sep = values |> Js.Array.map ~f:quoted |> Js.Array.join ~sep

(* Zod's [parsedType], with the locale's names for the numbers that are not finite. *)
let received input =
  match Value.view input with
  | Undefined -> "undefined"
  | Null -> "null"
  | Boolean _ -> "boolean"
  | Number number -> if Js.Float.isFinite number then "number" else Value.number_text number
  | String _ -> "string"
  | Function -> "function"
  | Array _ -> "array"
  | Object fields ->
      let is_plain = Value.prototype_of fields == Value.prototype_of (Value.new_object ()) in
      let constructor = Value.constructor fields in
      if (not is_plain) && Value.is_function constructor then Value.class_name constructor
      else "object"

let size { origin; limit; inclusive; exact; _ } sign =
  let sign = if exact then "exactly " else if inclusive then sign ^ "=" else sign in
  let amount = sign ^ Value.number_text limit in
  match origin with
  | "string" -> {j|string to have $amount characters|j}
  | "array" -> {j|array to have $amount items|j}
  | _ -> {j|$origin to be $amount|j}

let english ({ details; input; _ } : issue) =
  match details with
  | Invalid_type { expected; _ } ->
      let received = received input in
      {j|Invalid input: expected $expected, received $received|j}
  | Invalid_value [| only |] -> "Invalid input: expected " ^ quoted only
  | Invalid_value values -> "Invalid option: expected one of " ^ joined values "|"
  | Too_big bound -> "Too big: expected " ^ size bound "<"
  | Too_small bound -> "Too small: expected " ^ size bound ">"
  | Invalid_format (Named { label; _ }) -> "Invalid " ^ label
  | Invalid_format (Regex pattern) -> "Invalid string: must match pattern " ^ pattern
  | Invalid_format (Includes part) -> {j|Invalid string: must include "$part"|j}
  | Invalid_format (Starts_with prefix) -> {j|Invalid string: must start with "$prefix"|j}
  | Invalid_format (Ends_with suffix) -> {j|Invalid string: must end with "$suffix"|j}
  | Not_multiple_of divisor ->
      "Invalid number: must be a multiple of " ^ Value.number_text divisor
  | Unrecognized_keys keys ->
      let plural = if Array.length keys > 1 then "s" else "" in
      let names = joined (Js.Array.map ~f:Value.of_string keys) ", " in
      {j|Unrecognized key$plural: $names|j}
  | Invalid_key _ -> "Invalid key in record"
  | No_matching_discriminator { options; _ } when Array.length options > 0 ->
      let names = Js.Array.map ~f:(fun option -> "'" ^ Value.as_text option ^ "'") options in
      "Invalid discriminator value. Expected " ^ Js.Array.join ~sep:" | " names
  | No_matching_discriminator _ | Invalid_union _ | Custom -> "Invalid input"
