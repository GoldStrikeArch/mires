(* The user-written functions of libraries/zod/functions.mjs. *)
open Types

let unknown kind name = failwith {j|unknown $kind $name|j}
let text_field fields key = Value.as_text (Js.Dict.unsafeGet fields key)
let number_field fields key = Value.as_number (Js.Dict.unsafeGet fields key)

let to_number value payload =
  let number = Value.as_number value in
  if Float.is_nan number then (
    Issue.push payload (Issue.make Custom value ~path:[||] ~message:"Not a number");
    Value.undefined)
  else Value.of_float number

let transform name value payload =
  match (name, Value.view value) with
  | "size", String text -> Value.of_int (String.length text)
  | "size", Array items -> Value.of_int (Array.length items)
  | "cents", Number amount -> Value.of_float (Js.Math.round (amount *. 100.0))
  | "upper", String text -> Value.of_string (Js.String.toUpperCase text)
  | "split", String text ->
      Value.of_array (Js.Array.map ~f:Value.of_string (Js.String.split ~sep:"," text))
  | "wrap", _ -> Value.of_dict (Js.Dict.fromList [ ("value", value) ])
  | "fullName", Object person ->
      Value.of_string (text_field person "first" ^ " " ^ text_field person "last")
  | "toNumber", _ -> to_number value payload
  | _ -> unknown "transform" name

let refinement name value =
  match (name, Value.view value) with
  | "even", Number number -> Float.rem number 2.0 = 0.0
  | "noSpaces", String text -> not (Js.String.includes ~search:" " text)
  | "passwordsMatch", Object form ->
      Js.Dict.unsafeGet form "password" == Js.Dict.unsafeGet form "confirm"
  | "endAfterStart", Object range -> number_field range "end" >= number_field range "start"
  | "notEmpty", Object fields -> Array.length (Js.Dict.keys fields) > 0
  | "notEmpty", Array items -> Array.length items > 0
  | _ -> unknown "refinement" name

let unique_items items add_issue =
  Array.iteri
    (fun index item ->
      if Js.Array.indexOf ~value:item items < index then
        add_issue [| Index (float_of_int index) |] ("Duplicate item at " ^ string_of_int index))
    items

let total_matches order add_issue =
  let price sum item =
    match Value.view item with
    | Object item -> sum +. (number_field item "qty" *. number_field item "price")
    | _ -> sum
  in
  let sum =
    match Value.view (Js.Dict.unsafeGet order "items") with
    | Array items -> Array.fold_left price 0.0 items
    | _ -> 0.0
  in
  if Float.abs (sum -. number_field order "total") > 0.005 then
    add_issue [| Name "total" |] "Total does not match the items"

let super_refinement name value add_issue =
  match (name, Value.view value) with
  | "uniqueItems", Array items -> unique_items items add_issue
  | "totalMatches", Object order -> total_matches order add_issue
  | _ -> unknown "super refinement" name
