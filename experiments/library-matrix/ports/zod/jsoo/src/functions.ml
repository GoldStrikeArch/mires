(* The user-written functions of libraries/zod/functions.mjs. *)
open Js_of_ocaml
open Types

let unknown kind name = failwith ("unknown " ^ kind ^ " " ^ name)
let text_field fields key = Value.as_text (Value.get fields (Js.string key))
let number_field fields key = Value.as_number (Value.get fields (Js.string key))

let to_number value payload =
  let number = Value.as_number value in
  if Float.is_nan number then (
    Issue.push payload (Issue.make Custom value ~path:[] ~message:"Not a number");
    Value.undefined)
  else Value.of_float number

let transform name value payload =
  match (name, Value.view value) with
  | "size", String text -> Value.of_int text##.length
  | "size", Array items -> Value.of_int items##.length
  | "cents", Number amount -> Value.of_float (Value.round (amount *. 100.0))
  | "upper", String text -> Value.of_text text##toUpperCase
  | "split", String text ->
      Value.of_array (Js.array_map Value.of_text (Js.str_array (text##split (Js.string ","))))
  | "wrap", _ ->
      let wrapped = Value.new_object () in
      Value.set wrapped (Js.string "value") value;
      Value.of_fields wrapped
  | "fullName", Object person ->
      Value.of_text ((text_field person "first")##concat_2 (Js.string " ") (text_field person "last"))
  | "toNumber", _ -> to_number value payload
  | _ -> unknown "transform" name

let refinement name value =
  match (name, Value.view value) with
  | "even", Number number -> Float.rem number 2.0 = 0.0
  | "noSpaces", String text -> text##indexOf (Js.string " ") < 0
  | "passwordsMatch", Object form ->
      Value.get form (Js.string "password") == Value.get form (Js.string "confirm")
  | "endAfterStart", Object range -> number_field range "end" >= number_field range "start"
  | "notEmpty", Object fields -> Array.length (Value.keys fields) > 0
  | "notEmpty", Array items -> items##.length > 0
  | _ -> unknown "refinement" name

let unique_items items add_issue =
  for index = 0 to items##.length - 1 do
    if Value.index_of items (Value.item items index) < index then
      add_issue [ Index (float_of_int index) ] ("Duplicate item at " ^ string_of_int index)
  done

let total_matches order add_issue =
  let price sum item =
    match Value.view item with
    | Object item -> sum +. (number_field item "qty" *. number_field item "price")
    | _ -> sum
  in
  let sum =
    match Value.view (Value.get order (Js.string "items")) with
    | Array items -> Array.fold_left price 0.0 (Js.to_array items)
    | _ -> 0.0
  in
  if Float.abs (sum -. number_field order "total") > 0.005 then
    add_issue [ Name (Js.string "total") ] "Total does not match the items"

let super_refinement name value add_issue =
  match (name, Value.view value) with
  | "uniqueItems", Array items -> unique_items items add_issue
  | "totalMatches", Object order -> total_matches order add_issue
  | _ -> unknown "super refinement" name
