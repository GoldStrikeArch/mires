(* Builds the described schema with the combinators, as libraries/zod/program.mjs does. *)
open Js_of_ocaml
open Types

let optional d key =
  let value = Value.get d (Js.string key) in
  if value == Value.undefined then None else Some value

let required d key =
  match optional d key with
  | Some value -> value
  | None -> failwith ("the description has no " ^ key)

let fields value =
  match Value.view value with
  | Object fields -> fields
  | _ -> failwith "a description is an object"

let items d key =
  match Option.map Value.view (optional d key) with
  | Some (Array items) -> Array.to_list (Js.to_array items)
  | _ -> []

let text d key = Value.as_text (required d key)
let name d key = Js.to_string (text d key)
let number d key = Value.as_number (required d key)
let optional_name d key = Option.map (fun value -> Js.to_string (Value.as_text value)) (optional d key)
let flag d key = match optional d key with Some flag -> Value.as_boolean flag | None -> false
let params d = { error = optional_name d "message"; abort = flag d "abort" }

let path_key key =
  match Value.view key with Number number -> Index number | _ -> Name (Value.as_text key)

let check d =
  let d = fields d in
  let params = params d in
  match name d "check" with
  | "minLength" -> Check.min_length (number d "value") params
  | "maxLength" -> Check.max_length (number d "value") params
  | "length" -> Check.length (number d "value") params
  | "regex" ->
      let flags = Option.fold (optional d "flags") ~none:(Js.string "") ~some:Value.as_text in
      Check.regex (Value.regexp (text d "pattern") flags) params
  | "startsWith" -> Check.starts_with (text d "value") params
  | "endsWith" -> Check.ends_with (text d "value") params
  | "includes" -> Check.includes (text d "value") params
  | "trim" -> Check.overwrite (fun text -> text##trim)
  | "toLowerCase" -> Check.overwrite (fun text -> text##toLowerCase)
  | "gt" -> Check.greater_than (number d "value") false params
  | "gte" -> Check.greater_than (number d "value") true params
  | "lt" -> Check.less_than (number d "value") false params
  | "lte" -> Check.less_than (number d "value") true params
  | "multipleOf" -> Check.multiple_of (number d "value") params
  | "refine" ->
      let path = List.map path_key (items d "path") in
      Check.refine (Functions.refinement (name d "name")) path params
  | "superRefine" -> Check.super_refine (Functions.super_refinement (name d "name"))
  | check -> Functions.unknown "check" check

let entries d build =
  Names.of_list (List.map (fun key -> (key, build (Value.get d key))) (Array.to_list (Value.keys d)))

let rec schema definitions d =
  let d = fields d in
  let part key = schema definitions (required d key) in
  let list key = List.map (schema definitions) (items d key) in
  let checks = List.map check (items d "checks") in
  let params = params d in
  let coerce = flag d "coerce" in
  match name d "type" with
  | "string" -> Primitives.string ~coerce params checks
  | "number" -> Primitives.number ~coerce params checks
  | "boolean" -> Primitives.boolean ~coerce params checks
  | "int" -> Primitives.int params checks
  | "email" -> Primitives.email params checks
  | "url" -> Primitives.url params checks
  | "uuid" -> Primitives.uuid params checks
  | "null" -> Primitives.null params checks
  | "undefined" -> Primitives.undefined params checks
  | "any" | "unknown" -> Primitives.any checks
  | "never" -> Primitives.never params checks
  | "literal" ->
      Primitives.literal (List.filter_map Literals.read (items d "values")) params checks
  | "enum" -> Primitives.enum (List.map Value.as_text (items d "values")) params checks
  | "array" -> Containers.array (part "element") params checks
  | "tuple" ->
      let rest = Option.map (schema definitions) (optional d "rest") in
      Containers.tuple (Array.of_list (list "items")) rest params checks
  | "object" ->
      let catchall =
        match (optional d "catchall", optional_name d "mode") with
        | Some catchall, _ -> Some (schema definitions catchall)
        | None, Some "strict" -> Some (Primitives.never Schema.none [])
        | None, Some "loose" -> Some (Primitives.any [])
        | None, _ -> None
      in
      let shape = entries (fields (required d "shape")) (schema definitions) in
      Object_schema.make shape catchall params checks
  | "record" -> Record_schema.make (part "key") (part "value") params checks
  | "union" -> Union_schema.union (list "options") params checks
  | "discriminatedUnion" ->
      Union_schema.discriminated (text d "discriminator") (list "options") params checks
  | "intersection" -> Intersection_schema.make (part "left") (part "right") checks
  | "optional" -> Wrappers.optional (part "inner") checks
  | "nullable" -> Wrappers.nullable (part "inner") checks
  | "default" -> Wrappers.default (part "inner") (Value.get d (Js.string "value")) checks
  | "catch" ->
      let caught = Value.get d (Js.string "value") in
      Wrappers.catch (part "inner") (fun _ -> caught) checks
  | "transform" -> Wrappers.transform (Functions.transform (name d "name")) checks
  | "pipe" -> Wrappers.pipe (part "in") (part "out") checks
  | "ref" ->
      let name = name d "name" in
      Wrappers.lazy_ (fun () -> Hashtbl.find definitions name) checks
  | kind -> Functions.unknown "schema type" kind

let all description defs =
  let definitions = Hashtbl.create 8 in
  let define key =
    let definition = schema definitions (Value.get defs key) in
    Hashtbl.replace definitions (Js.to_string key) definition
  in
  Array.iter define (Value.keys defs);
  schema definitions description
