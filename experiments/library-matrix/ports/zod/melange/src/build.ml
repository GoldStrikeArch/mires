(* Builds the described schema with the combinators, as libraries/zod/program.mjs does. *)
open Types

let optional d key = Js.Dict.get d key

let required d key =
  match optional d key with
  | Some value -> value
  | None -> failwith {j|the description has no $key|j}

let fields value =
  match Value.view value with
  | Object fields -> fields
  | _ -> failwith "a description is an object"

let items d key =
  match Option.map Value.view (optional d key) with Some (Array items) -> items | _ -> [||]

let text d key = Value.to_string (required d key)
let number d key = Value.to_float (required d key)
let optional_text d key = Option.map Value.to_string (optional d key)
let flag d key = match optional d key with Some flag -> Value.as_boolean flag | None -> false
let params d = { error = optional_text d "message"; abort = flag d "abort" }

let path_key key =
  match Value.view key with Number number -> Index number | _ -> Name (Value.as_text key)

let check d =
  let d = fields d in
  let params = params d in
  match text d "check" with
  | "minLength" -> Check.min_length (number d "value") params
  | "maxLength" -> Check.max_length (number d "value") params
  | "length" -> Check.length (number d "value") params
  | "regex" -> Check.regex (Value.regexp (text d "pattern") ?flags:(optional_text d "flags") ()) params
  | "startsWith" -> Check.starts_with (text d "value") params
  | "endsWith" -> Check.ends_with (text d "value") params
  | "includes" -> Check.includes (text d "value") params
  | "trim" -> Check.overwrite Js.String.trim
  | "toLowerCase" -> Check.overwrite Js.String.toLowerCase
  | "gt" -> Check.greater_than (number d "value") false params
  | "gte" -> Check.greater_than (number d "value") true params
  | "lt" -> Check.less_than (number d "value") false params
  | "lte" -> Check.less_than (number d "value") true params
  | "multipleOf" -> Check.multiple_of (number d "value") params
  | "refine" ->
      let path = Js.Array.map ~f:path_key (items d "path") in
      Check.refine (Functions.refinement (text d "name")) path params
  | "superRefine" -> Check.super_refine (Functions.super_refinement (text d "name"))
  | check -> Functions.unknown "check" check

let rec schema definitions d =
  let d = fields d in
  let part key = schema definitions (required d key) in
  let list key = Js.Array.map ~f:(schema definitions) (items d key) in
  let checks = Js.Array.map ~f:check (items d "checks") in
  let params = params d in
  let coerce = flag d "coerce" in
  match text d "type" with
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
  | "literal" -> Primitives.literal (items d "values") params checks
  | "enum" -> Primitives.enum (Js.Array.map ~f:Value.to_string (items d "values")) params checks
  | "array" -> Containers.array (part "element") params checks
  | "tuple" ->
      let rest = Option.map (schema definitions) (optional d "rest") in
      Containers.tuple (list "items") rest params checks
  | "object" ->
      let catchall =
        match (optional d "catchall", optional_text d "mode") with
        | Some catchall, _ -> Some (schema definitions catchall)
        | None, Some "strict" -> Some (Primitives.never Schema.none [||])
        | None, Some "loose" -> Some (Primitives.any [||])
        | None, _ -> None
      in
      let field (key, d) = (key, schema definitions d) in
      let shape = Js.Dict.entries (fields (required d "shape")) in
      Object_schema.make (Js.Dict.fromArray (Js.Array.map ~f:field shape)) catchall params checks
  | "record" -> Record_schema.make (part "key") (part "value") params checks
  | "union" -> Union_schema.union (list "options") params checks
  | "discriminatedUnion" ->
      Union_schema.discriminated (text d "discriminator") (list "options") params checks
  | "intersection" -> Intersection_schema.make (part "left") (part "right") checks
  | "optional" -> Wrappers.optional (part "inner") checks
  | "nullable" -> Wrappers.nullable (part "inner") checks
  | "default" -> Wrappers.default (part "inner") (Js.Dict.unsafeGet d "value") checks
  | "catch" ->
      let caught = Js.Dict.unsafeGet d "value" in
      Wrappers.catch (part "inner") (fun _ -> caught) checks
  | "transform" -> Wrappers.transform (Functions.transform (text d "name")) checks
  | "pipe" -> Wrappers.pipe (part "in") (part "out") checks
  | "ref" ->
      let name = text d "name" in
      Wrappers.lazy_ (fun () -> required definitions name) checks
  | kind -> Functions.unknown "schema type" kind

let all description defs =
  let definitions = Js.Dict.empty () in
  Array.iter (fun (name, d) -> Js.Dict.set definitions name (schema definitions d)) (Js.Dict.entries defs);
  schema definitions description
