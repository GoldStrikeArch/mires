(* The hashes of the output, and the full results for [detail]. *)
open Js_of_ocaml
open Types

(* Integers have 32 bits here, so the product wraps as [Math.imul] does. *)
let mix hash word = (hash lxor word) * 16777619

let mix_text hash (text : text) =
  let unit index = int_of_float (Js.to_float (text##charCodeAt index)) in
  let length = text##.length in
  let hash = mix hash length in
  if length = 0 then hash
  else mix (mix (mix hash (unit 0)) (unit (length lsr 1))) (unit (length - 1))

(* A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits. *)
let mix_number hash number =
  let low = number -. (Float.floor (number /. 2147483648.0) *. 2147483648.0) in
  let whole = Float.floor low in
  mix (mix hash (int_of_float whole)) (int_of_float ((low -. whole) *. 1024.0))

let rec mix_value hash value =
  match Value.view value with
  | Undefined -> mix hash 1
  | Null -> mix hash 2
  | Boolean flag -> mix hash (if flag then 4 else 3)
  | Number number -> mix_number (mix hash 5) number
  | String text -> mix_text (mix hash 6) text
  | Function -> failwith "a function has no digest"
  | Array items ->
      let hash = ref (mix (mix hash 7) items##.length) in
      for index = 0 to items##.length - 1 do
        hash := mix_value !hash (Value.item items index)
      done;
      !hash
  | Object fields ->
      let keys = Value.keys fields in
      Array.fold_left
        (fun hash key -> mix_value (mix_text hash key) (Value.get fields key))
        (mix (mix hash 8) (Array.length keys))
        keys

let code = function
  | Invalid_type _ -> "invalid_type"
  | Invalid_value _ -> "invalid_value"
  | Too_big _ -> "too_big"
  | Too_small _ -> "too_small"
  | Invalid_format _ -> "invalid_format"
  | Not_multiple_of _ -> "not_multiple_of"
  | Unrecognized_keys _ -> "unrecognized_keys"
  | Invalid_key _ -> "invalid_key"
  | Invalid_union _ | No_matching_discriminator _ -> "invalid_union"
  | Custom -> "custom"

let mix_key hash = function
  | Index index -> mix hash (int_of_float index)
  | Name name -> mix_text hash name

let rec mix_issues hash issues =
  Array.fold_left mix_issue (mix hash (Array.length issues)) issues

and mix_issue hash ({ details; path; message } : zod_issue) =
  let hash = mix (mix_text hash (Js.string (code details))) (List.length path) in
  let hash = mix_text (List.fold_left mix_key hash path) (Value.js_string message) in
  match details with
  | Invalid_union errors -> List.fold_left mix_issues hash errors
  | Invalid_key issues -> mix_issues hash issues
  | _ -> hash

let key_value = function Index number -> Value.of_float number | Name name -> Value.of_text name
let list items ~f = Value.of_array (Js.array (Array.of_list (List.map f items)))
let texts = list ~f:Value.of_text

(* An issue with its fields in the order of libraries/zod/program.mjs. *)
let rec show ({ details; path; message } : zod_issue) =
  let shown = Value.new_object () in
  let set key = Value.set shown (Js.string key) in
  let set_text key text = set key (Value.of_string text) in
  let set_bound limit_key { origin; limit; inclusive; exact; note } =
    set_text "origin" origin;
    set limit_key (Value.of_float limit);
    set "inclusive" (Value.of_bool inclusive);
    if exact then set "exact" (Value.of_bool true);
    Option.iter (set_text "note") note
  in
  let set_format format key value =
    set_text "format" format;
    if Option.is_some value then set_text "origin" "string";
    Option.iter (fun text -> set key (Value.of_text text)) value
  in
  set_text "code" (code details);
  (match details with
  | Invalid_type { expected; received; format } ->
      set_text "expected" expected;
      Option.iter (fun text -> set "received" (Value.of_text text)) received;
      Option.iter (set_text "format") format
  | Invalid_value values -> set "values" (list ~f:Literals.value values)
  | Too_big bound -> set_bound "maximum" bound
  | Too_small bound -> set_bound "minimum" bound
  | Invalid_format (Named { format; pattern; _ }) -> set_format format "pattern" pattern
  | Invalid_format (Regex pattern) -> set_format "regex" "pattern" (Some pattern)
  | Invalid_format (Includes part) -> set_format "includes" "includes" (Some part)
  | Invalid_format (Starts_with prefix) -> set_format "starts_with" "prefix" (Some prefix)
  | Invalid_format (Ends_with suffix) -> set_format "ends_with" "suffix" (Some suffix)
  | Not_multiple_of divisor ->
      set_text "origin" "number";
      set "divisor" (Value.of_float divisor)
  | Unrecognized_keys keys -> set "keys" (texts keys)
  | Invalid_key issues ->
      set_text "origin" "record";
      set "issues" (show_all issues)
  | Invalid_union errors -> set "errors" (list ~f:show_all errors)
  | No_matching_discriminator { discriminator; options } ->
      set "discriminator" (Value.of_text discriminator);
      set "options" (list ~f:Literals.value options);
      set_text "note" "No matching discriminator";
      set "errors" (list ~f:show_all [])
  | Custom -> ());
  set "path" (list ~f:key_value path);
  set_text "message" message;
  Value.of_fields shown

and show_all issues = list ~f:show (Array.to_list issues)

let record entries =
  let fields = Value.new_object () in
  List.iter (fun (key, value) -> Value.set fields (Js.string key) value) entries;
  Value.of_fields fields

(* Zod's [flattenError]. *)
let flatten issues =
  let form_errors = new%js Js.array_empty in
  let field_errors = Value.new_object () in
  let messages : path_key list -> Value.t Js.js_array Js.t = function
    | [] -> form_errors
    | key :: _ -> (
        let name = Value.as_text (key_value key) in
        if not (Value.has_own field_errors name) then
          Value.set field_errors name (Value.of_array (new%js Js.array_empty));
        match Value.view (Value.get field_errors name) with
        | Array messages -> messages
        | _ -> assert false)
  in
  let add ({ path; message; _ } : zod_issue) =
    ignore ((messages path)##push (Value.of_string message))
  in
  Array.iter add issues;
  record [ ("formErrors", Value.of_array form_errors); ("fieldErrors", Value.of_fields field_errors) ]

let success value =
  record [ ("success", Value.of_bool true); ("data", value) ]

let failure issues =
  record [ ("success", Value.of_bool false); ("issues", show_all issues); ("flat", flatten issues) ]
