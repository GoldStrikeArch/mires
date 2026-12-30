(* The hashes of the output, and the full results for [detail]. *)
open Types

let mix hash word = Js.Math.imul (hash lxor word) 16777619

let mix_text hash text =
  let unit index = Char.code (String.unsafe_get text index) in
  let length = String.length text in
  let hash = mix hash length in
  if length = 0 then hash
  else mix (mix (mix hash (unit 0)) (unit (length lsr 1))) (unit (length - 1))

(* A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits. *)
let mix_number hash number =
  let low = number -. (Js.Math.floor_float (number /. 2147483648.0) *. 2147483648.0) in
  let whole = Js.Math.floor_float low in
  mix (mix hash (int_of_float whole)) (int_of_float ((low -. whole) *. 1024.0))

let rec mix_value hash value =
  match Value.view value with
  | Undefined -> mix hash 1
  | Null -> mix hash 2
  | Boolean flag -> mix hash (if flag then 4 else 3)
  | Number number -> mix_number (mix hash 5) number
  | String text -> mix_text (mix hash 6) text
  | Function -> failwith "a function has no digest"
  | Array items -> Array.fold_left mix_value (mix (mix hash 7) (Array.length items)) items
  | Object fields ->
      let keys = Js.Dict.keys fields in
      Array.fold_left
        (fun hash key -> mix_value (mix_text hash key) (Js.Dict.unsafeGet fields key))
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
  let hash = mix (mix_text hash (code details)) (Array.length path) in
  let hash = mix_text (Array.fold_left mix_key hash path) message in
  match details with
  | Invalid_union errors -> Array.fold_left mix_issues hash errors
  | Invalid_key issues -> mix_issues hash issues
  | _ -> hash

let key_value = function Index number -> Value.of_float number | Name name -> Value.of_string name
let list items ~f = Value.of_array (Js.Array.map ~f items)
let texts = list ~f:Value.of_string

(* An issue with its fields in the order of libraries/zod/program.mjs. *)
let rec show ({ details; path; message } : zod_issue) =
  let shown = Js.Dict.empty () in
  let set = Js.Dict.set shown in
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
    Option.iter (set_text key) value
  in
  set_text "code" (code details);
  (match details with
  | Invalid_type { expected; received; format } ->
      set_text "expected" expected;
      Option.iter (set_text "received") received;
      Option.iter (set_text "format") format
  | Invalid_value values -> set "values" (Value.of_array values)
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
      set "issues" (list ~f:show issues)
  | Invalid_union errors -> set "errors" (list ~f:(list ~f:show) errors)
  | No_matching_discriminator { discriminator; options } ->
      set_text "discriminator" discriminator;
      set "options" (Value.of_array options);
      set_text "note" "No matching discriminator";
      set "errors" (Value.of_array [||])
  | Custom -> ());
  set "path" (list ~f:key_value path);
  set_text "message" message;
  Value.of_dict shown

(* Zod's [flattenError]. *)
let flatten issues =
  let form_errors = [||] in
  let field_errors = Value.new_object () in
  let messages = function
    | [||] -> form_errors
    | path ->
        let name = Value.as_text (key_value path.(0)) in
        if not (Value.has_own field_errors name) then
          Js.Dict.set field_errors name (Value.of_array [||]);
        Value.to_array (Js.Dict.unsafeGet field_errors name)
  in
  Js.Array.forEach issues ~f:(fun ({ path; message; _ } : zod_issue) ->
      ignore (Js.Array.push ~value:(Value.of_string message) (messages path)));
  Value.of_dict
    (Js.Dict.fromList
       [ ("formErrors", Value.of_array form_errors); ("fieldErrors", Value.of_dict field_errors) ])

let success value =
  Value.of_dict (Js.Dict.fromList [ ("success", Value.of_bool true); ("data", value) ])

let failure issues =
  Value.of_dict
    (Js.Dict.fromList
       [ ("success", Value.of_bool false); ("issues", list ~f:show issues); ("flat", flatten issues) ])
