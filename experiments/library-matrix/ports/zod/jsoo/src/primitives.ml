(* Schemas without parts. *)
open Js_of_ocaml
open Types

(* An object without a primitive value makes [convert] throw, and stays as it is. *)
let coerce_with convert (payload : payload) =
  match convert payload.value with
  | value -> payload.value <- value
  | exception Js_error.Exn _ -> ()

let string ?(coerce = false) params checks =
  Schema.make ~params ~checks (fun payload _ ->
      if coerce then coerce_with (fun value -> Value.of_text (Value.as_text value)) payload;
      match Value.view payload.value with
      | String _ -> payload
      | _ -> Issue.invalid_type payload "string" params)

let number ?(coerce = false) params checks =
  Schema.make ~params ~checks (fun payload _ ->
      if coerce then coerce_with (fun value -> Value.of_float (Value.as_number value)) payload;
      let fail received =
        let details = Invalid_type { expected = "number"; received; format = None } in
        Issue.fail payload (Issue.make details payload.value ~inst:params)
      in
      match Value.view payload.value with
      | Number number when Float.is_finite number -> payload
      | Number number -> fail (Some (Value.number_text number))
      | _ -> fail None)

let boolean ?(coerce = false) params checks =
  Schema.make ~params ~checks (fun payload _ ->
      if coerce then payload.value <- Value.of_bool (Value.as_boolean payload.value);
      match Value.view payload.value with
      | Boolean _ -> payload
      | _ -> Issue.invalid_type payload "boolean" params)

(* A format is a schema and a check at once: its own check runs before the others. *)
let int params checks = number params (Check.safe_integer params :: checks)

let email params checks =
  let pattern =
    Value.regexp
      (Js.string {|^(?:[A-Za-z0-9_'+\-]+\.)*[A-Za-z0-9_'+\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$|})
      (Js.string "")
  in
  string params (Check.format "email" "email address" pattern params :: checks)

let uuid params checks =
  let pattern =
    Value.regexp
      (Js.string {|^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$|})
      (Js.string "")
  in
  string params (Check.format "uuid" "UUID" pattern params :: checks)

let url params checks = string params (Check.url params :: checks)

let exactly literal name params checks =
  let expected = Literals.value literal in
  let values = Lazy_prop.known (Some (Literals.set_of_list [ literal ])) in
  Schema.make ~params ~checks ~values (fun payload _ ->
      if payload.value == expected then payload else Issue.invalid_type payload name params)

let null params checks = exactly Null "null" params checks
let undefined params checks = exactly Undefined "undefined" params checks

(* Both [any] and [unknown]. *)
let any checks = Schema.make ~checks (fun payload _ -> payload)

let never params checks =
  Schema.make ~params ~checks ~parts:Never (fun payload _ ->
      Issue.invalid_type payload "never" params)

let literal values params checks =
  let set = Literals.set_of_list values in
  Schema.make ~params ~checks ~values:(Lazy_prop.known (Some set)) (fun payload _ ->
      let accepted = Option.fold (Literals.read payload.value) ~none:false ~some:(Literals.mem set) in
      if accepted then payload
      else Issue.fail payload (Issue.make (Invalid_value values) payload.value ~inst:params))

(* [z.enum] makes an object from the list, whose order puts integer names first. *)
let enum names params checks =
  let entries = Value.new_object () in
  List.iter (fun name -> Value.set entries name (Value.of_text name)) names;
  let text name : Literals.literal = Text name in
  literal (List.map text (Array.to_list (Value.keys entries))) params checks
