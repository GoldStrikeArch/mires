(* The operations that their input makes impossible. Any other exception is a bug. *)

exception Range_error of Text.t

(* The content of a replacement does not fit. A step reports it as a failure instead. *)
exception Replace_error of Text.t

(* An attribute value of the wrong type. *)
exception Validation_error of Text.t

(* A step that a transform had to apply has failed. *)
exception Transform_error of Text.t

let range format = Printf.ksprintf (fun message -> raise (Range_error (Text.of_string message))) format
let replace format = Printf.ksprintf (fun message -> raise (Replace_error (Text.of_string message))) format

let validation format =
  Printf.ksprintf (fun message -> raise (Validation_error (Text.of_string message))) format
