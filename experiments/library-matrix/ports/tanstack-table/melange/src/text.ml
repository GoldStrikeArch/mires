(* The string functions of JavaScript that the original calls. An OCaml string is a JS string at
   run time. *)

let code_at text index = Char.code (String.unsafe_get text index)

external lowercase : string -> string = "toLowerCase" [@@mel.send]
external includes : string -> string -> bool = "includes" [@@mel.send]
external starts_with : string -> string -> bool = "startsWith" [@@mel.send]

(* [String(number)] *)
external of_float : float -> string = "toString" [@@mel.send]

(* [parseFloat], [nan] without a number *)
external to_float : string -> float = "parseFloat"
