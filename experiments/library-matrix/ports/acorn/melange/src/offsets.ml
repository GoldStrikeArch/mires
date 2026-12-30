(* Offsets in the text are the UTF-16 offsets of the contract already. *)

type t = unit

let make (_ : string) = ()
let utf16 () offset = offset
