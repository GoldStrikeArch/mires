(* What differs between Melange and js_of_ocaml below the boundary. *)

external hypot : float -> float -> float = "hypot" [@@mel.scope "Math"]

(* A string is a JavaScript string here, so its characters are UTF-16 units. *)
let fold_utf16 f seed text = String.fold_left (fun seed unit -> f seed (Char.code unit)) seed text
