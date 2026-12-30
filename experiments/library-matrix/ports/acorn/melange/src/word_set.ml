(* The word lists that acorn tests with regular expressions, as sets. *)

include Set.Make (String)

let of_text text = of_list (String.split_on_char ' ' text)
