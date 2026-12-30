(* Maps with string and with integer keys. *)
module Names = Hashtbl.Make (String)
module Units = Hashtbl.Make (Int)
