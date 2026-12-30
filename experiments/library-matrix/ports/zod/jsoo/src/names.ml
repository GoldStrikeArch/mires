(* Ordered tables with the text of a key. *)

include Ordered.Make (struct
  type t = Value.text

  let equal = ( == )
  let hash (text : t) = Hashtbl.hash text
end)

let set_of_array names = of_list (List.map (fun name -> (name, ())) (Array.to_list names))
