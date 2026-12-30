(* What [Array] lacks. *)

let filter keeps array = Dynarray.to_array (Dynarray.filter keeps (Dynarray.of_array array))
let filter_map f array = Dynarray.to_array (Dynarray.filter_map f (Dynarray.of_array array))
let concat_map f array = Array.concat (Array.to_list (Array.map f array))
