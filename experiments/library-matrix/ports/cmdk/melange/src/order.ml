(* JavaScript's searches and stable sort over arrays. *)
let find test values = Js.Array.find ~f:test values
let find_index test values = Js.Array.findIndex ~f:test values

external sort_in_place : 'a array -> ('a -> 'a -> float) -> 'a array = "sort" [@@mel.send]

let sort_descending score values =
  ignore
    (sort_in_place values (fun a b ->
         let a = score a in
         score b -. a))
