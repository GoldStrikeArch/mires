(* Searches and the stable sort over arrays. *)
let find test values = Array.find_opt test values

let find_index test values =
  let rec search index =
    if index = Array.length values then -1 else if test values.(index) then index else search (index + 1)
  in
  search 0

let sort_descending score values =
  Array.stable_sort
    (fun a b ->
      let a = score a in
      Float.compare (score b) a)
    values
