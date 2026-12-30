(* What [Array] lacks. *)

let is_empty array = Array.length array = 0

let filter keeps array =
  let kept = Dynarray.create () in
  Array.iter (fun item -> if keeps item then Dynarray.add_last kept item) array;
  Dynarray.to_array kept

let filter_map f array =
  let kept = Dynarray.create () in
  Array.iter (fun item -> Option.iter (Dynarray.add_last kept) (f item)) array;
  Dynarray.to_array kept

let last array = if is_empty array then None else Some array.(Array.length array - 1)

(* The part from [start] up to, but not including, [stop]. *)
let slice array start stop = Array.sub array start (max 0 (stop - start))
let from array start = slice array start (Array.length array)

let for_alli test array =
  let rec go i = i = Array.length array || (test i array.(i) && go (i + 1)) in
  go 0

let find_last_index test array =
  let rec go i = if i < 0 || test array.(i) then i else go (i - 1) in
  go (Array.length array - 1)
