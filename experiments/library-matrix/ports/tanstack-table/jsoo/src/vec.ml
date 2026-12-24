(* A growable array: what the original does with JS arrays. [get] and [set] are unchecked: every
   caller's index is bounded by [length]. *)

type 'a t = { mutable data : 'a array; mutable length : int }

let create () = { data = [||]; length = 0 }
let singleton x = { data = [| x |]; length = 1 }
let length v = v.length
let is_empty v = v.length = 0
let get v i = Array.unsafe_get v.data i
let set v i x = Array.unsafe_set v.data i x

let push v x =
  let length = v.length in
  if length = Array.length v.data then begin
    let data = Array.make (max 4 (length * 2)) x in
    Array.blit v.data 0 data 0 length;
    v.data <- data
  end;
  Array.unsafe_set v.data length x;
  v.length <- length + 1

(* [v.slice(start, stop)], where [stop] may lie past the end *)
let slice v start stop =
  let start = min start v.length in
  let length = min stop v.length - start in
  { data = Array.sub v.data start length; length }

let copy v = slice v 0 v.length

(* [v.sort(compare)], which is stable as in JS. *)
let sort v compare =
  if v.length < Array.length v.data then v.data <- Array.sub v.data 0 v.length;
  Array.stable_sort compare v.data

let iter v f =
  for i = 0 to v.length - 1 do
    f (get v i)
  done

let exists v test =
  let rec from i = i < v.length && (test (get v i) || from (i + 1)) in
  from 0

let to_array v = Array.sub v.data 0 v.length
