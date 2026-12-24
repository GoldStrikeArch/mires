(* A growable array: what the original does with JS arrays. OCaml's own Dynarray boxes its
   elements in some versions and checks every access; this one is a plain array and a length.
   [get] and [set] are unchecked: every caller's index is bounded by [length]. *)

type 'a t = { mutable data : 'a array; mutable length : int }

let create () = { data = [||]; length = 0 }
let length v = v.length
let is_empty v = v.length = 0
let get v i = Array.unsafe_get v.data i
let set v i x = Array.unsafe_set v.data i x

(* Makes room for [length] elements; [x] fills the new slots. *)
let reserve v length x =
  let capacity = Array.length v.data in
  if length > capacity then begin
    let data = Array.make (max length (max 4 (capacity * 2))) x in
    Array.blit v.data 0 data 0 v.length;
    v.data <- data
  end

let push v x =
  reserve v (v.length + 1) x;
  Array.unsafe_set v.data v.length x;
  v.length <- v.length + 1

(* [v.push(...tail)] *)
let append v tail =
  if tail.length > 0 then begin
    let length = v.length + tail.length in
    reserve v length (get tail 0);
    Array.blit tail.data 0 v.data v.length tail.length;
    v.length <- length
  end

let last v = get v (v.length - 1)

let pop v =
  let x = last v in
  v.length <- v.length - 1;
  x

(* [v.slice(start, start + length)] *)
let sub v start length = { data = Array.sub v.data start length; length }

let copy v = sub v 0 v.length

(* [v.splice(start)]: removes and returns the tail. *)
let split_off v start =
  let tail = sub v start (v.length - start) in
  v.length <- start;
  tail

(* [v.splice(index, 1)] *)
let remove v index =
  v.length <- v.length - 1;
  Array.blit v.data (index + 1) v.data index (v.length - index)

(* [v.indexOf(x)], by physical equality *)
let index_of v x =
  let i = ref 0 in
  while !i < v.length && get v !i != x do
    incr i
  done;
  if !i < v.length then !i else -1

(* [v.sort(compare)], which is stable as in JS *)
let sort v compare =
  let sorted = Array.sub v.data 0 v.length in
  Array.stable_sort
    (fun a b ->
      let order : float = compare a b in
      if order < 0. then -1 else if order > 0. then 1 else 0)
    sorted;
  v.data <- sorted
