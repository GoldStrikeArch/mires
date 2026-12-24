(* A growable array: what the original does with JS arrays. It is a plain array and a length.
   [get] and [set] are unchecked: every caller's index is bounded by [length]. *)

type 'a t = { mutable data : 'a array; mutable length : int }

let create () = { data = [||]; length = 0 }
let singleton x = { data = [| x |]; length = 1 }
let length v = v.length
let get v i = Array.unsafe_get v.data i
let set v i x = Array.unsafe_set v.data i x
let last v = get v (v.length - 1)

(* Makes room for one more element; [x] fills the new slots. *)
let reserve v x =
  let capacity = Array.length v.data in
  if v.length = capacity then begin
    let data = Array.make (if capacity = 0 then 4 else capacity * 2) x in
    Array.blit v.data 0 data 0 v.length;
    v.data <- data
  end

let push v x =
  reserve v x;
  Array.unsafe_set v.data v.length x;
  v.length <- v.length + 1

(* The callers pop only when the array has an element. *)
let pop v =
  let x = last v in
  v.length <- v.length - 1;
  x

(* [v.splice(index, 0, x)] *)
let insert v index x =
  reserve v x;
  Array.blit v.data index v.data (index + 1) (v.length - index);
  Array.unsafe_set v.data index x;
  v.length <- v.length + 1

(* [v.splice(index, count)] *)
let remove v index count =
  v.length <- v.length - count;
  Array.blit v.data (index + count) v.data index (v.length - index)

let truncate v length = v.length <- length
let to_array v = Array.sub v.data 0 v.length

(* [v.sort(compare)], which is stable as in JS *)
let sort v compare =
  let sorted = to_array v in
  Array.stable_sort compare sorted;
  v.data <- sorted
