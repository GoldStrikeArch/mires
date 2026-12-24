(* A growable array: what the original does with JS arrays. It is a plain array and a length.
   [get] is unchecked: every caller's index is bounded by [length]. *)

type 'a t = { mutable data : 'a array; mutable length : int }

let create () = { data = [||]; length = 0 }
let of_array data = { data; length = Array.length data }
let length v = v.length
let get v i = Array.unsafe_get v.data i

let push v x =
  let capacity = Array.length v.data in
  if v.length = capacity then begin
    let data = Array.make (if capacity = 0 then 4 else capacity * 2) x in
    Array.blit v.data 0 data 0 v.length;
    v.data <- data
  end;
  Array.unsafe_set v.data v.length x;
  v.length <- v.length + 1

let iter v f =
  for i = 0 to v.length - 1 do
    f (get v i)
  done

let exists v f =
  let rec go i = i < v.length && (f (get v i) || go (i + 1)) in
  go 0

let map v f = { data = Array.init v.length (fun i -> f (get v i)); length = v.length }

let filter v f =
  let result = create () in
  iter v (fun x -> if f x then push result x);
  result

let concat a b =
  { data = Array.append (Array.sub a.data 0 a.length) (Array.sub b.data 0 b.length); length = a.length + b.length }
