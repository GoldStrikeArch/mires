(* A growable array. It is a plain array and a length. *)
type 'a t = { mutable data : 'a array; mutable length : int }

let create () = { data = [||]; length = 0 }
let of_array values = { data = values; length = Array.length values }
let to_array v = Array.sub v.data 0 v.length
let length v = v.length

(* Unchecked: every caller's index is bounded by [length]. *)
let get v i = Array.unsafe_get v.data i

let push v value =
  let capacity = Array.length v.data in
  if v.length = capacity then begin
    let data = Array.make (if capacity = 0 then 4 else capacity * 2) value in
    Array.blit v.data 0 data 0 v.length;
    v.data <- data
  end;
  Array.unsafe_set v.data v.length value;
  v.length <- v.length + 1

let insert v i value =
  push v value;
  Array.blit v.data i v.data (i + 1) (v.length - 1 - i);
  v.data.(i) <- value

let remove_at v i =
  Array.blit v.data (i + 1) v.data i (v.length - 1 - i);
  v.length <- v.length - 1

let iteri f v =
  for i = 0 to v.length - 1 do
    f i (get v i)
  done

let fold_left f init v =
  let result = ref init in
  iteri (fun _ value -> result := f !result value) v;
  !result

let find_opt f v =
  let rec go i =
    if i = v.length then None
    else
      let value = get v i in
      if f value then Some value else go (i + 1)
  in
  go 0

let stable_sort f v =
  let sorted = to_array v in
  Array.stable_sort f sorted;
  v.data <- sorted

let filter f values =
  let kept = create () in
  Array.iter (fun value -> if f value then push kept value) values;
  to_array kept
