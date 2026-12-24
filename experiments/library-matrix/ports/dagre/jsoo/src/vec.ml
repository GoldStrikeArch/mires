(* A growable array: what the original does with JS arrays. OCaml's own Dynarray boxes its
   elements in some versions and checks every access; this one is a plain array and a length.
   [get] and [set] are unchecked: every caller's index is bounded by [length]. *)

type 'a t = { mutable data : 'a array; mutable length : int }

let create () = { data = [||]; length = 0 }
let of_array data = { data; length = Array.length data }
let singleton x = { data = [| x |]; length = 1 }
let length v = v.length
let is_empty v = v.length = 0
let get v i = Array.unsafe_get v.data i
let set v i x = Array.unsafe_set v.data i x
let last v = get v (v.length - 1)

(* Makes room for [length] elements; [x] fills the new slots. *)
let reserve v length x =
  let capacity = Array.length v.data in
  if length > capacity then begin
    let data = Array.make (max length (max 4 (capacity * 2))) x in
    Array.blit v.data 0 data 0 v.length;
    v.data <- data
  end

let push v x =
  let length = v.length in
  if length = Array.length v.data then reserve v (length + 1) x;
  Array.unsafe_set v.data length x;
  v.length <- length + 1

(* [v[i] = x], where [i] may lie past the end; [hole] fills the skipped elements. *)
let put v i x ~hole =
  if i >= v.length then begin
    reserve v (i + 1) hole;
    Array.fill v.data v.length (i - v.length) hole;
    v.length <- i + 1
  end;
  Array.unsafe_set v.data i x

let pop v =
  let x = last v in
  v.length <- v.length - 1;
  x

(* [v.slice(start, stop)], which is also the copy *)
let slice v start stop = of_array (Array.sub v.data start (stop - start))
let copy v = slice v 0 v.length

let concat a b =
  if a.length = 0 then copy b
  else begin
    let data = Array.make (a.length + b.length) (get a 0) in
    Array.blit a.data 0 data 0 a.length;
    Array.blit b.data 0 data a.length b.length;
    of_array data
  end

(* [v.splice(i, 0, x)] and [v.splice(i, 1)] *)
let insert v i x =
  let length = v.length in
  reserve v (length + 1) x;
  Array.blit v.data i v.data (i + 1) (length - i);
  Array.unsafe_set v.data i x;
  v.length <- length + 1

let remove v i =
  v.length <- v.length - 1;
  Array.blit v.data (i + 1) v.data i (v.length - i)

let unshift v x = insert v 0 x

let reverse v =
  let last = v.length - 1 in
  for i = 0 to (v.length / 2) - 1 do
    let x = get v i in
    set v i (get v (last - i));
    set v (last - i) x
  done

let rev_copy v =
  let v = copy v in
  reverse v;
  v

(* [v.sort(compare)], which is stable as in JS *)
let sort v compare =
  if v.length > 1 then begin
    let sorted = Array.sub v.data 0 v.length in
    Array.stable_sort compare sorted;
    v.data <- sorted
  end

let iter v f =
  for i = 0 to v.length - 1 do
    f (get v i)
  done

let iteri v f =
  for i = 0 to v.length - 1 do
    f (get v i) i
  done

let map v f =
  let length = v.length in
  if length = 0 then create ()
  else begin
    let data = Array.make length (f (get v 0)) in
    for i = 1 to length - 1 do
      Array.unsafe_set data i (f (get v i))
    done;
    { data; length }
  end

let filter v test =
  let result = create () in
  iter v (fun x -> if test x then push result x);
  result

let find_index v test =
  let i = ref 0 in
  while !i < v.length && not (test (get v !i)) do
    incr i
  done;
  if !i < v.length then !i else -1

let find v test =
  let i = find_index v test in
  if i < 0 then None else Some (get v i)

let index_of v x = find_index v (fun y -> String.equal x y)

let append v tail = iter tail (fun x -> push v x)

let flat_map v f =
  let result = create () in
  iter v (fun x -> append result (f x));
  result

let flatten v = flat_map v (fun x -> x)

(* [range(start, limit, step)] of util.ts. *)
let range start limit step =
  let v = create () in
  let i = ref start in
  while if step < 0 then limit < !i else !i < limit do
    push v !i;
    i := !i + step
  done;
  v

let init n f = map (range 0 n 1) f
