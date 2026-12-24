(* The arrays of the trie nodes. JavaScript's arrays grow and shrink in place, as the original's
   nodes need; an OCaml array has a fixed length, so here [put], [drop_last] and [truncate] return
   a new array when the length changes. The melange port has the in-place version of this file. *)

let copy = Array.copy

(* [a.(i) <- x], where [i] may be past the end: the slots in between become [hole]. *)
let put a i x ~hole =
  let length = Array.length a in
  if i < length then begin
    Array.unsafe_set a i x;
    a
  end
  else begin
    let longer = Array.make (i + 1) hole in
    Array.blit a 0 longer 0 length;
    Array.unsafe_set longer i x;
    longer
  end

(* [put] on a copy of [a]. *)
let put_copy a i x ~hole = put (if i < Array.length a then copy a else a) i x ~hole

let truncate a length = if length < Array.length a then Array.sub a 0 length else a
let drop_last a = Array.sub a 0 (Array.length a - 1)

(* A growable array for the entries of array-map and collision nodes. *)
module Vec = struct
  type 'a t = { mutable data : 'a array; mutable length : int }

  let of_array data = { data; length = Array.length data }
  let length v = v.length
  let get v i = Array.unsafe_get v.data i
  let set v i x = Array.unsafe_set v.data i x
  let copy v = of_array (Array.sub v.data 0 v.length)

  let push v x =
    let length = v.length in
    if length = Array.length v.data then begin
      let data = Array.make (length + (length / 2) + 4) x in
      Array.blit v.data 0 data 0 length;
      v.data <- data
    end;
    Array.unsafe_set v.data length x;
    v.length <- length + 1

  let drop_last v = v.length <- v.length - 1
end
