(* A hash map with string keys in insertion order, where a key that is removed and added again moves
   to the end. It stands for the null-prototype objects of graphlib and dagre and for their [Map]s;
   none of their keys looks like an array index. OCaml's [Hashtbl] keeps no such order.

   The entries of a bucket form a chain, and all entries a doubly linked list in insertion order, so
   that a removal takes constant time. *)

type 'a entry =
  | Nil
  | Entry of {
      key : string;
      hash : int;
      mutable value : 'a;
      mutable chain : 'a entry;
      mutable before : 'a entry;
      mutable after : 'a entry;
    }

type 'a t = {
  mutable size : int;
  mutable buckets : 'a entry array;  (** The length is a power of two. *)
  mutable first : 'a entry;
  mutable last : 'a entry;
}

let create () = { size = 0; buckets = Array.make 4 Nil; first = Nil; last = Nil }
let bucket map hash = hash land (Array.length map.buckets - 1)

let rec search entry hash key =
  match entry with
  | Entry { key = k; hash = h; chain; _ } ->
    if h = hash && String.equal k key then entry else search chain hash key
  | Nil -> Nil

let find_entry map key =
  let hash = String.hash key in
  search (Array.unsafe_get map.buckets (bucket map hash)) hash key

let mem map key = match find_entry map key with Entry _ -> true | Nil -> false

(* The key is known to be present. *)
let find map key = match find_entry map key with Entry { value; _ } -> value | Nil -> raise Not_found
let find_opt map key = match find_entry map key with Entry { value; _ } -> Some value | Nil -> None

let find_or map key default =
  match find_entry map key with Entry { value; _ } -> value | Nil -> default

let grow map =
  map.buckets <- Array.make (2 * Array.length map.buckets) Nil;
  let entry = ref map.first in
  while
    match !entry with
    | Entry e ->
      let i = bucket map e.hash in
      e.chain <- Array.unsafe_get map.buckets i;
      Array.unsafe_set map.buckets i !entry;
      entry := e.after;
      true
    | Nil -> false
  do
    ()
  done

let set map key value =
  let hash = String.hash key in
  match search (Array.unsafe_get map.buckets (bucket map hash)) hash key with
  | Entry entry -> entry.value <- value
  | Nil ->
    if map.size >= Array.length map.buckets then grow map;
    let i = bucket map hash in
    let chain = Array.unsafe_get map.buckets i in
    let entry = Entry { key; hash; value; chain; before = map.last; after = Nil } in
    Array.unsafe_set map.buckets i entry;
    begin match map.last with Entry last -> last.after <- entry | Nil -> map.first <- entry
    end;
    map.last <- entry;
    map.size <- map.size + 1

let rec unchain previous entry =
  match previous with
  | Entry p -> (
    if p.chain != entry then unchain p.chain entry
    else match entry with Entry e -> p.chain <- e.chain | Nil -> ())
  | Nil -> ()

let remove map key =
  let hash = String.hash key in
  let i = bucket map hash in
  let head = Array.unsafe_get map.buckets i in
  let entry = search head hash key in
  match entry with
  | Entry { chain; before; after; _ } ->
    if head == entry then Array.unsafe_set map.buckets i chain else unchain head entry;
    begin match before with Entry b -> b.after <- after | Nil -> map.first <- after
    end;
    begin match after with Entry a -> a.before <- before | Nil -> map.last <- before
    end;
    map.size <- map.size - 1
  | Nil -> ()

let iter map f =
  let entry = ref map.first in
  while
    match !entry with
    | Entry { key; value; after; _ } ->
      f value key;
      entry := after;
      true
    | Nil -> false
  do
    ()
  done

let keys map =
  match map.first with
  | Nil -> Vec.create ()
  | Entry { key; _ } ->
    let data = Array.make map.size key in
    let i = ref 0 in
    iter map (fun _ key ->
        Array.unsafe_set data !i key;
        incr i);
    Vec.of_array data

let values map =
  match map.first with
  | Nil -> Vec.create ()
  | Entry { value; _ } ->
    let data = Array.make map.size value in
    let i = ref 0 in
    iter map (fun value _ ->
        Array.unsafe_set data !i value;
        incr i);
    Vec.of_array data

(* [mapValues] of util.ts. *)
let map source f =
  let result = create () in
  iter source (fun value key -> set result key (f value));
  result
