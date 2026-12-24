(* The hash map of the port, with string keys. OCaml's [Hashtbl] has no defined order, while a JS
   [Map] iterates in insertion order: here the entries are also linked in that order. A lookup
   returns the entry itself, so it allocates nothing. *)

type 'v entry =
  | Absent
  | Entry of {
      key : string;
      hash : int;
      mutable value : 'v;
      mutable chain : 'v entry;  (** the next entry in the same bucket *)
      mutable before : 'v entry;
      mutable after : 'v entry;
    }

type 'v t = {
  mutable size : int;
  mutable buckets : 'v entry array;  (** The length is a power of two. *)
  mutable first : 'v entry;
  mutable last : 'v entry;
}

let with_buckets count = { size = 0; buckets = Array.make count Absent; first = Absent; last = Absent }
let create () = with_buckets 4
let size table = table.size

let clear table =
  table.size <- 0;
  table.buckets <- Array.make 4 Absent;
  table.first <- Absent;
  table.last <- Absent

let slot buckets hash = hash land (Array.length buckets - 1)

let rec search entry hash key =
  match entry with
  | Entry e -> if e.hash = hash && String.equal e.key key then entry else search e.chain hash key
  | Absent -> Absent

let find table key =
  let hash = String.hash key in
  search (Array.unsafe_get table.buckets (slot table.buckets hash)) hash key

let mem table key = match find table key with Entry _ -> true | Absent -> false

let grow table =
  let buckets = Array.make (2 * Array.length table.buckets) Absent in
  let rec go = function
    | Entry e as entry ->
      let slot = slot buckets e.hash in
      e.chain <- Array.unsafe_get buckets slot;
      Array.unsafe_set buckets slot entry;
      go e.after
    | Absent -> ()
  in
  go table.first;
  table.buckets <- buckets

(* Adds a key that the table does not have. *)
let add table key hash value =
  if table.size >= Array.length table.buckets then grow table;
  let slot = slot table.buckets hash in
  let chain = Array.unsafe_get table.buckets slot in
  let entry = Entry { key; hash; value; chain; before = table.last; after = Absent } in
  Array.unsafe_set table.buckets slot entry;
  (match table.last with Entry last -> last.after <- entry | Absent -> table.first <- entry);
  table.last <- entry;
  table.size <- table.size + 1

let set table key value =
  let hash = String.hash key in
  match search (Array.unsafe_get table.buckets (slot table.buckets hash)) hash key with
  | Entry e -> e.value <- value
  | Absent -> add table key hash value

let remove table key =
  let hash = String.hash key in
  let slot = slot table.buckets hash in
  let rec unchain previous current =
    match current with
    | Absent -> ()
    | Entry e when e.hash = hash && String.equal e.key key ->
      (match previous with
      | Entry p -> p.chain <- e.chain
      | Absent -> Array.unsafe_set table.buckets slot e.chain);
      (match e.before with Entry b -> b.after <- e.after | Absent -> table.first <- e.after);
      (match e.after with Entry a -> a.before <- e.before | Absent -> table.last <- e.before);
      table.size <- table.size - 1
    | Entry e -> unchain current e.chain
  in
  unchain Absent (Array.unsafe_get table.buckets slot)

(* In insertion order. *)
let iter table f =
  let rec go = function
    | Entry e ->
      f e.value e.key;
      go e.after
    | Absent -> ()
  in
  go table.first

let iter_values table f =
  let rec go = function
    | Entry e ->
      f e.value;
      go e.after
    | Absent -> ()
  in
  go table.first

let copy table =
  let result = with_buckets (Array.length table.buckets) in
  let rec go = function
    | Entry e ->
      add result e.key e.hash e.value;
      go e.after
    | Absent -> ()
  in
  go table.first;
  result

let keys table =
  let keys = Vec.create () in
  iter table (fun _ key -> Vec.push keys key);
  keys
