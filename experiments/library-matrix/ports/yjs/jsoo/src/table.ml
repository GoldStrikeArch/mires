(* The hash map of the port. OCaml's [Hashtbl] has no defined order, while a JS [Map] iterates in
   insertion order: here the entries are also linked in that order. A lookup returns the entry
   itself, so it allocates nothing. *)

type ('k, 'v) entry =
  | Absent
  | Entry of {
      key : 'k;
      mutable value : 'v;
      mutable chain : ('k, 'v) entry;  (** the next entry in the same bucket *)
      mutable before : ('k, 'v) entry;
      mutable after : ('k, 'v) entry;
    }

type ('k, 'v) t = {
  mutable size : int;
  mutable buckets : ('k, 'v) entry array;
  mutable first : ('k, 'v) entry;
  mutable last : ('k, 'v) entry;
}

let create () = { size = 0; buckets = Array.make 4 Absent; first = Absent; last = Absent }
let size table = table.size

let clear table =
  if table.size > 0 then begin
    table.size <- 0;
    table.buckets <- Array.make 4 Absent;
    table.first <- Absent;
    table.last <- Absent
  end

(* In insertion order; entries that [f] adds are visited too. *)
let iter table f =
  let rec go = function
    | Entry e ->
        f e.key e.value;
        go e.after
    | Absent -> ()
  in
  go table.first

(* The first entry that satisfies [f], in insertion order. *)
let find_entry table f =
  let rec go = function
    | Entry e as entry -> if f e.key e.value then entry else go e.after
    | Absent -> Absent
  in
  go table.first

(* The keys in insertion order. *)
let keys table =
  let keys = Vec.create () in
  iter table (fun key _ -> Vec.push keys key);
  keys

module type Key = sig
  type t

  val hash : t -> int
  val equal : t -> t -> bool
end

(* The operations that need the hash of a key. *)
module Make (Key : Key) = struct
  (* The number of buckets is a power of two. *)
  let slot buckets key = Key.hash key land (Array.length buckets - 1)

  let find table key =
    let rec go = function
      | Entry e as entry -> if Key.equal e.key key then entry else go e.chain
      | Absent -> Absent
    in
    go (Array.unsafe_get table.buckets (slot table.buckets key))

  let mem table key = match find table key with Entry _ -> true | Absent -> false

  let grow table =
    let buckets = Array.make (2 * Array.length table.buckets) Absent in
    let rec go = function
      | Entry e as entry ->
          let slot = slot buckets e.key in
          e.chain <- Array.unsafe_get buckets slot;
          Array.unsafe_set buckets slot entry;
          go e.after
      | Absent -> ()
    in
    go table.first;
    table.buckets <- buckets

  (* Adds a key that the table does not have. *)
  let add table key value =
    if table.size >= 2 * Array.length table.buckets then grow table;
    let slot = slot table.buckets key in
    let chain = Array.unsafe_get table.buckets slot in
    let entry = Entry { key; value; chain; before = table.last; after = Absent } in
    Array.unsafe_set table.buckets slot entry;
    (match table.last with
    | Entry last -> last.after <- entry
    | Absent -> table.first <- entry);
    table.last <- entry;
    table.size <- table.size + 1

  let set table key value =
    match find table key with Entry e -> e.value <- value | Absent -> add table key value

  (* lib0's [map.setIfUndefined] *)
  let find_or_add table key create =
    match find table key with
    | Entry e -> e.value
    | Absent ->
        let value = create () in
        add table key value;
        value

  let remove table key =
    let slot = slot table.buckets key in
    let rec unchain previous current =
      match current with
      | Absent -> ()
      | Entry e when Key.equal e.key key ->
          (match previous with
          | Entry p -> p.chain <- e.chain
          | Absent -> Array.unsafe_set table.buckets slot e.chain);
          (match e.before with Entry b -> b.after <- e.after | Absent -> table.first <- e.after);
          (match e.after with Entry a -> a.before <- e.before | Absent -> table.last <- e.before);
          table.size <- table.size - 1
      | Entry e -> unchain current e.chain
    in
    unchain Absent (Array.unsafe_get table.buckets slot)
end

(* Keyed by client id. *)
module Client = Make (struct
  type t = int

  let hash client = client lxor (client lsr 7)
  let equal (a : int) b = a = b
end)

module Name = Make (struct
  type t = string

  let hash = String.hash
  let equal = String.equal
end)

(* Keyed by [parent_sub]. *)
module Sub = Make (struct
  type t = string option

  let hash = function Some name -> String.hash name | None -> 0

  let equal a b =
    match (a, b) with Some a, Some b -> String.equal a b | None, None -> true | _ -> false
end)

(* The clients of a table, highest first. *)
let clients_descending table =
  let clients = keys table in
  Vec.sort clients (fun a b -> b - a);
  clients
