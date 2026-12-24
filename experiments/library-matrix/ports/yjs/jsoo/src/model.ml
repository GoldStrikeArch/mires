(* The records of a document. Upstream these are the classes ID, Item, GC, AbstractType and its
   subclasses, Doc, StructStore, DeleteSet, Transaction and YEvent.

   js_of_ocaml allocates a block for every [Some], so the links between items, types and ids are
   not options: [nil], [no_type] and [no_id] stand for upstream's null, compared by [==]. *)

type id = { client : int; mutable clock : int }
type delete_item = { start : int; len : int }

(* The deleted clock ranges of each client. *)
type delete_set = (int, delete_item Vec.t) Table.t

(* A struct of the store. A garbage-collected one (upstream's [GC]) has the content [Collected]:
   its id and length count, the rest is unused. [parent_id] is the parent of a decoded item until
   [Item.get_missing] has found the type. *)
type item = {
  id : id;
  mutable length : int;
  mutable origin : id;
  mutable left : item;
  mutable right : item;
  mutable right_origin : id;
  mutable parent : shared;
  mutable parent_id : id;
  mutable parent_sub : string option;
  mutable redone : id;
  mutable content : content;
  mutable info : int;
}

and content =
  | Collected
  | Deleted of { mutable len : int }
  | Str of { mutable str : Value.text }
  | Any of { mutable arr : Value.t array }
  | Type of shared

(* A text, map or array. *)
and shared = {
  mutable item : item;
  mutable map : (string, item) Table.t;
  mutable start : item;
  mutable doc : doc option;
  mutable size : int;
  markers : marker Vec.t option;
  kind : kind;
}

(* [prelim] holds what was put into a map or an array before it was part of a document. *)
and kind =
  | Text
  | Map of { mutable prelim : (string, value) Table.t option }
  | List of { mutable prelim : value Vec.t option }

(* A value of a map or an array: plain data or another shared type. *)
and value = Plain of Value.t | Shared of shared

(* A search marker: the item that starts at [index]. *)
and marker = { mutable p : item; mutable index : int; mutable timestamp : int }

(* The structs of each client, ordered by clock. *)
and store = (int, item Vec.t) Table.t

(* [marker_timestamp] orders the uses of the search markers. It is global upstream; only markers
   of one type are compared, so a counter per document gives the same order. *)
and doc = {
  client_id : int;
  share : (string, shared) Table.t;
  store : store;
  listeners : (string, listener Vec.t) Table.t;
  mutable transaction : transaction option;
  mutable transaction_cleanups : transaction Vec.t;
  mutable marker_timestamp : int;
}

(* Only [update] events carry an update and the origin of the transaction. *)
and listener = Byte_array.t option -> string option -> unit

(* The changed keys of a type; [None] stands for the list. *)
and subs = (string option, unit) Table.t

and transaction = {
  in_doc : doc;
  delete_set : delete_set;
  before_state : (int, int) Table.t;
  mutable after_state : (int, int) Table.t;
  changed : (shared, subs) Table.t;
  changed_parent_types : (shared, event Vec.t) Table.t;
  merge_structs : item Vec.t;
  from : string option;
  mutable local : bool;
}

and event = {
  target : shared;
  within : transaction;
  child_list_changed : bool;
  keys_changed : subs;
}

let no_id = { client = -1; clock = -1 }

let rec nil =
  {
    id = no_id;
    length = 0;
    origin = no_id;
    left = nil;
    right = nil;
    right_origin = no_id;
    parent = no_type;
    parent_id = no_id;
    parent_sub = None;
    redone = no_id;
    content = Collected;
    info = 0;
  }

and no_type =
  {
    item = nil;
    map = { Table.size = 0; buckets = [||]; first = Table.Absent; last = Table.Absent };
    start = nil;
    doc = None;
    size = 0;
    markers = None;
    kind = Text;
  }

(* Items and types are compared by identity. An item hashes its id, and a type the id of the item
   that holds it; the few root types have none and share a bucket. *)
let hash_item item = (item.id.client * 31) + item.id.clock

module Item_set = Table.Make (struct
  type t = item

  let hash = hash_item
  let equal a b = a == b
end)

module By_type = Table.Make (struct
  type t = shared

  let hash shared = hash_item shared.item
  let equal a b = a == b
end)

(* The bits of [info]: 1 keep, 2 countable, 4 deleted, 8 marker. *)
let is_kept item = item.info land 1 > 0
let is_countable item = item.info land 2 > 0
let is_deleted item = item.info land 4 > 0
let is_marked item = item.info land 8 > 0
let is_collected item = match item.content with Collected -> true | _ -> false
let set_keep item = item.info <- item.info lor 1
let mark_deleted item = item.info <- item.info lor 4
let set_marker item marked = if is_marked item <> marked then item.info <- item.info lxor 8

(* No struct has the client id of [no_id]. *)
let same_id a b = a == b || (a.client = b.client && a.clock = b.clock)

(* The id of the last unit; an item of length 1 shares its id. *)
let last_id item =
  if item.length = 1 then item.id
  else { client = item.id.client; clock = item.id.clock + item.length - 1 }

let content_length = function
  | Collected -> 0
  | Deleted { len } -> len
  | Str { str } -> str##.length
  | Any { arr } -> Array.length arr
  | Type _ -> 1

let make_item id left origin right right_origin parent parent_sub content =
  {
    id;
    length = content_length content;
    origin;
    left;
    right;
    right_origin;
    parent;
    parent_id = no_id;
    parent_sub;
    redone = no_id;
    content;
    info = (match content with Collected | Deleted _ -> 0 | Str _ | Any _ | Type _ -> 2);
  }

let make_collected id length =
  {
    id;
    length;
    origin = no_id;
    left = nil;
    right = nil;
    right_origin = no_id;
    parent = no_type;
    parent_id = no_id;
    parent_sub = None;
    redone = no_id;
    content = Collected;
    info = 4;
  }

let make_type kind markers =
  { item = nil; map = Table.create (); start = nil; doc = None; size = 0; markers; kind }

let make_text () = make_type Text (Some (Vec.create ()))
let make_map () = make_type (Map { prelim = Some (Table.create ()) }) None
let make_list () = make_type (List { prelim = Some (Vec.create ()) }) (Some (Vec.create ()))

let add_to_delete_set (ds : delete_set) client start len =
  Vec.push (Table.Client.find_or_add ds client Vec.create) { start; len }

(* The state of a client before the transaction. *)
let state_before transaction client =
  match Table.Client.find transaction.before_state client with Entry e -> e.value | Absent -> 0

let add_changed_type transaction shared parent_sub =
  let item = shared.item in
  if
    item == nil
    || (item.id.clock < state_before transaction item.id.client && not (is_deleted item))
  then Table.Sub.set (By_type.find_or_add transaction.changed shared Table.create) parent_sub ()
