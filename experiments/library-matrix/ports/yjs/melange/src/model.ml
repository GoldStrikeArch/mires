(* The records of a document. Upstream these are the classes ID, Item, GC, AbstractType and its
   subclasses, Doc, StructStore, DeleteSet, Transaction and YEvent. *)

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
  mutable origin : id option;
  mutable left : item option;
  mutable right : item option;
  mutable right_origin : id option;
  mutable parent : shared option;
  mutable parent_id : id option;
  mutable parent_sub : string option;
  mutable redone : id option;
  mutable content : content;
  mutable info : int;
}

and content =
  | Collected
  | Deleted of { mutable len : int }
  | Str of { mutable str : string }
  | Any of { mutable arr : Value.t Vec.t }
  | Type of shared

(* A text, map or array. *)
and shared = {
  mutable item : item option;
  mutable map : (string, item) Table.t;
  mutable start : item option;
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
  listeners : (string, listener Idset.t) Table.t;
  mutable transaction : transaction option;
  mutable transaction_cleanups : transaction Vec.t;
  mutable marker_timestamp : int;
}

(* Only [update] events carry an update and the origin of the transaction. *)
and listener = (Bytes_js.t option -> string option -> unit[@u])

(* [changed]: the changed types with the changed keys; [None] stands for the list. *)
and transaction = {
  in_doc : doc;
  delete_set : delete_set;
  before_state : (int, int) Table.t;
  mutable after_state : (int, int) Table.t;
  changed : (shared, string option Idset.t) Table.t;
  changed_parent_types : (shared, event Vec.t) Table.t;
  merge_structs : item Vec.t;
  from : string option;
  mutable local : bool;
}

and event = {
  target : shared;
  within : transaction;
  child_list_changed : bool;
  keys_changed : string option Idset.t;
}

(* The bits of [info]: 1 keep, 2 countable, 4 deleted, 8 marker. *)
let is_kept item = item.info land 1 > 0
let is_countable item = item.info land 2 > 0
let is_deleted item = item.info land 4 > 0
let is_marked item = item.info land 8 > 0
let is_collected item = item.content == Collected
let set_keep item = item.info <- item.info lor 1
let mark_deleted item = item.info <- item.info lor 4
let set_marker item marked = if is_marked item <> marked then item.info <- item.info lxor 8

let same_id a b =
  a == b
  || match (a, b) with Some a, Some b -> a.client = b.client && a.clock = b.clock | _ -> false

(* The id of the last unit; an item of length 1 shares its id. *)
let last_id item =
  if item.length = 1 then item.id
  else { client = item.id.client; clock = item.id.clock + item.length - 1 }

let content_length = function
  | Collected -> 0
  | Deleted { len } -> len
  | Str { str } -> String.length str
  | Any { arr } -> Vec.length arr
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
    parent_id = None;
    parent_sub;
    redone = None;
    content;
    info = (match content with Collected | Deleted _ -> 0 | Str _ | Any _ | Type _ -> 2);
  }

let make_collected id length =
  {
    id;
    length;
    origin = None;
    left = None;
    right = None;
    right_origin = None;
    parent = None;
    parent_id = None;
    parent_sub = None;
    redone = None;
    content = Collected;
    info = 4;
  }

let make_type kind markers =
  { item = None; map = Table.create (); start = None; doc = None; size = 0; markers; kind }

let make_text () = make_type Text (Some (Vec.create ()))
let make_map () = make_type (Map { prelim = Some (Table.create ()) }) None
let make_list () = make_type (List { prelim = Some (Vec.create ()) }) (Some (Vec.create ()))

let add_to_delete_set (ds : delete_set) client start len =
  Vec.push (Table.find_or_add ds client (fun [@u] () -> Vec.create ())) { start; len }

(* The state of a client before the transaction. *)
let state_before transaction client =
  match Table.find transaction.before_state client with Some clock -> clock | None -> 0

let add_changed_type transaction shared parent_sub =
  let changed =
    match shared.item with
    | None -> true
    | Some item -> item.id.clock < state_before transaction item.id.client && not (is_deleted item)
  in
  if changed then
    Idset.add (Table.find_or_add transaction.changed shared (fun [@u] () -> Idset.create ())) parent_sub
