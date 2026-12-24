(* Doc.js: a document and its root types. *)

open Model

let create client_id =
  {
    client_id;
    share = Table.create ();
    store = Table.create ();
    listeners = Table.create ();
    transaction = None;
    transaction_cleanups = Vec.create ();
    marker_timestamp = 0;
  }

let transact doc f = Transaction.transact doc None true f

let define doc name shared =
  Table.Name.set doc.share name shared;
  shared.doc <- Some doc;
  (match shared.kind with
  | Text -> ()
  | Map kind -> kind.prelim <- None
  | List _ -> transact doc (fun transaction -> Item.integrate_type shared transaction nil));
  shared

let get_text doc name = define doc name (make_text ())
let get_map doc name = define doc name (make_map ())
let get_list doc name = define doc name (make_list ())

(* Runs [f] in a transaction of the type's document. *)
let change shared f =
  match shared.doc with Some doc -> transact doc f | None -> raise Value.Unexpected_case

(* [content.getContent()[index]]; the values are in a map or an array. *)
let value_at content index =
  match content with
  | Any { arr } -> Plain (Array.unsafe_get arr index)
  | Type shared -> Shared shared
  | Str { str } -> Plain (String (str##charAt index))
  | Deleted _ | Collected -> Plain Undefined

(* Makes sure that an item starts [offset] units into [item]. *)
let split_at transaction item offset =
  ignore
    (Store.get_item_clean_start transaction { client = item.id.client; clock = item.id.clock + offset })
