(* StructStore.js: finding and splitting the structs of a client. *)

open Js_of_ocaml
open Model

let end_of struct_ = struct_.id.clock + struct_.length

let state_vector (store : store) =
  let sv = Table.create () in
  Table.iter store (fun client structs -> Table.Client.set sv client (end_of (Vec.last structs)));
  sv

let get_state (store : store) client =
  match Table.Client.find store client with Absent -> 0 | Entry e -> end_of (Vec.last e.value)

let add_struct (store : store) struct_ =
  match Table.Client.find store struct_.id.client with
  | Absent -> Table.Client.set store struct_.id.client (Vec.singleton struct_)
  | Entry e ->
      if end_of (Vec.last e.value) <> struct_.id.clock then raise Value.Unexpected_case;
      Vec.push e.value struct_

(* Binary search with a pivot guess: the index of the struct that contains [clock]. *)
let find_index structs clock =
  let right = ref (Vec.length structs - 1) in
  let mid = Vec.get structs !right in
  if mid.id.clock = clock then !right
  else begin
    let left = ref 0 and found = ref (-1) in
    let index =
      ref (int_of_float (float_of_int clock /. float_of_int (end_of mid - 1) *. float_of_int !right))
    in
    while !found < 0 do
      if !left > !right then raise Value.Unexpected_case;
      let mid = Vec.get structs !index in
      let mid_clock = mid.id.clock in
      if mid_clock <= clock && clock < mid_clock + mid.length then found := !index
      else begin
        if mid_clock <= clock then left := !index + 1 else right := !index - 1;
        index := (!left + !right) / 2
      end
    done;
    !found
  end

(* The structs of a client that is known to have some. *)
let structs_of (store : store) client =
  match Table.Client.find store client with
  | Entry e -> e.value
  | Absent -> raise Value.Unexpected_case

let get_item store (id : id) =
  let structs = structs_of store id.client in
  Vec.get structs (find_index structs id.clock)

let replacement_character = Js.string "\xef\xbf\xbd"

(* Splits a content: it keeps the first [offset] units, the rest is returned. *)
let splice_content content offset =
  match content with
  | Deleted this ->
      let right = Deleted { len = this.len - offset } in
      this.len <- offset;
      right
  | Str this ->
      let right = this.str##slice_end offset and left = this.str##slice 0 offset in
      let first_char_code = Js.float_of_number (left##charCodeAt (offset - 1)) in
      if first_char_code >= 55296. && first_char_code <= 56319. then begin
        (* The split divides a surrogate pair (U+D800 to U+DBFF comes first): both halves become
           replacement characters. *)
        this.str <- (left##slice 0 (offset - 1))##concat replacement_character;
        Str { str = replacement_character##concat (right##slice_end 1) }
      end
      else begin
        this.str <- left;
        Str { str = right }
      end
  | Any this ->
      let right = Any { arr = Array.sub this.arr offset (Array.length this.arr - offset) } in
      this.arr <- Array.sub this.arr 0 offset;
      right
  | Type _ | Collected -> raise Value.Unexpected_case

(* Splits [left] after [diff] units and returns the new right half. *)
let split_item transaction left diff =
  let { client; clock } = left.id in
  let item =
    make_item
      { client; clock = clock + diff }
      left
      { client; clock = clock + diff - 1 }
      left.right left.right_origin left.parent left.parent_sub
      (splice_content left.content diff)
  in
  if is_deleted left then mark_deleted item;
  if is_kept left then set_keep item;
  if left.redone != no_id then
    item.redone <- { client = left.redone.client; clock = left.redone.clock + diff };
  (* do not set left.right_origin as it will lead to problems when syncing *)
  left.right <- item;
  if item.right != nil then item.right.left <- item
  else begin
    match item.parent_sub with
    | Some key when item.parent != no_type -> Table.Name.set item.parent.map key item
    | _ -> ()
  end;
  Vec.push transaction.merge_structs item;
  left.length <- diff;
  item

(* The struct that starts at [id]; an item that contains it is split. *)
let get_item_clean_start transaction (id : id) =
  let structs = structs_of transaction.in_doc.store id.client in
  let index = find_index structs id.clock in
  let struct_ = Vec.get structs index in
  if struct_.id.clock < id.clock && not (is_collected struct_) then begin
    let right = split_item transaction struct_ (id.clock - struct_.id.clock) in
    Vec.insert structs (index + 1) right;
    right
  end
  else struct_

(* The struct that ends with [id]; an item that contains it is split. *)
let get_item_clean_end transaction store (id : id) =
  let structs = structs_of store id.client in
  let index = find_index structs id.clock in
  let struct_ = Vec.get structs index in
  if id.clock <> end_of struct_ - 1 && not (is_collected struct_) then
    Vec.insert structs (index + 1) (split_item transaction struct_ (id.clock - struct_.id.clock + 1));
  struct_

let replace_struct store struct_ replacement =
  let structs = structs_of store struct_.id.client in
  Vec.set structs (find_index structs struct_.id.clock) replacement
