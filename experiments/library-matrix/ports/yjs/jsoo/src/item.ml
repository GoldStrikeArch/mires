(* Item.js, GC.js and the contents: what happens to a struct once it is in a document. *)

open Model

(* Whether the struct with [id] is in the store, or comes earlier from the same client. *)
let is_known store (id : id) client =
  id == no_id || id.client = client || id.clock < Store.get_state store id.client

(* The client whose structs must be integrated first, as an id of it. When there is none, the
   result is [no_id] and the ids of the item are resolved to its neighbours and its parent. *)
let get_missing this transaction store =
  let client = this.id.client in
  if is_collected this then no_id
  else if not (is_known store this.origin client) then this.origin
  else if not (is_known store this.right_origin client) then this.right_origin
  else if not (is_known store this.parent_id client) then this.parent_id
  else begin
    if this.origin != no_id then begin
      this.left <- Store.get_item_clean_end transaction store this.origin;
      this.origin <- last_id this.left
    end;
    if this.right_origin != no_id then begin
      this.right <- Store.get_item_clean_start transaction this.right_origin;
      this.right_origin <- this.right.id
    end;
    if (this.left != nil && is_collected this.left) || (this.right != nil && is_collected this.right)
    then this.parent <- no_type
    else if this.parent_id != no_id then
      this.parent <-
        (match (Store.get_item store this.parent_id).content with
        | Type shared -> shared
        | _ -> no_type)
    else if this.parent == no_type then begin
      let neighbour = if this.left != nil then this.left else this.right in
      if neighbour != nil then begin
        this.parent <- neighbour.parent;
        this.parent_sub <- neighbour.parent_sub
      end
    end;
    this.parent_id <- no_id;
    no_id
  end

let in_list item = match item.parent_sub with None -> true | Some _ -> false

(* js_of_ocaml turns mutually recursive tail calls into trampolines; the [()] after the calls in
   these functions makes them plain calls. *)
let rec delete this transaction =
  if not (is_deleted this) then begin
    let parent = this.parent in
    if parent == no_type then raise Value.Unexpected_case;
    if is_countable this && in_list this then parent.size <- parent.size - this.length;
    mark_deleted this;
    add_to_delete_set transaction.delete_set this.id.client this.id.clock this.length;
    add_changed_type transaction parent this.parent_sub;
    match this.content with
    | Type shared ->
        delete_type shared transaction;
        ()
    | _ -> ()
  end

and delete_type shared transaction =
  let item = ref shared.start in
  while !item != nil do
    delete_child !item transaction;
    item := !item.right
  done;
  Table.iter shared.map (fun _ child -> delete_child child transaction);
  By_type.remove transaction.changed shared

and delete_child child transaction =
  if not (is_deleted child) then begin
    delete child transaction;
    ()
  end
  else if child.id.clock < state_before transaction child.id.client then
    (* This will be gc'd later. It is not in the delete set, so merging it is noted here. *)
    Vec.push transaction.merge_structs child

let rec gc this store parent_gcd =
  if not (is_deleted this) then raise Value.Unexpected_case;
  (match this.content with
  | Type shared ->
      let item = ref shared.start in
      while !item != nil do
        gc !item store true;
        item := !item.right
      done;
      shared.start <- nil;
      Table.iter shared.map (fun _ child ->
          let item = ref child in
          while !item != nil do
            gc !item store true;
            item := !item.left
          done);
      shared.map <- Table.create ()
  | _ -> ());
  if parent_gcd then Store.replace_struct store this (make_collected this.id this.length)
  else this.content <- Deleted { len = this.length }

let merge_content left right =
  match (left, right) with
  | Str left, Str right ->
      left.str <- left.str##concat right.str;
      true
  | Any left, Any right ->
      left.arr <- Array.append left.arr right.arr;
      true
  | Deleted left, Deleted right ->
      left.len <- left.len + right.len;
      true
  | _ -> false

(* Appends [right] to this struct when they are contiguous in every respect. *)
let merge_with this right =
  if is_collected this || is_collected right then
    is_collected this && is_collected right
    && begin
         this.length <- this.length + right.length;
         true
       end
  else if
    same_id right.origin (last_id this)
    && this.right == right
    && same_id this.right_origin right.right_origin
    && this.id.client = right.id.client
    && this.id.clock + this.length = right.id.clock
    && is_deleted this = is_deleted right
    && this.redone == no_id && right.redone == no_id
    && merge_content this.content right.content
  then begin
    (match this.parent.markers with
    | Some markers ->
        for i = 0 to Vec.length markers - 1 do
          let marker = Vec.get markers i in
          if marker.p == right then begin
            (* right is going to be forgotten *)
            marker.p <- this;
            if (not (is_deleted this)) && is_countable this then marker.index <- marker.index - this.length
          end
        done
    | None -> ());
    if is_kept right then set_keep this;
    this.right <- right.right;
    if this.right != nil then this.right.left <- this;
    this.length <- this.length + right.length;
    true
  end
  else false

(* The first item among the siblings of [this]: of the list, or of the map entry. *)
let first_sibling this parent =
  match this.parent_sub with
  | None -> parent.start
  | Some key -> (
      match Table.Name.find parent.map key with
      | Absent -> nil
      | Entry e ->
          let item = ref e.value in
          while !item.left != nil do
            item := !item.left
          done;
          !item)

(* The left neighbour of an item with concurrent siblings (the YATA algorithm). *)
let resolve_conflicts this parent store =
  let left = ref this.left in
  (* the first conflicting item *)
  let o = ref (if !left != nil then !left.right else first_sibling this parent) in
  let conflicting_items = Table.create () and items_before_origin = Table.create () in
  (* Let c in conflicting_items, b in items_before_origin
     ***{origin}bbbb{this}{c,b}{c,b}{o}*** *)
  let searching = ref true in
  while !searching && !o != nil && !o != this.right do
    let other = !o in
    Item_set.set items_before_origin other ();
    Item_set.set conflicting_items other ();
    if same_id this.origin other.origin then begin
      if other.id.client < this.id.client then begin
        left := other;
        Table.clear conflicting_items
      end
      else if same_id this.right_origin other.right_origin then
        (* both point to the same integration points; the client id decides *)
        searching := false
    end
    else if
      other.origin != no_id && Item_set.mem items_before_origin (Store.get_item store other.origin)
    then begin
      if not (Item_set.mem conflicting_items (Store.get_item store other.origin)) then begin
        left := other;
        Table.clear conflicting_items
      end
    end
    else searching := false;
    o := other.right
  done;
  !left

(* Puts a struct into the document. The first [offset] units are known already. *)
let rec integrate this transaction offset =
  let store = transaction.in_doc.store in
  if offset > 0 then begin
    this.id.clock <- this.id.clock + offset;
    if not (is_collected this) then begin
      this.left <-
        Store.get_item_clean_end transaction store
          { client = this.id.client; clock = this.id.clock - 1 };
      this.origin <- last_id this.left;
      this.content <- Store.splice_content this.content offset
    end;
    this.length <- this.length - offset
  end;
  let parent = this.parent in
  if parent == no_type then
    (* without a parent the struct is garbage *)
    Store.add_struct store (if is_collected this then this else make_collected this.id this.length)
  else begin
    if
      if this.left != nil then this.left.right != this.right
      else this.right == nil || this.right.left != nil
    then this.left <- resolve_conflicts this parent store;
    (* reconnect left/right + update parent map/start if necessary *)
    if this.left != nil then begin
      this.right <- this.left.right;
      this.left.right <- this
    end
    else begin
      this.right <- first_sibling this parent;
      if in_list this then parent.start <- this
    end;
    if this.right != nil then this.right.left <- this
    else begin
      match this.parent_sub with
      | Some key ->
          (* the current value of the key *)
          Table.Name.set parent.map key this;
          if this.left != nil then delete this.left transaction
      | None -> ()
    end;
    if in_list this && is_countable this && not (is_deleted this) then
      parent.size <- parent.size + this.length;
    Store.add_struct store this;
    (match this.content with
    | Type shared -> integrate_type shared transaction this
    | Deleted { len } ->
        add_to_delete_set transaction.delete_set this.id.client this.id.clock len;
        mark_deleted this
    | _ -> ());
    add_changed_type transaction parent this.parent_sub;
    if
      (parent.item != nil && is_deleted parent.item)
      || ((not (in_list this)) && this.right != nil)
    then
      (* the parent is deleted, or this is not the current value of the key *)
      delete this transaction
  end

(* Makes a type part of the document, with what was put into it before. *)
and integrate_type shared transaction item =
  shared.doc <- Some transaction.in_doc;
  shared.item <- item;
  match shared.kind with
  | Text -> ()
  | Map kind ->
      (match kind.prelim with
      | Some prelim -> Table.iter prelim (fun key value -> map_set transaction shared key value)
      | None -> ());
      kind.prelim <- None
  | List kind ->
      (match kind.prelim with
      | Some prelim -> list_insert transaction shared 0 prelim
      | None -> ());
      kind.prelim <- None

(* Creates the next item of this client and integrates it. *)
and insert_item transaction parent left right parent_sub content =
  let { client_id; store; _ } = transaction.in_doc in
  let id = { client = client_id; clock = Store.get_state store client_id } in
  let origin = if left != nil then last_id left else no_id in
  let right_origin = if right != nil then right.id else no_id in
  let item = make_item id left origin right right_origin parent parent_sub content in
  integrate item transaction 0;
  item

and map_set transaction parent key value =
  let left = match Table.Name.find parent.map key with Entry e -> e.value | Absent -> nil in
  let content = match value with Plain value -> Any { arr = [| value |] } | Shared shared -> Type shared in
  ignore (insert_item transaction parent left nil (Some key) content)

and list_insert_after transaction parent reference content =
  let right = if reference == nil then parent.start else reference.right in
  let left = ref reference and plain = ref (Vec.create ()) in
  let pack () =
    if Vec.length !plain > 0 then begin
      let arr = Vec.to_array !plain in
      left := insert_item transaction parent !left right None (Any { arr });
      plain := Vec.create ()
    end
  in
  for i = 0 to Vec.length content - 1 do
    match Vec.get content i with
    | Plain value -> Vec.push !plain value
    | Shared shared ->
        pack ();
        left := insert_item transaction parent !left right None (Type shared)
  done;
  pack ()

and list_insert transaction parent index content =
  if index > parent.size then raise Value.Unexpected_case;
  let n = ref nil in
  if index > 0 then begin
    n := parent.start;
    let rest = ref index in
    let marker = Markers.find_marker parent index in
    if marker != Markers.no_marker then begin
      n := marker.p;
      rest := index - marker.index;
      if !rest = 0 then begin
        (* the undeleted item to the left, so that the index can decrease *)
        n := !n.left;
        while !n != nil && is_deleted !n do
          n := !n.left
        done;
        if !n != nil && is_countable !n then rest := !n.length
      end
    end;
    let walking = ref true in
    while !walking && !n != nil do
      let item = !n in
      if is_deleted item || not (is_countable item) then n := item.right
      else if !rest <= item.length then begin
        if !rest < item.length then
          (* insert in between *)
          ignore
            (Store.get_item_clean_start transaction
               { client = item.id.client; clock = item.id.clock + !rest });
        walking := false
      end
      else begin
        rest := !rest - item.length;
        n := item.right
      end
    done
  end;
  Markers.update_of parent index (Vec.length content);
  list_insert_after transaction parent !n content;
  ()

let content_ref = function Collected -> 0 | Deleted _ -> 1 | Str _ -> 4 | Type _ -> 7 | Any _ -> 8

let find_root_type_key shared =
  match shared.doc with
  | None -> raise Value.Unexpected_case
  | Some doc -> (
      match Table.find_entry doc.share (fun _ value -> value == shared) with
      | Entry e -> e.key
      | Absent -> raise Value.Unexpected_case)

let write_id encoder (id : id) =
  Encoder.write_var_uint encoder id.client;
  Encoder.write_var_uint encoder id.clock

let write_content encoder content offset =
  match content with
  | Deleted { len } -> Encoder.write_var_uint encoder (len - offset)
  | Str { str } -> Encoder.write_var_text encoder (if offset = 0 then str else str##slice_end offset)
  | Any { arr } ->
      let length = Array.length arr in
      Encoder.write_var_uint encoder (length - offset);
      for i = offset to length - 1 do
        Encoder.write_any encoder (Array.unsafe_get arr i)
      done
  | Type shared -> Encoder.write_var_uint encoder (match shared.kind with List _ -> 0 | Map _ -> 1 | Text -> 2)
  | Collected -> raise Value.Unexpected_case

let write this encoder offset =
  if is_collected this then begin
    Encoder.write encoder 0;
    Encoder.write_var_uint encoder (this.length - offset)
  end
  else begin
    let origin =
      if offset > 0 then { client = this.id.client; clock = this.id.clock + offset - 1 }
      else this.origin
    in
    let right_origin = this.right_origin in
    Encoder.write encoder
      (content_ref this.content
      lor (if origin == no_id then 0 else 128)
      lor (if right_origin == no_id then 0 else 64)
      lor if in_list this then 0 else 32);
    if origin != no_id then write_id encoder origin;
    if right_origin != no_id then write_id encoder right_origin;
    if origin == no_id && right_origin == no_id then begin
      let parent = this.parent in
      if parent.item != nil then begin
        Encoder.write_var_uint encoder 0;
        write_id encoder parent.item.id
      end
      else begin
        (* a root type, written by its name *)
        Encoder.write_var_uint encoder 1;
        Encoder.write_var_string encoder (find_root_type_key parent)
      end;
      match this.parent_sub with Some key -> Encoder.write_var_string encoder key | None -> ()
    end;
    write_content encoder this.content offset
  end
