(* Item.js, GC.js and the contents: what happens to a struct once it is in a document. *)

open Model

(* Whether the struct with [id] is in the store, or comes earlier from the same client. *)
let is_known store id client =
  match id with
  | Some (id : id) -> id.client = client || id.clock < Store.get_state store id.client
  | None -> true

let client_of = function Some (id : id) -> Some id.client | None -> None

(* The client whose structs must be integrated first. When there is none, the ids of the item are
   resolved to its neighbours and its parent. *)
let get_missing this transaction store =
  let client = this.id.client in
  if is_collected this then None
  else if not (is_known store this.origin client) then client_of this.origin
  else if not (is_known store this.right_origin client) then client_of this.right_origin
  else if not (is_known store this.parent_id client) then client_of this.parent_id
  else begin
    (match this.origin with
    | Some origin ->
        let left = Store.get_item_clean_end transaction store origin in
        this.left <- Some left;
        this.origin <- Some (last_id left)
    | None -> ());
    (match this.right_origin with
    | Some right_origin ->
        let right = Store.get_item_clean_start transaction right_origin in
        this.right <- Some right;
        this.right_origin <- Some right.id
    | None -> ());
    (match (this.left, this.right) with
    | Some left, _ when is_collected left -> this.parent <- None
    | _, Some right when is_collected right -> this.parent <- None
    | left, right -> (
        match this.parent_id with
        | Some parent_id -> (
            match (Store.get_item store parent_id).content with
            | Type shared -> this.parent <- Some shared
            | _ -> this.parent <- None)
        | None -> (
            if this.parent == None then
              match if left == None then right else left with
              | Some neighbour ->
                  this.parent <- neighbour.parent;
                  this.parent_sub <- neighbour.parent_sub
              | None -> ())));
    this.parent_id <- None;
    None
  end

let rec delete this transaction =
  if not (is_deleted this) then
    match this.parent with
    | None -> raise Value.Unexpected_case
    | Some parent -> (
        if is_countable this && this.parent_sub == None then parent.size <- parent.size - this.length;
        mark_deleted this;
        add_to_delete_set transaction.delete_set this.id.client this.id.clock this.length;
        add_changed_type transaction parent this.parent_sub;
        match this.content with Type shared -> delete_type shared transaction | _ -> ())

and delete_type shared transaction =
  let rec go = function
    | Some child ->
        delete_child child transaction;
        go child.right
    | None -> ()
  in
  go shared.start;
  Table.iter shared.map (fun child _ -> delete_child child transaction);
  Table.remove transaction.changed shared

and delete_child child transaction =
  if not (is_deleted child) then delete child transaction
  else if child.id.clock < state_before transaction child.id.client then
    (* This will be gc'd later. It is not in the delete set, so merging it is noted here. *)
    Vec.push transaction.merge_structs child

let rec gc this store parent_gcd =
  if not (is_deleted this) then raise Value.Unexpected_case;
  (match this.content with
  | Type shared ->
      let rec go_right = function
        | Some child ->
            gc child store true;
            go_right child.right
        | None -> ()
      in
      go_right shared.start;
      shared.start <- None;
      let rec go_left = function
        | Some child ->
            gc child store true;
            go_left child.left
        | None -> ()
      in
      Table.iter shared.map (fun child _ -> go_left (Some child));
      shared.map <- Table.create ()
  | _ -> ());
  if parent_gcd then Store.replace_struct store this (make_collected this.id this.length)
  else this.content <- Deleted { len = this.length }

let merge_content left right =
  match (left, right) with
  | Str left, Str right ->
      left.str <- left.str ^ right.str;
      true
  | Any left, Any right ->
      left.arr <- Vec.append left.arr right.arr;
      true
  | Deleted left, Deleted right ->
      left.len <- left.len + right.len;
      true
  | _ -> false

let points_to link item = match link with Some other -> other == item | None -> false

(* Appends [right] to this struct when they are contiguous in every respect. *)
let merge_with this right =
  if is_collected this || is_collected right then
    is_collected this && is_collected right
    && begin
         this.length <- this.length + right.length;
         true
       end
  else if
    same_id right.origin (Some (last_id this))
    && points_to this.right right
    && same_id this.right_origin right.right_origin
    && this.id.client = right.id.client
    && this.id.clock + this.length = right.id.clock
    && is_deleted this = is_deleted right
    && this.redone == None && right.redone == None
    && merge_content this.content right.content
  then begin
    (match this.parent with
    | Some { markers = Some markers; _ } ->
        for i = 0 to Vec.length markers - 1 do
          let marker = Vec.get markers i in
          if marker.p == right then begin
            (* right is going to be forgotten *)
            marker.p <- this;
            if (not (is_deleted this)) && is_countable this then marker.index <- marker.index - this.length
          end
        done
    | _ -> ());
    if is_kept right then set_keep this;
    this.right <- right.right;
    (match this.right with Some next -> next.left <- Some this | None -> ());
    this.length <- this.length + right.length;
    true
  end
  else false

let rec leftmost item = match item.left with Some left -> leftmost left | None -> item

(* The first item among the siblings of [this]: of the list, or of the map entry. *)
let first_sibling this parent =
  match this.parent_sub with
  | Some key -> ( match Table.find parent.map key with Some item -> Some (leftmost item) | None -> None)
  | None -> parent.start

(* The left neighbour of an item with concurrent siblings (the YATA algorithm). *)
let resolve_conflicts this parent store =
  let left = ref this.left in
  (* the first conflicting item *)
  let o = ref (match this.left with Some left -> left.right | None -> first_sibling this parent) in
  let conflicting_items = Idset.create () and items_before_origin = Idset.create () in
  (* Let c in conflicting_items, b in items_before_origin
     ***{origin}bbbb{this}{c,b}{c,b}{o}*** *)
  let searching = ref true in
  while !searching do
    match !o with
    | Some other when !o != this.right -> (
        Idset.add items_before_origin other;
        Idset.add conflicting_items other;
        o := other.right;
        if same_id this.origin other.origin then begin
          if other.id.client < this.id.client then begin
            left := Some other;
            Idset.clear conflicting_items
          end
          else if same_id this.right_origin other.right_origin then
            (* both point to the same integration points; the client id decides *)
            searching := false
        end
        else
          match other.origin with
          | Some origin when Idset.mem items_before_origin (Store.get_item store origin) ->
              if not (Idset.mem conflicting_items (Store.get_item store origin)) then begin
                left := Some other;
                Idset.clear conflicting_items
              end
          | _ -> searching := false)
    | _ -> searching := false
  done;
  !left

(* Puts a struct into the document. The first [offset] units are known already. *)
let rec integrate this transaction offset =
  let store = transaction.in_doc.store in
  if offset > 0 then begin
    this.id.clock <- this.id.clock + offset;
    if not (is_collected this) then begin
      let left =
        Store.get_item_clean_end transaction store
          { client = this.id.client; clock = this.id.clock - 1 }
      in
      this.left <- Some left;
      this.origin <- Some (last_id left);
      this.content <- Store.splice_content this.content offset
    end;
    this.length <- this.length - offset
  end;
  match this.parent with
  | None ->
      (* without a parent the struct is garbage *)
      Store.add_struct store (if is_collected this then this else make_collected this.id this.length)
  | Some parent ->
      let has_conflicts =
        match this.left with
        | Some left -> left.right != this.right
        | None -> ( match this.right with Some right -> right.left != None | None -> true)
      in
      if has_conflicts then this.left <- resolve_conflicts this parent store;
      (* reconnect left/right + update parent map/start if necessary *)
      (match this.left with
      | Some left ->
          this.right <- left.right;
          left.right <- Some this
      | None ->
          this.right <- first_sibling this parent;
          if this.parent_sub == None then parent.start <- Some this);
      (match (this.right, this.parent_sub) with
      | Some right, _ -> right.left <- Some this
      | None, Some key -> (
          (* the current value of the key *)
          Table.set parent.map key this;
          match this.left with Some left -> delete left transaction | None -> ())
      | None, None -> ());
      if this.parent_sub == None && is_countable this && not (is_deleted this) then
        parent.size <- parent.size + this.length;
      Store.add_struct store this;
      (match this.content with
      | Type shared -> integrate_type shared transaction (Some this)
      | Deleted { len } ->
          add_to_delete_set transaction.delete_set this.id.client this.id.clock len;
          mark_deleted this
      | _ -> ());
      add_changed_type transaction parent this.parent_sub;
      let parent_deleted = match parent.item with Some item -> is_deleted item | None -> false in
      (* the parent is deleted, or this is not the current value of the key *)
      if parent_deleted || (this.parent_sub != None && this.right != None) then delete this transaction

(* Makes a type part of the document, with what was put into it before. *)
and integrate_type shared transaction item =
  shared.doc <- Some transaction.in_doc;
  shared.item <- item;
  match shared.kind with
  | Text -> ()
  | Map kind ->
      (match kind.prelim with
      | Some prelim -> Table.iter prelim (fun value key -> map_set transaction shared key value)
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
  let origin = match left with Some left -> Some (last_id left) | None -> None in
  let right_origin = match right with Some right -> Some right.id | None -> None in
  let item = make_item id left origin right right_origin (Some parent) parent_sub content in
  integrate item transaction 0;
  item

and map_set transaction parent key value =
  let content = match value with Plain value -> Any { arr = [| value |] } | Shared shared -> Type shared in
  ignore (insert_item transaction parent (Table.find parent.map key) None (Some key) content)

and list_insert_after transaction parent reference content =
  let right = match reference with None -> parent.start | Some item -> item.right in
  let left = ref reference and plain = ref (Vec.create ()) in
  for i = 0 to Vec.length content - 1 do
    match Vec.get content i with
    | Plain value -> Vec.push !plain value
    | Shared shared ->
        if Vec.length !plain > 0 then begin
          left := Some (insert_item transaction parent !left right None (Any { arr = !plain }));
          plain := Vec.create ()
        end;
        left := Some (insert_item transaction parent !left right None (Type shared))
  done;
  if Vec.length !plain > 0 then
    ignore (insert_item transaction parent !left right None (Any { arr = !plain }))

and list_insert transaction parent index content =
  if index > parent.size then raise Value.Unexpected_case;
  if index = 0 then begin
    Markers.update_of parent index (Vec.length content);
    list_insert_after transaction parent None content
  end
  else begin
    let n = ref parent.start and rest = ref index in
    (match Markers.find_marker parent index with
    | Some marker ->
        n := Some marker.p;
        rest := index - marker.index;
        if !rest = 0 then begin
          (* the undeleted item to the left, so that the index can decrease *)
          let rec undeleted = function
            | Some item when is_deleted item -> undeleted item.left
            | link -> link
          in
          n := undeleted marker.p.left;
          match !n with Some item when is_countable item -> rest := item.length | _ -> ()
        end
    | None -> ());
    let walking = ref true in
    while !walking do
      match !n with
      | Some item ->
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
      | None -> walking := false
    done;
    Markers.update_of parent index (Vec.length content);
    list_insert_after transaction parent !n content
  end

let content_ref = function Collected -> 0 | Deleted _ -> 1 | Str _ -> 4 | Type _ -> 7 | Any _ -> 8

let find_root_type_key shared =
  match shared.doc with
  | None -> raise Value.Unexpected_case
  | Some doc -> (
      match Table.find_entry doc.share (fun [@u] _ value -> value == shared) with
      | Some (key, _) -> key
      | None -> raise Value.Unexpected_case)

let write_id encoder (id : id) =
  Encoder.write_var_uint encoder id.client;
  Encoder.write_var_uint encoder id.clock

let write_content encoder content offset =
  match content with
  | Deleted { len } -> Encoder.write_var_uint encoder (len - offset)
  | Str { str } -> Encoder.write_var_string encoder (if offset = 0 then str else Store.slice_from str offset)
  | Any { arr } ->
      let length = Vec.length arr in
      Encoder.write_var_uint encoder (length - offset);
      for i = offset to length - 1 do
        Encoder.write_any encoder (Vec.get arr i)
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
      if offset > 0 then Some { client = this.id.client; clock = this.id.clock + offset - 1 }
      else this.origin
    in
    let right_origin = this.right_origin and parent_sub = this.parent_sub in
    Encoder.write encoder
      (content_ref this.content
      lor (if origin == None then 0 else 128)
      lor (if right_origin == None then 0 else 64)
      lor if parent_sub == None then 0 else 32);
    (match origin with Some origin -> write_id encoder origin | None -> ());
    (match right_origin with Some right_origin -> write_id encoder right_origin | None -> ());
    if origin == None && right_origin == None then begin
      (match this.parent with
      | Some { item = Some parent_item; _ } ->
          Encoder.write_var_uint encoder 0;
          write_id encoder parent_item.id
      | Some parent ->
          (* a root type, written by its name *)
          Encoder.write_var_uint encoder 1;
          Encoder.write_var_string encoder (find_root_type_key parent)
      | None -> raise Value.Unexpected_case);
      match parent_sub with Some key -> Encoder.write_var_string encoder key | None -> ()
    end;
    write_content encoder this.content offset
  end
