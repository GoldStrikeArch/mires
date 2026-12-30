(* The element half of element/delta.ts: what changed between two states of the scene, in both
   directions, and how to apply it to a later state. *)

(* The properties before and after a change. *)
type t = { deleted : Update.t; inserted : Update.t }

(* Deltas by element. Which map an element is in depends on what happens to [is_deleted]. *)
type changes = { added : t Ordered_map.t; removed : t Ordered_map.t; updated : t Ordered_map.t }

let none () =
  { added = Ordered_map.create (); removed = Ordered_map.create (); updated = Ordered_map.create () }

let is_empty { added; removed; updated } =
  Ordered_map.is_empty added && Ordered_map.is_empty removed && Ordered_map.is_empty updated

let kind changes ~was_deleted ~is_deleted =
  match (was_deleted, is_deleted) with
  | true, false -> changes.added
  | false, true -> changes.removed
  | _ -> changes.updated

(* The other side of a delta that creates or removes an element. *)
let gone version =
  {
    Update.none with
    is_deleted = Some true;
    version = Some version;
    version_nonce = Some (Seeded.integer ());
  }

let present element = { (Side.everything element) with is_deleted = Some false }

let calculate previous next =
  let changes = none () in
  Ordered_map.iter_values
    (fun (element : Element.t) ->
      if not (Ordered_map.mem next element.id) then
        Ordered_map.set changes.removed element.id
          { deleted = present element; inserted = gone (element.version + 1) })
    previous;
  Ordered_map.iter_values
    (fun (element : Element.t) ->
      match Ordered_map.find_opt previous element.id with
      | None ->
          Ordered_map.set changes.added element.id
            { deleted = gone (element.version - 1); inserted = present element }
      | Some (before : Element.t) when before.version_nonce <> element.version_nonce ->
          let deltas = kind changes ~was_deleted:before.is_deleted ~is_deleted:element.is_deleted in
          Ordered_map.set deltas element.id
            { deleted = Side.differences before element; inserted = Side.differences element before }
      | Some _ -> ())
    next;
  changes

(* The changes that lead back. *)
let inverse { added; removed; updated } =
  let swap { deleted; inserted } = { deleted = inserted; inserted = deleted } in
  {
    added = Ordered_map.map swap removed;
    removed = Ordered_map.map swap added;
    updated = Ordered_map.map swap updated;
  }

let iter f { added; removed; updated } = List.iter (Ordered_map.iter f) [ added; removed; updated ]

(* Updates both sides of each delta to the elements before and after it was applied. *)
let apply_latest changes previous next =
  let latest = none () in
  let refresh side elements id =
    match Ordered_map.find_opt elements id with Some element -> Side.refresh side element | None -> side
  in
  iter
    (fun id { deleted; inserted } ->
      let deleted = refresh deleted previous id and inserted = refresh inserted next id in
      if Side.is_inner_different deleted inserted then
        let was_deleted = deleted.is_deleted = Some true and is_deleted = inserted.is_deleted = Some true in
        Ordered_map.set (kind latest ~was_deleted ~is_deleted) id { deleted; inserted })
    changes;
  latest

type flags = {
  mutable is_visible : bool;  (** does anything show? *)
  mutable is_reordered : bool;  (** did an index change? *)
}

(* Would the change show? A new index alone does not. *)
let is_visible_change (element : Element.t) (side : Update.t) =
  match (element.is_deleted, side.is_deleted) with
  | true, Some false | false, Some true -> true
  | true, _ -> false
  | false, _ -> Side.is_inner_different (Side.everything element) { side with index = None }

let apply_delta element { deleted; inserted } flags =
  (* A change that is undone is a new change, so it gets a version of its own. *)
  let side = { inserted with version = None; version_nonce = None } in
  if not flags.is_visible then flags.is_visible <- is_visible_change element side;
  if not flags.is_reordered then
    flags.is_reordered <- not (Option.equal String.equal deleted.index inserted.index);
  Update.apply side element

(* Sorts the elements by their index and repairs the indices of the changed ones that moved. *)
let reorder elements changed flags =
  if not flags.is_reordered then elements
  else begin
    let unordered = Ordered_map.values elements in
    let ordered = Array.copy unordered in
    Array.stable_sort Order.compare ordered;
    let moved = Ordered_map.create () in
    Array.iteri
      (fun position (element : Element.t) ->
        if element != ordered.(position) && String_table.mem changed element.id then
          Ordered_map.set moved element.id element)
      unordered;
    if not (Ordered_map.is_empty moved) then flags.is_visible <- true;
    Order.sync_moved ordered moved;
    Element.to_map ordered
  end

(* Applies the changes to new versions of the elements. Also tells whether anything shows. The scene
   keeps its deleted elements, so every element of a delta is there. *)
let apply changes elements =
  let next = Ordered_map.copy elements in
  let flags = { is_visible = false; is_reordered = false } in
  let changed = String_table.create 16 in
  iter
    (fun id delta ->
      match Ordered_map.find_opt next id with
      | Some element ->
          Ordered_map.set next id (apply_delta element delta flags);
          String_table.replace changed id ()
      | None -> ())
    changes;
  let next = reorder next changed flags in
  (* The package makes a scene here to update bindings with. There are none, but it also checks all
     indices and takes a random number for its nonce. *)
  ignore (Scene.create (Ordered_map.values next));
  (next, flags.is_visible)
