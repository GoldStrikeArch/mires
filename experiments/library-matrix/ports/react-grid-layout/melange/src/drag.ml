(* core/interaction: moving an item and pushing the ones it hits. *)
open Model
open Geometry

type entry = { mutable item : layout_item; order : int; mutable index : int; mutable max_end : float }

(* The items sorted along the compaction axis, with the largest end up to each of them, so that a
   search can start behind the items that end too early. *)
module Collision_index = struct
  type t = {
    axis : axis;
    sorted : bool;
    entries : entry Vec.t;
    by_item : (layout_item, entry Vec.t) Identity.t;
    mutable searchable : bool;
  }

  (* A coordinate that is not finite breaks the order binary search needs. *)
  let check_coordinates t (item : layout_item) =
    if not (Float.is_finite item.x && Float.is_finite item.y) then t.searchable <- false

  (* Recomputes from [start]; past [shifted], stops once the maxima agree. *)
  let refresh t start shifted =
    let count = Vec.length t.entries in
    let rec go i max_end =
      if i < count then begin
        let entry = Vec.get t.entries i in
        let stop = t.axis.pos entry.item +. t.axis.size entry.item in
        let max_end = if stop <= max_end then max_end else if Float.is_nan stop then infinity else stop in
        if not (i > shifted && entry.max_end = max_end) then begin
          entry.max_end <- max_end;
          entry.index <- i;
          go (i + 1) max_end
        end
      end
    in
    go start (if start > 0 then (Vec.get t.entries (start - 1)).max_end else neg_infinity)

  let sort_by_axis t = Vec.stable_sort (fun a b -> t.axis.compare a.item b.item) t.entries

  let make (layout : layout) compact_type =
    let t =
      { axis = (match compact_type with Horizontal -> horizontal | Vertical | Free -> vertical);
        sorted = compact_type <> Free;
        entries = Vec.create ();
        by_item = Identity.create ();
        searchable = compact_type <> Free }
    in
    Array.iteri
      (fun order item ->
        let entry = { item; order; index = order; max_end = 0. } in
        Vec.push t.entries entry;
        (match Identity.find_opt t.by_item item with
        | None -> Identity.replace t.by_item item (Vec.of_array [| entry |])
        | Some occurrences -> Vec.push occurrences entry);
        check_coordinates t item)
      layout;
    if t.sorted then sort_by_axis t;
    refresh t 0 (Vec.length t.entries);
    t

  let replace t item copy (slots : layout) =
    match Identity.find_opt t.by_item item with
    | None -> ()
    | Some occurrences ->
      Vec.iteri
        (fun _ entry ->
          entry.item <- copy;
          slots.(entry.order) <- copy)
        occurrences;
      Identity.remove t.by_item item;
      Identity.replace t.by_item copy occurrences

  let update t item =
    check_coordinates t item;
    match Identity.find_opt t.by_item item with
    | Some occurrences when t.sorted ->
      if not t.searchable then begin
        Vec.stable_sort (fun a b -> Int.compare a.order b.order) t.entries;
        sort_by_axis t;
        refresh t 0 (Vec.length t.entries)
      end
      else begin
        let first = ref (Vec.length t.entries) in
        let last = ref 0 in
        let touch slot =
          first := Int.min !first slot;
          last := Int.max !last slot
        in
        for i = Vec.length occurrences - 1 downto 0 do
          let { index; _ } = Vec.get occurrences i in
          touch index;
          Vec.remove_at t.entries index
        done;
        Vec.iteri
          (fun _ entry ->
            let is_before mid =
              let other = Vec.get t.entries mid in
              let order = t.axis.compare other.item item in
              (if order <> 0 then order else other.order - entry.order) < 0
            in
            let slot = partition_point is_before 0 (Vec.length t.entries) in
            Vec.insert t.entries slot entry;
            touch slot)
          occurrences;
        refresh t !first (!last + Vec.length occurrences)
      end
    | _ -> ()

  let scan t (item : layout_item) visit =
    let count = Vec.length t.entries in
    let start = t.axis.pos item in
    let stop = start +. t.axis.size item in
    let rec go i =
      if i < count then begin
        let entry = Vec.get t.entries i in
        if not (t.searchable && t.axis.pos entry.item >= stop) then begin
          if collides entry.item item then visit entry;
          go (i + 1)
        end
      end
    in
    go
      (if t.searchable && Float.is_finite start && not (Float.is_nan stop) then
         partition_point (fun mid -> (Vec.get t.entries mid).max_end <= start) 0 count
       else 0)

  (* A snapshot in sorted order; later moves only repair the index. *)
  let collisions t item =
    let found = Vec.create () in
    scan t item (fun entry -> Vec.push found entry.item);
    Vec.to_array found

  (* The first collision in the order of the layout. *)
  let first t item =
    let first = ref None in
    scan t item (fun entry ->
        match !first with Some { order; _ } when order <= entry.order -> () | _ -> first := Some entry);
    Option.map (fun entry -> entry.item) !first
end

type outcome = Moved | Overlapped | Rejected

(* Moves items of a working layout. Writes go to private copies, made on the first write. *)
type resolver = {
  compact_type : compact_type;
  slots : layout;
  originals : (layout_item, layout_item) Identity.t;
  copies : (layout_item, layout_item) Identity.t;
  mutable index : Collision_index.t option;
}

let latest t item = Option.value (Identity.find_opt t.copies item) ~default:item

let writable t item =
  if Identity.mem t.originals item then item
  else
    match Identity.find_opt t.copies item with
    | Some copy -> copy
    | None ->
      let copy = clone_item item in
      Identity.replace t.copies item copy;
      Identity.replace t.originals copy item;
      (match t.index with
      | Some index -> Collision_index.replace index item copy t.slots
      | None -> Array.iteri (fun n slot -> if slot == item then t.slots.(n) <- copy) t.slots);
      copy

let collision_index t =
  match t.index with
  | Some index -> index
  | None ->
    let index = Collision_index.make t.slots t.compact_type in
    t.index <- Some index;
    index

let is_fixed (item : layout_item) = item.static && match item.is_draggable with Some true -> false | _ -> true
let is_at value position = match value with Some (value : float) -> value = position | None -> false

let reverse items =
  let count = Array.length items in
  Array.init count (fun n -> items.(count - 1 - n))

let rec step t item ~x ~y ~is_user_action ~prevent_collision ~allow_overlap =
  let item = latest t item in
  if is_fixed item || (is_at y item.y && is_at x item.x) then Moved
  else begin
    let item = writable t item in
    let old_x = item.x and old_y = item.y in
    Option.iter (fun x -> item.x <- x) x;
    Option.iter (fun y -> item.y <- y) y;
    item.moved <- true;
    let built = Option.is_some t.index in
    let index = collision_index t in
    if built then Collision_index.update index item;
    let collisions = Collision_index.collisions index item in
    let collisions =
      match (t.compact_type, x, y) with
      | Vertical, _, Some y when old_y >= y -> reverse collisions
      | Horizontal, Some x, _ when old_x >= x -> reverse collisions
      | _ -> collisions
    in
    if Array.length collisions > 0 && allow_overlap then Overlapped
    else if Array.length collisions > 0 && prevent_collision then begin
      item.x <- old_x;
      item.y <- old_y;
      item.moved <- false;
      Collision_index.update index item;
      Rejected
    end
    else begin
      Array.iter
        (fun collision ->
          let collision = latest t collision in
          if not collision.moved then
            if collision.static then push_away t collision item ~is_user_action
            else push_away t item collision ~is_user_action)
        collisions;
      Moved
    end
  end

and push_away t (collides_with : layout_item) (item : layout_item) ~is_user_action =
  let move item ~x ~y =
    ignore
      (step t item ~x ~y ~is_user_action:false ~prevent_collision:collides_with.static ~allow_overlap:false)
  in
  let push_one () =
    match t.compact_type with
    | Horizontal -> move item ~x:(Some (item.x +. 1.)) ~y:None
    | Vertical -> move item ~x:None ~y:(Some (item.y +. 1.))
    | Free -> ()
  in
  if is_user_action then begin
    (* Is there room on the other side? *)
    let x = match t.compact_type with Horizontal -> Num.max (collides_with.x -. item.w) 0. | _ -> item.x in
    let y = match t.compact_type with Vertical -> Num.max (collides_with.y -. item.h) 0. | _ -> item.y in
    let probe = new_item "-1" ~x ~y ~w:item.w ~h:item.h in
    match (Collision_index.first (collision_index t) probe, t.compact_type) with
    | None, Horizontal -> move item ~x:(Some x) ~y:None
    | None, Vertical -> move item ~x:None ~y:(Some y)
    | None, Free -> move item ~x:None ~y:None
    | Some first, Free when first.y +. first.h > collides_with.y ->
      let above = writable t collides_with in
      let below = writable t item in
      above.y <- below.y;
      below.y <- below.y +. above.h
    | Some first, Horizontal when collides_with.x +. collides_with.w > first.x ->
      move collides_with ~x:(Some item.x) ~y:None
    | Some _, _ -> push_one ()
  end
  else push_one ()

(* [Float.equal] is JavaScript's [Object.is] but for the sign of zero. *)
let is_same_value a b = Float.equal a b && Float.sign_bit a = Float.sign_bit b

let is_shallow_equal (a : layout_item) (b : layout_item) =
  String.equal a.i b.i && is_same_value a.x b.x && is_same_value a.y b.y && is_same_value a.w b.w
  && is_same_value a.h b.h && a.min_w == b.min_w && a.max_w == b.max_w && a.min_h == b.min_h && a.max_h == b.max_h
  && a.moved = b.moved && a.static = b.static
  && a.is_draggable = b.is_draggable
  && a.is_resizable = b.is_resizable
  && a.resize_handles == b.resize_handles
  && a.constraints == b.constraints
  && a.is_bounded = b.is_bounded

(* Moves an item as the user does. Shares unchanged items with [layout], which stays as it is, and
   returns [layout] itself when nothing changed. *)
let move_without_mutation (layout : layout) (item : layout_item) ~compact_type ~x ~y ~prevent_collision
    ~allow_overlap =
  let entry =
    if Array.memq item layout then item else Option.value (find_by_id layout item.i) ~default:item
  in
  if is_fixed entry || (entry.y = y && entry.x = x) then Array.copy layout
  else begin
    let working = Array.copy layout in
    let resolver =
      { compact_type; slots = working; originals = Identity.create (); copies = Identity.create (); index = None }
    in
    let outcome =
      step resolver entry ~x:(Some x) ~y:(Some y) ~is_user_action:true ~prevent_collision ~allow_overlap
    in
    let result =
      match outcome with Rejected -> working | Overlapped -> clone working | Moved -> Array.copy working
    in
    let unchanged = ref (outcome = Rejected) in
    Array.iteri
      (fun n moved ->
        match Identity.find_opt resolver.originals moved with
        | None -> ()
        | Some original -> if is_shallow_equal moved original then result.(n) <- original else unchanged := false)
      result;
    if !unchanged then layout else result
  end

(* A horizontal drag resolves every step against the layout it started from, without the item. *)
type horizontal_base = {
  old_layout : layout;
  old_item : layout_item;
  slot : int;
  cols : float;
  compactor : compactor;
  rest_compacted : layout;
  owned : layout Identity.Weak_set.t;
}

type resolved = { new_layout : layout; compacted : layout; moved : layout_item }

let index_of (layout : layout) item = Array.find_index (fun other -> other == item) layout

let create_horizontal_base (layout : layout) (item : layout_item) (compactor : compactor) ~cols =
  if
    compactor.compact_type <> Horizontal
    || compactor.allow_overlap || compactor.prevent_collision || is_fixed item
  then None
  else
    index_of layout item
    |> Option.map (fun slot ->
           let after = Array.length layout - slot - 1 in
           let rest = Array.append (Array.sub layout 0 slot) (Array.sub layout (slot + 1) after) in
           let owned = Identity.Weak_set.create () in
           Identity.Weak_set.add owned layout;
           { old_layout = layout;
             old_item = clone_item item;
             slot;
             cols;
             compactor;
             rest_compacted = compactor.compact (clone rest) ~cols;
             owned })

let resolve_horizontal { old_layout; old_item; slot; rest_compacted; owned; _ } ~x ~y (compactor : compactor)
    ~cols =
  if x = old_item.x && y = old_item.y then
    { new_layout = old_layout; compacted = old_layout; moved = old_layout.(slot) }
  else begin
    let placed = { old_item with x = Num.max cols x +. 100.; y } in
    let after = Array.length rest_compacted - slot in
    let working =
      Array.concat [ Array.sub rest_compacted 0 slot; [| placed |]; Array.sub rest_compacted slot after ]
    in
    let new_layout =
      move_without_mutation working placed ~compact_type:compactor.compact_type ~x ~y ~prevent_collision:false
        ~allow_overlap:false
    in
    let compacted = compactor.compact (clone new_layout) ~cols in
    Identity.Weak_set.add owned compacted;
    { new_layout; compacted; moved = new_layout.(slot) }
  end
