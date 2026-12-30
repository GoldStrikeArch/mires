(* core/compaction/classic and core/compactors. *)
open Model
open Geometry

type context = {
  layout : layout;
  first_indices : int Table.Names.t;
  has_statics : bool;
  pending : Lane_index.t option;
}

let index_of context (item : layout_item) =
  Option.value (Table.Names.find_opt context.first_indices item.i) ~default:(-1)

(* Puts [item] at [move_to] after pushing the later items it would hit out of the way. Those are
   items of the input layout, which are compacted after this one. *)
let rec resolve_collision context (item : layout_item) move_to axis item_index =
  let { layout; pending; _ } = context in
  let tracked = if item_index >= 0 && layout.(item_index) == item then pending else None in
  Option.iter (fun pending -> Lane_index.remove pending item_index) tracked;
  axis.set_pos item (axis.pos item +. 1.);
  let visit (other : layout_item) =
    if (not other.static) && collides item other then
      resolve_collision context other (move_to +. axis.size item) axis (index_of context other)
  in
  (match pending with
  | Some pending ->
    Vec.iteri (fun _ index -> visit layout.(index)) (Lane_index.collisions_after pending item item_index)
  | None ->
    let rec go k =
      if k < Array.length layout then begin
        let other = layout.(k) in
        if other.static || context.has_statics || not (other.y > item.y +. item.h) then begin
          visit other;
          go (k + 1)
        end
      end
    in
    go (item_index + 1));
  axis.set_pos item move_to;
  Option.iter (fun pending -> Lane_index.add pending item_index) tracked

(* The items compacted so far, and their index when it covers the layout. *)
type placed = { items : layout_item Vec.t; index : Lane_index.t option }

let blocker_of placed item =
  match placed.index with
  | Some index -> Lane_index.first_collision index item
  | None -> Vec.find_opt (fun other -> collides other item) placed.items

let reach_steps (item : layout_item) axis start steps (other : layout_item) =
  if
    String.equal other.i item.i
    || axis.cross item +. axis.cross_size item <= axis.cross other
    || axis.cross item >= axis.cross other +. axis.cross_size other
  then steps
  else begin
    let distance = Num.max 1. (Float.floor (start -. (axis.pos other +. axis.size other)) +. 1.) in
    let position = start -. distance in
    if
      distance >= steps
      || position +. axis.size item <= axis.pos other
      || position >= axis.pos other +. axis.size other
    then steps
    else distance
  end

(* Moves the item one unit at a time towards 0 until it collides. *)
let move_toward_origin placed item axis =
  let start = axis.pos item in
  if start > 0. && Option.is_none (blocker_of placed item) then
    axis.set_pos item
      (match placed.index with
      | Some index -> Lane_index.stop_position index item
      | None -> start -. Vec.fold_left (reach_steps item axis start) (Float.ceil start) placed.items)

let row_past y (blocker : layout_item) =
  let stop = blocker.y +. blocker.h in
  let rec fewest steps =
    if steps > 1. && steps -. 1. < steps && advance_rows y (steps -. 1.) >= stop then fewest (steps -. 1.)
    else steps
  in
  let next = advance_rows y (fewest (Num.max 1. (Float.ceil (stop -. y)))) in
  if next > y then next else stop

(* The last row the item can go to before it pushes a later one. *)
let push_row context (item : layout_item) =
  let { layout; has_statics; _ } = context in
  let left = item.x +. 1. in
  let right = left +. item.w in
  let stop = ref infinity in
  let barrier = ref neg_infinity in
  for i = index_of context item + 1 to Array.length layout - 1 do
    let other = layout.(i) in
    if not other.static then begin
      let from = Num.max other.y !barrier -. item.h in
      if not has_statics then barrier := Num.max !barrier other.y;
      if
        (not (String.equal other.i item.i || other.x >= right || other.x +. other.w <= left))
        && other.y +. other.h > Num.max from item.y
      then stop := Num.min !stop from
    end
  done;
  if !stop = infinity then infinity
  else if not (!stop > item.y) then item.y
  else advance_rows item.y (Num.max 0. (Float.floor (!stop -. item.y) -. 1.))

(* Wraps an item that no longer fits its row to a later one. *)
let wrap_overflow placed (item : layout_item) cols context =
  if item.x +. item.w > cols then begin
    item.x <- cols -. item.w;
    let previous = item.y in
    item.y <- item.y +. 1.;
    let blocker = blocker_of placed item in
    let blocker =
      if Option.is_none blocker then None
      else begin
        let raw_stop = push_row context item in
        let stop = if raw_stop +. 1. > raw_stop then raw_stop else infinity in
        let rec search blocker =
          match blocker with
          | Some (hit : layout_item) when item.y < stop && hit.x +. hit.w +. item.w > cols ->
            let next = Num.min stop (row_past item.y hit) in
            if next > item.y then begin
              item.y <- next;
              search (blocker_of placed item)
            end
            else blocker
          | _ -> blocker
        in
        search blocker
      end
    in
    (match blocker with
    | Some hit when item.y = previous ->
      let past = row_past item.y hit in
      if past > item.y then item.y <- past
    | _ -> ());
    move_toward_origin placed item horizontal
  end

let compact_item placed (item : layout_item) axis cols max_y context =
  item.x <- Num.max item.x 0.;
  item.y <- Num.max item.y 0.;
  if axis.is_vertical then item.y <- Num.min max_y item.y;
  move_toward_origin placed item axis;
  let rec resolve () =
    match blocker_of placed item with
    | None -> ()
    | Some hit ->
      resolve_collision context item (axis.pos hit +. axis.size hit) axis (index_of context item);
      if not axis.is_vertical then wrap_overflow placed item cols context;
      resolve ()
  in
  resolve ();
  axis.set_pos item (Num.max (axis.pos item) 0.)

let compact_along axis layout ~cols =
  let layout = normalize layout in
  let fixed = statics layout in
  let has_statics = Array.length fixed > 0 in
  let max_y = ref (if axis.is_vertical then bottom fixed else 0.) in
  let sorted = Array.copy layout in
  Array.stable_sort axis.compare sorted;
  let count = Array.length sorted in
  let original_indices = Identity.create () in
  Array.iteri
    (fun index item ->
      if not (Identity.mem original_indices item) then Identity.replace original_indices item index)
    layout;
  let first_indices = Table.Names.create 64 in
  Array.iteri
    (fun index (item : layout_item) ->
      if not (Table.Names.mem first_indices item.i) then Table.Names.replace first_indices item.i index)
    sorted;
  let indexed = Lane_index.indexable sorted cols && Lane_index.is_worthwhile sorted axis in
  let items = Vec.of_array fixed in
  let index = if indexed then Some (Lane_index.make items axis count) else None in
  let pending = if indexed && has_statics then Some (Lane_index.make (Vec.of_array sorted) axis count) else None in
  Option.iter (fun placed -> Array.iteri (fun index _ -> Lane_index.add placed index) fixed) index;
  Option.iter
    (fun pending ->
      Array.iteri (fun index (item : layout_item) -> if not item.static then Lane_index.add pending index) sorted)
    pending;
  let placed = { items; index } in
  let context = { layout = sorted; first_indices; has_statics; pending } in
  let out = Array.copy layout in
  Array.iter
    (fun original ->
      let item = clone_item original in
      if not item.static then begin
        compact_item placed item axis cols !max_y context;
        if axis.is_vertical then max_y := Num.max !max_y (item.y +. item.h);
        Vec.push items item;
        Option.iter (fun placed -> Lane_index.add placed (Vec.length items - 1)) index
      end;
      Option.iter (fun index -> out.(index) <- item) (Identity.find_opt original_indices original);
      item.moved <- false)
    sorted;
  out

let compact_vertical : layout -> cols:float -> layout = compact_along vertical
let compact_horizontal : layout -> cols:float -> layout = compact_along horizontal
let keep_places layout ~cols:_ = clone (normalize layout)

let compactor_for ?(allow_overlap = false) ?(prevent_collision = false) compact_type =
  { compact_type;
    allow_overlap;
    prevent_collision;
    compact =
      (match compact_type with
      | Vertical when not allow_overlap -> compact_vertical
      | Horizontal when not allow_overlap -> compact_horizontal
      | _ -> keep_places) }

let default = compactor_for Vertical

let is_same a b =
  a == b
  || a.compact_type = b.compact_type && a.allow_overlap = b.allow_overlap
     && a.prevent_collision = b.prevent_collision && a.compact == b.compact
