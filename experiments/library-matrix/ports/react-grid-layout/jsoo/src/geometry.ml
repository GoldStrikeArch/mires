(* core/collision, core/geometry and core/layout. *)
open Model

let collides (a : layout_item) (b : layout_item) =
  (not (String.equal a.i b.i))
  && (not (a.x +. a.w <= b.x))
  && (not (a.x >= b.x +. b.w))
  && (not (a.y +. a.h <= b.y))
  && not (a.y >= b.y +. b.h)

let by (a : float) (b : float) = if a < b then -1 else if a > b then 1 else 0

(* The direction in which a layout is compacted, and the one across it. *)
type axis = {
  is_vertical : bool;
  pos : layout_item -> float;
  set_pos : layout_item -> float -> unit;
  size : layout_item -> float;
  cross : layout_item -> float;
  cross_size : layout_item -> float;
  compare : layout_item -> layout_item -> int;
}

let vertical =
  { is_vertical = true;
    pos = (fun item -> item.y);
    set_pos = (fun item y -> item.y <- y);
    size = (fun item -> item.h);
    cross = (fun item -> item.x);
    cross_size = (fun item -> item.w);
    compare = (fun a b -> if a.y <> b.y then by a.y b.y else by a.x b.x) }

let horizontal =
  { is_vertical = false;
    pos = (fun item -> item.x);
    set_pos = (fun item x -> item.x <- x);
    size = (fun item -> item.w);
    cross = (fun item -> item.y);
    cross_size = (fun item -> item.h);
    compare = (fun a b -> if a.x <> b.x then by a.x b.x else by a.y b.y) }

let bottom (layout : layout) =
  Array.fold_left (fun max (item : layout_item) -> if item.y +. item.h > max then item.y +. item.h else max) 0. layout

let statics (layout : layout) = Vec.filter (fun item -> item.static) layout
let clone_item (item : layout_item) = { item with i = item.i }
let clone (layout : layout) = Array.map clone_item layout
let find_by_id (layout : layout) id = Array.find_opt (fun (item : layout_item) -> String.equal item.i id) layout

let all_collisions (layout : layout) item = Vec.filter (fun other -> collides other item) layout

(* The layout with a changed copy of an item, and that copy. *)
let with_layout_item (layout : layout) id change =
  Option.map
    (fun found ->
      let item = change found in
      (Array.map (fun (other : layout_item) -> if String.equal other.i item.i then item else other) layout, item))
    (find_by_id layout id)

(* Replaces geometry that is not a number, and an infinite [y] by the rows below the layout. Returns
   the layout itself when there is nothing to replace. *)
let normalize ?(append_at_bottom = true) (layout : layout) =
  let output = ref layout in
  let replace index item =
    if !output == layout then output := Array.copy layout;
    !output.(index) <- item
  in
  let bottom = ref 0. in
  let append = ref false in
  let finite value fallback = if Float.is_finite value then value else fallback in
  Array.iteri
    (fun index (item : layout_item) ->
      let x = finite item.x 0. in
      let y = if Float.is_finite item.y || item.y = infinity then item.y else 0. in
      let w = finite item.w 1. in
      let h = finite item.h 1. in
      if y = infinity then append := true else bottom := Num.max !bottom (y +. h);
      if not (x = item.x && y = item.y && w = item.w && h = item.h) then replace index { item with x; y; w; h })
    layout;
  if !append && append_at_bottom then
    Array.iteri
      (fun index (item : layout_item) ->
        if item.y = infinity then begin
          replace index { item with y = !bottom };
          bottom := !bottom +. item.h
        end)
      !output;
  !output

let normalize_in_place (layout : layout) ~append_at_bottom =
  let normalized = normalize layout ~append_at_bottom in
  if normalized != layout then
    Array.iter2
      (fun (item : layout_item) (from : layout_item) ->
        if from != item then begin
          item.x <- from.x;
          item.y <- from.y;
          item.w <- from.w;
          item.h <- from.h
        end)
      layout normalized

(* [y +. steps], rounded as if the rows had been added one at a time. *)
let advance_rows y steps =
  let rec advance y steps =
    if steps <= 0. then y
    else if Float.is_integer y then y +. steps
    else begin
      let boundary = if y < 1. then 1. else Float.pow 2. (Float.floor (Num.log2 y) +. 1.) in
      let within_range = Num.min steps (Float.ceil (boundary -. y) -. 1.) in
      let y, steps = if within_range > 0. then (y +. within_range, steps -. within_range) else (y, steps) in
      if steps > 0. then advance (y +. 1.) (steps -. 1.) else y
    end
  in
  if Float.is_integer y || not (Float.is_finite steps) then y +. steps
  else if y < 0. then
    let first = Num.min steps (Float.ceil (-.y)) in
    advance (y +. first) (steps -. first)
  else advance y steps

(* The slot in [low, high) of the first element for which [before] is false. *)
let rec partition_point before low high =
  if low >= high then low
  else
    let mid = (low + high) / 2 in
    if before mid then partition_point before (mid + 1) high else partition_point before low mid

type blocker = { blocker : layout_item; order : int }

(* Moves a static item down until it is free of the items before it. *)
let correct_static (item : layout_item) (colliders : layout_item Vec.t) =
  let blockers = Vec.create () in
  Vec.iteri
    (fun order (other : layout_item) ->
      if not (String.equal other.i item.i || other.x +. other.w <= item.x || other.x >= item.x +. item.w) then
        Vec.push blockers { blocker = other; order })
    colliders;
  Vec.stable_sort (fun a b -> by a.blocker.y b.blocker.y) blockers;
  let active = Vec.create () in
  let next = ref 0 in
  let first_active () = if Vec.length active = 0 then None else Some (Vec.get active 0).blocker in
  let rec settle () =
    while !next < Vec.length blockers && not (item.y +. item.h <= (Vec.get blockers !next).blocker.y) do
      let blocker = Vec.get blockers !next in
      let slot =
        partition_point (fun mid -> (Vec.get active mid).order < blocker.order) 0 (Vec.length active)
      in
      Vec.insert active slot blocker;
      incr next
    done;
    let rec drop_passed () =
      match first_active () with
      | Some first when item.y >= first.y +. first.h ->
        Vec.remove_at active 0;
        drop_passed ()
      | first -> first
    in
    match drop_passed () with
    | None -> ()
    | Some first ->
      item.y <- advance_rows item.y (Num.max 1. (Float.ceil (first.y +. first.h -. item.y)));
      settle ()
  in
  settle ()

let correct_bounds (layout : layout) ~cols =
  normalize_in_place layout ~append_at_bottom:false;
  let collides_with = Vec.of_array (statics layout) in
  Array.iter
    (fun (item : layout_item) ->
      if item.x +. item.w > cols then item.x <- cols -. item.w;
      if item.x < 0. then begin
        item.x <- 0.;
        item.w <- cols
      end;
      if item.y = infinity then
        item.y <-
          bottom (Vec.filter (fun (other : layout_item) -> Float.is_finite other.y) (Vec.to_array collides_with));
      if item.static then correct_static item collides_with else Vec.push collides_with item)
    layout;
  layout
