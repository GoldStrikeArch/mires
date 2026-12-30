(* core/compaction/cellIndex: the items of each column (or row), sorted by position. *)
open Model
open Geometry

let max_columns = 48.
let min_indexed_items = 32
let max_lanes_per_item = 32.
let is_safe_integer value = Float.is_integer value && Float.abs value <= 9007199254740991.

(* Whether the index covers this layout: whole, unique and not too wide. *)
let indexable (layout : layout) cols =
  Array.length layout >= min_indexed_items
  && Float.is_integer cols && cols >= 1. && cols <= max_columns
  &&
  let ids = Table.Names.create 64 in
  let max_bottom = ref 0. in
  let total_h = ref 0. in
  Array.for_all
    (fun ({ i; x; y; w; h; _ } : layout_item) ->
      (not (Table.Names.mem ids i))
      && begin
           Table.Names.replace ids i ();
           Float.is_integer x && Float.is_integer y && Float.is_integer w && Float.is_integer h
         end
      && (not (x < 0. || y < 0. || w < 1. || h < 1. || w > cols || x +. w > max_columns))
      && is_safe_integer (y +. h)
      && begin
           max_bottom := Num.max !max_bottom (y +. h);
           total_h := !total_h +. h;
           is_safe_integer (!max_bottom +. (2. *. !total_h))
         end)
    layout

let is_worthwhile (layout : layout) axis =
  let lanes = ref 0. in
  let movable = ref 0 in
  Array.iter
    (fun (item : layout_item) ->
      if not item.static then incr movable;
      lanes := !lanes +. axis.cross_size item)
    layout;
  !lanes <= max_lanes_per_item *. float_of_int !movable

type t = {
  items : layout_item Vec.t;
  axis : axis;
  lanes : int Vec.t Table.Units.t;
  mutable longest : float;  (** The longest item added: how far before a query an overlap can start. *)
  mutable stamp : int;
  stamps : int array;
}

let make items axis capacity =
  { items; axis; lanes = Table.Units.create 16; longest = 0.; stamp = 0; stamps = Array.make capacity 0 }

(* The index is used for whole units only. *)
let each_unit t item visit =
  let first = int_of_float (t.axis.cross item) in
  for lane = first to first + int_of_float (t.axis.cross_size item) - 1 do
    visit lane
  done

let each_lane t item visit = each_unit t item (fun unit -> Option.iter visit (Table.Units.find_opt t.lanes unit))

(* The first slot of the lane whose item starts at or after [from]. *)
let lower_bound t lane from =
  partition_point (fun mid -> t.axis.pos (Vec.get t.items (Vec.get lane mid)) < from) 0 (Vec.length lane)

let add t index =
  let added = Vec.get t.items index in
  t.longest <- Num.max t.longest (t.axis.size added);
  each_unit t added (fun unit ->
      let lane =
        match Table.Units.find_opt t.lanes unit with
        | Some lane -> lane
        | None ->
          let lane = Vec.create () in
          Table.Units.replace t.lanes unit lane;
          lane
      in
      Vec.insert lane (lower_bound t lane (t.axis.pos added +. 1.)) index)

let remove t index =
  let removed = Vec.get t.items index in
  each_lane t removed (fun lane ->
      let rec go k =
        if k < Vec.length lane then if Vec.get lane k = index then Vec.remove_at lane k else go (k + 1)
      in
      go (lower_bound t lane (t.axis.pos removed)))

let overlapping t query visit =
  let { pos; size; _ } = t.axis in
  let from = pos query in
  let until = from +. size query in
  each_lane t query (fun lane ->
      let rec go k =
        if k < Vec.length lane then begin
          let index = Vec.get lane k in
          let other = Vec.get t.items index in
          if pos other < until then begin
            if pos other +. size other > from then visit index;
            go (k + 1)
          end
        end
      in
      go (lower_bound t lane (from -. t.longest +. 1.)))

(* The colliding item with the lowest index. *)
let first_collision t query =
  let first = ref None in
  overlapping t query (fun index ->
      match !first with Some lowest when lowest <= index -> () | _ -> first := Some index);
  Option.map (Vec.get t.items) !first

(* The indices after [after] of the items that collide with [query], in order. *)
let collisions_after t query after =
  t.stamp <- t.stamp + 1;
  let { stamp; stamps; _ } = t in
  let found = Vec.create () in
  overlapping t query (fun index ->
      if index > after && stamps.(index) <> stamp then begin
        stamps.(index) <- stamp;
        Vec.push found index
      end);
  Vec.stable_sort Int.compare found;
  found

(* Where [query], which collides with nothing, stops on its way to 0: the first position that
   collides, so that the caller resolves it and pushes later items. *)
let stop_position t query =
  let { pos; size; _ } = t.axis in
  let best = ref 0. in
  each_lane t query (fun lane ->
      let rec go k =
        if k >= 0 then begin
          let other = Vec.get t.items (Vec.get lane k) in
          if pos other +. t.longest > !best then begin
            best := Num.max !best (pos other +. size other);
            go (k - 1)
          end
        end
      in
      go (lower_bound t lane (pos query) - 1));
  if !best > 0. then !best -. 1. else 0.
