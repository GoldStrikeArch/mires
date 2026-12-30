(* react/utils: keeping a layout in step with the grid's children. *)
open Model
open Geometry

let is_same_children a b =
  let a = React.Children.to_array a in
  let b = React.Children.to_array b in
  Array.length a = Array.length b
  && Array.for_all2 (fun a b -> Same.is_same_option String.equal (Elements.key_of a) (Elements.key_of b)) a b

let each_child children visit =
  React.Children.iter children (fun child ->
      if React.is_valid_element child then Option.iter (fun key -> visit key child) (Elements.key_of child))

(* The items of [initial] in the order of the children. A child without one is placed by its
   [data-grid], or below the others. *)
let synchronize initial children ~cols ~max_rows (compactor : compactor) =
  let existing = Same.index_by_id initial in
  let layout = Vec.create () in
  each_child children (fun i child ->
      Vec.push layout
        (match (Table.Names.find_opt existing i, Elements.data_grid_of child) with
        | Some found, _ -> clone_item found
        | None, Some { x; y; w; h; min_w; max_w; min_h; max_h } ->
          let item = { (new_item i ~x ~y ~w ~h) with min_w; max_w; min_h; max_h } in
          (Constraints.bound_layout [| item |] ~cols ~max_rows).(0)
        | None, None -> new_item i ~x:0. ~y:(bottom (Vec.to_array layout)) ~w:1. ~h:1.));
  compactor.compact (correct_bounds (Vec.to_array layout) ~cols) ~cols

(* The current layout within new bounds, with the size limits its items were authored with. *)
let rebound (state : layout) (authored : layout) children ~cols ~max_rows =
  let from_props = Same.index_by_id authored in
  let from_children = Table.Names.create 64 in
  each_child children (fun key child ->
      Option.iter (fun (grid : data_grid) -> Table.Names.replace from_children key grid) (Elements.data_grid_of child));
  let authored_item (item : layout_item) =
    match (Table.Names.find_opt from_props item.i, Table.Names.find_opt from_children item.i) with
    | Some { min_w; max_w; min_h; max_h; _ }, _ -> { item with min_w; max_w; min_h; max_h }
    | None, Some { min_w; max_w; min_h; max_h; _ } -> { item with min_w; max_w; min_h; max_h }
    | None, None -> item
  in
  Constraints.bound_layout (Array.map authored_item state) ~cols ~max_rows
