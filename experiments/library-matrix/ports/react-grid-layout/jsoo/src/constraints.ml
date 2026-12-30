(* core/constraints and core/validation. *)
open Model
open Positions

let clamp_position (item : layout_item) ({ x; y } : cell) cols rows : cell =
  { x = clamp x 0. (Num.max 0. (cols -. item.w)); y = clamp y 0. (Num.max 0. (rows -. item.h)) }

let clamp_size (item : layout_item) handle ({ w; h } : size) cols rows : size =
  let max_w = if is_west handle then item.x +. item.w else cols -. item.x in
  let max_h = if is_north handle then item.y +. item.h else rows -. item.y in
  { w = clamp w 1. (Num.max 1. max_w); h = clamp h 1. (Num.max 1. max_h) }

let grid_bounds =
  { name = "gridBounds";
    constrain_position = Some (fun { cols; max_rows; _ } item cell -> clamp_position item cell cols max_rows);
    constrain_size = Some (fun { cols; max_rows; _ } item handle size -> clamp_size item handle size cols max_rows) }

let or_infinity = Option.value ~default:infinity
let or_one = Option.value ~default:1.

let min_max_size =
  { name = "minMaxSize";
    constrain_position = None;
    constrain_size =
      Some
        (fun _ { min_w; max_w; min_h; max_h; _ } _ { w; h } ->
          { w = clamp w (or_one min_w) (or_infinity max_w); h = clamp h (or_one min_h) (or_infinity max_h) }) }

let visible_rows { max_rows; container_height; row_height; margin = _, margin_y; _ } =
  let height = container_height () in
  if height > 0. then Float.floor ((height +. margin_y) /. (row_height +. margin_y)) else max_rows

let container_bounds =
  { name = "containerBounds";
    constrain_position = Some (fun context item cell -> clamp_position item cell context.cols (visible_rows context));
    constrain_size =
      Some (fun context item handle size -> clamp_size item handle size context.cols (visible_rows context)) }

let aspect_ratio ratio =
  { name = "aspectRatio(" ^ Num.text ratio ^ ")";
    constrain_position = None;
    constrain_size =
      Some
        (fun { cols; container_width; row_height; margin; max_rows; _ } _ _ { w; _ } ->
          let margin_x, margin_y = margin in
          let col_width =
            column_width
              { cols; container_width; row_height; margin; container_padding = (0., 0.); max_rows; direction = Ltr }
          in
          let pixel_height = ((col_width *. w) +. (margin_x *. Num.max 0. (w -. 1.))) /. ratio in
          { w; h = Num.max 1. (Num.round ((pixel_height +. margin_y) /. (row_height +. margin_y))) }) }

let snap_to_grid step_x step_y =
  if step_x <= 0. || step_y <= 0. then
    invalid_arg
      ("snapToGrid: step values must be positive (got stepX=" ^ Num.text step_x ^ ", stepY=" ^ Num.text step_y ^ ")");
  { name = "snapToGrid(" ^ Num.text step_x ^ ", " ^ Num.text step_y ^ ")";
    constrain_position =
      Some
        (fun _ _ { x; y } ->
          { x = Num.round (x /. step_x) *. step_x; y = Num.round (y /. step_y) *. step_y });
    constrain_size = None }

let default = [| grid_bounds; min_max_size |]

(* The constraints of the grid, then those of the item. *)
let apply_all apply constraints (item : layout_item) value =
  let value = Array.fold_left apply value constraints in
  match item.constraints with Some own -> Array.fold_left apply value own | None -> value

let apply_position constraints item cell context =
  let apply cell { constrain_position; _ } =
    match constrain_position with Some constrain -> constrain context item cell | None -> cell
  in
  apply_all apply constraints item cell

let apply_size constraints item size handle context =
  let apply size { constrain_size; _ } =
    match constrain_size with Some constrain -> constrain context item handle size | None -> size
  in
  apply_all apply constraints item size

let max_grid_rows = 10000.

let bounded value lower upper =
  if value = infinity then upper
  else if not (Float.is_finite value) then lower
  else Num.max lower (Num.min value upper)

let length value upper =
  if value = infinity then upper
  else if (not (Float.is_finite value)) || value <= 0. then 1.
  else Num.min value upper

let minimum value upper =
  if value = infinity then upper else if Float.is_finite value then Num.min value upper else 1.

let maximum value min =
  let lower = Option.value min ~default:0. in
  let raised = if Float.is_nan value || value < lower then lower else value in
  if raised > 0. then raised else Num.max 1. (or_one min)

let is_same_limit (a : float option) b =
  match (a, b) with Some a, Some b -> a = b | None, None -> true | Some _, None | None, Some _ -> false

(* The layout within the bounds of the grid, or the layout itself when it is already. *)
let bound_layout (layout : layout) ~cols ~max_rows =
  let width_limit = if Float.is_finite cols then Num.max 1. cols else 1. in
  let row_limit =
    if Float.is_finite max_rows then Num.max 1. (Num.min max_grid_rows max_rows) else max_grid_rows
  in
  let output = ref layout in
  Array.iteri
    (fun index (item : layout_item) ->
      let w = length item.w width_limit in
      let h = length item.h row_limit in
      let x = bounded item.x 0. (width_limit -. w) in
      let y = if item.y = infinity then infinity else bounded item.y 0. row_limit in
      let min_w = Option.map (fun value -> minimum value width_limit) item.min_w in
      let max_w = Option.map (fun value -> maximum value min_w) item.max_w in
      let min_h = Option.map (fun value -> minimum value row_limit) item.min_h in
      let max_h = Option.map (fun value -> maximum value min_h) item.max_h in
      let is_within =
        x = item.x && y = item.y && w = item.w && h = item.h
        && is_same_limit min_w item.min_w && is_same_limit max_w item.max_w
        && is_same_limit min_h item.min_h && is_same_limit max_h item.max_h
      in
      if not is_within then begin
        if !output == layout then output := Array.copy layout;
        !output.(index) <- { item with x; y; w; h; min_w; max_w; min_h; max_h }
      end)
    layout;
  !output
