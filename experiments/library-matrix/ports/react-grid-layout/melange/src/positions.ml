(* core/calculate and core/position: between grid units and pixels. *)
open Model

let clamp value lower upper = Num.max (Num.min value upper) lower

let column_width { container_width; margin = margin_x, _; container_padding = padding_x, _; cols; _ } =
  (container_width -. (margin_x *. (cols -. 1.)) -. (padding_x *. 2.)) /. cols

let units_to_pixels units unit_size margin =
  if Float.is_finite units then Num.round ((unit_size *. units) +. (Num.max 0. (units -. 1.) *. margin)) else units

(* Where an item is while nothing moves it. A gap between neighbours is always one margin wide,
   whatever the rounding. *)
let resting_rect geometry x y w h : rect =
  let { margin = margin_x, margin_y; container_padding = padding_x, padding_y; row_height; _ } = geometry in
  let col_width = column_width geometry in
  let span units start length unit_size margin padding =
    let size = units_to_pixels length unit_size margin in
    if Float.is_finite length then begin
      let next = Num.round (((unit_size +. margin) *. (units +. length)) +. padding) in
      let gap = next -. start -. size in
      if gap <> margin then size +. (gap -. margin) else size
    end
    else size
  in
  let top = Num.round (((row_height +. margin_y) *. y) +. padding_y) in
  let left = Num.round (((col_width +. margin_x) *. x) +. padding_x) in
  let width = span x left w col_width margin_x padding_x in
  let height = span y top h row_height margin_y padding_y in
  let left =
    match geometry.direction with
    | Rtl -> Num.round geometry.container_width -. left -. width
    | Ltr -> left
  in
  { top; left; width; height }

type live = Resting | Dragged of point | Resized of rect

let item_rect geometry x y w h live : rect =
  match live with
  | Resting -> resting_rect geometry x y w h
  | Dragged { left; top } ->
    let { margin = margin_x, margin_y; row_height; _ } = geometry in
    { top = Num.round top;
      left = Num.round left;
      width = units_to_pixels w (column_width geometry) margin_x;
      height = units_to_pixels h row_height margin_y }
  | Resized { left; top; width; height } ->
    { top = Num.round top; left = Num.round left; width = Num.round width; height = Num.round height }

let cell_at geometry ({ left; top } : point) ~w : cell =
  let { margin = margin_x, margin_y; container_padding = padding_x, padding_y; row_height; _ } = geometry in
  let col_width = column_width geometry in
  let logical_left =
    match geometry.direction with
    | Rtl -> geometry.container_width -. left -. units_to_pixels w col_width margin_x
    | Ltr -> left
  in
  { x = Num.round ((logical_left -. padding_x) /. (col_width +. margin_x));
    y = Num.round ((top -. padding_y) /. (row_height +. margin_y)) }

let size_of geometry ({ width; height; _ } : rect) : size =
  let { margin = margin_x, margin_y; row_height; _ } = geometry in
  let col_width = column_width geometry in
  { w = Num.max 1. (Num.round ((width +. margin_x) /. (col_width +. margin_x)));
    h = Num.max 1. (Num.round ((height +. margin_y) /. (row_height +. margin_y))) }

let resize_in_direction handle (current : rect) ({ width; height } : extent) container_width : rect =
  let left, width =
    if is_east handle then
      (Num.max 0. current.left, if current.left +. width > container_width then current.width else width)
    else if is_west handle then
      let right = current.left +. current.width in
      let left = right -. width in
      if left < 0. then (0., right) else (left, width)
    else (current.left, width)
  in
  let top = if is_west handle then Num.max 0. current.top else current.top in
  let top = if is_north handle then current.top -. (height -. current.height) else top in
  let top, height =
    if is_north handle || is_south handle then (Num.max 0. top, if top < 0. then current.height else height)
    else (top, height)
  in
  { left; top; width; height }
