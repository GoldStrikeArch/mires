(* react/components/edgeScroll: scrolls the ancestors while the pointer stays near their edges. *)
type t = { feed : float -> float -> unit; stop : unit -> unit }
type sideways = { element : Page.element; is_rtl : bool }

let threshold = 50.
let step_size = 12.
let scrolls overflow = overflow = "auto" || overflow = "scroll"

let axis_step pointer start stop scroll min_scroll max_scroll =
  if pointer < start +. threshold && scroll > min_scroll then -.step_size
  else if pointer > stop -. threshold && scroll < max_scroll then step_size
  else 0.

let make node =
  let sideways = Vec.create () in
  let upright = Vec.create () in
  let rec collect element =
    let { overflow_x; overflow_y; direction } : Page.computed_style = Page.computed_style element in
    if scrolls overflow_x then Vec.push sideways { element; is_rtl = direction = "rtl" };
    if scrolls overflow_y then Vec.push upright element;
    Option.iter collect (Page.parent_element element)
  in
  collect node;
  let frame = ref None in
  let last_x = ref 0. in
  let last_y = ref 0. in
  let running = ref false in
  let rec step () =
    let x = Vec.find_opt (fun { element; _ } -> Page.scroll_width element > Page.client_width element) sideways in
    let y = Vec.find_opt (fun element -> Page.scroll_height element > Page.client_height element) upright in
    Option.iter
      (fun element ->
        let { top; bottom; _ } : Page.dom_rect = Page.rect_of element in
        let range = Page.scroll_height element -. Page.client_height element in
        let dy = axis_step !last_y top bottom (Page.scroll_top element) 0. range in
        if dy <> 0. then Page.set_scroll_top element (Page.scroll_top element +. dy))
      y;
    Option.iter
      (fun { element; is_rtl } ->
        let { left; right; _ } : Page.dom_rect = Page.rect_of element in
        let range = Page.scroll_width element -. Page.client_width element in
        let low, high = if is_rtl then (-.range, 0.) else (0., range) in
        let dx = axis_step !last_x left right (Page.scroll_left element) low high in
        if dx <> 0. then Page.set_scroll_left element (Page.scroll_left element +. dx))
      x;
    if !running then frame := Some (Page.request_animation_frame step)
  in
  let feed x y =
    last_x := x;
    last_y := y;
    if (not !running) && Vec.length sideways + Vec.length upright > 0 then begin
      running := true;
      frame := Some (Page.request_animation_frame step)
    end
  in
  let stop () =
    running := false;
    Option.iter Page.cancel_animation_frame !frame;
    frame := None
  in
  { feed; stop }
