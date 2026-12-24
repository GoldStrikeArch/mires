(* The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start. *)
open Js_of_ocaml

module Flat = struct
  type t = Typed_array.float64Array Js.t

  let create (length : int) : t = new%js Typed_array.float64Array length
  let length (flat : t) = flat##.length
  let get (flat : t) index : float = Js.to_float (Typed_array.unsafe_get flat index)
  let set (flat : t) index (value : float) = Typed_array.set flat index (Js.float value)

  let copy_prefix ~(from : t) ~(into : t) length =
    into##set_fromTypedArray (from##subarray 0 length) 0
end

module Sizes = Hashtbl.Make (struct
  type t = int

  let equal = Int.equal
  let hash key = key
end)

type virtual_item = { index : int; key : int; start : float; size : float; finish : float; lane : int }
type range = { start_index : int; end_index : int }
type extent = { from_index : int; to_index : int; overscan : int; count : int; lanes : int }
type rect = { width : float; height : float }
type direction = Idle | Forward | Backward
type lane_assignment_mode = Estimate | Measured
type align = Start | Center | End | Auto
type scroll_event_kind = Spurious | Read_back | External

(* [flat] holds start and size of every row, [keys] its key, [items] its item once it was read
   ([unread] before that) and [built] the indices of the rows with an item. *)
type measurements = { flat : Flat.t; keys : int array; items : virtual_item array; built : int Dynarray.t }

let unread = { index = -1; key = -1; start = 0.; size = 0.; finish = 0.; lane = 0 }

type measurement_options = {
  count : int;
  padding_start : float;
  scroll_margin : float;
  get_item_key : int -> int;
  enabled : bool;
  lanes : int;
  lane_assignment_mode : lane_assignment_mode;
  gap : float;
}

type resize = { index : int; delta : float; lane : int }
type pending_write = { mutable target : float }
type measurement_deps = { options : measurement_options; version : int }

type range_deps = {
  measurements : measurements;
  outer_size : float;
  scroll_offset : float;
  lanes : int;
  list_end : float;
  trailing : float;
}

type notify_deps = { is_scrolling : bool; first : int option; last : int option }

type index_deps = {
  range_extractor : extent -> int array;
  overscan : int;
  count : int;
  first : int option;
  last : int option;
  lanes : int;
}

type item_deps = { indexes : int array; measurements : measurements; hold : float }

type t = {
  mutable options : options;
  mutable own_initial_offset : bool;
  mutable detached_from : Page.node option;
  mutable last_seen_offset : float option;
  mutable scroll_element : Page.node option;
  mutable target_window : Page.any option;
  mutable unsubs : (unit -> unit) list;
  mutable is_scrolling : bool;
  mutable scroll_direction : direction;
  mutable scroll_rect : rect option;
  mutable scroll_offset : float option;
  mutable measurements_cache : measurements;
  item_size_cache : float Sizes.t;
  mutable item_size_cache_version : int;
  mutable built_measurement_options : measurement_options option;
  mutable built_item_size_cache_version : int;
  mutable pending_resizes : resize Dynarray.t;
  mutable pending_min : int option;
  mutable hold_offset : float;
  mutable reported_overscroll : bool;
  mutable trailing : float;
  mutable drawn_list_end : float;
  mutable pending_write : pending_write option;
  mutable touching : bool;
  mutable range : range option;
  mutable should_adjust_scroll_position_on_item_size_change : (virtual_item -> float -> t -> bool) option;
  maybe_notify_memo : (notify_deps, unit) Memo.t;
  measurement_options_memo : (measurement_options, measurement_options option) Memo.t;
  measurements_memo : (measurement_deps, measurements) Memo.t;
  range_memo : (range_deps, range option) Memo.t;
  indexes_memo : (index_deps, int array) Memo.t;
  items_memo : (item_deps, virtual_item array) Memo.t;
}

and options = {
  count : int;
  get_scroll_element : unit -> Page.node option;
  estimate_size : int -> float;
  initial_offset : float;
  overscan : int;
  padding_start : float;
  padding_end : float;
  scroll_padding_start : float;
  scroll_padding_end : float;
  get_item_key : int -> int;
  range_extractor : extent -> int array;
  on_change : t -> bool -> unit;
  initial_rect : rect;
  scroll_margin : float;
  gap : float;
  lanes : int;
  is_scrolling_reset_delay : int;
  enabled : bool;
  lane_assignment_mode : lane_assignment_mode;
}

(* What the caller passes on every render. *)
type config = {
  count : int;
  get_scroll_element : unit -> Page.node option;
  estimate_size : int -> float;
  overscan : int option;
  initial_offset : float option;
  on_change : (t -> bool -> unit) option;
}

let float_max (a : float) b = if a >= b then a else b
let float_min (a : float) b = if a <= b then a else b
let float_round value = Float.floor (value +. 0.5)
let some_node = function Some _ -> true | None -> false

let same_node (a : Page.node option) b =
  match (a, b) with Some a, Some b -> a == b | None, None -> true | _ -> false

let same_index (a : int option) b =
  match (a, b) with Some a, Some b -> a = b | None, None -> true | _ -> false

let default_key_extractor (index : int) = index

let default_range_extractor (range : extent) =
  let overscan = range.overscan * Int.max range.lanes 1 in
  let first = Int.max (range.from_index - overscan) 0 in
  let last = Int.min (range.to_index + overscan) (range.count - 1) in
  Array.init (last - first + 1) (fun k -> first + k)

let merge_options (config : config) : options =
  {
    count = config.count;
    get_scroll_element = config.get_scroll_element;
    estimate_size = config.estimate_size;
    initial_offset = (match config.initial_offset with Some offset -> offset | None -> 0.);
    overscan = (match config.overscan with Some overscan -> overscan | None -> 1);
    padding_start = 0.;
    padding_end = 0.;
    scroll_padding_start = 0.;
    scroll_padding_end = 0.;
    get_item_key = default_key_extractor;
    range_extractor = default_range_extractor;
    on_change = (match config.on_change with Some on_change -> on_change | None -> fun _ _ -> ());
    initial_rect = { width = 0.; height = 0. };
    scroll_margin = 0.;
    gap = 0.;
    lanes = 1;
    is_scrolling_reset_delay = 150;
    enabled = true;
    lane_assignment_mode = Estimate;
  }

let set_options (v : t) (config : config) =
  v.own_initial_offset <- Option.is_some config.initial_offset;
  v.options <- merge_options config

let same_notify (a : notify_deps) (b : notify_deps) =
  a.is_scrolling = b.is_scrolling && same_index a.first b.first && same_index a.last b.last

let same_options (a : measurement_options) (b : measurement_options) =
  a.count = b.count
  && a.padding_start = b.padding_start
  && a.scroll_margin = b.scroll_margin
  && a.get_item_key == b.get_item_key
  && a.enabled = b.enabled && a.lanes = b.lanes
  && a.lane_assignment_mode == b.lane_assignment_mode
  && a.gap = b.gap

let same_measurements (a : measurement_deps) (b : measurement_deps) =
  a.options == b.options && a.version = b.version

let same_range (a : range_deps) (b : range_deps) =
  a.measurements == b.measurements
  && a.outer_size = b.outer_size
  && a.scroll_offset = b.scroll_offset
  && a.lanes = b.lanes && a.list_end = b.list_end && a.trailing = b.trailing

let same_indexes (a : index_deps) (b : index_deps) =
  a.range_extractor == b.range_extractor
  && a.overscan = b.overscan && a.count = b.count && same_index a.first b.first && same_index a.last b.last && a.lanes = b.lanes

let same_items (a : item_deps) (b : item_deps) =
  a.indexes == b.indexes && a.measurements == b.measurements && a.hold = b.hold

let no_measurements () = { flat = Flat.create 0; keys = [||]; items = [||]; built = Dynarray.create () }

let make (config : config) : t =
  let empty = no_measurements () in
  {
    options = merge_options config;
    own_initial_offset = Option.is_some config.initial_offset;
    detached_from = None;
    last_seen_offset = None;
    scroll_element = None;
    target_window = None;
    unsubs = [];
    is_scrolling = false;
    scroll_direction = Idle;
    scroll_rect = None;
    scroll_offset = None;
    measurements_cache = empty;
    item_size_cache = Sizes.create 16;
    item_size_cache_version = 0;
    built_measurement_options = None;
    built_item_size_cache_version = -1;
    pending_resizes = Dynarray.create ();
    pending_min = None;
    hold_offset = 0.;
    reported_overscroll = false;
    trailing = 0.;
    drawn_list_end = infinity;
    pending_write = None;
    touching = false;
    range = None;
    should_adjust_scroll_position_on_item_size_change = None;
    maybe_notify_memo =
      Memo.make ~deps:{ is_scrolling = false; first = None; last = None } same_notify ();
    measurement_options_memo = Memo.make same_options None;
    measurements_memo = Memo.make same_measurements empty;
    range_memo = Memo.make same_range None;
    indexes_memo = Memo.make same_indexes [||];
    items_memo = Memo.make same_items [||];
  }

let notify (v : t) sync = v.options.on_change v sync
let is_index_in_range (v : t) index = index >= 0 && index < v.options.count

(* Reads the item of a row and builds it on the first read. *)
let item_at measurements index =
  let item = Array.unsafe_get measurements.items index in
  if item != unread then item
  else begin
    let start = Flat.get measurements.flat (index * 2) in
    let size = Flat.get measurements.flat ((index * 2) + 1) in
    let key = Array.unsafe_get measurements.keys index in
    let item = { index; key; start; size; finish = start +. size; lane = 0 } in
    Array.unsafe_set measurements.items index item;
    Dynarray.add_last measurements.built index;
    item
  end

let get_size (v : t) =
  if not v.options.enabled then begin
    v.scroll_rect <- None;
    0.
  end
  else begin
    let rect = match v.scroll_rect with Some rect -> rect | None -> v.options.initial_rect in
    v.scroll_rect <- Some rect;
    rect.height
  end

let get_scroll_offset (v : t) =
  if not v.options.enabled then begin
    v.scroll_offset <- None;
    0.
  end
  else begin
    let offset = match v.scroll_offset with Some offset -> offset | None -> v.options.initial_offset in
    v.scroll_offset <- Some offset;
    offset
  end

let get_measurement_options (v : t) =
  let { count; padding_start; scroll_margin; get_item_key; enabled; lanes; lane_assignment_mode; gap; _ } = v.options in
  let deps : measurement_options =
    { count; padding_start; scroll_margin; get_item_key; enabled; lanes; lane_assignment_mode; gap }
  in
  let memo = v.measurement_options_memo in
  if Memo.changed memo deps then begin
    v.pending_min <- None;
    memo.result <- Some { deps with count }
  end;
  match memo.result with Some options -> options | None -> deps

let only_pending_resizes_since_build (v : t) =
  v.item_size_cache_version = v.built_item_size_cache_version + Dynarray.length v.pending_resizes

let is_built_with_current_options (v : t) =
  match v.built_measurement_options with Some built -> get_measurement_options v == built | None -> false

let can_shift_from_pending_resizes (v : t) =
  v.options.lanes = 1 && is_built_with_current_options v && only_pending_resizes_since_build v

let size_of (v : t) index key =
  match Sizes.find_opt v.item_size_cache key with
  | Some measured -> measured
  | None -> v.options.estimate_size index

(* Only sizes changed: every later row moves by the resizes before it. *)
let shift_measurements (v : t) (resizes : resize Dynarray.t) count =
  let { flat; keys; items; built } = v.measurements_cache in
  let resized_rows = List.map (fun (resize : resize) -> resize.index) (Dynarray.to_list resizes) in
  let indices = Array.of_list (List.sort_uniq Int.compare resized_rows) in
  let deltas =
    Array.map
      (fun index ->
        let size = size_of v index (Array.unsafe_get keys index) in
        let delta = size -. Flat.get flat ((index * 2) + 1) in
        Flat.set flat ((index * 2) + 1) size;
        delta)
      indices
  in
  let resized = Array.length indices in
  let shift = ref 0. in
  for k = 0 to resized - 1 do
    shift := !shift +. Array.unsafe_get deltas k;
    let by = !shift in
    if by <> 0. then begin
      let last = if k + 1 < resized then Array.unsafe_get indices (k + 1) else count - 1 in
      for i = Array.unsafe_get indices k + 1 to last do
        Flat.set flat (i * 2) (Flat.get flat (i * 2) +. by)
      done
    end
  done;
  let first = Array.unsafe_get indices 0 in
  let kept = ref 0 in
  for b = 0 to Dynarray.length built - 1 do
    let index = Dynarray.get built b in
    if index < first then begin
      Dynarray.set built !kept index;
      incr kept
    end
    else Array.unsafe_set items index unread
  done;
  Dynarray.truncate built !kept;
  { flat; keys; items; built }

let rebuild_measurements (v : t) (options : measurement_options) min =
  let ({ count; padding_start; scroll_margin; get_item_key; gap; _ } : measurement_options) = options in
  let previous = v.measurements_cache in
  let need = count * 2 in
  let flat =
    if Flat.length previous.flat < need then begin
      let next = Flat.create need in
      if min > 0 then Flat.copy_prefix ~from:previous.flat ~into:next (min * 2);
      next
    end
    else previous.flat
  in
  let keys = if min = 0 then Array.make count 0 else Array.copy previous.keys in
  let items =
    if min = 0 then Array.make count unread
    else begin
      let kept = Array.copy previous.items in
      Array.fill kept min (count - min) unread;
      kept
    end
  in
  let running_start =
    ref
      (if min = 0 then padding_start +. scroll_margin
       else Flat.get flat ((min - 1) * 2) +. Flat.get flat (((min - 1) * 2) + 1) +. gap)
  in
  for i = min to count - 1 do
    let key = get_item_key i in
    Array.unsafe_set keys i key;
    let size = size_of v i key in
    Flat.set flat (i * 2) !running_start;
    Flat.set flat ((i * 2) + 1) size;
    running_start := !running_start +. size +. gap
  done;
  let built = if min = 0 then Dynarray.create () else Dynarray.filter (fun index -> index < min) previous.built in
  { flat; keys; items; built }

let get_measurements (v : t) =
  let options = get_measurement_options v in
  let version = v.item_size_cache_version in
  let memo = v.measurements_memo in
  if Memo.changed memo { options; version } then begin
    let resizes = v.pending_resizes in
    let shift =
      Dynarray.length resizes > 0
      && can_shift_from_pending_resizes v
      && Dynarray.for_all
           (fun ({ index; _ } : resize) ->
             Array.unsafe_get v.measurements_cache.keys index = options.get_item_key index)
           resizes
    in
    v.built_measurement_options <- Some options;
    v.built_item_size_cache_version <- version;
    v.pending_resizes <- Dynarray.create ();
    if options.enabled then begin
      let min = match v.pending_min with Some min -> min | None -> 0 in
      v.pending_min <- None;
      v.measurements_cache <-
        (if shift then shift_measurements v resizes options.count else rebuild_measurements v options min)
    end
    else begin
      v.measurements_cache <- no_measurements ();
      Sizes.reset v.item_size_cache
    end;
    memo.result <- v.measurements_cache
  end;
  memo.result

let get_layout_total_size (v : t) =
  let { flat; items; _ } = get_measurements v in
  let { scroll_margin; padding_start; padding_end; _ } = v.options in
  let count = Array.length items in
  let finish =
    if count = 0 then scroll_margin +. padding_start
    else Flat.get flat ((count - 1) * 2) +. Flat.get flat (((count - 1) * 2) + 1)
  in
  float_max (finish -. scroll_margin +. padding_end) 0.

(* The last row that starts at or before [value]. *)
let find_nearest_binary_search flat high value =
  let low = ref 0 and high = ref high and found = ref (-1) in
  while !found < 0 && !low <= !high do
    let middle = (!low + !high) / 2 in
    let current = Flat.get flat (middle * 2) in
    if current < value then low := middle + 1 else if current > value then high := middle - 1 else found := middle
  done;
  if !found >= 0 then !found else if !low > 0 then !low - 1 else 0

let find_range { flat; items; _ } outer_size scroll_offset lanes =
  let last_index = Array.length items - 1 in
  if Array.length items <= lanes then { start_index = 0; end_index = last_index }
  else begin
    let start_index = find_nearest_binary_search flat last_index scroll_offset in
    let end_index = ref start_index in
    let limit = scroll_offset +. outer_size in
    while
      !end_index < last_index
      && Flat.get flat (!end_index * 2) +. Flat.get flat ((!end_index * 2) + 1) < limit
    do
      incr end_index
    done;
    { start_index; end_index = !end_index }
  end

let calculate_range (v : t) =
  let measurements = get_measurements v in
  let outer_size = get_size v in
  let scroll_offset = get_scroll_offset v in
  let lanes = v.options.lanes in
  let list_end = get_layout_total_size v +. v.options.scroll_margin in
  let trailing = v.trailing in
  let memo = v.range_memo in
  if Memo.changed memo { measurements; outer_size; scroll_offset; lanes; list_end; trailing } then begin
    v.range <-
      (if Array.length measurements.items = 0 || outer_size = 0. then None
       else
         let max_scroll_offset = float_max (list_end +. trailing -. outer_size) 0. in
         Some (find_range measurements outer_size (float_min scroll_offset max_scroll_offset) lanes));
    memo.result <- v.range
  end;
  memo.result

let notify_deps (v : t) range : notify_deps =
  match range with
  | Some { start_index; end_index } ->
      { is_scrolling = v.is_scrolling; first = Some start_index; last = Some end_index }
  | None -> { is_scrolling = v.is_scrolling; first = None; last = None }

let maybe_notify (v : t) =
  ignore (calculate_range v);
  let deps = notify_deps v v.range in
  if Memo.changed v.maybe_notify_memo deps then notify v deps.is_scrolling

let get_virtual_indexes (v : t) =
  let rendered = notify_deps v (calculate_range v) in
  v.maybe_notify_memo.deps <- Some rendered;
  let ({ range_extractor; overscan; count; lanes; _ } : options) = v.options in
  let { first; last; _ } : notify_deps = rendered in
  let memo = v.indexes_memo in
  if Memo.changed memo { range_extractor; overscan; count; first; last; lanes } then
    memo.result <-
      (match (first, last) with
      | Some from_index, Some to_index ->
          range_extractor { from_index; to_index; overscan; count; lanes }
      | _ -> [||]);
  memo.result

let get_virtual_items (v : t) =
  let indexes = get_virtual_indexes v in
  let measurements = get_measurements v in
  let hold = v.hold_offset in
  let memo = v.items_memo in
  if Memo.changed memo { indexes; measurements; hold } then begin
    memo.result <-
      Array.map
        (fun index ->
          let item = item_at measurements index in
          if hold = 0. then item else { item with start = item.start -. hold; finish = item.finish -. hold })
        indexes
  end;
  memo.result

let get_total_size (v : t) =
  let total = float_max (get_layout_total_size v -. v.hold_offset) 0. in
  v.drawn_list_end <- total +. v.options.scroll_margin;
  total

let element_max_scroll_offset (v : t) =
  match v.scroll_element with
  | Some element ->
      let scroll_height = Page.scroll_height element in
      Some (scroll_height -. Page.client_height element)
  | None -> None

let get_max_scroll_offset (v : t) =
  (match element_max_scroll_offset v with Some max -> max | None -> 0.) +. v.hold_offset

(* Space the element scrolls past the drawn list, such as its padding. *)
let read_trailing (v : t) element_max =
  match element_max with
  | Some element_max ->
      let trailing = element_max +. get_size v -. v.drawn_list_end in
      v.trailing <- (if trailing > 0. then trailing else 0.)
  | None -> ()

let scroll_to_offset (v : t) offset =
  v.pending_write <- Some { target = offset };
  match v.scroll_element with
  | Some element ->
      Page.scroll_to element (offset -. v.hold_offset);
      v.last_seen_offset <- Some (Page.scroll_top element)
  | None -> ()

let is_unscrollable (v : t) =
  if get_layout_total_size v +. v.options.scroll_margin -. get_size v > 0. then false
  else if v.drawn_list_end <> float_max (get_layout_total_size v -. v.hold_offset) 0. +. v.options.scroll_margin then
    false
  else match element_max_scroll_offset v with Some element_max -> element_max <= 0.5 | None -> false

(* A list that no longer fills its element is back at the top, without a scroll event. *)
let reset_unscrollable_offset (v : t) =
  if some_node v.scroll_element && v.options.enabled && not v.reported_overscroll then
    match v.scroll_offset with
    | Some target when target > 0. && v.hold_offset = 0. && is_unscrollable v ->
        v.scroll_offset <- Some 0.;
        (match v.pending_write with
        | Some write when Float.abs (write.target -. target) < 1.01 -> write.target <- 0.
        | _ -> ());
        notify v false
    | _ -> ()

let classify_scroll_event (v : t) offset is_scrolling =
  match v.pending_write with
  | None -> if is_scrolling && Option.equal Float.equal v.scroll_offset (Some offset) then Spurious else External
  | Some { target } -> if Float.abs (offset -. target) < 1.5 then Read_back else External

let on_element_offset (v : t) element_offset is_scrolling =
  let element_max = if is_scrolling then element_max_scroll_offset v else None in
  read_trailing v element_max;
  v.reported_overscroll <-
    (element_offset < 0. || match element_max with Some max -> element_offset > max +. 1. | None -> false);
  v.last_seen_offset <- Some element_offset;
  let offset = element_offset +. v.hold_offset in
  let kind = classify_scroll_event v offset is_scrolling in
  if kind <> Spurious then begin
    let offset = match v.pending_write with Some { target } when kind = Read_back -> target | _ -> offset in
    v.pending_write <- None;
    let prev_offset = get_scroll_offset v in
    v.scroll_direction <-
      (if not is_scrolling then Idle
       else if prev_offset = offset then v.scroll_direction
       else if prev_offset < offset then Forward
       else Backward);
    v.scroll_offset <- Some offset;
    v.is_scrolling <- is_scrolling;
    maybe_notify v
  end

let observe_element_rect element on_rect =
  let read () =
    let width = float_round (Page.client_width element) in
    let height = float_round (Page.client_height element) in
    on_rect { width; height }
  in
  read ();
  let observer = Page.resize_observer read in
  Page.observe observer element;
  fun () -> Page.unobserve observer element

let observe_element_offset element window reset_delay (on_offset : float -> bool -> unit) =
  let timer = ref (Page.any Js.undefined) in
  let on_scroll () =
    let offset = Page.scroll_top element in
    Page.clear_timeout window !timer;
    timer := Page.set_timeout window (fun () -> on_offset (Page.scroll_top element) false) reset_delay;
    on_offset offset true
  in
  let handler = Page.listener on_scroll in
  Page.listen element "scroll" handler Page.passive;
  fun () ->
    Page.unlisten element "scroll" handler;
    Page.clear_timeout window !timer

let observe_touch (v : t) element =
  let on_touch_start = Page.listener (fun () -> v.touching <- true) in
  let on_touch_end = Page.listener (fun () -> v.touching <- false) in
  Page.listen element "touchstart" on_touch_start Page.touch_options;
  Page.listen element "touchend" on_touch_end Page.touch_options;
  Page.listen element "touchcancel" on_touch_end Page.touch_options;
  fun () ->
    Page.unlisten_with element "touchstart" on_touch_start Page.touch_options;
    Page.unlisten_with element "touchend" on_touch_end Page.touch_options;
    Page.unlisten_with element "touchcancel" on_touch_end Page.touch_options;
    v.touching <- false

let cleanup (v : t) =
  List.iter (fun unsubscribe -> unsubscribe ()) (List.rev v.unsubs);
  v.unsubs <- [];
  v.is_scrolling <- false;
  v.scroll_direction <- Idle;
  v.hold_offset <- 0.;
  v.reported_overscroll <- false;
  v.trailing <- 0.;
  v.pending_write <- None;
  if some_node v.scroll_element then v.detached_from <- v.scroll_element;
  v.scroll_element <- None;
  v.target_window <- None

let attach (v : t) element =
  let window = Page.window_of element in
  v.scroll_element <- Some element;
  v.target_window <- Some window;
  if not v.own_initial_offset then v.scroll_offset <- Some (Page.scroll_top element)
  else if same_node v.detached_from (Some element) && Option.is_some v.scroll_offset then begin
    let offset = Page.scroll_top element in
    match v.last_seen_offset with
    | Some seen when Float.abs (offset -. seen) > 1. -> v.scroll_offset <- Some offset
    | _ -> ()
  end;
  v.detached_from <- None;
  let subscribed unsubscribe = v.unsubs <- unsubscribe :: v.unsubs in
  subscribed
    (observe_element_rect element (fun rect ->
         v.scroll_rect <- Some rect;
         maybe_notify v));
  subscribed
    (observe_element_offset element window v.options.is_scrolling_reset_delay (on_element_offset v));
  subscribed (observe_touch v element);
  scroll_to_offset v (get_scroll_offset v);
  read_trailing v (element_max_scroll_offset v);
  maybe_notify v

let did_mount (v : t) () = cleanup v

let will_update (v : t) =
  let scroll_element = if v.options.enabled then v.options.get_scroll_element () else None in
  if not (same_node v.scroll_element scroll_element) then begin
    cleanup v;
    match scroll_element with Some element -> attach v element | None -> maybe_notify v
  end;
  if some_node v.scroll_element then reset_unscrollable_offset v

(* The item as the caller of the predicate may see it: pending resizes make the cached one stale. *)
let callback_item (v : t) index key start size =
  let cached = item_at v.measurements_cache index in
  if cached.start = start && cached.size = size then cached
  else { index; key; start; size; finish = start +. size; lane = cached.lane }

exception Scroll_compensation

let resize_item (v : t) index size =
  if is_index_in_range v index then begin
    if (not (is_built_with_current_options v)) || not (only_pending_resizes_since_build v) then
      ignore (get_measurements v);
    let flat = v.measurements_cache.flat in
    let key = v.options.get_item_key index in
    let item_start = Flat.get flat (index * 2) in
    let item_size =
      match Sizes.find_opt v.item_size_cache key with
      | Some measured -> measured
      | None -> Flat.get flat ((index * 2) + 1)
    in
    let delta = size -. item_size in
    if delta <> 0. then begin
      let scroll_offset = get_scroll_offset v in
      let should_adjust_by_default =
        if Sizes.mem v.item_size_cache key then
          item_start +. item_size <= scroll_offset && v.scroll_direction <> Backward
        else item_start < scroll_offset
      in
      let should_adjust =
        match v.should_adjust_scroll_position_on_item_size_change with
        | Some predicate -> predicate (callback_item v index key item_start item_size) delta v
        | None -> should_adjust_by_default
      in
      (match v.pending_min with Some min when min <= index -> () | _ -> v.pending_min <- Some index);
      Sizes.replace v.item_size_cache key size;
      v.item_size_cache_version <- v.item_size_cache_version + 1;
      Dynarray.add_last v.pending_resizes { index; delta; lane = 0 };
      (* Moving the scroll position with a resized row is outside this port. *)
      if should_adjust then raise Scroll_compensation;
      notify v false
    end
    else if not (Sizes.mem v.item_size_cache key) then Sizes.replace v.item_size_cache key size
  end

let get_offset_for_alignment (v : t) to_offset align item_size =
  if not (some_node v.scroll_element) then 0.
  else begin
    let size = get_size v in
    let scroll_offset = get_scroll_offset v in
    let align =
      match align with Auto -> if to_offset >= scroll_offset +. size then End else Start | align -> align
    in
    let to_offset =
      match align with
      | Center -> to_offset +. ((item_size -. size) /. 2.)
      | End -> to_offset -. size
      | Start | Auto -> to_offset
    in
    float_max (float_min (get_max_scroll_offset v) to_offset) 0.
  end

let clamp_index (v : t) index = Int.max 0 (Int.min index (v.options.count - 1))

(* The edge of the viewport an item is past; none for an item in view or one that fills it. *)
let get_auto_edge (v : t) index =
  let measurements = get_measurements v in
  if Array.length measurements.items = 0 then None
  else begin
    let item = item_at measurements (clamp_index v index) in
    let size = get_size v in
    let scroll_offset = get_scroll_offset v in
    let view_start = scroll_offset +. v.options.scroll_padding_start in
    let view_end = scroll_offset +. size -. v.options.scroll_padding_end in
    let is_larger = size > 0. && item.size > view_end -. view_start in
    if is_larger && item.start <= view_start && item.finish >= view_end then None
    else if item.finish >= view_end then Some End
    else if item.start <= view_start then Some Start
    else None
  end

let get_offset_for_index (v : t) index align =
  let auto_edge = if align = Auto then get_auto_edge v index else None in
  let index = clamp_index v index in
  let size = get_size v in
  let scroll_offset = get_scroll_offset v in
  let measurements = get_measurements v in
  if Array.length measurements.items = 0 then None
  else begin
    let item = item_at measurements index in
    let { scroll_padding_start; scroll_padding_end; padding_end; count; _ } = v.options in
    match (align, auto_edge) with
    | Auto, None -> Some (scroll_offset, align)
    | _ ->
        let align =
          match (align, auto_edge) with
          | Auto, Some End when size <= 0. || item.size <= size -. scroll_padding_start -. scroll_padding_end -> End
          | Auto, _ -> Start
          | align, _ -> align
        in
        if align = End && index = count - 1 then begin
          let max_offset = get_max_scroll_offset v in
          let own_end = item.finish +. scroll_padding_end -. size in
          let to_offset = float_min (max_offset -. padding_end +. scroll_padding_end) max_offset in
          let to_offset = if to_offset +. scroll_padding_start >= item.finish then own_end else to_offset in
          Some (float_max (float_min to_offset max_offset) 0., align)
        end
        else
          let to_offset =
            if align = End then item.finish +. scroll_padding_end else item.start -. scroll_padding_start
          in
          Some (get_offset_for_alignment v to_offset align item.size, align)
  end

let measure (v : t) =
  v.pending_min <- None;
  Sizes.reset v.item_size_cache;
  v.item_size_cache_version <- v.item_size_cache_version + 1;
  notify v false
