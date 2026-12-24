(* The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start. *)
module Dom = React.Dom
module Flat = Js.Typed_array.Float64Array

type virtual_item = { index : int; key : int; start : float; size : float; finish : float; lane : int }
type range = { start_index : int; end_index : int }
type extent = { from_index : int; to_index : int; overscan : int; count : int; lanes : int }
type rect = { width : float; height : float }
type direction = Idle | Forward | Backward
type lane_assignment_mode = Estimate | Measured
type align = Start | Center | End | Auto
type scroll_event_kind = Spurious | Read_back | External

(* [flat] holds start and size of every row, [keys] its key, [items] its item once it was read and
   [built] the indices of the rows with an item. *)
type measurements = { flat : Flat.t; keys : int array; items : virtual_item option array; built : int array }

type measurement_options = {
  count : int;
  padding_start : float;
  scroll_margin : float;
  get_item_key : (int -> int[@u]);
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
  range_extractor : (extent -> int array[@u]);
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
  mutable detached_from : Dom.node option;
  mutable last_seen_offset : float option;
  mutable scroll_element : Dom.node option;
  mutable target_window : Dom.window option;
  mutable unsubs : (unit -> unit) array;
  mutable is_scrolling : bool;
  mutable scroll_direction : direction;
  mutable scroll_rect : rect option;
  mutable scroll_offset : float option;
  mutable measurements_cache : measurements;
  item_size_cache : (int, float) Js.Map.t;
  mutable item_size_cache_version : int;
  mutable built_measurement_options : measurement_options option;
  mutable built_item_size_cache_version : int;
  mutable pending_resizes : resize array;
  mutable pending_min : int option;
  mutable hold_offset : float;
  mutable reported_overscroll : bool;
  mutable trailing : float;
  mutable drawn_list_end : float;
  mutable pending_write : pending_write option;
  mutable touching : bool;
  mutable range : range option;
  mutable should_adjust_scroll_position_on_item_size_change : (virtual_item -> float -> t -> bool[@u]) option;
  maybe_notify_memo : (notify_deps, unit) Memo.t;
  measurement_options_memo : (measurement_options, measurement_options option) Memo.t;
  measurements_memo : (measurement_deps, measurements) Memo.t;
  range_memo : (range_deps, range option) Memo.t;
  indexes_memo : (index_deps, int array) Memo.t;
  items_memo : (item_deps, virtual_item array) Memo.t;
}

and options = {
  count : int;
  get_scroll_element : (unit -> Dom.node option[@u]);
  estimate_size : (int -> float[@u]);
  initial_offset : float;
  overscan : int;
  padding_start : float;
  padding_end : float;
  scroll_padding_start : float;
  scroll_padding_end : float;
  get_item_key : (int -> int[@u]);
  range_extractor : (extent -> int array[@u]);
  on_change : (t -> bool -> unit[@u]);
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
  get_scroll_element : (unit -> Dom.node option[@u]);
  estimate_size : (int -> float[@u]);
  overscan : int option;
  initial_offset : float option;
  on_change : (t -> bool -> unit[@u]) option;
}

external empty_array : int -> 'a array = "Array" [@@mel.new]
external flat_copy : Flat.t -> Flat.t -> unit = "set" [@@mel.send]
external set_length : 'a array -> int -> unit = "length" [@@mel.set]
external int_max : int -> int -> int = "max" [@@mel.scope "Math"]
external int_min : int -> int -> int = "min" [@@mel.scope "Math"]
external float_max : float -> float -> float = "max" [@@mel.scope "Math"]
external float_min : float -> float -> float = "min" [@@mel.scope "Math"]
external float_abs : float -> float = "abs" [@@mel.scope "Math"]
external float_round : float -> float = "round" [@@mel.scope "Math"]

let push value array = ignore (Js.Array.push ~value array)
let default_key_extractor = fun [@u] (index : int) -> index

let default_range_extractor =
 fun [@u] (range : extent) ->
  let overscan = range.overscan * int_max range.lanes 1 in
  let first = int_max (range.from_index - overscan) 0 in
  let last = int_min (range.to_index + overscan) (range.count - 1) in
  let indexes = [||] in
  for index = first to last do
    push index indexes
  done;
  indexes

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
    on_change = (match config.on_change with Some on_change -> on_change | None -> fun [@u] _ _ -> ());
    initial_rect = { width = 0.; height = 0. };
    scroll_margin = 0.;
    gap = 0.;
    lanes = 1;
    is_scrolling_reset_delay = 150;
    enabled = true;
    lane_assignment_mode = Estimate;
  }

let set_options (v : t) (config : config) =
  v.own_initial_offset <- config.initial_offset != None;
  v.options <- merge_options config

let same_notify =
 fun [@u] (a : notify_deps) (b : notify_deps) ->
  a.is_scrolling = b.is_scrolling && a.first == b.first && a.last == b.last

let same_options =
 fun [@u] (a : measurement_options) (b : measurement_options) ->
  a.count = b.count
  && a.padding_start = b.padding_start
  && a.scroll_margin = b.scroll_margin
  && a.get_item_key == b.get_item_key
  && a.enabled = b.enabled && a.lanes = b.lanes
  && a.lane_assignment_mode == b.lane_assignment_mode
  && a.gap = b.gap

let same_measurements =
 fun [@u] (a : measurement_deps) (b : measurement_deps) -> a.options == b.options && a.version = b.version

let same_range =
 fun [@u] (a : range_deps) (b : range_deps) ->
  a.measurements == b.measurements
  && a.outer_size = b.outer_size
  && a.scroll_offset = b.scroll_offset
  && a.lanes = b.lanes && a.list_end = b.list_end && a.trailing = b.trailing

let same_indexes =
 fun [@u] (a : index_deps) (b : index_deps) ->
  a.range_extractor == b.range_extractor
  && a.overscan = b.overscan && a.count = b.count && a.first == b.first && a.last == b.last && a.lanes = b.lanes

let same_items =
 fun [@u] (a : item_deps) (b : item_deps) ->
  a.indexes == b.indexes && a.measurements == b.measurements && a.hold = b.hold

let no_measurements () = { flat = Flat.fromLength 0; keys = [||]; items = [||]; built = [||] }

let make (config : config) : t =
  let empty = no_measurements () in
  {
    options = merge_options config;
    own_initial_offset = config.initial_offset != None;
    detached_from = None;
    last_seen_offset = None;
    scroll_element = None;
    target_window = None;
    unsubs = [||];
    is_scrolling = false;
    scroll_direction = Idle;
    scroll_rect = None;
    scroll_offset = None;
    measurements_cache = empty;
    item_size_cache = Js.Map.make ();
    item_size_cache_version = 0;
    built_measurement_options = None;
    built_item_size_cache_version = -1;
    pending_resizes = [||];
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
      Memo.make ~deps:(Js.Null.return { is_scrolling = false; first = None; last = None }) same_notify ();
    measurement_options_memo = Memo.make same_options None;
    measurements_memo = Memo.make same_measurements empty;
    range_memo = Memo.make same_range None;
    indexes_memo = Memo.make same_indexes [||];
    items_memo = Memo.make same_items [||];
  }

let notify (v : t) sync = v.options.on_change v sync [@u]
let is_index_in_range (v : t) index = index >= 0 && index < v.options.count

(* Reads the item of a row and builds it on the first read. *)
let item_at measurements index =
  match Array.unsafe_get measurements.items index with
  | Some item -> item
  | None ->
      let start = Flat.unsafe_get measurements.flat (index * 2) in
      let size = Flat.unsafe_get measurements.flat ((index * 2) + 1) in
      let item =
        { index; key = Array.unsafe_get measurements.keys index; start; size; finish = start +. size; lane = 0 }
      in
      Array.unsafe_set measurements.items index (Some item);
      push index measurements.built;
      item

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
  v.item_size_cache_version = v.built_item_size_cache_version + Array.length v.pending_resizes

let is_built_with_current_options (v : t) =
  match v.built_measurement_options with Some built -> get_measurement_options v == built | None -> false

let can_shift_from_pending_resizes (v : t) =
  v.options.lanes = 1 && is_built_with_current_options v && only_pending_resizes_since_build v

let size_of (v : t) index key =
  match Js.Map.get ~key v.item_size_cache with
  | Some measured -> measured
  | None -> v.options.estimate_size index [@u]

(* Only sizes changed: every later row moves by the resizes before it. *)
let shift_measurements (v : t) (resizes : resize array) count =
  let { flat; keys; items; built } = v.measurements_cache in
  let indices = Js.Set.toArray (Js.Set.fromArray (Array.map (fun (resize : resize) -> resize.index) resizes)) in
  ignore (Js.Array.sortInPlaceWith ~f:(fun a b -> a - b) indices);
  let deltas =
    Array.map
      (fun index ->
        let size = size_of v index (Array.unsafe_get keys index) in
        let delta = size -. Flat.unsafe_get flat ((index * 2) + 1) in
        Flat.unsafe_set flat ((index * 2) + 1) size;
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
        Flat.unsafe_set flat (i * 2) (Flat.unsafe_get flat (i * 2) +. by)
      done
    end
  done;
  let first = Array.unsafe_get indices 0 in
  let kept = ref 0 in
  for b = 0 to Array.length built - 1 do
    let index = Array.unsafe_get built b in
    if index < first then begin
      Array.unsafe_set built !kept index;
      incr kept
    end
    else Array.unsafe_set items index None
  done;
  set_length built !kept;
  { flat; keys; items; built }

let rebuild_measurements (v : t) (options : measurement_options) min =
  let ({ count; padding_start; scroll_margin; get_item_key; gap; _ } : measurement_options) = options in
  let previous = v.measurements_cache in
  let need = count * 2 in
  let flat =
    if Flat.length previous.flat < need then begin
      let next = Flat.fromLength need in
      if min > 0 then flat_copy next (Flat.subarray ~start:0 ~end_:(min * 2) previous.flat);
      next
    end
    else previous.flat
  in
  let keys = if min = 0 then empty_array count else Js.Array.copy previous.keys in
  let items =
    if min = 0 then empty_array count
    else begin
      let kept = Js.Array.slice ~start:0 ~end_:min previous.items in
      set_length kept count;
      kept
    end
  in
  let running_start =
    ref
      (if min = 0 then padding_start +. scroll_margin
       else Flat.unsafe_get flat ((min - 1) * 2) +. Flat.unsafe_get flat (((min - 1) * 2) + 1) +. gap)
  in
  for i = min to count - 1 do
    let key = get_item_key i [@u] in
    Array.unsafe_set keys i key;
    let size = size_of v i key in
    Flat.unsafe_set flat (i * 2) !running_start;
    Flat.unsafe_set flat ((i * 2) + 1) size;
    running_start := !running_start +. size +. gap
  done;
  let built = if min = 0 then [||] else Js.Array.filter ~f:(fun index -> index < min) previous.built in
  { flat; keys; items; built }

let get_measurements (v : t) =
  let options = get_measurement_options v in
  let version = v.item_size_cache_version in
  let memo = v.measurements_memo in
  if Memo.changed memo { options; version } then begin
    let resizes = v.pending_resizes in
    let shift =
      Array.length resizes > 0
      && can_shift_from_pending_resizes v
      && Js.Array.every
           ~f:(fun ({ index; _ } : resize) ->
             Array.unsafe_get v.measurements_cache.keys index = (options.get_item_key index [@u]))
           resizes
    in
    v.built_measurement_options <- Some options;
    v.built_item_size_cache_version <- version;
    v.pending_resizes <- [||];
    if options.enabled then begin
      let min = match v.pending_min with Some min -> min | None -> 0 in
      v.pending_min <- None;
      v.measurements_cache <-
        (if shift then shift_measurements v resizes options.count else rebuild_measurements v options min)
    end
    else begin
      v.measurements_cache <- no_measurements ();
      Js.Map.clear v.item_size_cache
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
    else Flat.unsafe_get flat ((count - 1) * 2) +. Flat.unsafe_get flat (((count - 1) * 2) + 1)
  in
  float_max (finish -. scroll_margin +. padding_end) 0.

(* The last row that starts at or before [value]. *)
let find_nearest_binary_search flat high value =
  let low = ref 0 and high = ref high and found = ref (-1) in
  while !found < 0 && !low <= !high do
    let middle = (!low + !high) / 2 in
    let current = Flat.unsafe_get flat (middle * 2) in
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
      && Flat.unsafe_get flat (!end_index * 2) +. Flat.unsafe_get flat ((!end_index * 2) + 1) < limit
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
  v.maybe_notify_memo.deps <- Js.Null.return rendered;
  let ({ range_extractor; overscan; count; lanes; _ } : options) = v.options in
  let { first; last; _ } : notify_deps = rendered in
  let memo = v.indexes_memo in
  if Memo.changed memo { range_extractor; overscan; count; first; last; lanes } then
    memo.result <-
      (match (first, last) with
      | Some from_index, Some to_index ->
          range_extractor { from_index; to_index; overscan; count; lanes } [@u]
      | _ -> [||]);
  memo.result

let get_virtual_items (v : t) =
  let indexes = get_virtual_indexes v in
  let measurements = get_measurements v in
  let hold = v.hold_offset in
  let memo = v.items_memo in
  if Memo.changed memo { indexes; measurements; hold } then begin
    let virtual_items = [||] in
    for k = 0 to Array.length indexes - 1 do
      let item = item_at measurements (Array.unsafe_get indexes k) in
      push
        (if hold = 0. then item else { item with start = item.start -. hold; finish = item.finish -. hold })
        virtual_items
    done;
    memo.result <- virtual_items
  end;
  memo.result

let get_total_size (v : t) =
  let total = float_max (get_layout_total_size v -. v.hold_offset) 0. in
  v.drawn_list_end <- total +. v.options.scroll_margin;
  total

let element_max_scroll_offset (v : t) =
  match v.scroll_element with
  | Some element -> Some (Dom.scroll_height element -. Dom.client_height element)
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
      Dom.scroll_to element { top = offset -. v.hold_offset; behavior = None };
      v.last_seen_offset <- Some (Dom.scroll_top element)
  | None -> ()

let is_unscrollable (v : t) =
  if get_layout_total_size v +. v.options.scroll_margin -. get_size v > 0. then false
  else if v.drawn_list_end <> float_max (get_layout_total_size v -. v.hold_offset) 0. +. v.options.scroll_margin then
    false
  else match element_max_scroll_offset v with Some element_max -> element_max <= 0.5 | None -> false

(* A list that no longer fills its element is back at the top, without a scroll event. *)
let reset_unscrollable_offset (v : t) =
  if v.scroll_element != None && v.options.enabled && not v.reported_overscroll then
    match v.scroll_offset with
    | Some target when target > 0. && v.hold_offset = 0. && is_unscrollable v ->
        v.scroll_offset <- Some 0.;
        (match v.pending_write with
        | Some write when float_abs (write.target -. target) < 1.01 -> write.target <- 0.
        | _ -> ());
        notify v false
    | _ -> ()

let classify_scroll_event (v : t) offset is_scrolling =
  match v.pending_write with
  | None -> if is_scrolling && v.scroll_offset == Some offset then Spurious else External
  | Some { target } -> if float_abs (offset -. target) < 1.5 then Read_back else External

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
    on_rect { width = float_round (Dom.client_width element); height = float_round (Dom.client_height element) }
  in
  read ();
  let observer = Dom.resize_observer read in
  Dom.observe observer element { box = "content-box" };
  fun () -> Dom.unobserve observer element

let passive = Dom.listener_options ~passive:true ()

let observe_element_offset element window reset_delay (on_offset : (float -> bool -> unit[@u])) =
  let timer = ref None in
  let handler () =
    let offset = Dom.scroll_top element in
    Dom.clear_timeout window !timer;
    timer := Some (Dom.set_timeout window (fun () -> on_offset (Dom.scroll_top element) false [@u]) reset_delay);
    on_offset offset true [@u]
  in
  Dom.listen element "scroll" handler passive;
  fun () ->
    Dom.unlisten element "scroll" handler;
    Dom.clear_timeout window !timer

let touch_listener = Dom.listener_options ~capture:true ~passive:true ()

let observe_touch (v : t) element =
  let on_touch_start () = v.touching <- true in
  let on_touch_end () = v.touching <- false in
  Dom.listen element "touchstart" on_touch_start touch_listener;
  Dom.listen element "touchend" on_touch_end touch_listener;
  Dom.listen element "touchcancel" on_touch_end touch_listener;
  fun () ->
    Dom.unlisten_with element "touchstart" on_touch_start touch_listener;
    Dom.unlisten_with element "touchend" on_touch_end touch_listener;
    Dom.unlisten_with element "touchcancel" on_touch_end touch_listener;
    v.touching <- false

let cleanup (v : t) =
  Array.iter (fun unsubscribe -> unsubscribe ()) v.unsubs;
  v.unsubs <- [||];
  v.is_scrolling <- false;
  v.scroll_direction <- Idle;
  v.hold_offset <- 0.;
  v.reported_overscroll <- false;
  v.trailing <- 0.;
  v.pending_write <- None;
  if v.scroll_element != None then v.detached_from <- v.scroll_element;
  v.scroll_element <- None;
  v.target_window <- None

let attach (v : t) element =
  let window = Dom.default_view (Dom.owner_document element) in
  v.scroll_element <- Some element;
  v.target_window <- Some window;
  if not v.own_initial_offset then v.scroll_offset <- Some (Dom.scroll_top element)
  else if v.detached_from == Some element && v.scroll_offset != None then begin
    let offset = Dom.scroll_top element in
    match v.last_seen_offset with
    | Some seen when float_abs (offset -. seen) > 1. -> v.scroll_offset <- Some offset
    | _ -> ()
  end;
  v.detached_from <- None;
  push
    (observe_element_rect element (fun rect ->
         v.scroll_rect <- Some rect;
         maybe_notify v))
    v.unsubs;
  push
    (observe_element_offset element window v.options.is_scrolling_reset_delay
       (fun [@u] offset is_scrolling -> on_element_offset v offset is_scrolling))
    v.unsubs;
  push (observe_touch v element) v.unsubs;
  scroll_to_offset v (get_scroll_offset v);
  read_trailing v (element_max_scroll_offset v);
  maybe_notify v

let did_mount (v : t) () = cleanup v

let will_update (v : t) =
  let scroll_element = if v.options.enabled then v.options.get_scroll_element () [@u] else None in
  if v.scroll_element != scroll_element then begin
    cleanup v;
    match scroll_element with Some element -> attach v element | None -> maybe_notify v
  end;
  if v.scroll_element != None then reset_unscrollable_offset v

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
    let key = v.options.get_item_key index [@u] in
    let item_start = Flat.unsafe_get flat (index * 2) in
    let item_size =
      match Js.Map.get ~key v.item_size_cache with
      | Some measured -> measured
      | None -> Flat.unsafe_get flat ((index * 2) + 1)
    in
    let delta = size -. item_size in
    if delta <> 0. then begin
      let scroll_offset = get_scroll_offset v in
      let should_adjust_by_default =
        if Js.Map.has ~key v.item_size_cache then
          item_start +. item_size <= scroll_offset && v.scroll_direction <> Backward
        else item_start < scroll_offset
      in
      let should_adjust =
        match v.should_adjust_scroll_position_on_item_size_change with
        | Some predicate -> predicate (callback_item v index key item_start item_size) delta v [@u]
        | None -> should_adjust_by_default
      in
      (match v.pending_min with Some min when min <= index -> () | _ -> v.pending_min <- Some index);
      ignore (Js.Map.set ~key ~value:size v.item_size_cache);
      v.item_size_cache_version <- v.item_size_cache_version + 1;
      push ({ index; delta; lane = 0 } : resize) v.pending_resizes;
      (* Moving the scroll position with a resized row is outside this port. *)
      if should_adjust then raise Scroll_compensation;
      notify v false
    end
    else if not (Js.Map.has ~key v.item_size_cache) then ignore (Js.Map.set ~key ~value:size v.item_size_cache)
  end

let get_offset_for_alignment (v : t) to_offset align item_size =
  if v.scroll_element == None then 0.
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

let clamp_index (v : t) index = int_max 0 (int_min index (v.options.count - 1))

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
  Js.Map.clear v.item_size_cache;
  v.item_size_cache_version <- v.item_size_cache_version + 1;
  notify v false
