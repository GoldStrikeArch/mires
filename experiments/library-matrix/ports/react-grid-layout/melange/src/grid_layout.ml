(* react/components/GridLayout. *)
open Model
open Geometry
open Drag

(* What the application sets. The grid completes it with the defaults. *)
type grid_config = {
  cols : float option;
  row_height : float option;
  margin : (float * float) option;
  container_padding : (float * float) option;
  max_rows : float option;
  direction : direction option;
}

type drag_config = { enabled : bool option; bounded : bool option; threshold : float option }
type resize_config = { enabled : bool option; handles : handle array option }
type drag_settings = { can_drag : bool; is_bounded : bool; threshold : float }
type resize_settings = { can_resize : bool; handles : handle array }

let grid_config ?cols ?row_height ?margin ?container_padding ?max_rows ?direction () =
  { cols; row_height; margin; container_padding; max_rows; direction }

let drag_config ?enabled ?bounded ?threshold () : drag_config = { enabled; bounded; threshold }
let resize_config ?enabled ?handles () : resize_config = { enabled; handles }
let cols_of (config : grid_config) = Option.value config.cols ~default:12.
let max_rows_of (config : grid_config) = Option.value config.max_rows ~default:infinity

(* The width of the container is not part of the configuration. *)
let complete_grid (config : grid_config) : geometry =
  let margin = Option.value config.margin ~default:(10., 10.) in
  { cols = cols_of config;
    row_height = Option.value config.row_height ~default:150.;
    max_rows = max_rows_of config;
    margin;
    direction = Option.value config.direction ~default:Ltr;
    container_padding = Option.value config.container_padding ~default:margin;
    container_width = 0. }

let complete_drag ({ enabled; bounded; threshold } : drag_config) =
  { can_drag = Option.value enabled ~default:true;
    is_bounded = Option.value bounded ~default:false;
    threshold = Option.value threshold ~default:3. }

let complete_resize ({ enabled; handles } : resize_config) =
  { can_resize = Option.value enabled ~default:true; handles = Option.value handles ~default:[| SE |] }

type gesture_handler =
  layout -> layout_item option -> layout_item option -> placeholder option -> Grid_item.gesture -> unit

type props = {
  width : float;
  layout : layout;
  grid_config : grid_config;
  drag_config : drag_config;
  resize_config : resize_config;
  strategy : Style.strategy;
  constraints : grid_constraint array;
  compactor : compactor option;
  auto_size : bool;
  class_name : string;
  style : Style.t;
  on_layout_change : layout -> unit;
  on_drag_start : gesture_handler;
  on_drag : gesture_handler;
  on_drag_stop : gesture_handler;
  on_resize_start : gesture_handler;
  on_resize : gesture_handler;
  on_resize_stop : gesture_handler;
  children : React.element;
}

(* The last step of a gesture that left the layout as it was, for pointer moves within one cell. *)
type settled = { key : string; layout : layout; new_layout : layout; moved : layout_item; placeholder : placeholder }

(* What the layout was last synchronised with. *)
type synced = {
  authored : layout;
  children : React.element;
  cols : float;
  max_rows : float;
  compactor : compactor;
}

(* Handlers that stay the same function and run the one of the latest render. *)
let use_event handler =
  let latest = React.use_ref handler in
  React.set_current latest handler;
  React.use_callback (fun i x y gesture -> (React.current latest) i x y gesture) [||]

let use_resize_event handler =
  let latest = React.use_ref handler in
  React.set_current latest handler;
  React.use_callback (fun i w h gesture handle -> (React.current latest) i w h gesture handle) [||]

(* A ref that holds the value of the latest render. *)
let use_latest value =
  let latest = React.use_ref value in
  React.set_current latest value;
  latest

let placeholder_of ({ i; x; y; w; h; _ } : layout_item) : placeholder = { i; x; y; w; h }

let is_same_placeholder (a : placeholder) (b : placeholder) =
  String.equal a.i b.i && a.x = b.x && a.y = b.y && a.w = b.w && a.h = b.h

let moved_item (before : layout) (after : layout) item =
  match index_of before item with Some index -> after.(index) | None -> item

let is_item i (item : layout_item) = String.equal item.i i

(* [props.layout] is the application's layout within the bounds of the grid, [authored] as it was
   passed. *)
type core_props = { grid : props; authored : layout }

let render_core { grid = props; authored } =
  let { children; width; strategy; constraints; layout = props_layout; on_layout_change; _ } = props in
  let config = React.use_memo (fun () -> complete_grid props.grid_config) [| React.dep props.grid_config |] in
  let drag = React.use_memo (fun () -> complete_drag props.drag_config) [| React.dep props.drag_config |] in
  let resize = React.use_memo (fun () -> complete_resize props.resize_config) [| React.dep props.resize_config |] in
  let { cols; row_height; max_rows; margin; direction; container_padding; _ } : geometry = config in
  let compactor = Option.value props.compactor ~default:Compaction.default in
  let { compact_type; allow_overlap; prevent_collision; compact } = compactor in
  let uses_transforms = strategy.kind = Transform in
  let geometry : geometry = { config with container_width = width } in

  let mounted, set_mounted = React.use_state (fun () -> false) in
  let layout, set_layout =
    React.use_state (fun () -> Sync.synchronize props_layout children ~cols ~max_rows compactor)
  in
  let active_drag, set_active_drag = React.use_state (fun () -> (None : placeholder option)) in
  let resizing, set_resizing = React.use_state (fun () -> false) in
  let old_drag_item = React.use_ref (None : layout_item option) in
  let horizontal_base = React.use_ref None in
  let old_resize_item = React.use_ref (None : layout_item option) in
  let settled = React.use_ref None in
  let previous_layout = React.use_ref layout in
  let synced = React.use_ref { authored; children; cols; max_rows; compactor } in
  let layout_map = React.use_memo (fun () -> Same.index_by_id layout) [| React.dep layout |] in
  let latest_layout = use_latest layout in
  let horizontal_config = use_latest (compactor, cols) in
  let previous_horizontal_config = React.use_ref (compactor, cols) in
  let latest_active_drag = use_latest active_drag in
  let latest_map = use_latest layout_map in

  let move =
    React.use_callback
      (fun from item x y -> move_without_mutation from item ~compact_type ~x ~y ~prevent_collision ~allow_overlap)
      React.[| dep compact_type; dep prevent_collision; dep allow_overlap |]
  in
  React.use_effect
    (fun () ->
      React.set_current settled None;
      let previous, (previous_cols : float) = React.current previous_horizontal_config in
      if cols <> previous_cols || not (Compaction.is_same compactor previous) then begin
        React.set_current horizontal_base None;
        React.set_current previous_horizontal_config (compactor, cols)
      end;
      None)
    React.[| dep compactor; dep cols; dep prevent_collision; dep move |];
  React.use_effect
    (fun () ->
      set_mounted (fun _ -> true);
      if not (Same.is_equal layout props_layout) then on_layout_change layout;
      None)
    [||];
  React.use_effect
    (fun () ->
      if Option.is_none active_drag then begin
        let previous = React.current synced in
        let layout_changed = not (Same.is_equal authored previous.authored) in
        let bounds_changed = cols <> previous.cols || max_rows <> previous.max_rows in
        let children_changed = not (Sync.is_same_children children previous.children) in
        if
          layout_changed || bounds_changed || children_changed
          || not (Compaction.is_same compactor previous.compactor)
        then begin
          let base =
            if layout_changed then props_layout
            else if bounds_changed then Sync.rebound layout props_layout children ~cols ~max_rows
            else layout
          in
          let next = Sync.synchronize base children ~cols ~max_rows compactor in
          if not (Same.is_equal next layout) then set_layout (fun _ -> next)
        end;
        React.set_current synced { authored; children; cols; max_rows; compactor }
      end;
      None)
    React.
      [| dep props_layout; dep children; dep cols; dep max_rows; dep compactor; dep active_drag; dep layout |];
  let notify_layout_change =
    React.use_callback
      (fun next ->
        if not (Same.is_same_layout next (React.current previous_layout)) then begin
          React.set_current previous_layout next;
          on_layout_change next
        end)
      [| React.dep on_layout_change |]
  in
  React.use_effect
    (fun () ->
      if Option.is_none active_drag then notify_layout_change layout;
      None)
    React.[| dep layout; dep active_drag; dep notify_layout_change |];
  let container_height =
    React.use_memo
      (fun () ->
        let rows = bottom layout in
        let _, margin_y = margin in
        let _, padding_y = container_padding in
        Style.pixels ((rows *. row_height) +. ((rows -. 1.) *. margin_y) +. (padding_y *. 2.)))
      React.[| dep layout; dep row_height; dep margin; dep container_padding |]
  in

  let commit_gesture key current_layout compacted new_layout moved placeholder =
    let commit () =
      React.set_current latest_active_drag (Some placeholder);
      React.set_current latest_layout compacted;
      set_layout (fun _ -> compacted);
      set_active_drag (fun _ -> Some placeholder)
    in
    if Same.is_same_positions compacted current_layout then begin
      let unchanged = Option.fold (React.current latest_active_drag) ~none:false ~some:(is_same_placeholder placeholder) in
      let layout = if unchanged then current_layout else compacted in
      React.set_current settled (Some { key; layout; new_layout; moved; placeholder });
      if not unchanged then commit ()
    end
    else begin
      React.set_current settled None;
      commit ()
    end
  in
  let item_of current_layout i =
    if current_layout == layout then Table.Names.find_opt (React.current latest_map) i
    else find_by_id current_layout i
  in
  let settled_step key current_layout =
    match React.current settled with
    | Some hit when String.equal hit.key key && hit.layout == current_layout -> Some hit
    | _ -> None
  in
  let finish_gesture compacted =
    React.set_current settled None;
    React.set_current latest_active_drag None;
    set_active_drag (fun _ -> None);
    set_layout (fun _ -> compacted);
    notify_layout_change compacted
  in

  let { on_drag_start; on_resize_start; _ } : props = props in
  let on_drag_start =
    React.use_callback
      (fun i (_ : float) (_ : float) gesture ->
        Option.iter
          (fun item ->
            let compactor, cols = React.current horizontal_config in
            let base = create_horizontal_base (React.current latest_layout) item compactor ~cols in
            React.set_current settled None;
            React.set_current old_drag_item (Some (clone_item item));
            React.set_current horizontal_base base;
            let placeholder = Some (placeholder_of item) in
            React.set_current latest_active_drag placeholder;
            set_active_drag (fun _ -> placeholder);
            on_drag_start (React.current latest_layout) (Some item) (Some item) None gesture)
          (Table.Names.find_opt (React.current latest_map) i))
      [| React.dep on_drag_start |]
  in
  let resolve_drag_step current_layout (item : layout_item) x y =
    match React.current horizontal_base with
    | Some base
      when is_item item.i base.old_item && base.cols = cols
           && Identity.Weak_set.mem base.owned current_layout
           && Compaction.is_same base.compactor compactor -> resolve_horizontal base ~x ~y compactor ~cols
    | _ ->
      let new_layout = move current_layout item x y in
      let compacted = compact new_layout ~cols in
      { new_layout; compacted; moved = moved_item current_layout new_layout item }
  in
  let on_drag =
    use_event (fun i x y gesture ->
        match React.current old_drag_item with
        | Some old_item when is_item i old_item ->
          let current_layout = React.current latest_layout in
          Option.iter
            (fun item ->
              let key = i ^ "," ^ Num.text x ^ "," ^ Num.text y in
              match settled_step key current_layout with
              | Some { new_layout; moved; placeholder; _ } ->
                props.on_drag new_layout (Some old_item) (Some moved) (Some placeholder) gesture
              | None ->
                let { new_layout; compacted; moved } = resolve_drag_step current_layout item x y in
                let placeholder = placeholder_of (Option.value (find_by_id compacted i) ~default:item) in
                props.on_drag new_layout (Some old_item) (Some moved) (Some placeholder) gesture;
                commit_gesture key current_layout compacted new_layout moved placeholder)
            (item_of current_layout i)
        | _ -> ())
  in
  let on_drag_stop =
    use_event (fun i x y gesture ->
        match React.current old_drag_item with
        | Some old_item when is_item i old_item ->
          let current_layout = React.current latest_layout in
          Option.iter
            (fun item ->
              let { compacted; moved; _ } = resolve_drag_step current_layout item x y in
              props.on_drag_stop compacted (Some old_item) (Some moved) None gesture;
              React.set_current old_drag_item None;
              React.set_current horizontal_base None;
              finish_gesture compacted)
            (item_of current_layout i)
        | _ -> ())
  in
  let on_resize_start =
    React.use_callback
      (fun i (_ : float) (_ : float) ({ event; _ } as gesture : Grid_item.gesture) (_ : handle) ->
        let is_gesturing =
          Option.is_some (React.current old_drag_item) || Option.is_some (React.current old_resize_item)
        in
        if not (Page.event_type event = "keydown" && is_gesturing) then
          Option.iter
            (fun item ->
              React.set_current settled None;
              React.set_current old_resize_item (Some (clone_item item));
              set_resizing (fun _ -> true);
              on_resize_start (React.current latest_layout) (Some item) (Some item) None gesture)
            (Table.Names.find_opt (React.current latest_map) i))
      [| React.dep on_resize_start |]
  in
  let resize_item key (current_layout : layout) old_item (item : layout_item) w h gesture handle =
    let from_north = is_north handle in
    let from_west = is_west handle in
    (* A west or north handle moves the item, but not out of the grid. *)
    let x = if from_west then item.x +. (item.w -. w) else item.x in
    let y = if from_north then item.y +. (item.h -. h) else item.y in
    let x, w = if from_west && x < 0. then (0., item.w) else (x, w) in
    let y, h = if from_north && y < 0. then (0., item.h) else (y, h) in
    let is_blocked =
      prevent_collision && (not allow_overlap)
      && Array.exists (fun other -> not (is_item item.i other)) (all_collisions current_layout { item with x; y; w; h })
    in
    let x, y, w, h = if is_blocked then (item.x, item.y, item.w, item.h) else (x, y, w, h) in
    let resize (found : layout_item) = { found with w; h; y = (if from_north then y else found.y) } in
    Option.iter
      (fun (resized_layout, copy) ->
        let should_move = (from_west || from_north) && not is_blocked in
        let new_layout = if should_move then move resized_layout copy x y else resized_layout in
        let moved = moved_item resized_layout new_layout copy in
        (* Read the moved item now: compaction moves the items of its input. *)
        let placeholder = placeholder_of moved in
        props.on_resize new_layout (Some old_item) (Some moved) (Some placeholder) gesture;
        let compacted = compact new_layout ~cols in
        Option.iter
          (fun (resized : layout_item) -> if from_north then resized.y <- placeholder.y)
          (find_by_id compacted item.i);
        commit_gesture key current_layout compacted new_layout moved placeholder)
      (with_layout_item current_layout item.i resize)
  in
  let on_resize =
    use_resize_event (fun i w h gesture handle ->
        match React.current old_resize_item with
        | Some old_item when is_item i old_item -> (
          let current_layout = React.current latest_layout in
          let key = i ^ "," ^ Num.text w ^ "," ^ Num.text h ^ "," ^ handle_name handle in
          match settled_step key current_layout with
          | Some { new_layout; moved; placeholder; _ } ->
            props.on_resize new_layout (Some old_item) (Some moved) (Some placeholder) gesture
          | None ->
            Option.iter
              (fun item -> resize_item key current_layout old_item item w h gesture handle)
              (item_of current_layout i))
        | _ -> ())
  in
  let on_resize_stop =
    use_resize_event (fun i (_ : float) (_ : float) gesture _ ->
        match React.current old_resize_item with
        | Some old_item when is_item i old_item ->
          let current_layout = React.current latest_layout in
          let compacted = compact current_layout ~cols in
          let item =
            if current_layout == layout then Table.Names.find_opt (React.current latest_map) i
            else find_by_id compacted i
          in
          props.on_resize_stop compacted (Some old_item) item None gesture;
          React.set_current old_resize_item None;
          set_resizing (fun _ -> false);
          finish_gesture compacted
        | _ -> ())
  in

  let handlers : Grid_item.handlers option =
    Some { on_drag_start; on_drag; on_drag_stop; on_resize_start; on_resize; on_resize_stop }
  in
  let grid_item child =
    match Option.bind (Elements.key_of child) (Table.Names.find_opt layout_map) with
    | None -> React.null
    | Some item ->
      let { i; x; y; w; h; static; _ } : layout_item = item in
      let is_draggable = Option.value item.is_draggable ~default:((not static) && drag.can_drag) in
      React.jsx_keyed Grid_item.component
        { geometry;
          item;
          x;
          y;
          w;
          h;
          class_name = "";
          handlers;
          is_draggable;
          is_resizable = Option.value item.is_resizable ~default:((not static) && resize.can_resize);
          is_bounded = is_draggable && drag.is_bounded && Option.value item.is_bounded ~default:true;
          css_transforms = uses_transforms && mounted;
          strategy;
          drag_threshold = drag.threshold;
          resize_handles = Option.value item.resize_handles ~default:resize.handles;
          constraints;
          child }
        i
  in
  let placeholder ({ i; x; y; w; h } : placeholder) =
    React.jsx Grid_item.component
      { geometry;
        item = new_item i ~x ~y ~w ~h;
        x;
        y;
        w;
        h;
        class_name = Elements.classes [ "react-grid-placeholder"; (if resizing then "placeholder-resizing" else "") ];
        handlers = None;
        is_draggable = false;
        is_resizable = false;
        is_bounded = false;
        css_transforms = uses_transforms;
        strategy;
        drag_threshold = 0.;
        resize_handles = [| SE |];
        constraints;
        child = Elements.empty () }
  in
  let own_style = [| ("height", if props.auto_size then container_height else "") |] in
  Elements.grid ~direction
    ~class_name:(Elements.classes [ "react-grid-layout"; props.class_name ])
    ~style:(Array.append own_style props.style)
    [| React.Children.map children (fun child ->
           if React.is_valid_element child then grid_item child else React.null);
       Option.fold active_drag ~none:React.null ~some:placeholder |]

let core = React.component render_core

let component =
  React.component (fun (props : props) ->
      let cols = cols_of props.grid_config and max_rows = max_rows_of props.grid_config in
      let authored = props.layout in
      let layout =
        React.use_memo
          (fun () -> Constraints.bound_layout authored ~cols ~max_rows)
          React.[| dep authored; dep cols; dep max_rows |]
      in
      React.jsx core { grid = { props with layout }; authored })
