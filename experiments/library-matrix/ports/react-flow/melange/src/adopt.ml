(* utils/store.ts of @xyflow/system: user nodes become internal nodes. Flat graphs only. *)
open Model

let selected_node_z = 1000.

type options = {
  node_origin : (float * float) option;
  node_extent : coordinate_extent option;
  elevate_nodes_on_select : bool option;
  z_index_mode : z_index_mode option;
  check_equality : bool option;
}

type all_options = {
  node_origin : float * float;
  node_extent : coordinate_extent;
  elevate_nodes_on_select : bool;
  z_index_mode : z_index_mode;
  check_equality : bool;
}

let default_options =
  { node_origin = (0., 0.);
    node_extent = Geometry.infinite_extent;
    elevate_nodes_on_select = true;
    z_index_mode = Basic;
    check_equality = true }

let merge_options (base : all_options) (incoming : options) : all_options =
  { node_origin = get incoming.node_origin base.node_origin;
    node_extent = get incoming.node_extent base.node_extent;
    elevate_nodes_on_select = get incoming.elevate_nodes_on_select base.elevate_nodes_on_select;
    z_index_mode = get incoming.z_index_mode base.z_index_mode;
    check_equality = get incoming.check_equality base.check_equality }

let get_position_absolute (node : node) node_origin node_extent =
  let position = Geometry.get_node_position_with_origin node node_origin in
  let extent = match node.extent with Some (Bounds extent) -> extent | Some Parent | None -> node_extent in
  Geometry.clamp_position position extent (Geometry.user_node_dimensions node)

let parse_handles (user_node : node) (internal_node : internal_node option) =
  match user_node.handles with
  | None -> (
    match (user_node.measured, internal_node) with
    | Some _, Some node -> node.internals.handle_bounds
    | _ -> None)
  | Some handles ->
    let sources = [||] in
    let targets = [||] in
    Js.Array.forEach
      ~f:(fun handle ->
        let bounds =
          { bounds_id = handle.handle_id;
            bounds_width = get handle.handle_width 1.;
            bounds_height = get handle.handle_height 1.;
            bounds_node_id = user_node.id;
            bounds_x = handle.handle_x;
            bounds_y = handle.handle_y;
            bounds_position = handle.handle_position;
            bounds_type = handle.handle_type }
        in
        ignore (Js.Array.push ~value:bounds (match handle.handle_type with Source -> sources | Target -> targets)))
      handles;
    Some { sources; targets }

let calculate_z (node : node) selected_node_z (mode : z_index_mode) =
  let z_index = match node.z_index with Some z when Js.Float.isFinite z -> z | _ -> 0. in
  match mode with
  | Manual -> z_index
  | Auto | Basic -> z_index +. if get node.selected false then selected_node_z else 0.

let internal_node (user_node : node) measured internals : internal_node =
  { id = user_node.id;
    position = user_node.position;
    data = user_node.data;
    width = user_node.width;
    height = user_node.height;
    handles = user_node.handles;
    selected = user_node.selected;
    dragging = user_node.dragging;
    draggable = user_node.draggable;
    selectable = user_node.selectable;
    connectable = user_node.connectable;
    focusable = user_node.focusable;
    hidden = user_node.hidden;
    z_index = user_node.z_index;
    initial_width = user_node.initial_width;
    initial_height = user_node.initial_height;
    origin = user_node.origin;
    extent = user_node.extent;
    parent_id = user_node.parent_id;
    measured;
    internals }

type adopted = { nodes_initialized : bool; has_selected_nodes : bool; updated_nodes : string Collection.t }

let adopt_user_nodes (nodes : node array) (node_lookup : node_lookup) (parent_lookup : node_lookup Table.t) options =
  let options = merge_options default_options options in
  let previous = Table.copy node_lookup in
  if Js.Array.some ~f:(fun (node : node) -> node.parent_id != None) nodes then
    invalid_arg "sub-flows are outside this port";
  let selected_node_z =
    if options.elevate_nodes_on_select && options.z_index_mode <> Manual then selected_node_z else 0.
  in
  let nodes_initialized = ref (Array.length nodes > 0) in
  let has_selected_nodes = ref false in
  let updated_nodes = Collection.create () in
  let update_node (node : internal_node) =
    if not (Collection.mem updated_nodes node.id) then begin
      Collection.add updated_nodes node.id;
      Table.set node_lookup node.id node
    end
  in
  Table.clear node_lookup;
  Table.clear parent_lookup;
  for i = 0 to Array.length nodes - 1 do
    let user_node = Array.unsafe_get nodes i in
    let existing = Table.find previous user_node.id in
    let node =
      match existing with
      | Some node when options.check_equality && node.internals.user_node == user_node ->
        Table.set node_lookup user_node.id node;
        node
      | _ ->
        let measured =
          match user_node.measured with
          | Some { measured_width; measured_height } -> { measured_width; measured_height }
          | None -> { measured_width = None; measured_height = None }
        in
        let node =
          internal_node user_node measured
            { position_absolute = get_position_absolute user_node options.node_origin options.node_extent;
              handle_bounds = parse_handles user_node existing;
              z = calculate_z user_node selected_node_z options.z_index_mode;
              user_node;
              is_parent = false }
        in
        update_node node;
        node
    in
    if (node.measured.measured_width == None || node.measured.measured_height == None) && not (get node.hidden false)
    then nodes_initialized := false;
    if not !has_selected_nodes then has_selected_nodes := get user_node.selected false
  done;
  Table.iter previous (fun _ id ->
      match Table.find node_lookup id with
      | None -> Collection.add updated_nodes id
      | Some node ->
        if node.internals.is_parent && not (Table.mem parent_lookup id) then
          update_node { node with internals = { node.internals with is_parent = false } });
  { nodes_initialized = !nodes_initialized; has_selected_nodes = !has_selected_nodes; updated_nodes }
