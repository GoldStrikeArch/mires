(* changes/*.ts of @xyflow/system: batches of changes to nodes or edges. *)
open Model

type data_update = { new_label : string option }

type 'element change =
  | Position of { id : string; position : xy option; dragging : bool option }
  | Select of { id : string; selected : bool }
  | Data of { id : string; data : data_update }
  | Add of { id : string; item : 'element }
  | Remove of { id : string }

type change_types = {
  mutable position : bool;
  mutable select : bool;
  mutable data : bool;
  mutable add : bool;
  mutable remove : bool;
}

type 'element t = {
  change_types : change_types;
  change_map : 'element change array Table.t;
  add_changes : 'element Table.t;
}

let queue change_map id change =
  match Table.find change_map id with
  | Some changes -> ignore (Js.Array.push ~value:change changes)
  | None -> Table.set change_map id [| change |]

let make changes =
  let change_types = { position = false; select = false; data = false; add = false; remove = false } in
  let change_map = Table.create () in
  let add_changes = Table.create () in
  Js.Array.forEach
    ~f:(fun change ->
      match change with
      | Add { id; item } ->
        change_types.add <- true;
        Table.set add_changes id item
      | Position { id; _ } ->
        change_types.position <- true;
        queue change_map id change
      | Select { id; _ } ->
        change_types.select <- true;
        queue change_map id change
      | Data { id; _ } ->
        change_types.data <- true;
        queue change_map id change
      | Remove { id } ->
        change_types.remove <- true;
        queue change_map id change)
    changes;
  { change_types; change_map; add_changes }

(* Pushes the element after its changes, one copy per change, unless one of them removes it. *)
let rec apply_all element changes index (apply_change : ('e -> 'e change -> 'e)[@u]) result =
  if index = Array.length changes then ignore (Js.Array.push ~value:element result)
  else
    match Array.unsafe_get changes index with
    | Remove _ -> ()
    | change -> apply_all (apply_change element change [@u]) changes (index + 1) apply_change result

let apply_to changeset previous (id : ('e -> string)[@u]) apply_change =
  let result = [||] in
  let added = [||] in
  Table.iter_values changeset.add_changes (fun item -> ignore (Js.Array.push ~value:item added));
  let added_ids = Collection.of_array (Js.Array.map ~f:(fun element -> (id element [@u])) added) in
  let visit element element_id =
    (match Table.find changeset.change_map element_id with
    | None -> ignore (Js.Array.push ~value:element result)
    | Some changes -> apply_all element changes 0 apply_change result);
    Collection.remove added_ids element_id
  in
  Js.Array.forEach ~f:(fun element -> visit element (id element [@u])) previous;
  Js.Array.forEach
    ~f:(fun element ->
      (* An element that already existed is not added again. *)
      let element_id = (id element [@u]) in
      if Collection.mem added_ids element_id then visit element element_id)
    added;
  result

let apply_node_change (node : node) (change : node change) : node =
  match change with
  | Select { selected; _ } -> { node with selected = Some selected }
  | Position { position = Some position; dragging = Some _ as dragging; _ } -> { node with position; dragging }
  | Position { position = Some position; dragging = None; _ } -> { node with position }
  | Position { position = None; dragging = Some _ as dragging; _ } -> { node with dragging }
  | Position { position = None; dragging = None; _ } -> node
  | Data { data = { new_label }; _ } -> { node with data = { label = get new_label node.data.label } }
  | Add _ | Remove _ -> node

let apply_edge_change (edge : edge) (change : edge change) : edge =
  match change with
  | Select { selected; _ } -> { edge with selected = Some selected }
  | Position _ | Data _ | Add _ | Remove _ -> edge

let apply_to_nodes changeset nodes =
  apply_to changeset nodes (fun [@u] (node : node) -> node.id) (fun [@u] node change -> apply_node_change node change)

let apply_to_edges changeset edges =
  apply_to changeset edges (fun [@u] (edge : edge) -> edge.id) (fun [@u] edge change -> apply_edge_change edge change)

(* getSelectionChanges, for one element of a lookup *)
let add_selection_change changes selected_ids id (selected : bool option) =
  let will_be_selected = Collection.mem selected_ids id in
  let changed = match selected with None -> will_be_selected | Some selected -> selected <> will_be_selected in
  if changed then ignore (Js.Array.push ~value:(Select { id; selected = will_be_selected }) changes)

let get_node_selection_changes (nodes : node_lookup) selected_ids : node change array =
  let changes = [||] in
  Table.iter_values nodes (fun node -> add_selection_change changes selected_ids node.id node.selected);
  changes

let get_edge_selection_changes (edges : edge_lookup) selected_ids : edge change array =
  let changes = [||] in
  Table.iter_values edges (fun edge -> add_selection_change changes selected_ids edge.id edge.selected);
  changes
