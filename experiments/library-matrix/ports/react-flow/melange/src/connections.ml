(* updateConnectionLookup of utils/store.ts: edges by node, by node and side, and by handle. *)
open Model

(* The map at [key], cloned once per update so that earlier snapshots keep theirs. *)
let own_map (lookup : connection_lookup) key updated_keys =
  match Table.find lookup key with
  | Some map when Collection.mem updated_keys key -> map
  | existing ->
    let map = match existing with Some map -> Table.copy map | None -> Table.create () in
    Collection.add updated_keys key;
    Table.set lookup key map;
    map

let add_connection side connection connection_key lookup node_id handle_id updated_keys =
  Table.set (own_map lookup node_id updated_keys) connection_key connection;
  Table.set (own_map lookup (node_id ^ "-" ^ type_name side) updated_keys) connection_key connection;
  match handle_id with
  | None | Some "" -> ()
  | Some handle_id ->
    Table.set (own_map lookup (node_id ^ "-" ^ type_name side ^ "-" ^ handle_id) updated_keys) connection_key connection

let remove_connection side connection_key (lookup : connection_lookup) node_id handle_id updated_keys =
  let keys = [| node_id; node_id ^ "-" ^ type_name side |] in
  (match handle_id with
  | None | Some "" -> ()
  | Some handle_id -> ignore (Js.Array.push ~value:(node_id ^ "-" ^ type_name side ^ "-" ^ handle_id) keys));
  Js.Array.forEach
    ~f:(fun key ->
      if Table.mem lookup key then begin
        let map = own_map lookup key updated_keys in
        Table.remove map connection_key;
        if Table.size map = 0 then Table.remove lookup key
      end)
    keys

type action = Add | Remove

let handle_text = function Some id -> id | None -> "null"

let sync_edge_connections lookup (edge : edge) action updated_keys =
  let { id; source; target; source_handle; target_handle; _ } : edge = edge in
  let connection =
    { edge_id = id; from_node = source; to_node = target; from_handle = source_handle; to_handle = target_handle }
  in
  let source_key = source ^ "-" ^ handle_text source_handle ^ "--" ^ target ^ "-" ^ handle_text target_handle in
  let target_key = target ^ "-" ^ handle_text target_handle ^ "--" ^ source ^ "-" ^ handle_text source_handle in
  match action with
  | Add ->
    add_connection Source connection target_key lookup source source_handle updated_keys;
    add_connection Target connection source_key lookup target target_handle updated_keys
  | Remove ->
    remove_connection Source target_key lookup source source_handle updated_keys;
    remove_connection Target source_key lookup target target_handle updated_keys

let same_handle a b =
  match (a, b) with Some a, Some b -> String.equal a b | None, None -> true | _ -> false

(* The ids of the edges that are new, changed or gone. *)
let update_connection_lookup lookup (edge_lookup : edge_lookup) (edges : edge array) =
  let previous = Table.copy edge_lookup in
  let updated_edges = Collection.create () in
  let updated_keys = Collection.create () in
  let connections_to_add = [||] in
  Table.clear edge_lookup;
  Js.Array.forEach
    ~f:(fun (edge : edge) ->
      match Table.find previous edge.id with
      | Some existing when existing == edge -> Table.set edge_lookup edge.id edge
      | existing ->
        (match existing with
        | Some old
          when String.equal old.source edge.source && String.equal old.target edge.target
               && same_handle old.source_handle edge.source_handle
               && same_handle old.target_handle edge.target_handle -> ()
        | Some old ->
          sync_edge_connections lookup old Remove updated_keys;
          ignore (Js.Array.push ~value:edge connections_to_add)
        | None -> ignore (Js.Array.push ~value:edge connections_to_add));
        Table.set edge_lookup edge.id edge;
        Collection.add updated_edges edge.id)
    edges;
  Table.iter_values previous (fun edge ->
      if not (Table.mem edge_lookup edge.id) then begin
        sync_edge_connections lookup edge Remove updated_keys;
        Collection.add updated_edges edge.id
      end);
  Js.Array.forEach ~f:(fun edge -> sync_edge_connections lookup edge Add updated_keys) connections_to_add;
  updated_edges
