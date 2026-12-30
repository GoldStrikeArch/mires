(* A piece cut out of a document. The nodes on its edges are open to the given depths. *)

open Model

type t = { content : fragment; open_start : int; open_end : int }

let empty = { content = Fragment.empty; open_start = 0; open_end = 0 }
let closed content = { content; open_start = 0; open_end = 0 }
let of_node node = closed (Fragment.of_node node)
let size slice = slice.content.size - slice.open_start - slice.open_end

let of_range ?(include_parents = false) doc from upto =
  if from = upto then empty
  else
    let first = Resolved_pos.resolve doc from in
    let last = Resolved_pos.resolve doc upto in
    let depth = if include_parents then 0 else Resolved_pos.shared_depth first upto in
    let start = Resolved_pos.start first depth in
    let content = Fragment.cut (content (Resolved_pos.node first depth)) (from - start) ~upto:(upto - start) in
    { content; open_start = Resolved_pos.depth first - depth; open_end = Resolved_pos.depth last - depth }

(* The slice of a fragment that is as open as possible on both sides. *)
let max_open fragment =
  let rec count side fragment =
    match side fragment with Some node when not (is_leaf node.node_type) -> 1 + count side (content node) | _ -> 0
  in
  { content = fragment; open_start = count Fragment.first_child fragment; open_end = count Fragment.last_child fragment }

let rec insert_into fragment distance insert open_start open_end parent =
  let index, offset = Fragment.find_index fragment distance in
  match Fragment.maybe_child fragment index with
  | Some ({ body = Children inner; _ } as child) when offset <> distance ->
      let open_start = if index = 0 then open_start - 1 else 0 in
      let open_end = if index = Fragment.child_count fragment - 1 then open_end - 1 else 0 in
      insert_into inner (distance - offset - 1) insert open_start open_end (Some child)
      |> Option.map (fun inner -> Fragment.replace_child fragment index (Fragment.copy child inner))
  | _ ->
      let fits =
        open_start > 0 || open_end > 0
        || Option.fold parent ~none:true ~some:(fun parent -> Node.can_replace parent index index ~replacement:insert)
      in
      if fits then
        let before = Fragment.append (Fragment.cut fragment 0 ~upto:distance) insert in
        Some (Fragment.append before (Fragment.cut fragment distance))
      else None

let insert_at slice pos fragment =
  insert_into slice.content (pos + slice.open_start) fragment (slice.open_start + 1) (slice.open_end + 1) None
  |> Option.map (fun content -> { slice with content })

let rec remove_range fragment from upto =
  let index, offset = Fragment.find_index fragment from in
  let index_to, offset_to = Fragment.find_index fragment upto in
  let not_flat () = Error.range "Removing non-flat range" in
  match Fragment.maybe_child fragment index with
  | Some ({ body = Children inner; _ } as child) when offset <> from ->
      if index <> index_to then not_flat ();
      let start = offset + 1 in
      Fragment.replace_child fragment index (Fragment.copy child (remove_range inner (from - start) (upto - start)))
  | _ ->
      (if offset_to <> upto then
         match (Fragment.child fragment index_to).body with Text _ -> () | Children _ -> not_flat ());
      Fragment.append (Fragment.cut fragment 0 ~upto:from) (Fragment.cut fragment upto)

let remove_between slice from upto =
  { slice with content = remove_range slice.content (from + slice.open_start) (upto + slice.open_start) }

let equal a b = Fragment.equal a.content b.content && a.open_start = b.open_start && a.open_end = b.open_end

let to_text { content; open_start; open_end } =
  Text.append (Fragment.to_text content) (Text.of_string (Printf.sprintf "(%d,%d)" open_start open_end))

let to_json { content; open_start; open_end } =
  if content.size = 0 then Json.Null
  else
    let depth name depth = if depth > 0 then [ (name, Json.Number depth) ] else [] in
    Json.obj ((("content", Fragment.to_json content) :: depth "openStart" open_start) @ depth "openEnd" open_end)

let of_json schema json =
  let invalid () = Error.range "Invalid input for Slice.fromJSON" in
  match json with
  | None | Some Json.Null -> empty
  | Some (Object fields) ->
      let depth name = match Name_map.find name fields with None -> 0 | Some (Number depth) -> depth | Some _ -> invalid () in
      let open_start = depth "openStart" and open_end = depth "openEnd" in
      { content = Node.fragment_of_json schema (Name_map.find "content" fields); open_start; open_end }
  | Some _ -> invalid ()
