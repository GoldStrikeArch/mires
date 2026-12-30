open Model

let empty = empty_fragment
let of_node node = { nodes = [| node |]; size = node_size node }
let of_array nodes = { nodes; size = Array.fold_left (fun size node -> size + node_size node) 0 nodes }
let child_count fragment = Array.length fragment.nodes
let child fragment index = fragment.nodes.(index)
let maybe_child fragment index = if index >= 0 && index < child_count fragment then Some (child fragment index) else None
let first_child fragment = maybe_child fragment 0
let last_child fragment = maybe_child fragment (child_count fragment - 1)

let has_markup ?attrs ?(marks = no_marks) node ty =
  let attrs = match attrs with Some attrs -> attrs | None -> Option.value ty.default_attrs ~default:Name_map.empty in
  node.node_type == ty && Json.equal_fields node.attrs attrs && Mark.same_set node.marks marks

let same_markup a b = has_markup a b.node_type ~attrs:b.attrs ~marks:b.marks

(* The text node that two nodes join into, if both are text with the same marks. *)
let join_text a b =
  match (a.body, b.body) with
  | Text before, Text after when same_markup a b -> Some { a with body = Text (Text.append before after) }
  | _ -> None

(* Adds a node, or joins it with the text at the end. *)
let push nodes node =
  match Option.bind (Dynarray.find_last nodes) (fun last -> join_text last node) with
  | Some joined -> Dynarray.set nodes (Dynarray.length nodes - 1) joined
  | None -> Dynarray.add_last nodes node

(* Joins adjacent text nodes with the same marks. *)
let of_nodes nodes =
  if Array.length nodes = 0 then empty
  else begin
    let joined = Dynarray.create () in
    Array.iter (push joined) nodes;
    of_array (Dynarray.to_array joined)
  end

let copy node content =
  match node.body with
  | Children current when current != content -> { node with body = Children content }
  | Children _ | Text _ -> node

(* Calls [visit] with each node in the range, its position and its parent, if any. The children of a node are
   visited only if it returns true. *)
let rec nodes_between ?(node_start = 0) ?parent fragment ~from ~upto visit =
  let rec go i pos =
    if pos < upto then begin
      let node = child fragment i in
      let stop = pos + node_size node in
      if stop > from && visit node (node_start + pos) parent then begin
        let inner = content node in
        let start = pos + 1 in
        if inner.size > 0 then
          nodes_between inner ~node_start:(node_start + start) ~parent:node
            ~from:(max 0 (from - start))
            ~upto:(min inner.size (upto - start))
            visit
      end;
      go (i + 1) stop
    end
  in
  go 0 0

let text_between fragment ~from ~upto ~block_separator ~leaf_text =
  let texts = Dynarray.create () in
  let add = Dynarray.add_last texts in
  let first = ref true in
  nodes_between fragment ~from ~upto (fun { node_type; body; _ } pos _ ->
      let is_leaf = is_leaf node_type in
      let text =
        match body with
        | Text text -> Text.slice text (max from pos - pos) (min (Text.length text) (upto - pos))
        | Children _ -> if is_leaf then leaf_text else Text.empty
      in
      let separates = (is_leaf && not (Text.is_empty text)) || is_textblock node_type in
      if node_type.is_block && separates && not (Text.is_empty block_separator) then
        if !first then first := false else add block_separator;
      add text;
      true);
  Text.concat Text.empty (Dynarray.to_array texts)

let append a b =
  if b.size = 0 then a
  else if a.size = 0 then b
  else
    let last = child_count a - 1 in
    match join_text (child a last) (child b 0) with
    | None -> { nodes = Array.append a.nodes b.nodes; size = a.size + b.size }
    | Some joined ->
        let before = Array.sub a.nodes 0 last in
        let after = Array.sub b.nodes 1 (child_count b - 1) in
        { nodes = Array.concat [ before; [| joined |]; after ]; size = a.size + b.size }

let cut_text node text from upto =
  if from = 0 && upto = Text.length text then node else { node with body = Text (Text.slice text from upto) }

let rec cut ?upto fragment from =
  let upto = Option.value upto ~default:fragment.size in
  if from = 0 && upto = fragment.size then fragment
  else
    let nodes = Dynarray.create () in
    let rec go i pos size =
      if pos >= upto then { nodes = Dynarray.to_array nodes; size }
      else
        let node = child fragment i in
        let stop = pos + node_size node in
        if stop <= from then go (i + 1) stop size
        else begin
          let node = if pos < from || stop > upto then cut_node node (from - pos) (upto - pos) else node in
          Dynarray.add_last nodes node;
          go (i + 1) stop (size + node_size node)
        end
    in
    if upto > from then go 0 0 0 else empty

(* Cuts a node at positions that are relative to its start, and can be outside of it. *)
and cut_node node from upto =
  match node.body with
  | Text text -> cut_text node text (max 0 from) (min (Text.length text) upto)
  | Children content -> copy node (cut content (max 0 (from - 1)) ~upto:(min content.size (upto - 1)))

let cut_by_index fragment from upto =
  if from = upto then empty
  else if from = 0 && upto = child_count fragment then fragment
  else of_array (Array.sub fragment.nodes from (upto - from))

let replace_child fragment index node =
  let current = child fragment index in
  if current == node then fragment
  else begin
    let nodes = Array.copy fragment.nodes in
    nodes.(index) <- node;
    { nodes; size = fragment.size + node_size node - node_size current }
  end

let rec equal a b = child_count a = child_count b && Array.for_all2 equal_node a.nodes b.nodes

and equal_node a b =
  a == b
  || same_markup a b
     &&
     match (a.body, b.body) with
     | Text a, Text b -> Text.equal a b
     | Children a, Children b -> equal a b
     | (Text _ | Children _), _ -> false

let rec inner_to_text fragment = Text.concat (Text.of_string ", ") (Array.map node_to_text fragment.nodes)

and node_to_text { node_type = { name; _ }; marks; body; _ } =
  let wrap name inner = Text.concat Text.empty [| Text.of_string (name ^ "("); inner; Text.of_string ")" |] in
  let text =
    match body with
    | Text text -> Text.quote text
    | Children content -> if content.size > 0 then wrap name (inner_to_text content) else Text.of_string name
  in
  Array.fold_right (fun mark inner -> wrap mark.mark_type.mark_name inner) marks text

let to_text fragment = Text.concat Text.empty [| Text.of_string "<"; inner_to_text fragment; Text.of_string ">" |]

(* The index of the child at or after [pos], and where it starts. *)
let find_index fragment pos =
  if pos = 0 then (0, pos)
  else if pos = fragment.size then (child_count fragment, pos)
  else if pos > fragment.size || pos < 0 then
    let before = Text.of_string (Printf.sprintf "Position %d outside of fragment (" pos) in
    raise (Error.Range_error (Text.concat Text.empty [| before; to_text fragment; Text.of_string ")" |]))
  else
    let rec find i start =
      let stop = start + node_size (child fragment i) in
      if stop = pos then (i + 1, stop) else if stop > pos then (i, start) else find (i + 1) stop
    in
    find 0 0

let rec to_json fragment =
  if child_count fragment = 0 then Json.Null
  else Json.Array (Array.map node_to_json fragment.nodes)

and node_to_json { node_type; attrs; marks; body } =
  let attrs = if Name_map.is_empty attrs then [] else [ ("attrs", Json.Object attrs) ] in
  let marks = if Array.length marks = 0 then [] else [ ("marks", Json.Array (Array.map Mark.to_json marks)) ] in
  let content, text =
    match body with
    | Children { size = 0; _ } -> ([], [])
    | Children content -> ([ ("content", to_json content) ], [])
    | Text text -> ([], [ ("text", Json.String text) ])
  in
  Json.obj (List.concat [ [ ("type", Json.string node_type.name) ]; attrs; content; marks; text ])
