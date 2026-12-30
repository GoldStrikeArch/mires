open Model

let content_match_at node index =
  match Content_match.match_fragment node.node_type.content_match (content node) ~stop:index with
  | Some state -> state
  | None -> invalid_arg "content_match_at: the node has invalid content"

let ends_validly = function Some { valid_end; _ } -> valid_end | None -> false

let can_replace ?(replacement = Fragment.empty) node from upto =
  let start = Content_match.match_fragment (content_match_at node from) replacement in
  let rest state = Content_match.match_fragment state (content node) ~start:upto in
  ends_validly (Option.bind start rest) && Node_type.allows_content_marks node.node_type replacement

let can_replace_with ?(marks = no_marks) node from upto ty =
  Node_type.allows_marks node.node_type marks
  &&
  let start = Content_match.match_type (content_match_at node from) ty in
  let rest state = Content_match.match_fragment state (content node) ~start:upto in
  ends_validly (Option.bind start rest)

let with_marks (node : node) marks = if node.marks == marks then node else { node with marks }

let rec node_at node pos =
  let index, offset = Fragment.find_index (content node) pos in
  match Fragment.maybe_child (content node) index with
  | Some ({ body = Children _; _ } as child) when offset <> pos -> node_at child (pos - offset - 1)
  | found -> found

let nodes_between node ~from ~upto visit = Fragment.nodes_between (content node) ~parent:node ~from ~upto visit

let range_has_mark node ~from ~upto ty =
  let found = ref false in
  if upto > from then
    nodes_between node ~from ~upto (fun node _ _ ->
        if Mark.type_is_in_set ty node.marks then found := true;
        not !found);
  !found

(* Raises when the node or one below it breaks the schema. *)
let rec check { node_type = { name; _ } as ty; attrs; marks; body } =
  let content = match body with Children content -> content | Text _ -> Fragment.empty in
  Node_type.check_content ty content;
  Attributes.check ty.attributes attrs ~owner:name ~kind:"node";
  let add set mark =
    Attributes.check mark.mark_type.mark_attributes mark.mark_attrs ~owner:mark.mark_type.mark_name ~kind:"mark";
    Mark.add_to_set mark set
  in
  if not (Mark.same_set (Array.fold_left add no_marks marks) marks) then
    Error.range "Invalid collection of marks for node %s: %s" name
      (String.concat "," (Array.to_list (Array.map (fun mark -> mark.mark_type.mark_name) marks)));
  Array.iter check content.nodes

let rec of_json schema = function
  | Json.Object fields -> (
      let marks =
        match Name_map.find "marks" fields with
        | None | Some Null -> no_marks
        | Some (Array marks) -> Array.map (fun mark -> Mark.of_json schema (Some mark)) marks
        | Some _ -> Error.range "Invalid mark data for Node.fromJSON"
      in
      match Json.find_string "type" fields with
      | Some "text" -> (
          match Name_map.find "text" fields with
          | Some (String text) -> Schema.text schema text ~marks
          | _ -> Error.range "Invalid text node in JSON")
      | name ->
          let content = fragment_of_json schema (Name_map.find "content" fields) in
          let ty = Schema.node_type schema (Option.value name ~default:"undefined") in
          Node_type.create ty ?attrs:(Mark.attrs_of_json (Name_map.find "attrs" fields)) ~content ~marks)
  | _ -> Error.range "Invalid input for Node.fromJSON"

and fragment_of_json schema = function
  | None | Some Null -> Fragment.empty
  | Some (Array nodes) -> Fragment.of_nodes (Array.map (of_json schema) nodes)
  | Some _ -> Error.range "Invalid input for Fragment.fromJSON"
