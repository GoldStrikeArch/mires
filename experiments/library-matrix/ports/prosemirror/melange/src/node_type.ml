open Model

let create_attrs (ty : node_type) attrs =
  match (attrs, ty.default_attrs) with
  | None, Some defaults -> defaults
  | _ -> Attributes.compute ~owner:ty.name ty.attributes attrs

let create ?attrs ?(content = Fragment.empty) ?(marks = no_marks) ty =
  if ty.is_text then Error.range "NodeType.create can't construct text nodes";
  { node_type = ty; attrs = create_attrs ty attrs; marks = Mark.set_of marks; body = Children content }

let allows_mark_type (ty : node_type) mark_type =
  match ty.allowed_marks with None -> true | Some allowed -> Array.memq mark_type allowed

let allows_marks (ty : node_type) marks =
  Option.is_none ty.allowed_marks || Array.for_all (fun mark -> allows_mark_type ty mark.mark_type) marks

let allowed_marks (ty : node_type) marks =
  if allows_marks ty marks then marks else Arrays.filter (fun mark -> allows_mark_type ty mark.mark_type) marks

let allows_content_marks ty content = Array.for_all (fun (node : node) -> allows_marks ty node.marks) content.nodes

let valid_content ty content =
  match Content_match.match_fragment ty.content_match content with
  | Some { valid_end = true; _ } -> allows_content_marks ty content
  | _ -> false

let check_content (ty : node_type) content =
  if not (valid_content ty content) then
    let message = Text.of_string (Printf.sprintf "Invalid content for node %s: " ty.name) in
    raise (Error.Range_error (Text.append message (Text.slice (Fragment.to_text content) 0 50)))

let create_checked ?attrs ?(content = Fragment.empty) ty =
  check_content ty content;
  { node_type = ty; attrs = create_attrs ty attrs; marks = no_marks; body = Children content }

(* The nodes to insert before [after] so that it matches here, and up to a valid end with [to_end]. *)
let rec fill_before ?(to_end = false) ?(start = 0) state after =
  let seen = Dynarray.of_array [| state |] in
  let rec search state types =
    match Content_match.match_fragment state after ~start with
    | Some finished when finished.valid_end || not to_end ->
        Some (Fragment.of_nodes (Array.map (fun ty -> Option.get (create_and_fill ty)) types))
    | _ ->
        let follow { accepts; next } =
          if is_generatable accepts && not (Dynarray.exists (( == ) next) seen) then begin
            Dynarray.add_last seen next;
            search next (Array.append types [| accepts |])
          end
          else None
        in
        Array.find_map follow state.edges
  in
  search state [||]

(* Makes a node with the content that its type requires. None if that is impossible. *)
and create_and_fill ty =
  let attrs = create_attrs ty None in
  let node content = { node_type = ty; attrs; marks = no_marks; body = Children content } in
  Option.map node (fill_before ty.content_match Fragment.empty ~to_end:true)

(* What to add after content that ends in [state]. *)
let fill_to_end state = Option.get (fill_before state Fragment.empty ~to_end:true)
