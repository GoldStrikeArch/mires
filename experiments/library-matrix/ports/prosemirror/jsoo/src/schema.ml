open Model

let node_type schema name =
  match Name_map.find name schema.node_types with
  | Some ty -> ty
  | None -> Error.range "Unknown node type: %s" name

let mark_type schema name = Option.get (Name_map.find name schema.mark_types)

let text ?(marks = no_marks) schema text =
  if Text.is_empty text then Error.range "Empty text nodes are not allowed";
  let node_type = schema.text_type in
  { node_type; attrs = Option.get node_type.default_attrs; marks = Mark.set_of marks; body = Text text }

let node ?attrs ?content schema name = Node_type.create_checked (node_type schema name) ?attrs ?content

let make_node_type schema name (spec : Spec.node) =
  let attributes = Attributes.of_specs spec.attributes in
  let is_text = String.equal name "text" in
  {
    name;
    spec;
    schema;
    attributes;
    default_attrs = Attributes.defaults attributes;
    groups = Array.of_list (String.split_on_char ' ' spec.group);
    is_text;
    is_block = not (spec.inline || is_text);
    content_match = empty_match;
    inline_content = false;
    allowed_marks = None;
  }

let make_mark_type rank name (spec : Spec.mark) =
  let mark_attributes = Attributes.of_specs spec.attributes in
  let make ty mark_attrs = { mark_type = ty; mark_attrs } in
  let rec ty =
    {
      mark_name = name;
      rank;
      mark_spec = spec;
      mark_attributes;
      instance = lazy (Option.map (make ty) (Attributes.defaults mark_attributes));
      excluded = [||];
    }
  in
  ty

let gather_marks mark_types names =
  let found = Dynarray.create () in
  let gather name =
    match Name_map.find name mark_types with
    | Some ty -> Dynarray.add_last found ty
    | None ->
        let known = Dynarray.length found in
        let add_match _ ty =
          let in_group () = List.exists (String.equal name) (String.split_on_char ' ' ty.mark_spec.group) in
          if String.equal name "_" || in_group () then Dynarray.add_last found ty
        in
        Name_map.iter add_match mark_types;
        if Dynarray.length found = known then Error.range "Unknown mark type: '%s'" name
  in
  List.iter gather (String.split_on_char ' ' names);
  Dynarray.to_array found

(* Types with the same content expression share its automaton. *)
let compile_contents node_types =
  let compiled = String_table.create 16 in
  fun source ->
    match String_table.find_opt compiled source with
    | Some state -> state
    | None ->
        let state = Content_match.parse source node_types in
        String_table.replace compiled source state;
        state

let create ~nodes ~marks ~top_node =
  let rec schema =
    lazy
      (let node_types = Name_map.map (make_node_type schema) nodes in
       let add_mark mark_types name spec =
         Name_map.set name (make_mark_type (Array.length mark_types.Name_map.names) name spec) mark_types
       in
       let named name = Option.get (Name_map.find name node_types) in
       {
         node_types;
         mark_types = Name_map.fold add_mark Name_map.empty marks;
         top_type = named top_node;
         text_type = named "text";
         linebreak_replacement =
           Array.find_opt (fun ty -> ty.spec.linebreak_replacement) (Name_map.values node_types);
       })
  in
  let ({ node_types; mark_types; _ } as result) = Lazy.force schema in
  let content_match = compile_contents node_types in
  Name_map.iter
    (fun _ (ty : node_type) ->
      ty.content_match <- content_match ty.spec.content;
      ty.inline_content <- Content_match.has_inline_content ty.content_match;
      ty.allowed_marks <-
        (match ty.spec.marks with
        | Some "_" -> None
        | None when ty.inline_content -> None
        | None | Some "" -> Some [||]
        | Some names -> Some (gather_marks mark_types names)))
    node_types;
  Name_map.iter
    (fun _ ty ->
      ty.excluded <-
        (match ty.mark_spec.excludes with
        | None -> [| ty |]
        | Some "" -> [||]
        | Some names -> gather_marks mark_types names))
    mark_types;
  result
