(* The ESTree JSON of the [detail] cases. *)

let position ({ line; column } : Ast.position) =
  Json.obj [ ("line", Json.int line); ("column", Json.int column) ]

let span_fields offsets ({ start; stop; loc; range } : Ast.span) =
  let offset value = Json.int (Offsets.utf16 offsets value) in
  let loc_field (first, last) =
    ("loc", Json.obj [ ("start", position first); ("end", position last) ])
  in
  let range_field (start, stop) = ("range", Json.arr [ offset start; offset stop ]) in
  [ ("start", offset start); ("end", offset stop) ]
  @ Option.to_list (Option.map loc_field loc)
  @ Option.to_list (Option.map range_field range)

let literal_fields (literal : Ast.literal) =
  match literal with
  | Null -> [ ("value", Json.null) ]
  | Bool value -> [ ("value", Json.bool value) ]
  | Number value -> [ ("value", Json.float value) ]
  | String value -> [ ("value", Json.string value) ]
  | Big_int digits -> [ ("value", Json.null); ("bigint", Json.string digits) ]
  | Regexp { pattern; flags; is_valid } ->
      let regex = Json.obj [ ("pattern", Json.string pattern); ("flags", Json.string flags) ] in
      [ ("value", if is_valid then Json.obj [] else Json.null); ("regex", regex) ]

let optional json = function None -> Json.null | Some value -> json value

let rec of_node offsets ({ desc; span } : Ast.node) =
  (* The last field first. *)
  let fields = ref [] in
  let add name value = fields := (name, value) :: !fields in
  let node = of_node offsets in
  Ast.fields
    {
      text = (fun name text -> add name (Json.string text));
      optional_text = (fun name text -> add name (optional Json.string text));
      flag = (fun name flag -> add name (Json.bool flag));
      child = (fun name child -> add name (node child));
      optional_child = (fun name child -> add name (optional node child));
      list = (fun name nodes -> add name (Json.arr (List.map node nodes)));
      optional_list = (fun name nodes -> add name (Json.arr (List.map (optional node) nodes)));
      literal = (fun literal -> List.iter (fun (name, value) -> add name value) (literal_fields literal));
    }
    desc;
  let type_name = Ast.type_names.(Ast.ordinal desc) in
  Json.obj ((("type", Json.string type_name) :: span_fields offsets span) @ List.rev !fields)

let of_comment offsets ({ is_block; text; span } : Ast.comment) =
  let type_name = if is_block then "Block" else "Line" in
  Json.obj
    ((("type", Json.string type_name) :: span_fields offsets span) @ [ ("value", Json.string text) ])
