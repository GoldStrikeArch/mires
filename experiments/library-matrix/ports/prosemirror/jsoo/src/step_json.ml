(* Steps to and from JSON. *)

let slice_fields slice structure =
  let slice = if Slice.size slice > 0 then [ ("slice", Slice.to_json slice) ] else [] in
  if structure then slice @ [ ("structure", Json.Bool true) ] else slice

let rec to_json (step : Step.t) =
  let fields =
    match step with
    | Replace { from; upto; slice; structure } ->
        ("from", Json.Number from) :: ("to", Json.Number upto) :: slice_fields slice structure
    | Replace_around { from; upto; gap_from; gap_upto; slice; insert; structure } ->
        ("from", Json.Number from)
        :: ("to", Json.Number upto)
        :: ("gapFrom", Json.Number gap_from)
        :: ("gapTo", Json.Number gap_upto)
        :: ("insert", Json.Number insert)
        :: slice_fields slice structure
    | Inline_mark { from; upto; mark; _ } ->
        [ ("mark", Mark.to_json mark); ("from", Number from); ("to", Number upto) ]
    | Mark_set steps -> [ ("steps", Array (Array.map (fun step -> to_json (Step.Inline_mark step)) steps)) ]
    | Node_mark { pos; mark; _ } -> [ ("pos", Number pos); ("mark", Mark.to_json mark) ]
    | Attr { pos; attr; value } -> [ ("pos", Number pos); ("attr", Json.string attr); ("value", value) ]
    | Doc_attr { attr; value } -> [ ("attr", Json.string attr); ("value", value) ]
  in
  Json.obj (("stepType", Json.string (Step.id step)) :: fields)

let invalid name = Error.range "Invalid input for %s.fromJSON" name

let position owner name fields =
  match Json.find_int name fields with Some pos -> pos | None -> invalid owner

let slice schema fields = Slice.of_json schema (Name_map.find "slice" fields)
let mark schema fields = Mark.of_json schema (Name_map.find "mark" fields)
let structure fields = match Name_map.find "structure" fields with Some (Json.Bool true) -> true | _ -> false
let attr owner fields = match Json.find_string "attr" fields with Some attr -> attr | None -> invalid owner
let value fields = Option.value (Name_map.find "value" fields) ~default:Json.Null

let replace schema fields : Step.t =
  let from = position "ReplaceStep" "from" fields in
  let upto = position "ReplaceStep" "to" fields in
  Replace { from; upto; slice = slice schema fields; structure = structure fields }

let replace_around schema fields : Step.t =
  let position name = position "ReplaceAroundStep" name fields in
  let from = position "from" in
  let upto = position "to" in
  let gap_from = position "gapFrom" in
  let gap_upto = position "gapTo" in
  let insert = position "insert" in
  Replace_around
    { from; upto; gap_from; gap_upto; slice = slice schema fields; insert; structure = structure fields }

let inline_mark change owner schema fields : Step.inline_mark =
  let from = position owner "from" fields in
  let upto = position owner "to" fields in
  { change; from; upto; mark = mark schema fields }

let add_mark = inline_mark Add "AddMarkStep"
let remove_mark = inline_mark Remove "RemoveMarkStep"

let node_mark change owner schema fields : Step.t =
  let pos = position owner "pos" fields in
  Node_mark { change; pos; mark = mark schema fields }

let mark_set schema fields : Step.t =
  let reader = function
    | Json.Object fields -> (
        match Json.find_string "stepType" fields with
        | Some "addMark" -> Some (fun () -> add_mark schema fields)
        | Some "removeMark" -> Some (fun () -> remove_mark schema fields)
        | _ -> None)
    | _ -> None
  in
  match Name_map.find "steps" fields with
  | Some (Json.Array steps) when Array.for_all (fun step -> Option.is_some (reader step)) steps ->
      Mark_set (Arrays.filter_map (fun step -> Option.map (fun read -> read ()) (reader step)) steps)
  | _ -> Error.range "Invalid JSON for MarkSetStep"

let attr_step _ fields : Step.t =
  let pos = position "AttrStep" "pos" fields in
  Attr { pos; attr = attr "AttrStep" fields; value = value fields }

let doc_attr_step _ fields : Step.t = Doc_attr { attr = attr "DocAttrStep" fields; value = value fields }

(* The functions that read steps, by the ID of the step. *)
let decoders : (Model.schema -> Json.fields -> Step.t) String_table.t =
  let mark_step read schema fields = Step.Inline_mark (read schema fields) in
  let decoders = String_table.create 16 in
  List.iter
    (fun (id, decode) -> String_table.replace decoders id decode)
    [
      ("replace", replace);
      ("replaceAround", replace_around);
      ("addMark", mark_step add_mark);
      ("removeMark", mark_step remove_mark);
      ("markSet", mark_set);
      ("addNodeMark", node_mark Add "AddNodeMarkStep");
      ("removeNodeMark", node_mark Remove "RemoveNodeMarkStep");
      ("attr", attr_step);
      ("docAttr", doc_attr_step);
    ];
  decoders

let of_json schema json =
  match json with
  | Json.Object fields -> (
      match Json.find_string "stepType" fields with
      | None -> invalid "Step"
      | Some id -> (
          match String_table.find_opt decoders id with
          | Some decode -> decode schema fields
          | None -> Error.range "No step type %s defined" id))
  | _ -> invalid "Step"
