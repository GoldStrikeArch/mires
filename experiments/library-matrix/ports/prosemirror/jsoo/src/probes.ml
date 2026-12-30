(* Invalid calls, slices and JSON. *)

open Model

(* The value as text, or the message of the exception that it ends with. *)
let message run =
  match run () with
  | text -> text
  | exception (Error.(Range_error message | Replace_error message | Validation_error message | Transform_error message))
    ->
      message

let describe_step step = Text.of_string (Step.id step)
let node_json ty fields = Json.obj (("type", Json.string ty) :: fields)
let step_json id fields = Json.obj (("stepType", Json.string id) :: fields)

let run (generator : Generator.t) doc =
  let schema = generator.schema in
  let size = Commands.size doc in
  let node = Generator.node generator and ty = Generator.node_type generator in
  let text ?marks content = Generator.text generator (Text.of_string content) ?marks in
  let x = Json.string "x" in
  let quoted = Text.append (Text.of_string "a\"b\n") Generator.astral.(0) in
  let p = node "paragraph" [| Generator.text generator quoted |] in
  let deep : Slice.t =
    { content = Fragment.of_node (node "blockquote" [| p |]); open_start = 2; open_end = 2 }
  in
  let show_position at = Text.of_string (Resolved_pos.to_string at) in
  let show_int n = Text.of_string (string_of_int n) in
  let edited edit =
    let tr = Transform.create doc in
    edit tr;
    Fragment.node_to_text tr.doc
  in
  let create_image attrs () = Fragment.node_to_text (Node_type.create (ty "image") ?attrs) in
  let read_node json () = Fragment.node_to_text (Node.of_json schema json) in
  let read_step json () = describe_step (Step_json.of_json schema json) in
  let start () = Resolved_pos.resolve doc 0 in
  Array.map message
    [|
      (fun () -> Fragment.node_to_text (node "nope" [||]));
      (fun () -> Fragment.node_to_text (text ""));
      (fun () -> Fragment.node_to_text (Node_type.create (ty "text")));
      create_image None;
      create_image (Some (Generator.attr "src" (Json.Number 5)));
      create_image (Some (Name_map.of_list [ ("src", Json.string "/"); ("alt", Json.Bool false) ]));
      (fun () -> Text.of_string (Generator.mark generator "comment" ~attrs:Name_map.empty).mark_type.mark_name);
      (fun () -> Fragment.node_to_text (node "paragraph" [| p |]));
      (fun () ->
        Fragment.node_to_text (node "code_block" [| text "x" ~marks:[| Generator.mark generator "em" |]; text "y" |]));
      (fun () -> show_position (Resolved_pos.resolve doc (size + 1)));
      (fun () -> show_position (Resolved_pos.resolve doc size));
      (fun () -> show_int (Resolved_pos.before (start ()) 0));
      (fun () -> show_int (Resolved_pos.after (start ()) 0));
      (fun () -> Option.fold (Node.node_at doc (size + 3)) ~none:Text.empty ~some:Fragment.node_to_text);
      (fun () -> Fragment.node_to_text (Replace.replace doc 0 0 deep));
      (fun () -> Fragment.node_to_text (Replace.replace doc 0 0 { (Slice.of_node p) with open_end = 1 }));
      (fun () -> Slice.to_text deep);
      (fun () ->
        Text.of_string (string_of_bool (Slice.equal deep (Slice.of_json schema (Some (Slice.to_json deep))))));
      (fun () -> Slice.to_text (Slice.max_open deep.content));
      (fun () -> edited (fun tr -> Structure.set_block_type tr 0 size (ty "blockquote")));
      (fun () -> edited (fun tr -> Structure.set_node_markup tr 0 (ty "table")));
      (fun () -> edited (fun tr -> Transform.step tr (Step.replace 0 size Slice.empty)));
      read_node Null;
      read_node (node_json "text" []);
      read_node (node_json "nope" []);
      read_node (node_json "paragraph" [ ("content", x) ]);
      read_node (node_json "paragraph" [ ("marks", x) ]);
      read_node (node_json "text" [ ("text", x); ("marks", Array [| node_json "nope" [] |]) ]);
      read_node (node_json "heading" [ ("attrs", Object (Generator.attr "level" (Json.string "1"))) ]);
      read_node
        (node_json "heading"
           [ ("attrs", Object (Generator.level 4)); ("content", Array [| node_json "text" [ ("text", x) ] |]) ]);
      read_step (Object Name_map.empty);
      read_step (step_json "nope" []);
      read_step (step_json "replace" [ ("from", Json.string "1"); ("to", Number 2) ]);
      read_step (step_json "replaceAround" [ ("from", Number 1); ("to", Number 2) ]);
      read_step (step_json "addMark" [ ("from", Number 1) ]);
      read_step (step_json "attr" [ ("pos", Number 1) ]);
      read_step (step_json "markSet" [ ("steps", Array [| step_json "attr" [] |]) ]);
    |]
