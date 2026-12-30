(* The schema of the program: basic blocks, lists, tables and marks. *)

let number ?default () = Spec.attribute ?default:(Option.map (fun value -> Json.Number value) default) ~validate:"number" ()
let string = Spec.attribute ~validate:"string" ()
let optional_string = Spec.attribute ~default:Json.Null ~validate:"string|null" ()
let block = Spec.node ~group:"block"
let inline = Spec.node ~group:"inline"

let nodes =
  Name_map.of_list
  [
    ("doc", Spec.node ~content:"block+" ~attributes:[ ("version", number ~default:0 ()) ] ());
    ("paragraph", block ~content:"inline*" ());
    ("blockquote", block ~content:"block+" ~defining:true ());
    ("horizontal_rule", block ());
    ( "heading",
      block ~content:"(text | image)*" ~attributes:[ ("level", number ~default:1 ()) ] ~defining:true () );
    ("code_block", block ~content:"text*" ~marks:"" ~code:true ~defining:true ());
    ("text", inline ());
    ("image", inline ~inline:true ~attributes:[ ("src", string); ("alt", optional_string) ] ());
    ("hard_break", inline ~inline:true ~linebreak_replacement:true ());
    ("ordered_list", block ~content:"list_item+" ~attributes:[ ("order", number ~default:1 ()) ] ());
    ("bullet_list", block ~content:"list_item+" ());
    ("list_item", Spec.node ~content:"paragraph block*" ~defining:true ());
    ("table", block ~content:"table_row+" ~isolating:true ());
    ("table_row", Spec.node ~content:"table_cell{2,3}" ());
    ("table_cell", Spec.node ~content:"block+" ~isolating:true ());
  ]

let marks =
  Name_map.of_list
  [
    ("link", Spec.mark ~attributes:[ ("href", string); ("title", optional_string) ] ~inclusive:false ());
    ("em", Spec.mark ~group:"format" ());
    ("strong", Spec.mark ~group:"format" ());
    ("code", Spec.mark ~excludes:"code format" ());
    ("comment", Spec.mark ~attributes:[ ("id", number ()) ] ~excludes:"" ~inclusive:false ());
  ]
