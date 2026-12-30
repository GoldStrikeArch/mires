(* The js_of_ocaml side of the boundary. *)

open Js_of_ocaml

class type input = object
  method seed : int Js.readonly_prop
  method shapes : int Js.readonly_prop
  method steps : int Js.readonly_prop
  method spread : Js.number_t Js.readonly_prop
  method marquee : Js.number_t Js.readonly_prop
  method moves : int Js.readonly_prop
  method prefix : Js.js_string Js.t Js.readonly_prop
  method weights : int Js.js_array Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let read (input : input Js.t) : Input.t =
  {
    seed = input##.seed;
    shapes = input##.shapes;
    steps = input##.steps;
    spread = Js.to_float input##.spread;
    marquee = Js.to_float input##.marquee;
    moves = input##.moves;
    prefix = Js.to_string input##.prefix;
    weights = Js.to_array input##.weights;
    detail = Js.to_bool input##.detail;
  }

let numbers values = Js.array (Array.map Js.float values)
(* Js.string decodes a leading U+FEFF as a BOM. Keep it inside the decoded text. *)
let js_string text =
  if String.starts_with ~prefix:"\u{FEFF}" text then (Js.string (" " ^ text))##substring_toEnd 1
  else Js.string text

let strings values = Js.array (Array.map js_string values)

let write_element (element : Element.t) =
  object%js
    val id = js_string element.id
    val _type = Js.string (Element.kind_name element.kind)
    val x = Js.float element.x
    val y = Js.float element.y
    val width = Js.float element.width
    val height = Js.float element.height
    val angle = Js.float element.angle
    val strokeColor = Js.string element.stroke_color
    val backgroundColor = Js.string element.background_color
    val fillStyle = Js.string element.fill_style
    val strokeWidth = element.stroke_width
    val strokeStyle = Js.string (Element.stroke_style_name element.stroke_style)
    val roughness = element.roughness
    val opacity = element.opacity
    val groupIds = strings element.group_ids
    val index = Js.string (Option.value element.index ~default:"")
    val seed = element.seed
    val version = element.version
    val versionNonce = element.version_nonce
    val roundness = Element.roundness_code element.roundness
    val isDeleted = Js.bool element.is_deleted
    val points = Js.array (Array.map (fun { Point.x; y } -> numbers [| x; y |]) element.points)
  end

let write ({ counts; hashes; hash; visible; bounds; history; detail } : Program.output) =
  let { Box.min_x; min_y; max_x; max_y } = bounds in
  let undo, redo = history in
  let field name value = (name, Js.Unsafe.inject value) in
  let fields =
    [
      field "counts" (Js.array counts);
      field "hashes" (Js.array hashes);
      field "hash" hash;
      field "visible" visible;
      field "bounds" (numbers [| min_x; min_y; max_x; max_y |]);
      field "history" (Js.array [| undo; redo |]);
    ]
  in
  let details =
    match detail with
    | None -> []
    | Some { elements; selection } ->
        [
          field "elements" (Js.array (Array.map write_element elements));
          field "selection" (strings selection);
        ]
  in
  Js.Unsafe.obj (Array.of_list (fields @ details))
