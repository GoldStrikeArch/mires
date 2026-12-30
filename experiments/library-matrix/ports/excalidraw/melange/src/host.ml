(* The Melange side of the boundary. *)

type input =
  < seed : int
  ; shapes : int
  ; steps : int
  ; spread : float
  ; marquee : float
  ; moves : int
  ; prefix : string
  ; weights : int array
  ; detail : bool >
  Js.t

let read (input : input) : Input.t =
  {
    seed = input##seed;
    shapes = input##shapes;
    steps = input##steps;
    spread = input##spread;
    marquee = input##marquee;
    moves = input##moves;
    prefix = input##prefix;
    weights = input##weights;
    detail = input##detail;
  }

let write_element (element : Element.t) =
  [%mel.obj
    {
      id = element.id;
      _type = Element.kind_name element.kind;
      x = element.x;
      y = element.y;
      width = element.width;
      height = element.height;
      angle = element.angle;
      strokeColor = element.stroke_color;
      backgroundColor = element.background_color;
      fillStyle = element.fill_style;
      strokeWidth = element.stroke_width;
      strokeStyle = Element.stroke_style_name element.stroke_style;
      roughness = element.roughness;
      opacity = element.opacity;
      groupIds = element.group_ids;
      index = Option.value element.index ~default:"";
      seed = element.seed;
      version = element.version;
      versionNonce = element.version_nonce;
      roundness = Element.roundness_code element.roundness;
      isDeleted = element.is_deleted;
      points = Array.map (fun { Point.x; y } -> (x, y)) element.points;
    }]

let write ({ counts; hashes; hash; visible; bounds; history; detail } : Program.output) =
  let { Box.min_x; min_y; max_x; max_y } = bounds in
  let output =
    [%mel.obj { counts; hashes; hash; visible; bounds = (min_x, min_y, max_x, max_y); history }]
  in
  match detail with
  | None -> Js.Obj.empty () |> Fun.flip Js.Obj.assign output
  | Some { elements; selection } ->
      Js.Obj.assign output [%mel.obj { elements = Array.map write_element elements; selection }]
