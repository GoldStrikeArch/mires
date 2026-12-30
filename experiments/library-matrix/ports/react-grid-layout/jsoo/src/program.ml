(* The user of program.mjs: random drags, resizes and edits through DOM events. *)
open Model
open Dashboard
open Random

type input = {
  seed : int;
  salt : int;
  tiles : int;
  columns : int array;
  width : int;
  row_height : float;
  margin : float * float;
  padding : (float * float) option;
  height : int option;
  compactors : string array;
  constraints : string;
  step : float;
  strategy : string;
  rtl : bool;
  bounded : bool;
  scroll : bool;
  handles : int;
  statics : int;
  variety : int;
  wild : bool;
  fractions : bool;
  prefix : string;
  ticks : int;
  reach : int;
  steps : int;
  script : string array;
  stride : int;
  detail : bool;
}

type row = { op : string; tiles : int; items : int; children : int; height : Text.t; log : log; hash : int }
type output = Row of row | Html of Text.t | Error of string

let keys = [| "ArrowRight"; "ArrowLeft"; "ArrowDown"; "ArrowUp" |]
let all_handles = [| SE; SW; NE; NW; S; N; E; W |]

(* Grid units are whole numbers or quarters. *)
let hash_cell hash x y w h =
  List.fold_left (fun hash value -> mix hash (int_of_float (value *. 4.))) hash [ x; y; w; h ]

let hash_item hash (item : layout_item option) =
  match item with Some { x; y; w; h; _ } -> hash_cell hash x y w h | None -> mix hash (-1)

let hash_placeholder hash (placeholder : placeholder option) =
  match placeholder with Some { x; y; w; h; _ } -> hash_cell hash x y w h | None -> mix hash (-1)

let hash_layout hash (layout : layout) =
  Array.fold_left
    (fun hash (item : layout_item) ->
      let hash = hash_item (hash_string hash (Text.of_string item.i)) (Some item) in
      mix hash ((if item.static then 2 else 0) + if item.moved then 1 else 0))
    hash layout

let make_compactor name =
  let make = Compaction.compactor_for in
  let compact_type = function "vertical" -> Vertical | "horizontal" -> Horizontal | _ -> Free in
  match String.split_on_char '-' name with
  | [ "default" ] -> None
  | [ kind; "overlap" ] -> Some (make (compact_type kind) ~allow_overlap:true)
  | [ kind; "fixed" ] -> Some (make (compact_type kind) ~prevent_collision:true)
  | kind :: _ -> Some (make (compact_type kind))
  | [] -> None

let make_constraints name step =
  let open Constraints in
  match name with
  | "snap" -> Array.append default [| snap_to_grid step 1. |]
  | "aspect" -> [| grid_bounds; min_max_size; aspect_ratio (4. /. 3.) |]
  | "container" -> [| container_bounds; min_max_size |]
  | _ -> default

(* Counts how often an item is styled: once per item render and once per painted pointer move. *)
let counting_strategy name (log : log) : Style.strategy =
  let base =
    match name with "absolute" -> Style.absolute | "scaled" -> Style.scaled 0.5 | _ -> Style.transform
  in
  { base with
    calc_style =
      (fun rect ->
        log.styled <- log.styled + 1;
        base.calc_style rect) }

type gesture = Drag_start | Drag | Drag_stop | Resize_start | Resize | Resize_stop

let gesture_code = function
  | Drag_start -> 1
  | Drag -> 2
  | Drag_stop -> 3
  | Resize_start -> 4
  | Resize -> 5
  | Resize_stop -> 6

let below random n = int_of_float (Float.floor (random () *. float_of_int n))

(* The random tiles and their geometry. *)
module Generator = struct
  let vary pick (item : layout_item) =
    match pick 8 with
    | 0 -> { item with min_w = Some 2.; max_w = Some 5. }
    | 1 -> { item with min_h = Some 2.; max_h = Some 4. }
    | 2 -> { item with is_draggable = Some false }
    | 3 -> { item with is_resizable = Some false }
    | 4 -> { item with resize_handles = Some [| E; SW |] }
    | 5 -> { item with constraints = Some [| Constraints.snap_to_grid 2. 1. |] }
    | 6 -> { item with is_bounded = Some false }
    | _ -> { item with static = true; is_draggable = Some true }

  let distort pick cols (item : layout_item) =
    match pick 8 with
    | 0 -> { item with x = -3. }
    | 1 -> { item with w = float_of_int (cols + 4) }
    | 2 -> { item with y = infinity }
    | 3 -> { item with h = 0. }
    | 4 -> { item with x = nan; w = neg_infinity }
    | 5 -> { item with min_w = Some 6.; max_w = Some 3. }
    | 6 -> { item with y = -2.; max_h = Some 0. }
    | _ -> item

  let item input pick i cols rows =
    let float n = float_of_int (pick n) in
    let w = Int.min cols (1 + pick 4) in
    let x = float (cols - w + 1) in
    let y = float rows in
    let h = 1. +. float 3 in
    let static = pick 100 < input.statics in
    let item = { (new_item i ~x ~y ~w:(float_of_int w) ~h) with static } in
    let item = if pick 100 < input.variety then vary pick item else item in
    let item = if input.wild then distort pick cols item else item in
    if input.fractions then begin
      item.x <- item.x +. (float 4 /. 4.);
      item.y <- item.y +. (float 4 /. 4.);
      item.h <- item.h +. (float 4 /. 4.)
    end;
    item

  let tile input pick n =
    let title = Text.titles.(pick (Array.length Text.titles)) ^ " " ^ string_of_int n in
    let text = "Value " ^ string_of_int (pick 1000) in
    let red = string_of_int (pick 256) in
    let green = string_of_int (pick 256) in
    let blue = string_of_int (pick 256) in
    { id = input.prefix ^ string_of_int n;
      title;
      text;
      color = "rgb(" ^ red ^ ", " ^ green ^ ", " ^ blue ^ ")";
      grid = None }

  (* About as many rows as a full grid of these tiles has. *)
  let rows_for count cols = 1 + (count * 5 / cols)

  let layout input pick (tiles : tile array) cols =
    Array.map (fun tile -> item input pick tile.id cols (rows_for (Array.length tiles) cols)) tiles
end

let make_setup input constraints tiles layout log listen =
  let px value = string_of_int value ^ "px" in
  { tiles;
    layout;
    cols = float_of_int input.columns.(0);
    width = float_of_int input.width;
    compactor = make_compactor input.compactors.(0);
    constraints;
    log;
    auto_size = Option.is_none input.height;
    style =
      (match input.height with
      | None -> [| ("position", "relative") |]
      | Some height -> [| ("position", "relative"); ("height", px height) |]);
    grid =
      Grid_layout.grid_config ~row_height:input.row_height ~margin:input.margin ?container_padding:input.padding
        ~direction:(if input.rtl then Rtl else Ltr)
        ();
    drag = Grid_layout.drag_config ~bounded:input.bounded ();
    resize = Grid_layout.resize_config ~handles:(Array.sub all_handles 0 input.handles) ();
    strategy = counting_strategy input.strategy log;
    on_drag_start = listen Drag_start;
    on_drag = listen Drag;
    on_drag_stop = listen Drag_stop;
    on_resize_start = listen Resize_start;
    on_resize = listen Resize;
    on_resize_stop = listen Resize_stop }

let host_css input =
  "position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: "
  ^ (if input.scroll then "auto" else "visible")
  ^ if input.strategy = "scaled" then "; transform: scale(0.5); transform-origin: 0px 0px" else ""

let play input constraints =
  let random = mulberry32 input.seed in
  let int = below random in
  let content = mulberry32 (input.seed + input.salt) in
  let pick = below content in
  let make_tile = Generator.tile input pick in
  let make_item = Generator.item input pick in
  let next_tile = ref input.tiles in
  let cols = ref input.columns.(0) in
  let mode = ref 0 in
  let hash = ref 0 in
  let log : log = { tiles = 0; styled = 0; changes = 0; events = 0 } in
  let listen kind layout before after placeholder _ =
    log.events <- log.events + 1;
    let start = mix (mix !hash (gesture_code kind)) (Array.length layout) in
    hash := hash_placeholder (hash_item (hash_item start before) after) placeholder
  in
  let tiles = Array.init input.tiles make_tile in
  let layout = Generator.layout input pick tiles !cols in
  let setup = make_setup input constraints tiles layout log listen in

  let app = ref None in
  let pulse = ref (fun _ -> ()) in
  let host = Page.create_element "div" in
  Page.set_css_text host (host_css input);
  Page.append_child (Page.body ()) host;
  let root = React.create_root host in
  let settle () =
    for _ = 1 to 2 do
      React.flush_sync (fun () -> !pulse (fun n -> n + 1))
    done
  in
  let mouse target name x y = React.flush_sync (fun () -> Page.send_mouse target name x y) in
  let finish () =
    React.flush_sync (fun () -> React.unmount root);
    Page.remove host
  in
  let session () =
    React.flush_sync (fun () ->
        React.render root
          (React.fragments
             [| React.jsx Dashboard.component { setup; app }; React.jsx Dashboard.pulse { pulse } |]));
    settle ();
    let grid = Page.first_element_child host in

    (* Presses at a point of [target], moves the pointer in one general direction and releases it. *)
    let gesture tile target across down =
      let rect = Page.rect_of target in
      let x = ref (Num.round (rect.left +. (rect.width *. across))) in
      let y = ref (Num.round (rect.top +. (rect.height *. down))) in
      let vx = int ((2 * input.reach) + 1) - input.reach in
      let vy = int ((2 * input.reach) + 1) - input.reach in
      mouse target "mousedown" !x !y;
      for _ = 1 to input.ticks do
        x := !x +. float_of_int (vx + int 9 - 4);
        y := !y +. float_of_int (vy + int 9 - 4);
        mouse target "mousemove" !x !y;
        hash :=
          hash_string (hash_string !hash (Page.css_text tile)) (Page.css_text (Page.last_element_child grid))
      done;
      mouse target "mouseup" !x !y
    in
    let random_tile () =
      let tiles = Page.children grid in
      Page.nth tiles (int (Page.count tiles))
    in
    let random_handle tile =
      let handles = Page.query_all tile ".react-resizable-handle" in
      if Page.count handles = 0 then None else Some (Page.nth handles (int (Page.count handles)))
    in

    let out = Vec.create () in
    let look op =
      let { tiles; layout; _ } = Option.get !app in
      hash := hash_layout !hash layout;
      let items = Page.children grid in
      let children = Page.count items in
      let rec hash_styles n =
        if n < children then begin
          hash := hash_string !hash (Page.css_text (Page.nth items n));
          hash_styles (n + input.stride)
        end
      in
      hash_styles 0;
      Vec.push out
        (Row
           { op;
             tiles = Array.length tiles;
             items = Array.length layout;
             children;
             height = Page.style_height grid;
             log = { log with tiles = log.tiles };
             hash = !hash });
      if input.detail then Vec.push out (Html (Page.inner_html host))
    in
    let edit change =
      React.flush_sync change;
      settle ()
    in
    let step op =
      let { tiles; layout; set_tiles; set_layout; set_cols; set_width; set_compactor } = Option.get !app in
      let count = Array.length tiles in
      match op with
      | "drag" when count > 0 ->
        let tile = random_tile () in
        let across = random () in
        let down = random () in
        gesture tile (Page.first_element_child tile) across down;
        settle ()
      | "resize" when count > 0 ->
        let tile = random_tile () in
        Option.iter
          (fun handle ->
            gesture tile handle 0.5 0.5;
            settle ())
          (random_handle tile)
      | "key" when count > 0 ->
        Option.iter
          (fun handle ->
            let key = keys.(int (Array.length keys)) in
            edit (fun () -> Page.send_key handle key))
          (random_handle (random_tile ()))
      | "add" ->
        let tile = make_tile !next_tile in
        incr next_tile;
        let kind = int 3 in
        let grid =
          if kind = 1 then
            let { x; y; w; h; _ } = make_item tile.id !cols (Generator.rows_for count !cols) in
            Some { x; y; w; h; min_w = Some 1.; max_w = Some 6.; min_h = None; max_h = Some 4. }
          else None
        in
        let tile = { tile with grid } in
        edit (fun () ->
            set_tiles (fun current -> Array.append current [| tile |]);
            if kind = 2 then
              set_layout (fun current ->
                  let item = { (make_item tile.id !cols 1) with x = 0.; y = infinity } in
                  Array.append current [| item |]))
      | "remove" when count > 0 ->
        let { id; _ } = tiles.(int count) in
        edit (fun () -> set_tiles (Vec.filter (fun tile -> not (String.equal tile.id id))))
      | "rename" when count > 0 ->
        let { id; _ } = tiles.(int count) in
        let text = "Value " ^ string_of_int (pick 1000) in
        edit (fun () ->
            set_tiles (Array.map (fun tile -> if String.equal tile.id id then { tile with text } else tile)))
      | "static" when Array.length layout > 0 ->
        let { i; _ } : layout_item = layout.(int (Array.length layout)) in
        edit (fun () ->
            set_layout
              (Array.map (fun (item : layout_item) ->
                   if String.equal item.i i then { item with static = not item.static } else item)))
      | "load" ->
        edit (fun () ->
            let layout = Generator.layout input pick tiles !cols in
            set_layout (fun _ -> layout))
      | "cols" ->
        cols := input.columns.(int (Array.length input.columns));
        let next = float_of_int !cols in
        edit (fun () -> set_cols (fun _ -> next))
      | "width" ->
        let next = float_of_int (input.width - (40 * int 6)) in
        edit (fun () -> set_width (fun _ -> next))
      | "compactor" ->
        mode := (!mode + 1) mod Array.length input.compactors;
        let next = make_compactor input.compactors.(!mode) in
        edit (fun () -> set_compactor (fun _ -> next))
      | _ -> ()
    in

    look "mount";
    for n = 0 to input.steps - 1 do
      let op = input.script.(n mod Array.length input.script) in
      step op;
      look op
    done;
    Vec.to_array out
  in
  (* Not [Fun.protect]: it needs a backtrace primitive that Melange does not provide. *)
  match session () with
  | out ->
    finish ();
    out
  | exception failure ->
    finish ();
    raise failure

let run input =
  match make_constraints input.constraints input.step with
  | constraints -> play input constraints
  | exception Invalid_argument message -> [| Error message |]
