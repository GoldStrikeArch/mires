(* The application of program.mjs: random tiles in a controlled grid. *)
open Model

type tile = { id : string; title : string; text : string; color : string; grid : data_grid option }

(* What the rows report: tile renders, styled items, layout changes and gesture events. *)
type log = { mutable tiles : int; mutable styled : int; mutable changes : int; mutable events : int }

type setup = {
  tiles : tile array;
  layout : layout;
  cols : float;
  width : float;
  compactor : compactor option;
  constraints : grid_constraint array;
  log : log;
  auto_size : bool;
  style : Style.t;
  grid : Grid_layout.grid_config;
  drag : Grid_layout.drag_config;
  resize : Grid_layout.resize_config;
  strategy : Style.strategy;
  on_drag_start : Grid_layout.gesture_handler;
  on_drag : Grid_layout.gesture_handler;
  on_drag_stop : Grid_layout.gesture_handler;
  on_resize_start : Grid_layout.gesture_handler;
  on_resize : Grid_layout.gesture_handler;
  on_resize_stop : Grid_layout.gesture_handler;
}

type 'a update = ('a -> 'a) -> unit

(* The state of the latest render, for the user that the program plays. *)
type app = {
  tiles : tile array;
  layout : layout;
  set_tiles : tile array update;
  set_layout : layout update;
  set_cols : float update;
  set_width : float update;
  set_compactor : compactor option update;
}

type tile_props = { tile : tile; log : log }

let tile =
  React.component (fun { tile = { title; text; _ }; log } ->
      log.tiles <- log.tiles + 1;
      Elements.tile_content ~title ~text)

type props = { setup : setup; app : app option ref }

let component =
  React.component (fun { setup; app } ->
      let ({ log; _ } : setup) = setup in
      let tiles, set_tiles = React.use_state (fun () -> setup.tiles) in
      let layout, set_layout = React.use_state (fun () -> setup.layout) in
      let cols, set_cols = React.use_state (fun () -> setup.cols) in
      let width, set_width = React.use_state (fun () -> setup.width) in
      let compactor, set_compactor = React.use_state (fun () -> setup.compactor) in
      app := Some { tiles; layout; set_tiles; set_layout; set_cols; set_width; set_compactor };
      let grid_config = React.use_memo (fun () -> { setup.grid with cols = Some cols }) React.[| dep setup; dep cols |] in
      let on_layout_change =
        React.use_callback
          (fun next ->
            log.changes <- log.changes + 1;
            set_layout (fun _ -> next))
          [| React.dep log |]
      in
      let children =
        React.use_memo
          (fun () ->
            React.array
              (Array.map
                 (fun ({ id; color; grid; _ } as shown) ->
                   Elements.tile ~key:id ~color ~data_grid:grid (React.jsx tile { tile = shown; log }))
                 tiles))
          React.[| dep tiles; dep log |]
      in
      React.jsx Grid_layout.component
        { width;
          layout;
          grid_config;
          drag_config = setup.drag;
          resize_config = setup.resize;
          strategy = setup.strategy;
          constraints = setup.constraints;
          compactor;
          auto_size = setup.auto_size;
          class_name = "dashboard";
          style = setup.style;
          on_layout_change;
          on_drag_start = setup.on_drag_start;
          on_drag = setup.on_drag;
          on_drag_stop = setup.on_drag_stop;
          on_resize_start = setup.on_resize_start;
          on_resize = setup.on_resize;
          on_resize_stop = setup.on_resize_stop;
          children })

(* An update that takes the ones waiting from passive effects along. *)
type pulse_props = { pulse : int update ref }

let pulse =
  React.component (fun { pulse } ->
      let _, set_count = React.use_state (fun () -> 0) in
      pulse := set_count;
      React.null)
