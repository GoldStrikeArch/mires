(* The host elements of the grid and of the application, and what the grid reads from its children. *)
open Model

(* The names that are not empty. *)
let classes names = String.concat " " (List.filter (fun name -> name <> "") names)
let dict_of (style : Style.t) = Js.Dict.fromArray style

type child_props = {
  data_grid : data_grid option; [@mel.as "data-grid"]
  class_name : string option; [@mel.as "className"]
  style : string Js.Dict.t option;
  children : React.element option;
}

external key_of : React.element -> string option = "key" [@@mel.get] [@@mel.return null_to_opt]
external props_of : React.element -> child_props = "props" [@@mel.get]

let data_grid_of child = (props_of child).data_grid
let class_name_of child = Option.value (props_of child).class_name ~default:""

(* The handlers that an enclosing [Draggable_core] gives its child. *)
type mouse = {
  on_mouse_down : Page.listener option; [@mel.as "onMouseDown"]
  on_mouse_up : Page.listener option; [@mel.as "onMouseUp"]
}

external mouse_of_props : 'p -> mouse = "%identity"

(* A component that can be the child of a [Draggable_core]. *)
let draggable_component render = React.component (fun props -> render props (mouse_of_props props))

let with_mouse child ~on_mouse_down ~on_mouse_up =
  React.clone_element child [%mel.obj { onMouseDown = on_mouse_down; onMouseUp = on_mouse_up }]

let with_handles child ~class_name { on_mouse_down; on_mouse_up } handles =
  let children =
    match (props_of child).children with
    | Some content -> Array.append (React.Children.to_array content) handles
    | None -> handles
  in
  React.clone_element child
    [%mel.obj { onMouseDown = on_mouse_down; onMouseUp = on_mouse_up; className = class_name; children }]

let with_geometry child ~(ref : Page.node_ref) ~class_name ~style =
  let own = Option.fold (props_of child).style ~none:[||] ~some:Js.Dict.entries in
  React.clone_element child [%mel.obj { ref; className = class_name; style = dict_of (Array.append own style) }]

let plain_handle ~(ref : Page.node_ref) ~class_name = React.tag "span" [%mel.obj { className = class_name; ref }]

type handle_props = {
  ref : Page.node_ref;
  class_name : string; [@mel.as "className"]
  tab_index : int; [@mel.as "tabIndex"]
  role : string;
  label : string; [@mel.as "aria-label"]
  orientation : string option; [@mel.as "aria-orientation"]
  value_min : float; [@mel.as "aria-valuemin"]
  value_max : float option; [@mel.as "aria-valuemax"]
  value_now : float; [@mel.as "aria-valuenow"]
  value_text : string; [@mel.as "aria-valuetext"]
  on_key_down : Page.event -> unit; [@mel.as "onKeyDown"]
}

external handle : (_[@mel.as "span"]) -> handle_props -> React.element = "jsx" [@@mel.module "react/jsx-runtime"]

let grid ~direction ~class_name ~style children =
  let dir = match direction with Rtl -> Some "rtl" | Ltr -> None in
  React.tags "div" [%mel.obj { dir; className = class_name; style = dict_of style; children }]

let empty () = React.tag "div" (Js.Obj.empty ())

let tile_content ~title ~text =
  React.fragments
    [| React.tag "h3" [%mel.obj { children = React.text title }]; React.tag "p" [%mel.obj { children = React.text text }] |]

type tile_props = {
  class_name : string; [@mel.as "className"]
  style : string Js.Dict.t;
  data_grid : data_grid option; [@mel.as "data-grid"]
  children : React.element;
}

external tile_box : (_[@mel.as "div"]) -> tile_props -> string -> React.element = "jsx"
[@@mel.module "react/jsx-runtime"]

let tile ~key ~color ~data_grid children =
  tile_box { class_name = "tile"; style = dict_of [| ("backgroundColor", color) |]; data_grid; children } key
