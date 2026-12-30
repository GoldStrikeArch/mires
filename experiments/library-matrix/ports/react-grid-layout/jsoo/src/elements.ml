(* The host elements of the grid and of the application, and what the grid reads from its children. *)
open Js_of_ocaml
open Model

let any = React.any
let str = React.str
let optional value = any (Js.Optdef.option value)

(* The names that are not empty. *)
let classes names = String.concat " " (List.filter (fun name -> name <> "") names)
let style_of (style : Style.t) = Js.Unsafe.obj (Array.map (fun (name, value) -> (name, str value)) style)

(* The [data-grid] prop is a JS object, as an application would write it. *)
class type js_grid = object
  method x : float Js.readonly_prop
  method y : float Js.readonly_prop
  method w : float Js.readonly_prop
  method h : float Js.readonly_prop
  method minW : float Js.optdef Js.readonly_prop
  method maxW : float Js.optdef Js.readonly_prop
  method minH : float Js.optdef Js.readonly_prop
  method maxH : float Js.optdef Js.readonly_prop
end

let js_grid_of ({ x; y; w; h; min_w; max_w; min_h; max_h } : data_grid) : js_grid Js.t =
  object%js
    val x = x
    val y = y
    val w = w
    val h = h
    val minW = Js.Optdef.option min_w
    val maxW = Js.Optdef.option max_w
    val minH = Js.Optdef.option min_h
    val maxH = Js.Optdef.option max_h
  end

let grid_of_js (grid : js_grid Js.t) : data_grid =
  { x = grid##.x;
    y = grid##.y;
    w = grid##.w;
    h = grid##.h;
    min_w = Js.Optdef.to_option grid##.minW;
    max_w = Js.Optdef.to_option grid##.maxW;
    min_h = Js.Optdef.to_option grid##.minH;
    max_h = Js.Optdef.to_option grid##.maxH }

let key_of (child : React.element) : string option =
  Option.map Js.to_string (Js.Opt.to_option (Js.Unsafe.coerce child)##.key)

let prop (child : React.element) name : 'a option =
  Js.Optdef.to_option (Js.Unsafe.get (Js.Unsafe.coerce child)##.props (Js.string name))

let data_grid_of child = Option.map grid_of_js (prop child "data-grid")
let class_name_of child = Option.fold (prop child "className") ~none:"" ~some:Js.to_string

(* The handlers that an enclosing [Draggable_core] gives its child. *)
class type mouse = object
  method onMouseDown : Page.listener Js.optdef Js.readonly_prop
  method onMouseUp : Page.listener Js.optdef Js.readonly_prop
end

(* A component that can be the child of a [Draggable_core]. *)
let draggable_component (render : 'p -> mouse Js.t -> React.element) : 'p React.component =
  React.component_of_props (fun props -> render props##.value (Js.Unsafe.coerce props))

let with_mouse child ~(on_mouse_down : Page.listener) ~(on_mouse_up : Page.listener) =
  React.clone_element child [| ("onMouseDown", any on_mouse_down); ("onMouseUp", any on_mouse_up) |]

let with_handles child ~class_name (mouse : mouse Js.t) handles =
  let children =
    match prop child "children" with
    | Some content -> Array.append (React.Children.to_array content) handles
    | None -> handles
  in
  React.clone_element child
    [| ("onMouseDown", any mouse##.onMouseDown);
       ("onMouseUp", any mouse##.onMouseUp);
       ("className", str class_name);
       ("children", React.array children) |]

let assign_function = Js.Unsafe.get (Js.Unsafe.get Js.Unsafe.global (Js.string "Object")) (Js.string "assign")

let with_geometry child ~(ref : Page.node_ref) ~class_name ~style =
  let own = optional (prop child "style") in
  let style = Js.Unsafe.fun_call assign_function [| Js.Unsafe.obj [||]; own; style_of style |] in
  React.clone_element child [| ("ref", any ref); ("className", str class_name); ("style", style) |]

let plain_handle ~(ref : Page.node_ref) ~class_name =
  React.tag "span" [| ("className", str class_name); ("ref", any ref) |]

type handle_props = {
  ref : Page.node_ref;
  class_name : string;
  tab_index : int;
  role : string;
  label : string;
  orientation : string option;
  value_min : float;
  value_max : float option;
  value_now : float;
  value_text : string;
  on_key_down : Page.event -> unit;
}

let handle props =
  React.tag "span"
    [| ("ref", any props.ref);
       ("className", str props.class_name);
       ("tabIndex", any props.tab_index);
       ("role", str props.role);
       ("aria-label", str props.label);
       ("aria-orientation", optional (Option.map Js.string props.orientation));
       ("aria-valuemin", any props.value_min);
       ("aria-valuemax", optional props.value_max);
       ("aria-valuenow", any props.value_now);
       ("aria-valuetext", str props.value_text);
       ("onKeyDown", any (Page.listener props.on_key_down)) |]

let grid ~direction ~class_name ~style children =
  let dir = match direction with Rtl -> Some (Js.string "rtl") | Ltr -> None in
  React.tags "div"
    [| ("dir", optional dir);
       ("className", str class_name);
       ("style", style_of style);
       ("children", React.array children) |]

let empty () = React.tag "div" [||]

let tile_content ~title ~text =
  React.fragments
    [| React.tag "h3" [| ("children", React.text title) |]; React.tag "p" [| ("children", React.text text) |] |]

let tile ~key ~color ~data_grid children =
  React.tag_keyed "div"
    [| ("className", str "tile");
       ("style", style_of [| ("backgroundColor", color) |]);
       ("data-grid", optional (Option.map js_grid_of data_grid));
       ("children", children) |]
    key
