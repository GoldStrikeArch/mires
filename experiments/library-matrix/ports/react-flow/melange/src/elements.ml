(* The props of the host elements, in the reference's attribute order. *)

type node_ref = Dom.node Js.nullable React.ref

type handle_props = {
  data_handle_id : string Js.null; [@mel.as "data-handleid"]
  data_node_id : string; [@mel.as "data-nodeid"]
  data_handle_position : string; [@mel.as "data-handlepos"]
  data_id : string; [@mel.as "data-id"]
  class_name : string; [@mel.as "className"]
}

type node_style = {
  z_index : float; [@mel.as "zIndex"]
  transform : string;
  pointer_events : string; [@mel.as "pointerEvents"]
  visibility : string;
  width : float option;
  height : float option;
}

type node_props = {
  class_name : string; [@mel.as "className"]
  ref : node_ref;
  style : node_style;
  data_id : string; [@mel.as "data-id"]
  data_test_id : string; [@mel.as "data-testid"]
  on_click : React.callback; [@mel.as "onClick"]
  tab_index : int option; [@mel.as "tabIndex"]
  role : string option;
  aria_role_description : string; [@mel.as "aria-roledescription"]
  aria_described_by : string; [@mel.as "aria-describedby"]
  children : React.element;
}

type edge_style = { z_index : float [@mel.as "zIndex"] }
type svg_props = { style : edge_style; children : React.element }

type edge_props = {
  class_name : string; [@mel.as "className"]
  on_click : React.callback; [@mel.as "onClick"]
  tab_index : int option; [@mel.as "tabIndex"]
  role : string;
  aria_role_description : string; [@mel.as "aria-roledescription"]
  data_id : string; [@mel.as "data-id"]
  data_test_id : string; [@mel.as "data-testid"]
  aria_label : string; [@mel.as "aria-label"]
  aria_described_by : string option; [@mel.as "aria-describedby"]
  ref : node_ref;
  children : React.element;
}

type path_props = { d : string; fill : string; class_name : string [@mel.as "className"] }

type interaction_props = {
  d : string;
  fill : string;
  stroke_opacity : int; [@mel.as "strokeOpacity"]
  stroke_width : float; [@mel.as "strokeWidth"]
  class_name : string; [@mel.as "className"]
}

type layer_style = { position : string; width : string; height : string; top : int; left : int }

type node_layer_props = {
  class_name : string; [@mel.as "className"]
  style : layer_style;
  children : React.element;
}

type edge_layer_props = { class_name : string; [@mel.as "className"] children : React.element }
type viewport_style = { transform : string }

type viewport_props = {
  ref : node_ref;
  class_name : string; [@mel.as "className"]
  style : viewport_style;
  children : React.element;
}

let handle (props : handle_props) = React.tag "div" props
let node (props : node_props) = React.tag "div" props
let svg (props : svg_props) = React.tag "svg" props
let edge (props : edge_props) = React.tag "g" props
let path (props : path_props) = React.tag "path" props
let interaction (props : interaction_props) = React.tag "path" props
let node_layer (props : node_layer_props) = React.tag "div" props
let edge_layer (props : edge_layer_props) = React.tag "div" props
let viewport (props : viewport_props) = React.tag "div" props

(* The names that are not empty. *)
let classes names = Js.Array.join ~sep:" " (Js.Array.filter ~f:(fun name -> name <> "") names)
