(* Inline styles, by property name, and the package's position strategies. *)
open Model

type t = (string * string) array
type kind = Transform | Absolute

type strategy = {
  kind : kind;
  scale : float;
  calc_style : rect -> t;
  calc_drag_position : (client:point -> offset:point -> point) option;
}

let pixels value = Num.text value ^ "px"

let transform_style ({ left; top; width; height } : rect) =
  let translate = "translate(" ^ pixels left ^ "," ^ pixels top ^ ")" in
  [| ("transform", translate);
     ("WebkitTransform", translate);
     ("MozTransform", translate);
     ("msTransform", translate);
     ("OTransform", translate);
     ("width", pixels width);
     ("height", pixels height);
     ("position", "absolute") |]

let top_left_style ({ left; top; width; height } : rect) =
  [| ("top", pixels top);
     ("left", pixels left);
     ("width", pixels width);
     ("height", pixels height);
     ("position", "absolute") |]

let transform = { kind = Transform; scale = 1.; calc_style = transform_style; calc_drag_position = None }
let absolute = { transform with kind = Absolute; calc_style = top_left_style }

let scaled scale =
  let calc_drag_position ~(client : point) ~(offset : point) : point =
    { left = (client.left -. offset.left) /. scale; top = (client.top -. offset.top) /. scale }
  in
  { transform with scale; calc_drag_position = Some calc_drag_position }

(* Writes a style to the element outside React, and clears the properties an earlier one set. *)
let paint node style tracked =
  Table.Names.iter
    (fun key () -> if not (Array.exists (fun (name, _) -> String.equal name key) style) then Page.set_style node key "")
    tracked;
  Array.iter
    (fun (key, value) ->
      Table.Names.replace tracked key ();
      Page.set_style node key value)
    style
