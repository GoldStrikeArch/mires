(* The DOM as the port sees it. *)
type element

type dom_rect = {
  left : float;
  top : float;
  right : float;
  bottom : float;
  width : float;
  height : float;
}

external rect_of : element -> dom_rect = "getBoundingClientRect" [@@mel.send]
external offset_parent : element -> element option = "offsetParent" [@@mel.get] [@@mel.return null_to_opt]
external parent_element : element -> element option = "parentElement" [@@mel.get] [@@mel.return null_to_opt]
external client_height : element -> float = "clientHeight" [@@mel.get]
external client_width : element -> float = "clientWidth" [@@mel.get]
external client_left : element -> float = "clientLeft" [@@mel.get]
external client_top : element -> float = "clientTop" [@@mel.get]
external scroll_height : element -> float = "scrollHeight" [@@mel.get]
external scroll_width : element -> float = "scrollWidth" [@@mel.get]
external scroll_left : element -> float = "scrollLeft" [@@mel.get]
external set_scroll_left : element -> float -> unit = "scrollLeft" [@@mel.set]
external scroll_top : element -> float = "scrollTop" [@@mel.get]
external set_scroll_top : element -> float -> unit = "scrollTop" [@@mel.set]
external matches : element -> string -> bool = "matches" [@@mel.send]
external style : element -> string Js.Dict.t = "style" [@@mel.get]
external document : element = "document"
external body : element = "body" [@@mel.scope "document"]
let body () = body

let set_style element name value = Js.Dict.set (style element) name value

type computed_style = { overflow_x : string; [@mel.as "overflowX"] overflow_y : string; [@mel.as "overflowY"] direction : string }

external computed_style : element -> computed_style = "getComputedStyle"

type frame

external request_animation_frame : (unit -> unit) -> frame = "requestAnimationFrame"
external cancel_animation_frame : frame -> unit = "cancelAnimationFrame"

(* A mouse or keyboard event, native or React's own. *)
type event
type listener = event -> unit

external target : event -> element = "target" [@@mel.get]
external current_target : event -> element = "currentTarget" [@@mel.get]
external native_event : event -> event option = "nativeEvent" [@@mel.get] [@@mel.return undefined_to_opt]
external event_type : event -> string = "type" [@@mel.get]
external button : event -> int = "button" [@@mel.get]
external client_x : event -> float = "clientX" [@@mel.get]
external client_y : event -> float = "clientY" [@@mel.get]
external key : event -> string = "key" [@@mel.get]
external ctrl_key : event -> bool = "ctrlKey" [@@mel.get]
external meta_key : event -> bool = "metaKey" [@@mel.get]
external alt_key : event -> bool = "altKey" [@@mel.get]
external default_prevented : event -> bool = "defaultPrevented" [@@mel.get]
external prevent_default : event -> unit = "preventDefault" [@@mel.send]
external stop_propagation : event -> unit = "stopPropagation" [@@mel.send]
external add_listener : element -> string -> listener -> bool -> unit = "addEventListener" [@@mel.send]
external remove_listener : element -> string -> listener -> bool -> unit = "removeEventListener" [@@mel.send]

let listener (f : event -> unit) : listener = f

(* Listens in the capture phase. *)
let listen element name listener = add_listener element name listener true
let unlisten element name listener = remove_listener element name listener true

(* A ref that React sets to an element. *)
type node_ref = element Js.nullable React.ref

external create_ref : unit -> node_ref = "createRef" [@@mel.module "react"]

let use_node_ref () : node_ref = React.use_ref Js.Nullable.null
let node_of (ref : node_ref) = Js.Nullable.toOption (React.current ref)

(* What the driver needs. *)
external create_element : string -> element = "createElement" [@@mel.scope "document"]
external append_child : element -> element -> unit = "appendChild" [@@mel.send]
external remove : element -> unit = "remove" [@@mel.send]
type nodes

external query_all : element -> string -> nodes = "querySelectorAll" [@@mel.send]
external count : nodes -> int = "length" [@@mel.get]
external nth : nodes -> int -> element = "" [@@mel.get_index]
external inner_html : element -> Text.t = "innerHTML" [@@mel.get]
external children : element -> nodes = "children" [@@mel.get]
external first_element_child : element -> element = "firstElementChild" [@@mel.get]
external last_element_child : element -> element = "lastElementChild" [@@mel.get]
external css_text : element -> Text.t = "cssText" [@@mel.get] [@@mel.scope "style"]
external set_css_text : element -> string -> unit = "cssText" [@@mel.set] [@@mel.scope "style"]
external style_height : element -> Text.t = "height" [@@mel.get] [@@mel.scope "style"]
external mouse_event : string -> 'init Js.t -> event = "MouseEvent" [@@mel.new]
external keyboard_event : string -> 'init Js.t -> event = "KeyboardEvent" [@@mel.new]
external dispatch : element -> event -> bool = "dispatchEvent" [@@mel.send]

let send_mouse element name x y =
  let init = [%mel.obj { bubbles = true; cancelable = true; button = 0; clientX = x; clientY = y }] in
  ignore (dispatch element (mouse_event name init))

let send_key element key =
  ignore (dispatch element (keyboard_event "keydown" [%mel.obj { bubbles = true; cancelable = true; key }]))
