(* The DOM as the port sees it. *)
open Js_of_ocaml

type element = Dom_html.element Js.t

type dom_rect = {
  left : float;
  top : float;
  right : float;
  bottom : float;
  width : float;
  height : float;
}

class type js_rect = object
  method left : float Js.readonly_prop
  method top : float Js.readonly_prop
  method right : float Js.readonly_prop
  method bottom : float Js.readonly_prop
  method width : float Js.readonly_prop
  method height : float Js.readonly_prop
end

let rect_of (element : element) =
  let rect : js_rect Js.t = (Js.Unsafe.coerce element)##getBoundingClientRect in
  { left = rect##.left;
    top = rect##.top;
    right = rect##.right;
    bottom = rect##.bottom;
    width = rect##.width;
    height = rect##.height }

let offset_parent (element : element) = Js.Opt.to_option element##.offsetParent

let parent_element (element : element) : element option =
  Js.Opt.to_option (Js.Unsafe.coerce element)##.parentElement

let client_height (element : element) = float_of_int element##.clientHeight
let client_width (element : element) = float_of_int element##.clientWidth
let client_left (element : element) = float_of_int element##.clientLeft
let client_top (element : element) = float_of_int element##.clientTop
let scroll_height (element : element) = float_of_int element##.scrollHeight
let scroll_width (element : element) = float_of_int element##.scrollWidth
let scroll_left (element : element) = Js.to_float element##.scrollLeft
let set_scroll_left (element : element) value = element##.scrollLeft := Js.float value
let scroll_top (element : element) = Js.to_float element##.scrollTop
let set_scroll_top (element : element) value = element##.scrollTop := Js.float value

let matches (element : element) selector =
  Js.to_bool ((Js.Unsafe.coerce element)##matches (Js.string selector))

let document : element = Js.Unsafe.coerce Dom_html.document
let body () : element = (Dom_html.document##.body :> element)
let set_style (element : element) name value = Js.Unsafe.set element##.style (Js.string name) (Js.string value)

type computed_style = { overflow_x : string; overflow_y : string; direction : string }

let computed_style (element : element) =
  let style = Dom_html.window##getComputedStyle element in
  { overflow_x = Js.to_string style##.overflowX;
    overflow_y = Js.to_string style##.overflowY;
    direction = Js.to_string style##.direction }

type frame = Dom_html.animation_frame_request_id

let request_animation_frame (f : unit -> unit) : frame =
  Dom_html.window##requestAnimationFrame (Js.wrap_callback (fun _ -> f ()))

let cancel_animation_frame (frame : frame) = Dom_html.window##cancelAnimationFrame frame

(* A mouse or keyboard event, native or React's own. *)
class type js_event = object
  method target : element Js.readonly_prop
  method currentTarget : element Js.readonly_prop
  method nativeEvent : js_event Js.t Js.optdef Js.readonly_prop
  method _type : Js.js_string Js.t Js.readonly_prop
  method button : int Js.readonly_prop
  method clientX : float Js.readonly_prop
  method clientY : float Js.readonly_prop
  method key : Js.js_string Js.t Js.readonly_prop
  method ctrlKey : bool Js.t Js.readonly_prop
  method metaKey : bool Js.t Js.readonly_prop
  method altKey : bool Js.t Js.readonly_prop
  method defaultPrevented : bool Js.t Js.readonly_prop
  method preventDefault : unit Js.meth
  method stopPropagation : unit Js.meth
end

type event = js_event Js.t

let target (event : event) = event##.target
let current_target (event : event) = event##.currentTarget
let native_event (event : event) = Js.Optdef.to_option event##.nativeEvent
let event_type (event : event) = Js.to_string event##._type
let button (event : event) = event##.button
let client_x (event : event) = event##.clientX
let client_y (event : event) = event##.clientY
let key (event : event) = Js.to_string event##.key
let ctrl_key (event : event) = Js.to_bool event##.ctrlKey
let meta_key (event : event) = Js.to_bool event##.metaKey
let alt_key (event : event) = Js.to_bool event##.altKey
let default_prevented (event : event) = Js.to_bool event##.defaultPrevented
let prevent_default (event : event) = event##preventDefault
let stop_propagation (event : event) = event##stopPropagation

(* What the DOM and React get keeps its identity: a listener is a JS function. *)
type listener = (event -> unit) Js.callback

let listener (f : event -> unit) : listener = Js.wrap_callback f

(* Listens in the capture phase. *)
let listen (element : element) name (listener : listener) : unit =
  (Js.Unsafe.coerce element)##addEventListener (Js.string name) listener Js._true

let unlisten (element : element) name (listener : listener) : unit =
  (Js.Unsafe.coerce element)##removeEventListener (Js.string name) listener Js._true

(* A ref that React sets to an element. *)
type node_ref = element Js.opt React.ref

let create_ref () : node_ref = Js.Unsafe.meth_call React.react "createRef" [||]
let use_node_ref () : node_ref = React.use_ref Js.null
let node_of (ref : node_ref) = Js.Opt.to_option (React.current ref)

(* What the driver needs. *)
let create_element name : element = Dom_html.document##createElement (Js.string name)
let append_child (parent : element) (child : element) = Dom.appendChild parent child
let remove (element : element) : unit = (Js.Unsafe.coerce element)##remove

class type js_nodes = object
  method length : int Js.readonly_prop
end

type nodes = js_nodes Js.t

let query_all (element : element) selector : nodes = Js.Unsafe.coerce (element##querySelectorAll (Js.string selector))
let count (nodes : nodes) = nodes##.length
let nth (nodes : nodes) (i : int) : element = Js.Unsafe.get nodes i
let inner_html (element : element) : Text.t = element##.innerHTML
let children (element : element) : nodes = (Js.Unsafe.coerce element)##.children
let first_element_child (element : element) : element = (Js.Unsafe.coerce element)##.firstElementChild
let last_element_child (element : element) : element = (Js.Unsafe.coerce element)##.lastElementChild
let css_text (element : element) : Text.t = element##.style##.cssText
let set_css_text (element : element) css = element##.style##.cssText := Js.string css
let style_height (element : element) : Text.t = element##.style##.height
let dispatch (element : element) event : unit = (Js.Unsafe.coerce element)##dispatchEvent event

let new_event constructor name init : event =
  Js.Unsafe.new_obj constructor [| Js.Unsafe.inject (Js.string name); Js.Unsafe.inject init |]

let send_mouse element name (x : float) (y : float) =
  let init =
    object%js
      val bubbles = Js._true
      val cancelable = Js._true
      val button = 0
      val clientX = x
      val clientY = y
    end
  in
  dispatch element (new_event Js.Unsafe.global##._MouseEvent name init)

let send_key element key =
  let init =
    object%js
      val bubbles = Js._true
      val cancelable = Js._true
      val key = Js.string key
    end
  in
  dispatch element (new_event Js.Unsafe.global##._KeyboardEvent "keydown" init)
