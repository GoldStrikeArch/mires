(* The DOM as the port sees it. *)
type element
type event

external body : element = "body" [@@mel.scope "document"]
external create_element : string -> element = "createElement" [@@mel.scope "document"]
external active : element Js.nullable = "activeElement" [@@mel.scope "document"]

external element_by_id : string -> element option = "getElementById"
[@@mel.scope "document"] [@@mel.return null_to_opt]

let body () = body
let active_element () = Js.Nullable.toOption active

external append_child : element -> element -> unit = "appendChild" [@@mel.send]
external remove : element -> unit = "remove" [@@mel.send]
external query : element -> string -> element option = "querySelector" [@@mel.send] [@@mel.return null_to_opt]

type nodes

external nodes : element -> string -> nodes = "querySelectorAll" [@@mel.send]
external array_of_nodes : nodes -> element array = "from" [@@mel.scope "Array"]

let query_all element selector = array_of_nodes (nodes element selector)

external closest : element -> string -> element option = "closest" [@@mel.send] [@@mel.return null_to_opt]
external matches : element -> string -> bool = "matches" [@@mel.send]
external parent_element : element -> element option = "parentElement" [@@mel.get] [@@mel.return null_to_opt]
external first_child : element -> element option = "firstChild" [@@mel.get] [@@mel.return null_to_opt]
external next_sibling : element -> element option = "nextElementSibling" [@@mel.get] [@@mel.return null_to_opt]

external previous_sibling : element -> element option = "previousElementSibling"
[@@mel.get] [@@mel.return null_to_opt]

external attribute : element -> string -> string option = "getAttribute" [@@mel.send] [@@mel.return null_to_opt]
external set_attribute : element -> string -> string -> unit = "setAttribute" [@@mel.send]
external has_attribute : element -> string -> bool = "hasAttribute" [@@mel.send]
external id : element -> string = "id" [@@mel.get]
external hidden : element -> bool = "hidden" [@@mel.get]
external text_content : element -> string = "textContent" [@@mel.get]
external inner_html : element -> string = "innerHTML" [@@mel.get]
external offset_height : element -> int = "offsetHeight" [@@mel.get]
external scroll_top : element -> float = "scrollTop" [@@mel.get]
external set_css_text : element -> string -> unit = "cssText" [@@mel.set] [@@mel.scope "style"]
external set_property : element -> string -> string -> unit = "setProperty" [@@mel.send] [@@mel.scope "style"]
external focus : element -> unit = "focus" [@@mel.send]
external scroll_into_view : element -> < block : string > Js.t -> unit = "scrollIntoView" [@@mel.send]
external encode_uri_component : string -> string = "encodeURIComponent"

let same (a : element) (b : element) = a == b
let id_attribute element = attribute element "id"
let scroll_to_nearest element = scroll_into_view element [%mel.obj { block = "nearest" }]

external input_value : element -> string = "value" [@@mel.get]

external set_range_text : element -> string -> int -> int -> (_[@mel.as "end"]) -> unit = "setRangeText"
[@@mel.send]

type observer

external resize_observer : (unit -> unit) -> observer = "ResizeObserver" [@@mel.new]
external observe : observer -> element -> unit = "observe" [@@mel.send]
external unobserve : observer -> element -> unit = "unobserve" [@@mel.send]

type frame

external request_animation_frame : (unit -> unit) -> frame = "requestAnimationFrame"
external cancel_animation_frame : frame -> unit = "cancelAnimationFrame"

(* React's keyboard event. *)
type native_event

external native_event : event -> native_event = "nativeEvent" [@@mel.get]
external is_native_composing : native_event -> bool = "isComposing" [@@mel.get]
external key : event -> string = "key" [@@mel.get]
external key_code : event -> int = "keyCode" [@@mel.get]
external ctrl_key : event -> bool = "ctrlKey" [@@mel.get]
external meta_key : event -> bool = "metaKey" [@@mel.get]
external alt_key : event -> bool = "altKey" [@@mel.get]
external default_prevented : event -> bool = "defaultPrevented" [@@mel.get]
external prevent_default : event -> unit = "preventDefault" [@@mel.send]
external target : event -> element = "target" [@@mel.get]

let is_composing event = is_native_composing (native_event event) || key_code event = 229

type listener = unit -> unit

external listen : element -> string -> listener -> unit = "addEventListener" [@@mel.send]
external unlisten : element -> string -> listener -> unit = "removeEventListener" [@@mel.send]

let listener (f : unit -> unit) : listener = f

(* A ref that React sets to an element. *)
type node_ref = element Js.nullable React.ref

let use_node_ref () : node_ref = React.use_ref Js.Nullable.null
let node_of (ref : node_ref) = Js.Nullable.toOption (React.current ref)
let set_node (ref : node_ref) element = React.set_current ref (Js.Nullable.fromOption element)

(* The events of the user. *)
type modifier = Ctrl | Alt | Meta | Composing

type key_init = {
  bubbles : bool;
  cancelable : bool;
  key : string;
  ctrl_key : bool; [@mel.as "ctrlKey"]
  alt_key : bool; [@mel.as "altKey"]
  meta_key : bool; [@mel.as "metaKey"]
  is_composing : bool; [@mel.as "isComposing"]
}

external plain_event : string -> event = "Event" [@@mel.new]
external event : string -> 'init Js.t -> event = "Event" [@@mel.new]
external mouse_event : string -> 'init Js.t -> event = "MouseEvent" [@@mel.new]
external pointer_event : string -> 'init Js.t -> event = "PointerEvent" [@@mel.new]
external keyboard_event : string -> key_init -> event = "KeyboardEvent" [@@mel.new]
external dispatch : element -> event -> bool = "dispatchEvent" [@@mel.send]

let send element event = ignore (dispatch element event)
let send_select element = send element (plain_event "cmdk-item-select")
let send_input element = send element (event "input" [%mel.obj { bubbles = true }])
let send_pointer_move element = send element (pointer_event "pointermove" [%mel.obj { bubbles = true }])
let send_click element = send element (mouse_event "click" [%mel.obj { bubbles = true; cancelable = true }])

let send_key element key modifier =
  let has flag = modifier = Some flag in
  let init =
    { bubbles = true;
      cancelable = true;
      key;
      ctrl_key = has Ctrl;
      alt_key = has Alt;
      meta_key = has Meta;
      is_composing = has Composing }
  in
  send element (keyboard_event "keydown" init)
