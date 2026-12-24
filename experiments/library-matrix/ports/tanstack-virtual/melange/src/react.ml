(* The React 19 and DOM bindings the port uses. *)
type element
(* Abstract: a value of a polymorphic arrow type would be eta-expanded into a new component. *)
type 'p component
type 'a dispatch = ('a -> unit[@u])
type 'a ref = { mutable current : 'a }

external text : string -> element = "%identity"
external array : element array -> element = "%identity"
external component : ('p -> element) -> 'p component = "%identity"
(* A reducer that ignores its action, and a dispatch without one. *)
external use_counter : (int -> int[@u]) -> int -> int * (unit -> unit[@u]) = "useReducer" [@@mel.module "react"]
external use_state : (unit -> 's) -> 's * ('s -> 's) dispatch = "useState" [@@mel.module "react"]
external use_ref : 'a -> 'a ref = "useRef" [@@mel.module "react"]

external use_layout_effect_once : (unit -> (unit -> unit) option) -> (_[@mel.as {json|[]|json}]) -> unit
  = "useLayoutEffect"
[@@mel.module "react"]

external use_layout_effect : (unit -> (unit -> unit) option) -> unit = "useLayoutEffect" [@@mel.module "react"]
external jsx : 'p component -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag : string -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag_keyed : string -> 'p -> int -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tags : string -> 'p -> element = "jsxs" [@@mel.module "react/jsx-runtime"]

module Dom = struct
  type node
  type root
  type event
  type window
  type document
  type timer
  type resize_observer

  external create : string -> node = "createElement" [@@mel.scope "document"]
  external body : node = "body" [@@mel.scope "document"]
  external append : node -> node -> unit = "appendChild" [@@mel.send]
  external remove : node -> unit = "remove" [@@mel.send]
  external click : node -> unit = "click" [@@mel.send]
  external query : node -> string -> node = "querySelector" [@@mel.send]
  external inner_html : node -> string = "innerHTML" [@@mel.get]
  external create_root : node -> root = "createRoot" [@@mel.module "react-dom/client"]
  external render : root -> element -> unit = "render" [@@mel.send]
  external unmount : root -> unit = "unmount" [@@mel.send]
  external flush_sync : (unit -> unit[@u]) -> unit = "flushSync" [@@mel.module "react-dom"]
  external client_width : node -> float = "clientWidth" [@@mel.get]
  external client_height : node -> float = "clientHeight" [@@mel.get]
  external scroll_height : node -> float = "scrollHeight" [@@mel.get]
  external scroll_top : node -> float = "scrollTop" [@@mel.get]
  external set_scroll_top : node -> float -> unit = "scrollTop" [@@mel.set]

  type scroll_options = { top : float; behavior : string option }

  external scroll_to : node -> scroll_options -> unit = "scrollTo" [@@mel.send]
  external owner_document : node -> document = "ownerDocument" [@@mel.get]
  external default_view : document -> window = "defaultView" [@@mel.get]
  external set_timeout : window -> (unit -> unit) -> int -> timer = "setTimeout" [@@mel.send]
  external clear_timeout : window -> timer option -> unit = "clearTimeout" [@@mel.send]
  external event : string -> event = "Event" [@@mel.new]
  external dispatch : node -> event -> unit = "dispatchEvent" [@@mel.send]

  type listener_options

  external listener_options : ?capture:bool -> passive:bool -> unit -> listener_options = "" [@@mel.obj]
  external listen : node -> string -> (unit -> unit) -> listener_options -> unit = "addEventListener" [@@mel.send]
  external unlisten : node -> string -> (unit -> unit) -> unit = "removeEventListener" [@@mel.send]

  external unlisten_with : node -> string -> (unit -> unit) -> listener_options -> unit = "removeEventListener"
  [@@mel.send]

  type observe_options = { box : string }

  external resize_observer : (unit -> unit) -> resize_observer = "ResizeObserver" [@@mel.new]
  external observe : resize_observer -> node -> observe_options -> unit = "observe" [@@mel.send]
  external unobserve : resize_observer -> node -> unit = "unobserve" [@@mel.send]
end
