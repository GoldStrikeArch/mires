(* The DOM bindings the port uses. *)
type node
type style
type root
type event

external create : string -> node = "createElement" [@@mel.scope "document"]
external body : node = "body" [@@mel.scope "document"]
external append : node -> node -> unit = "appendChild" [@@mel.send]
external remove : node -> unit = "remove" [@@mel.send]
external query : node -> string -> node = "querySelector" [@@mel.send]
external attribute : node -> string -> string = "getAttribute" [@@mel.send]
external children : node -> node array = "children" [@@mel.get]
external child_count : node -> int = "childElementCount" [@@mel.get]
external inner_html : node -> string = "innerHTML" [@@mel.get]
external style : node -> style = "style" [@@mel.get]
external transform : style -> string = "transform" [@@mel.get]
external set_transform : style -> string -> unit = "transform" [@@mel.set]
external mouse_event : string -> < bubbles : bool > Js.t -> event = "MouseEvent" [@@mel.new]
external dispatch : node -> event -> unit = "dispatchEvent" [@@mel.send]
external create_root : node -> root = "createRoot" [@@mel.module "react-dom/client"]
external render : root -> React.element -> unit = "render" [@@mel.send]
external unmount : root -> unit = "unmount" [@@mel.send]
external flush_sync : ((unit -> unit)[@u]) -> unit = "flushSync" [@@mel.module "react-dom"]
