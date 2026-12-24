(* The React 19 bindings the port uses. *)
type element
(* Abstract: a value of a polymorphic arrow type would be eta-expanded and `memo` called again. *)
type 'p component
type 'a ref = { mutable current : 'a Js.nullable }

external text : string -> element = "%identity"
external int : int -> element = "%identity"
external array : element array -> element = "%identity"
external component : ('p -> element) -> 'p component = "%identity"
external memo : ('p -> element) -> 'p component = "memo" [@@mel.module "react"]
external use_state : (unit -> 's) -> 's * (('s -> 's) -> unit) = "useState" [@@mel.module "react"]
external use_callback : 'f -> 'd array -> 'f = "useCallback" [@@mel.module "react"]
external use_ref : 'a Js.nullable -> 'a ref = "useRef" [@@mel.module "react"]
external use_effect : (unit -> unit) -> 'd array -> unit = "useEffect" [@@mel.module "react"]
external jsx : 'p component -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external jsx_keyed : 'p component -> 'p -> int -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag : string -> 'p Js.t -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tags : string -> 'p Js.t -> element = "jsxs" [@@mel.module "react/jsx-runtime"]

module Dom = struct
  type node
  type root

  external create : string -> node = "createElement" [@@mel.scope "document"]
  external body : node = "body" [@@mel.scope "document"]
  external append : node -> node -> unit = "appendChild" [@@mel.send]
  external remove : node -> unit = "remove" [@@mel.send]
  external click : node -> unit = "click" [@@mel.send]
  external query : node -> string -> node = "querySelector" [@@mel.send]
  external query_all : node -> string -> node array = "querySelectorAll" [@@mel.send]
  external inner_html : node -> string = "innerHTML" [@@mel.get]
  external text_content : node -> string = "textContent" [@@mel.get]
  external set_title : node -> string -> unit = "title" [@@mel.set]
  external create_root : node -> root = "createRoot" [@@mel.module "react-dom/client"]
  external render : root -> element -> unit = "render" [@@mel.send]
  external unmount : root -> unit = "unmount" [@@mel.send]
  external flush_sync : (unit -> unit) -> unit = "flushSync" [@@mel.module "react-dom"]
end
