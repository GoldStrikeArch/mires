(* The React 19 and DOM bindings the port uses. *)
type element
(* Abstract: a value of a polymorphic arrow type would be eta-expanded and `memo` called again. *)
type 'p component
type 'a dispatch = ('a -> unit[@u])

external text : string -> element = "%identity"
external int : int -> element = "%identity"
external array : element array -> element = "%identity"
external component : ('p -> element) -> 'p component = "%identity"
external memo : ('p -> element) -> ('p -> 'p -> bool[@u]) -> 'p component = "memo" [@@mel.module "react"]
external use_reducer : ('s -> 'a -> 's[@u]) -> 's -> 's * 'a dispatch = "useReducer" [@@mel.module "react"]
external jsx : 'p component -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external jsx_keyed : 'p component -> 'p -> int -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag : string -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tags : string -> 'p -> element = "jsxs" [@@mel.module "react/jsx-runtime"]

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
  external children : node -> node array = "children" [@@mel.get]
  external child_count : node -> int = "childElementCount" [@@mel.get]
  external inner_html : node -> string = "innerHTML" [@@mel.get]
  external text_content : node -> string = "textContent" [@@mel.get]
  external create_root : node -> root = "createRoot" [@@mel.module "react-dom/client"]
  external render : root -> element -> unit = "render" [@@mel.send]
  external unmount : root -> unit = "unmount" [@@mel.send]
  external flush_sync : (unit -> unit) -> unit = "flushSync" [@@mel.module "react-dom"]
end
