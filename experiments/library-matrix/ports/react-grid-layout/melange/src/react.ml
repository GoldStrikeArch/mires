(* The React 19 bindings the port uses. *)
type element

(* Abstract: a value of a polymorphic arrow type would be eta-expanded and [memo] called again. *)
type 'p component
type 'a ref
type dep

external text : string -> element = "%identity"
external array : element array -> element = "%identity"
external of_null : element Js.null -> element = "%identity"
external component : ('p -> element) -> 'p component = "%identity"
external memo : ('p -> element) -> ('p -> 'p -> bool) -> 'p component = "memo" [@@mel.module "react"]
external fragment : 'p component = "Fragment" [@@mel.module "react/jsx-runtime"]
external dep : 'a -> dep = "%identity"
external use_state : (unit -> 's) -> 's * (('s -> 's) -> unit) = "useState" [@@mel.module "react"]
external use_ref : 'a -> 'a ref = "useRef" [@@mel.module "react"]
external current : 'a ref -> 'a = "current" [@@mel.get]
external set_current : 'a ref -> 'a -> unit = "current" [@@mel.set]
external use_callback : 'f -> dep array -> 'f = "useCallback" [@@mel.module "react"]
external use_memo : (unit -> 'a) -> dep array -> 'a = "useMemo" [@@mel.module "react"]
external use_effect : (unit -> (unit -> unit) option) -> dep array -> unit = "useEffect" [@@mel.module "react"]

external use_layout_effect : (unit -> (unit -> unit) option) -> dep array -> unit = "useLayoutEffect"
[@@mel.module "react"]

external use_layout_effect_always : (unit -> (unit -> unit) option) -> unit = "useLayoutEffect"
[@@mel.module "react"]

external jsx : 'p component -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external jsx_keyed : 'p component -> 'p -> string -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag : string -> 'p Js.t -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag_keyed : string -> 'p Js.t -> string -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tags : string -> 'p Js.t -> element = "jsxs" [@@mel.module "react/jsx-runtime"]

external jsx_fragment : 'p component -> 'props Js.t -> element = "jsxs" [@@mel.module "react/jsx-runtime"]
external clone_element : element -> 'p Js.t -> element = "cloneElement" [@@mel.module "react"]
external is_valid_element : element -> bool = "isValidElement" [@@mel.module "react"]

module Children = struct
  external iter : element -> (element -> unit) -> unit = "forEach" [@@mel.module "react"] [@@mel.scope "Children"]
  external map : element -> (element -> element) -> element = "map" [@@mel.module "react"] [@@mel.scope "Children"]
  external only : element -> element = "only" [@@mel.module "react"] [@@mel.scope "Children"]
  external to_array : element -> element array = "toArray" [@@mel.module "react"] [@@mel.scope "Children"]
end

type root

external create_root : 'node -> root = "createRoot" [@@mel.module "react-dom/client"]
external render : root -> element -> unit = "render" [@@mel.send]
external unmount : root -> unit = "unmount" [@@mel.send]
external flush_sync : (unit -> unit) -> unit = "flushSync" [@@mel.module "react-dom"]

let null = of_null Js.null
let fragments children = jsx_fragment fragment [%mel.obj { children }]
