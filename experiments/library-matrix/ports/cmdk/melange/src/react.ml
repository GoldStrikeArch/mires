(* The React 19 bindings the port uses. *)
type element

(* Abstract: a value of a polymorphic arrow type would be eta-expanded into a new component. *)
type 'p component
type 'a ref
type dep
type 'a context

external text : string -> element = "%identity"
external array : element array -> element = "%identity"
external of_null : element Js.null -> element = "%identity"
external component : ('p -> element) -> 'p component = "%identity"
external fragment : 'p component = "Fragment" [@@mel.module "react/jsx-runtime"]
external dep : 'a -> dep = "%identity"
external use_id : unit -> string = "useId" [@@mel.module "react"]
external use_state : (unit -> 's) -> 's * (('s -> 's) -> unit) = "useState" [@@mel.module "react"]
external use_ref : 'a -> 'a ref = "useRef" [@@mel.module "react"]
external current : 'a ref -> 'a = "current" [@@mel.get]
external set_current : 'a ref -> 'a -> unit = "current" [@@mel.set]
(* A name for the type of the result: its arrow would count as a third argument of the hook. *)
type 'a callback = 'a -> unit

external use_callback : 'a callback -> dep array -> 'a callback = "useCallback" [@@mel.module "react"]
external use_memo : (unit -> 'a) -> dep array -> 'a = "useMemo" [@@mel.module "react"]
external use_effect : (unit -> (unit -> unit) option) -> dep array -> unit = "useEffect" [@@mel.module "react"]

external use_layout_effect : (unit -> (unit -> unit) option) -> dep array -> unit = "useLayoutEffect"
[@@mel.module "react"]

external use_layout_effect_always : (unit -> (unit -> unit) option) -> unit = "useLayoutEffect"
[@@mel.module "react"]

external jsx : 'p component -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external jsx_keyed : 'p component -> 'p -> string -> element = "jsx" [@@mel.module "react/jsx-runtime"]
(* A component without props still needs an object of them. *)
external plain : unit component -> (_[@mel.as {json|{}|json}]) -> element = "jsx" [@@mel.module "react/jsx-runtime"]

external plain_keyed : unit component -> (_[@mel.as {json|{}|json}]) -> string -> element = "jsx"
[@@mel.module "react/jsx-runtime"]

external jsxs : 'p component -> 'props Js.t -> element = "jsxs" [@@mel.module "react/jsx-runtime"]

(* A context without a default value. *)
external new_context : 'a option -> 'a context = "createContext" [@@mel.module "react"]
external use_context : 'a context -> 'a option = "useContext" [@@mel.module "react"] [@@mel.return undefined_to_opt]
external provider : 'a context -> 'p component = "Provider" [@@mel.get]

type root

external create_root : 'node -> root = "createRoot" [@@mel.module "react-dom/client"]
external render : root -> element -> unit = "render" [@@mel.send]
external unmount : root -> unit = "unmount" [@@mel.send]
external flush_sync : (unit -> unit) -> unit = "flushSync" [@@mel.module "react-dom"]

let null = of_null Js.null
let fragments children = jsxs fragment [%mel.obj { children }]
let create_context () = new_context None
let provide context value children = jsxs (provider context) [%mel.obj { value; children }]
let optional_dep (value : 'a option) = dep value

(* The text of a child that is text. *)
let text_of (child : element) =
  match Js.Types.classify child with JSString text -> Some text | _ -> None
