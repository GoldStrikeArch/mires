(* The React 19 and DOM bindings the port uses. *)
type element

(* Abstract: a value of a polymorphic arrow type would be eta-expanded and `memo` called again. *)
type 'p component
type 'a context
type 'a ref = { mutable current : 'a }
type 'a set_state = (('a -> 'a[@u]) -> unit[@u])

(* What React calls or gets back keeps its identity: these are uncurried functions. *)
type callback = (unit -> unit[@u])
type subscribe = (callback -> callback[@u])

external text : string -> element = "%identity"
external array : element array -> element = "%identity"
external of_null : element Js.null -> element = "%identity"
external component : ('p -> element) -> 'p component = "%identity"
external memo : ('p -> element) -> 'p component = "memo" [@@mel.module "react"]
external fragment : 'p component = "Fragment" [@@mel.module "react/jsx-runtime"]
external create_context : 'a Js.null -> 'a context = "createContext" [@@mel.module "react"]
external use_context : 'a context -> 'a = "useContext" [@@mel.module "react"]
external use_state : ((unit -> 's)[@u]) -> 's * 's set_state = "useState" [@@mel.module "react"]
external use_ref : 'a -> 'a ref = "useRef" [@@mel.module "react"]
external use_callback : 'f -> 'deps -> 'f = "useCallback" [@@mel.module "react"]
external use_memo : ((unit -> 'a)[@u]) -> 'deps -> 'a = "useMemo" [@@mel.module "react"]
external use_effect : ((unit -> callback option)[@u]) -> 'deps -> unit = "useEffect" [@@mel.module "react"]
external use_layout_effect : ((unit -> callback option)[@u]) -> 'deps -> unit = "useLayoutEffect" [@@mel.module "react"]

external use_sync_external_store : subscribe -> ((unit -> 'a)[@u]) -> ((unit -> 'a)[@u]) -> 'a = "useSyncExternalStore"
[@@mel.module "react"]

external jsx : 'p component -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external jsxs : 'p component -> 'p -> element = "jsxs" [@@mel.module "react/jsx-runtime"]
external jsx_keyed : 'p component -> 'p -> string -> element = "jsx" [@@mel.module "react/jsx-runtime"]
external tag : string -> 'p -> element = "jsx" [@@mel.module "react/jsx-runtime"]

type 'a provided = { value : 'a; children : element }

external provider : 'a context -> 'a provided component = "Provider" [@@mel.get]

let null = of_null Js.null
