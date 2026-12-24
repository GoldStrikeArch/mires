(* The React 19 bindings the port uses. The builder's facade provides React as
   globalThis.__matrixReact while the program starts. *)
open Js_of_ocaml

type any = Js.Unsafe.any
type element = any
type 'p component
type 'a context

(* What React calls or gets back keeps its identity: these are JS functions. *)
type callback = (unit -> unit) Js.callback
type subscribe = (callback -> callback) Js.callback

class type ['a] react_ref = object
  method current : 'a Js.prop
end

external any : 'a -> any = "%identity"
external as_component : any -> 'p component = "%identity"

let lib = Js.Unsafe.get Js.Unsafe.global (Js.string "__matrixReact")
let react = Js.Unsafe.get lib (Js.string "React")
let runtime = Js.Unsafe.get lib (Js.string "JsxRuntime")
let react_dom = Js.Unsafe.get lib (Js.string "ReactDOM")
let client = Js.Unsafe.get lib (Js.string "ReactDOMClient")
let str s = any (Js.string s)
let hook name = Js.Unsafe.get react (Js.string name)
let use_context_fn = hook "useContext"
let use_state_fn = hook "useState"
let use_ref_fn = hook "useRef"
let use_callback_fn = hook "useCallback"
let use_memo_fn = hook "useMemo"
let use_effect_fn = hook "useEffect"
let use_layout_effect_fn = hook "useLayoutEffect"
let use_sync_external_store_fn = hook "useSyncExternalStore"
let jsx_fn = Js.Unsafe.get runtime (Js.string "jsx")
let jsxs_fn = Js.Unsafe.get runtime (Js.string "jsxs")
let flush_sync_fn = Js.Unsafe.get react_dom (Js.string "flushSync")
let callback (f : unit -> unit) : callback = Js.wrap_callback f
let call (f : callback) : unit = Js.Unsafe.fun_call f [||]
let no_callback = callback ignore

(* A component is a JS function of its props object. *)
let component (render : 'p Js.t -> element) : 'p component =
  as_component (any (Js.wrap_callback render))

let memo (render : 'p Js.t -> element) : 'p component =
  Js.Unsafe.meth_call react "memo" [| any (component render) |]

class type children = object
  method children : element Js.readonly_prop
end

let fragment : children component = Js.Unsafe.get runtime (Js.string "Fragment")
let null : element = any Js.null
let jsx (kind : 'p component) (props : 'p Js.t) : element = Js.Unsafe.fun_call jsx_fn [| any kind; any props |]
let jsxs (kind : 'p component) (props : 'p Js.t) : element = Js.Unsafe.fun_call jsxs_fn [| any kind; any props |]

let jsx_keyed (kind : 'p component) (props : 'p Js.t) key : element =
  Js.Unsafe.fun_call jsx_fn [| any kind; any props; str key |]

let tag name props : element = Js.Unsafe.fun_call jsx_fn [| str name; any props |]

(* The default value is null: every context has a provider. *)
let create_context () : 'a context = Js.Unsafe.meth_call react "createContext" [| any Js.null |]
let use_context (context : 'a context) : 'a = Js.Unsafe.fun_call use_context_fn [| any context |]

let provider (context : 'a context) = Js.Unsafe.get context (Js.string "Provider")

let provide (context : 'a context) (value : 'a) (children : element) =
  jsx (provider context) (object%js val value = value val children = children end)

let provide_all (context : 'a context) (value : 'a) (children : element array) =
  jsxs (provider context) (object%js val value = value val children = Js.array children end)

let use_state (init : unit -> 's) : 's * (('s -> 's) -> unit) =
  let pair = Js.Unsafe.fun_call use_state_fn [| any (Js.wrap_callback init) |] in
  let set = Js.Unsafe.get pair 1 in
  (Js.Unsafe.get pair 0, fun update -> Js.Unsafe.fun_call set [| any (Js.wrap_callback update) |])

let use_ref (init : 'a) : 'a react_ref Js.t = Js.Unsafe.fun_call use_ref_fn [| any init |]

let use_callback (f : 'f Js.callback) deps : 'f Js.callback =
  Js.Unsafe.fun_call use_callback_fn [| any f; any (Js.array deps) |]

let use_memo (f : unit -> 'a) deps : 'a =
  Js.Unsafe.fun_call use_memo_fn [| any (Js.wrap_callback f); any (Js.array deps) |]

(* An effect returns undefined or a cleanup function: React would call OCaml's unit, the number 0. *)
let use_effect (f : unit -> unit) deps : unit =
  Js.Unsafe.fun_call use_effect_fn
    [| any
         (Js.wrap_callback (fun () ->
              f ();
              Js.undefined));
       any (Js.array deps) |]

let use_layout_effect (f : unit -> callback) deps : unit =
  Js.Unsafe.fun_call use_layout_effect_fn [| any (Js.wrap_callback f); any (Js.array deps) |]

(* React compares snapshots by identity, so a snapshot is a value of the store as it is, never a new
   block such as [Some value]. *)
let use_sync_external_store (subscribe : subscribe) (get_snapshot : (unit -> 'a) Js.callback) : 'a =
  Js.Unsafe.fun_call use_sync_external_store_fn [| any subscribe; any get_snapshot; any get_snapshot |]

let flush_sync (f : unit -> unit) : unit = Js.Unsafe.fun_call flush_sync_fn [| any (Js.wrap_callback f) |]
let create_root host : any = Js.Unsafe.meth_call client "createRoot" [| any host |]
let render root (element : element) : unit = Js.Unsafe.meth_call root "render" [| element |]
let unmount root : unit = Js.Unsafe.meth_call root "unmount" [||]
