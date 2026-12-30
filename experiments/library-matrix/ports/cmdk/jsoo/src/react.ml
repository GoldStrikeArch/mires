(* The React 19 bindings the port uses. The builder's facade provides React as
   globalThis.__matrixReact while the program starts. *)
open Js_of_ocaml

type any = Js.Unsafe.any
type element = any
type dep = any
type root = any
type cleanup = unit -> unit

external any : 'a -> any = "%identity"

let dep = Js.Unsafe.inject
let optional_dep value = dep (Js.Optdef.option value)
let library name = Js.Unsafe.get (Js.Unsafe.get Js.Unsafe.global (Js.string "__matrixReact")) (Js.string name)
let react = library "React"
let runtime = library "JsxRuntime"
let react_dom = library "ReactDOM"
let client = library "ReactDOMClient"
let react_function name = Js.Unsafe.get react (Js.string name)
let null : element = any Js.null
let text (text : Text.t) : element = any text
let array (elements : element array) : element = any (Js.array elements)

(* The text of a child that is text. *)
let text_of (child : element) : Text.t option =
  if Text.equal (Js.typeof child) (Text.of_string "string") then Some (Js.Unsafe.coerce child) else None

(* The props of a component are an OCaml value, which is the [value] of React's props object. *)
class type ['p] boxed = object
  method value : 'p Js.readonly_prop
end

type 'p component

external as_component : any -> 'p component = "%identity"

let component (render : 'p -> element) : 'p component =
  as_component (any (Js.wrap_callback (fun (props : 'p boxed Js.t) -> render props##.value)))

let jsx_function = Js.Unsafe.get runtime (Js.string "jsx")
let jsxs_function = Js.Unsafe.get runtime (Js.string "jsxs")
let fragment = Js.Unsafe.get runtime (Js.string "Fragment")
let box (props : 'p) = any (object%js val value = props end)
let jsx (kind : 'p component) (props : 'p) : element = Js.Unsafe.fun_call jsx_function [| any kind; box props |]

let jsx_keyed (kind : 'p component) (props : 'p) key : element =
  Js.Unsafe.fun_call jsx_function [| any kind; box props; any (Js.string key) |]

let plain component = jsx component ()
let plain_keyed component key = jsx_keyed component () key

(* An element with an object of props: of a tag, or of a component that takes such an object. *)
let element kind props : element = Js.Unsafe.fun_call jsx_function [| any kind; props |]

let fragments children : element =
  Js.Unsafe.fun_call jsxs_function [| fragment; Js.Unsafe.obj [| ("children", array children) |] |]

class type ['a] js_ref = object
  method current : 'a Js.prop
end

type 'a ref = 'a js_ref Js.t

let use_id_function = react_function "useId"
let use_id () = Js.to_string (Js.Unsafe.fun_call use_id_function [||])
let use_ref_function = react_function "useRef"
let use_ref (init : 'a) : 'a ref = Js.Unsafe.fun_call use_ref_function [| any init |]
let current (ref : 'a ref) = ref##.current
let set_current (ref : 'a ref) value = ref##.current := value
let use_state_function = react_function "useState"

let use_state (init : unit -> 's) : 's * (('s -> 's) -> unit) =
  let pair = Js.Unsafe.fun_call use_state_function [| any (Js.wrap_callback init) |] in
  let set = Js.Unsafe.get pair 1 in
  (Js.Unsafe.get pair 0, fun update -> Js.Unsafe.fun_call set [| any (Js.wrap_callback update) |])

let use_callback_function = react_function "useCallback"

let use_callback (f : 'a -> unit) (deps : dep array) : 'a -> unit =
  Js.Unsafe.fun_call use_callback_function [| any f; any (Js.array deps) |]

let use_memo_function = react_function "useMemo"

let use_memo (f : unit -> 'a) (deps : dep array) : 'a =
  Js.Unsafe.fun_call use_memo_function [| any (Js.wrap_callback f); any (Js.array deps) |]

(* React expects undefined or a function from an effect. *)
let effect_callback (run : unit -> cleanup option) =
  any (Js.wrap_callback (fun () -> Js.Optdef.option (Option.map Js.wrap_callback (run ()))))

let use_effect_function = react_function "useEffect"

let use_effect run (deps : dep array) : unit =
  Js.Unsafe.fun_call use_effect_function [| effect_callback run; any (Js.array deps) |]

let use_layout_effect_function = react_function "useLayoutEffect"

let use_layout_effect run (deps : dep array) : unit =
  Js.Unsafe.fun_call use_layout_effect_function [| effect_callback run; any (Js.array deps) |]

let use_layout_effect_always run : unit =
  Js.Unsafe.fun_call use_layout_effect_function [| effect_callback run |]

let use_store_function = react_function "useSyncExternalStore"

let use_sync_external_store subscribe (snapshot : unit -> 'a) : 'a =
  let snapshot = any (Js.wrap_callback snapshot) in
  Js.Unsafe.fun_call use_store_function [| any subscribe; snapshot; snapshot |]

(* A context without a default value. *)
type 'a context

let create_context () : 'a context = Js.Unsafe.meth_call react "createContext" [||]
let use_context_function = react_function "useContext"

let use_context (context : 'a context) : 'a option =
  Js.Optdef.to_option (Js.Unsafe.fun_call use_context_function [| any context |])

let provide (context : 'a context) (value : 'a) children : element =
  element (Js.Unsafe.get context (Js.string "Provider")) (Js.Unsafe.obj [| ("value", any value); ("children", children) |])

let create_root host : root = Js.Unsafe.meth_call client "createRoot" [| any host |]
let render (root : root) (element : element) : unit = Js.Unsafe.meth_call root "render" [| element |]
let unmount (root : root) : unit = Js.Unsafe.meth_call root "unmount" [||]

let flush_sync (f : unit -> unit) : unit =
  Js.Unsafe.meth_call react_dom "flushSync" [| any (Js.wrap_callback f) |]
