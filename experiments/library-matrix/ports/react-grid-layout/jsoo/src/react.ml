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
let library name = Js.Unsafe.get (Js.Unsafe.get Js.Unsafe.global (Js.string "__matrixReact")) (Js.string name)
let react = library "React"
let runtime = library "JsxRuntime"
let react_dom = library "ReactDOM"
let client = library "ReactDOMClient"
let react_function name = Js.Unsafe.get react (Js.string name)
let str text = any (Text.of_string text)
let null : element = any Js.null
let text = str
let array (elements : element array) : element = any (Js.array elements)

(* The props of a component are an OCaml record, which is the [value] of React's props object. *)
class type ['p] boxed = object
  method value : 'p Js.readonly_prop
end

type 'p component

external as_component : any -> 'p component = "%identity"

let component_of_props (render : 'p boxed Js.t -> element) : 'p component =
  as_component (any (Js.wrap_callback render))

let component (render : 'p -> element) : 'p component = component_of_props (fun props -> render props##.value)
let memo_function = react_function "memo"

let memo (render : 'p -> element) (is_same : 'p -> 'p -> bool) : 'p component =
  let is_same (a : 'p boxed Js.t) (b : 'p boxed Js.t) = Js.bool (is_same a##.value b##.value) in
  as_component (Js.Unsafe.fun_call memo_function [| any (component render); any (Js.wrap_callback is_same) |])

let jsx_function = Js.Unsafe.get runtime (Js.string "jsx")
let jsxs_function = Js.Unsafe.get runtime (Js.string "jsxs")
let fragment = Js.Unsafe.get runtime (Js.string "Fragment")
let box (props : 'p) = any (object%js val value = props end)
let jsx (kind : 'p component) (props : 'p) : element = Js.Unsafe.fun_call jsx_function [| any kind; box props |]

let jsx_keyed (kind : 'p component) (props : 'p) key : element =
  Js.Unsafe.fun_call jsx_function [| any kind; box props; str key |]

(* Host elements take an object of attributes. *)
let tag name attributes : element =
  Js.Unsafe.fun_call jsx_function [| str name; Js.Unsafe.obj attributes |]

let tag_keyed name attributes key : element =
  Js.Unsafe.fun_call jsx_function [| str name; Js.Unsafe.obj attributes; str key |]

let tags name attributes : element = Js.Unsafe.fun_call jsxs_function [| str name; Js.Unsafe.obj attributes |]

let fragments children : element =
  Js.Unsafe.fun_call jsxs_function [| fragment; Js.Unsafe.obj [| ("children", array children) |] |]

let clone_function = react_function "cloneElement"

let clone_element (element : element) attributes : element =
  Js.Unsafe.fun_call clone_function [| element; Js.Unsafe.obj attributes |]

let is_valid_element (element : element) = Js.to_bool (Js.Unsafe.meth_call react "isValidElement" [| element |])

class type ['a] js_ref = object
  method current : 'a Js.prop
end

type 'a ref = 'a js_ref Js.t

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

let use_callback (f : 'f) (deps : dep array) : 'f =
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

module Children = struct
  let children = react_function "Children"

  let iter (elements : element) (f : element -> unit) : unit =
    Js.Unsafe.meth_call children "forEach" [| elements; any (Js.wrap_callback f) |]

  let map (elements : element) (f : element -> element) : element =
    Js.Unsafe.meth_call children "map" [| elements; any (Js.wrap_callback f) |]

  let only (element : element) : element = Js.Unsafe.meth_call children "only" [| element |]

  let to_array (elements : element) : element array =
    Js.to_array (Js.Unsafe.meth_call children "toArray" [| elements |])
end

let create_root host : root = Js.Unsafe.meth_call client "createRoot" [| any host |]
let render (root : root) (element : element) : unit = Js.Unsafe.meth_call root "render" [| element |]
let unmount (root : root) : unit = Js.Unsafe.meth_call root "unmount" [||]

let flush_sync (f : unit -> unit) : unit =
  Js.Unsafe.meth_call react_dom "flushSync" [| any (Js.wrap_callback f) |]
