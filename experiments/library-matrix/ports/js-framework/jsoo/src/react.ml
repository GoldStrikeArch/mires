(* The React 19 bindings the port uses. The builder's facade provides React as
   globalThis.__matrixReact while the program starts. *)
open Js_of_ocaml

type any = Js.Unsafe.any
type element = any
type 'a dispatch

let lib = Js.Unsafe.get Js.Unsafe.global (Js.string "__matrixReact")
let react = Js.Unsafe.get lib (Js.string "React")
let runtime = Js.Unsafe.get lib (Js.string "JsxRuntime")
let react_dom = Js.Unsafe.get lib (Js.string "ReactDOM")
let client = Js.Unsafe.get lib (Js.string "ReactDOMClient")

external any : 'a -> any = "%identity"

let str s = any (Js.string s)
let use_reducer_fn = Js.Unsafe.get react (Js.string "useReducer")
let jsx_fn = Js.Unsafe.get runtime (Js.string "jsx")
let jsxs_fn = Js.Unsafe.get runtime (Js.string "jsxs")
let flush_sync_fn = Js.Unsafe.get react_dom (Js.string "flushSync")

(* A component is a JS function of its props object. *)
let component (render : 'p Js.t -> element) = any (Js.wrap_callback render)

let memo (render : 'p Js.t -> element) (equal : 'p Js.t -> 'p Js.t -> bool) : any =
  Js.Unsafe.meth_call react "memo"
    [| component render; any (Js.wrap_callback (fun prev next -> Js.bool (equal prev next))) |]

let jsx kind props : element = Js.Unsafe.fun_call jsx_fn [| kind; any props |]
let jsx_keyed kind props key : element = Js.Unsafe.fun_call jsx_fn [| kind; any props; key |]
let jsxs kind props : element = Js.Unsafe.fun_call jsxs_fn [| kind; any props |]

let use_reducer (reducer : any) (init : 's) : 's * 'a dispatch =
  let pair = Js.Unsafe.fun_call use_reducer_fn [| reducer; any init |] in
  (Js.Unsafe.get pair 0, Js.Unsafe.get pair 1)

let dispatch (f : 'a dispatch) (action : 'a) : unit = Js.Unsafe.fun_call f [| any action |]
let flush_sync (f : unit -> unit) : unit = Js.Unsafe.fun_call flush_sync_fn [| any (Js.wrap_callback f) |]
let create_root host : any = Js.Unsafe.meth_call client "createRoot" [| any host |]
let render root (element : element) : unit = Js.Unsafe.meth_call root "render" [| element |]
let unmount root : unit = Js.Unsafe.meth_call root "unmount" [||]
