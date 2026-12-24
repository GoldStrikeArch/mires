(* The React 19 bindings the port uses. The builder's facade provides React as
   globalThis.__matrixReact while the program starts. *)
open Js_of_ocaml

type any = Js.Unsafe.any
type element = any
type 'a dispatch
type 'a ref

let lib = Js.Unsafe.get Js.Unsafe.global (Js.string "__matrixReact")
let react = Js.Unsafe.get lib (Js.string "React")
let runtime = Js.Unsafe.get lib (Js.string "JsxRuntime")
let react_dom = Js.Unsafe.get lib (Js.string "ReactDOM")
let client = Js.Unsafe.get lib (Js.string "ReactDOMClient")

external any : 'a -> any = "%identity"

let str s = any (Js.string s)
let use_reducer_fn = Js.Unsafe.get react (Js.string "useReducer")
let use_state_fn = Js.Unsafe.get react (Js.string "useState")
let use_ref_fn = Js.Unsafe.get react (Js.string "useRef")
let use_layout_effect_fn = Js.Unsafe.get react (Js.string "useLayoutEffect")
let jsx_fn = Js.Unsafe.get runtime (Js.string "jsx")
let jsxs_fn = Js.Unsafe.get runtime (Js.string "jsxs")
let flush_sync_fn = Js.Unsafe.get react_dom (Js.string "flushSync")

(* A component is a JS function of its props object. *)
let component (render : 'p Js.t -> element) = any (Js.wrap_callback render)
let jsx kind props : element = Js.Unsafe.fun_call jsx_fn [| kind; any props |]
let jsx_keyed kind props key : element = Js.Unsafe.fun_call jsx_fn [| kind; any props; key |]
let jsxs kind props : element = Js.Unsafe.fun_call jsxs_fn [| kind; any props |]

let use_reducer (reducer : any) (init : 's) : 's * 'a dispatch =
  let pair = Js.Unsafe.fun_call use_reducer_fn [| reducer; any init |] in
  (Js.Unsafe.get pair 0, Js.Unsafe.get pair 1)

let use_state (init : unit -> 's) : 's * ('s -> 's) dispatch =
  let pair = Js.Unsafe.fun_call use_state_fn [| any (Js.wrap_callback init) |] in
  (Js.Unsafe.get pair 0, Js.Unsafe.get pair 1)

let use_ref (init : 'a) : 'a ref = Js.Unsafe.fun_call use_ref_fn [| any init |]
let current (r : 'a ref) : 'a = Js.Unsafe.get r (Js.string "current")
let update (f : ('s -> 's) dispatch) (change : 's -> 's) : unit = Js.Unsafe.fun_call f [| any (Js.wrap_callback change) |]
let signal (f : unit dispatch) : unit = Js.Unsafe.fun_call f [||]

(* React takes anything an effect returns but [undefined] for its cleanup, and OCaml's unit is 0. *)
let use_layout_effect (effect_ : unit -> unit) : unit =
  let run () =
    effect_ ();
    Js.undefined
  in
  Js.Unsafe.fun_call use_layout_effect_fn [| any (Js.wrap_callback run) |]

let use_mount_effect (effect_ : unit -> unit -> unit) : unit =
  let run () = Js.wrap_callback (effect_ ()) in
  Js.Unsafe.fun_call use_layout_effect_fn [| any (Js.wrap_callback run); any (Js.array [||]) |]

let flush_sync (f : unit -> unit) : unit = Js.Unsafe.fun_call flush_sync_fn [| any (Js.wrap_callback f) |]
let flush_signal (f : unit dispatch) : unit = Js.Unsafe.fun_call flush_sync_fn [| any f |]
let create_root host : any = Js.Unsafe.meth_call client "createRoot" [| any host |]
let render root (element : element) : unit = Js.Unsafe.meth_call root "render" [| element |]
let unmount root : unit = Js.Unsafe.meth_call root "unmount" [||]
