(* The React 19 bindings the port uses. The builder's facade provides React as
   globalThis.__matrixReact while the program starts. *)
open Js_of_ocaml

type any = Js.Unsafe.any
type element = any

let lib = Js.Unsafe.get Js.Unsafe.global (Js.string "__matrixReact")
let react = Js.Unsafe.get lib (Js.string "React")
let runtime = Js.Unsafe.get lib (Js.string "JsxRuntime")
let react_dom = Js.Unsafe.get lib (Js.string "ReactDOM")
let client = Js.Unsafe.get lib (Js.string "ReactDOMClient")

external any : 'a -> any = "%identity"

let str s = any (Js.string s)
let use_state_fn = Js.Unsafe.get react (Js.string "useState")
let use_callback_fn = Js.Unsafe.get react (Js.string "useCallback")
let use_effect_fn = Js.Unsafe.get react (Js.string "useEffect")
let use_ref_fn = Js.Unsafe.get react (Js.string "useRef")
let jsx_fn = Js.Unsafe.get runtime (Js.string "jsx")
let jsxs_fn = Js.Unsafe.get runtime (Js.string "jsxs")
let flush_sync_fn = Js.Unsafe.get react_dom (Js.string "flushSync")

(* A component is a JS function of its props object. *)
let component (render : 'p Js.t -> element) = any (Js.wrap_callback render)
let memo component : any = Js.Unsafe.meth_call react "memo" [| component |]
let jsx kind props : element = Js.Unsafe.fun_call jsx_fn [| kind; any props |]
let jsx_keyed kind props key : element = Js.Unsafe.fun_call jsx_fn [| kind; any props; key |]
let jsxs kind props : element = Js.Unsafe.fun_call jsxs_fn [| kind; any props |]

let use_state (init : 's) : 's * ('s -> unit) * (('s -> 's) -> unit) =
  let pair = Js.Unsafe.fun_call use_state_fn [| any init |] in
  let set = Js.Unsafe.get pair 1 in
  ( Js.Unsafe.get pair 0,
    (fun value -> Js.Unsafe.fun_call set [| any value |]),
    fun update -> Js.Unsafe.fun_call set [| any (Js.wrap_callback update) |] )

let use_callback f deps = Js.Unsafe.fun_call use_callback_fn [| any (Js.wrap_callback f); any (Js.array deps) |]
let use_ref () = Js.Unsafe.fun_call use_ref_fn [| any Js.null |]

(* An effect must return undefined: React would call OCaml's unit, the number 0, as a cleanup. *)
let use_effect (f : unit -> unit) deps : unit =
  Js.Unsafe.fun_call use_effect_fn [| any (Js.wrap_callback (fun () -> f (); Js.undefined)); any (Js.array deps) |]

let flush_sync (f : unit -> unit) : unit = Js.Unsafe.fun_call flush_sync_fn [| any (Js.wrap_callback f) |]
let create_root host : any = Js.Unsafe.meth_call client "createRoot" [| any host |]
let render root (element : element) : unit = Js.Unsafe.meth_call root "render" [| element |]
let unmount root : unit = Js.Unsafe.meth_call root "unmount" [||]
