(* The browser API of the scroll element. Its offsets may be fractional, so all of them are floats. *)
open Js_of_ocaml

type node = Dom_html.element Js.t
type any = Js.Unsafe.any
type listener = any

let any = Js.Unsafe.inject
let client_width (node : node) : float = Js.Unsafe.get node (Js.string "clientWidth")
let client_height (node : node) : float = Js.Unsafe.get node (Js.string "clientHeight")
let scroll_height (node : node) : float = Js.Unsafe.get node (Js.string "scrollHeight")
let scroll_top (node : node) : float = Js.Unsafe.get node (Js.string "scrollTop")
let set_scroll_top (node : node) (top : float) : unit = Js.Unsafe.set node (Js.string "scrollTop") top

let scroll_to (node : node) (top : float) : unit =
  Js.Unsafe.meth_call node "scrollTo"
    [| any
         (object%js
            val top = top
            val behavior = Js.undefined
         end)
    |]

let window_of (node : node) : any =
  Js.Unsafe.get (Js.Unsafe.get node (Js.string "ownerDocument")) (Js.string "defaultView")

let set_timeout window (f : unit -> unit) (ms : int) : any =
  Js.Unsafe.meth_call window "setTimeout" [| any (Js.wrap_callback f); any ms |]

let clear_timeout window (timer : any) : unit = Js.Unsafe.meth_call window "clearTimeout" [| timer |]
let listener (f : unit -> unit) : listener = any (Js.wrap_callback f)
let passive = any (object%js val passive = Js._true end)

let touch_options =
  any
    (object%js
       val capture = Js._true
       val passive = Js._true
    end)

let listen (node : node) name listener options : unit =
  Js.Unsafe.meth_call node "addEventListener" [| any (Js.string name); listener; options |]

let unlisten (node : node) name listener : unit =
  Js.Unsafe.meth_call node "removeEventListener" [| any (Js.string name); listener |]

let unlisten_with (node : node) name listener options : unit =
  Js.Unsafe.meth_call node "removeEventListener" [| any (Js.string name); listener; options |]

let resize_observer (f : unit -> unit) : any =
  Js.Unsafe.new_obj (Js.Unsafe.get Js.Unsafe.global (Js.string "ResizeObserver")) [| any (Js.wrap_callback f) |]

let observe observer (node : node) : unit =
  Js.Unsafe.meth_call observer "observe" [| any node; any (object%js val box = Js.string "content-box" end) |]

let unobserve observer (node : node) : unit = Js.Unsafe.meth_call observer "unobserve" [| any node |]

let dispatch_event (node : node) name : unit =
  let event = Js.Unsafe.new_obj (Js.Unsafe.get Js.Unsafe.global (Js.string "Event")) [| any (Js.string name) |] in
  Js.Unsafe.meth_call node "dispatchEvent" [| event |]
