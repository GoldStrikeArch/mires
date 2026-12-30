(* The DOM as the port sees it. *)
open Js_of_ocaml

type text = Js.js_string Js.t

class type js_style = object
  method cssText : text Js.prop
  method setProperty : text -> text -> unit Js.meth
end

class type scroll_options = object
  method block : text Js.readonly_prop
end

class type js_event = object
  method preventDefault : unit Js.meth
end

type listener = (unit -> unit) Js.callback

class type js_element = object
  method appendChild : js_element Js.t -> unit Js.meth
  method remove : unit Js.meth
  method querySelector : text -> js_element Js.t Js.opt Js.meth
  method querySelectorAll : text -> js_element Js.t Js.js_array Js.t Js.meth
  method closest : text -> js_element Js.t Js.opt Js.meth
  method matches : text -> bool Js.t Js.meth
  method parentElement : js_element Js.t Js.opt Js.readonly_prop
  method firstChild : js_element Js.t Js.opt Js.readonly_prop
  method nextElementSibling : js_element Js.t Js.opt Js.readonly_prop
  method previousElementSibling : js_element Js.t Js.opt Js.readonly_prop
  method getAttribute : text -> text Js.opt Js.meth
  method setAttribute : text -> text -> unit Js.meth
  method hasAttribute : text -> bool Js.t Js.meth
  method id : text Js.readonly_prop
  method hidden : bool Js.t Js.readonly_prop
  method textContent : text Js.readonly_prop
  method innerHTML : text Js.readonly_prop
  method offsetHeight : int Js.readonly_prop
  method scrollTop : Js.number_t Js.readonly_prop
  method style : js_style Js.t Js.readonly_prop
  method focus : unit Js.meth
  method scrollIntoView : scroll_options Js.t -> unit Js.meth
  method value : text Js.readonly_prop
  method setRangeText : text -> int -> int -> text -> unit Js.meth
  method addEventListener : text -> listener -> unit Js.meth
  method removeEventListener : text -> listener -> unit Js.meth
  method dispatchEvent : js_event Js.t -> bool Js.t Js.meth
end

type element = js_element Js.t

class type js_document = object
  method body : element Js.readonly_prop
  method activeElement : element Js.opt Js.readonly_prop
  method createElement : text -> element Js.meth
  method getElementById : text -> element Js.opt Js.meth
end

let document : js_document Js.t = Js.Unsafe.global##.document
let option = Js.Opt.to_option
let str = Js.string
let body () = document##.body
let create_element name = document##createElement (str name)
let active_element () = option document##.activeElement
let element_by_id id = option (document##getElementById (str id))
let append_child (parent : element) child = parent##appendChild child
let remove (element : element) = element##remove
let query (element : element) selector = option (element##querySelector (str selector))
let array_class = Js.Unsafe.global##._Array

let query_all (element : element) selector : element array =
  Js.to_array (Js.Unsafe.meth_call array_class "from" [| Js.Unsafe.inject (element##querySelectorAll (str selector)) |])

let closest (element : element) selector = option (element##closest (str selector))
let matches (element : element) selector = Js.to_bool (element##matches (str selector))
let parent_element (element : element) = option element##.parentElement
let first_child (element : element) = option element##.firstChild
let next_sibling (element : element) = option element##.nextElementSibling
let previous_sibling (element : element) = option element##.previousElementSibling
let attribute (element : element) name = option (element##getAttribute (str name))
let set_attribute (element : element) name value = element##setAttribute (str name) value
let has_attribute (element : element) name = Js.to_bool (element##hasAttribute (str name))
let id (element : element) = Js.to_string element##.id
let id_attribute element = Option.map Js.to_string (attribute element "id")
let hidden (element : element) = Js.to_bool element##.hidden
let text_content (element : element) = element##.textContent
let inner_html (element : element) = element##.innerHTML
let offset_height (element : element) = element##.offsetHeight
let scroll_top (element : element) = Js.to_float element##.scrollTop
let set_css_text (element : element) css = element##.style##.cssText := str css
let set_property (element : element) name value = element##.style##setProperty (str name) (str value)
let focus (element : element) = element##focus
let same (a : element) (b : element) = a == b
let scroll_to_nearest (element : element) = element##scrollIntoView (object%js val block = str "nearest" end)
let input_value (element : element) = element##.value
let set_range_text (element : element) text start stop = element##setRangeText text start stop (str "end")

let encode_uri_component id =
  Js.to_string (Js.Unsafe.fun_call Js.Unsafe.global##.encodeURIComponent [| Js.Unsafe.inject (str id) |])

class type js_observer = object
  method observe : element -> unit Js.meth
  method unobserve : element -> unit Js.meth
end

type observer = js_observer Js.t

let new_observer : ((unit -> unit) Js.callback -> observer) Js.constr = Js.Unsafe.global##._ResizeObserver
let resize_observer (f : unit -> unit) : observer = new%js new_observer (Js.wrap_callback f)
let observe (observer : observer) element = observer##observe element
let unobserve (observer : observer) element = observer##unobserve element

let request_animation_frame (f : unit -> unit) =
  Dom_html.window##requestAnimationFrame (Js.wrap_callback (fun _ -> f ()))

let cancel_animation_frame frame = Dom_html.window##cancelAnimationFrame frame

(* React's keyboard event. *)
class type native_event = object
  method isComposing : bool Js.t Js.readonly_prop
end

class type key_event = object
  method key : text Js.readonly_prop
  method keyCode : int Js.readonly_prop
  method ctrlKey : bool Js.t Js.readonly_prop
  method altKey : bool Js.t Js.readonly_prop
  method metaKey : bool Js.t Js.readonly_prop
  method defaultPrevented : bool Js.t Js.readonly_prop
  method nativeEvent : native_event Js.t Js.readonly_prop
  method preventDefault : unit Js.meth
end

type event = key_event Js.t

let key (event : event) = Js.to_string event##.key
let ctrl_key (event : event) = Js.to_bool event##.ctrlKey
let alt_key (event : event) = Js.to_bool event##.altKey
let meta_key (event : event) = Js.to_bool event##.metaKey
let default_prevented (event : event) = Js.to_bool event##.defaultPrevented
let prevent_default (event : event) = event##preventDefault
let is_composing (event : event) = Js.to_bool event##.nativeEvent##.isComposing || event##.keyCode = 229

(* What the DOM gets keeps its identity: a listener is a JS function. *)
let listener (f : unit -> unit) : listener = Js.wrap_callback f
let listen (element : element) name listener = element##addEventListener (str name) listener
let unlisten (element : element) name listener = element##removeEventListener (str name) listener

(* A ref that React sets to an element. *)
type node_ref = element Js.opt React.ref

let use_node_ref () : node_ref = React.use_ref Js.null
let node_of (ref : node_ref) = option (React.current ref)
let set_node (ref : node_ref) element = React.set_current ref (Js.Opt.option element)

(* The events of the user. *)
type modifier = Ctrl | Alt | Meta | Composing

let send constructor (element : element) name init =
  let event = Js.Unsafe.new_obj constructor [| Js.Unsafe.inject (str name); Js.Unsafe.inject init |] in
  ignore (element##dispatchEvent event)

let event_class = Js.Unsafe.global##._Event
let send_select element = send event_class element "cmdk-item-select" (object%js end)
let send_input element = send event_class element "input" (object%js val bubbles = Js._true end)

let send_pointer_move element =
  send Js.Unsafe.global##._PointerEvent element "pointermove" (object%js val bubbles = Js._true end)

let send_click element =
  send Js.Unsafe.global##._MouseEvent element "click"
    (object%js
       val bubbles = Js._true
       val cancelable = Js._true
    end)

let send_key element key modifier =
  let has flag = Js.bool (modifier = Some flag) in
  send Js.Unsafe.global##._KeyboardEvent element "keydown"
    (object%js
       val bubbles = Js._true
       val cancelable = Js._true
       val key = str key
       val ctrlKey = has Ctrl
       val altKey = has Alt
       val metaKey = has Meta
       val isComposing = has Composing
    end)
