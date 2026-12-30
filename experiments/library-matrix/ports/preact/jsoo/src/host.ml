(* The browser API of the renderer, and what Preact keeps on its DOM nodes. The Melange port has the
   same interface over its own bindings; the modules above it are shared. *)
open Js_of_ocaml

type text = Js.js_string Js.t

(* Js.string decodes a leading U+FEFF as a BOM. Keep it inside the decoded text. *)
let text text =
  if String.starts_with ~prefix:"\u{FEFF}" text then (Js.string (" " ^ text))##substring_toEnd 1
  else Js.string text

let same_text (a : text) b = Js.strict_equals a b

let fold_code_units add initial (text : text) =
  let result = ref initial in
  for i = 0 to text##.length - 1 do
    result := add !result (int_of_float (Js.to_float (text##charCodeAt i)))
  done;
  !result

class type event_js = object
  method dispatched : int Js.optdef Js.prop
  method target : target_js Js.t Js.readonly_prop
end

and target_js = object
  method value : text Js.prop
end

type event = event_js Js.t
type handler = event -> unit

type value =
  | Null
  | String of string
  | Int of int
  | Bool of bool
  | Style of (string * string option) list
  | Handler of handler

type listener = { name : string; mutable handler : handler option; mutable attached : int }

(* What a callback ref left on its element, until the ref is detached. *)
type attachment = Plain | With_cleanup of (unit -> unit)
type state = { mutable listeners : listener list; mutable attachment : attachment option }

class type style_js = object
  method cssText : text Js.prop
  method setProperty : text -> text -> unit Js.meth
end

(* Elements, text nodes and comments behind one type: the renderer asks each for what it has. *)
class type node_js = object
  method preact : state Js.optdef Js.prop
  method ownerDocument : document_js Js.t Js.opt Js.readonly_prop
  method namespaceURI : text Js.readonly_prop
  method nodeType : int Js.readonly_prop
  method parentNode : node_js Js.t Js.opt Js.readonly_prop
  method nextSibling : node_js Js.t Js.opt Js.readonly_prop
  method firstChild : node_js Js.t Js.opt Js.readonly_prop
  method insertBefore : node_js Js.t -> node_js Js.t Js.opt -> unit Js.meth
  method moveBefore : Js.Unsafe.any Js.optdef Js.readonly_prop
  method moveBefore_node : node_js Js.t -> node_js Js.t Js.opt -> unit Js.meth
  method remove : unit Js.meth
  method data : text Js.prop
  method value : text Js.prop
  method checked : bool Js.t Js.readonly_prop
  method title : text Js.writeonly_prop
  method setAttribute : text -> Js.Unsafe.any -> unit Js.meth
  method removeAttribute : text -> unit Js.meth
  method style : style_js Js.t Js.readonly_prop
  method addEventListener : text -> (node_js Js.t, event -> unit) Js.meth_callback -> bool Js.t -> unit Js.meth
  method removeEventListener : text -> (node_js Js.t, event -> unit) Js.meth_callback -> bool Js.t -> unit Js.meth
end

and document_js = object
  method createTextNode : text -> node_js Js.t Js.meth
  method createElementNS : text -> text -> node_js Js.t -> node_js Js.t Js.meth
end

type node = node_js Js.t
type proxy = (node, event -> unit) Js.meth_callback

let same_node (a : node) (b : node) = a == b
let state (node : node) = Js.Optdef.to_option node##.preact
let set_state (node : node) state = node##.preact := Js.def state
let proxy (listener : node -> event -> unit) : proxy = Js.wrap_meth_callback listener
let event_time (event : event) = Js.Optdef.to_option event##.dispatched
let set_event_time (event : event) time = event##.dispatched := Js.def time
let target_value (event : event) = Js.to_string event##.target##.value

let add_event_listener (node : node) event proxy capture =
  node##addEventListener (text event) proxy (Js.bool capture)

let remove_event_listener (node : node) event proxy capture =
  node##removeEventListener (text event) proxy (Js.bool capture)

let document : document_js Js.t = Js.Unsafe.coerce Dom_html.document
let document_of (node : node) = Js.Opt.get node##.ownerDocument (fun () -> document)
let create_text parent string = (document_of parent)##createTextNode (text string)

(* The parent doubles as the creation options, as in Preact. *)
let create_element parent namespace tag =
  (document_of parent)##createElementNS (text namespace) (text tag) parent

let namespace_uri (node : node) = Js.to_string node##.namespaceURI
let is_comment (node : node) = node##.nodeType = 8
let parent_node (node : node) = Js.Opt.to_option node##.parentNode
let next_sibling (node : node) = Js.Opt.to_option node##.nextSibling
let first_child (node : node) = Js.Opt.to_option node##.firstChild
let can_move (parent : node) = Js.Optdef.test parent##.moveBefore
let move_before (parent : node) node before = parent##moveBefore_node node (Js.Opt.option before)
let insert_before (parent : node) node before = parent##insertBefore node (Js.Opt.option before)
let remove (node : node) = node##remove
let data (node : node) = Js.to_string node##.data
let set_data (node : node) data = node##.data := text data
let value (node : node) = Js.to_string node##.value
let checked (node : node) = Js.to_bool node##.checked
let set_title (node : node) title = node##.title := text title

class type reflect = object
  method has : node -> text -> bool Js.t Js.meth
end

let reflect : reflect Js.t = Js.Unsafe.global##._Reflect
let has_property node name = Js.to_bool (reflect##has node (text name))

let primitive = function
  | String value -> Js.Unsafe.inject (text value)
  | Int value -> Js.Unsafe.inject value
  | Bool value -> Js.Unsafe.inject (Js.bool value)
  | Null | Style _ | Handler _ -> Js.Unsafe.inject Js.null

let assign (node : node) name value = Js.Unsafe.set node (text name) (primitive value)
let set_attribute (node : node) name value = node##setAttribute (text name) (primitive value)
let remove_attribute (node : node) name = node##removeAttribute (text name)
let set_css_text (node : node) css = node##.style##.cssText := text css
let set_custom_style (node : node) name value = node##.style##setProperty (text name) (text value)
let assign_style (node : node) name value = Js.Unsafe.set node##.style (text name) (text value)
