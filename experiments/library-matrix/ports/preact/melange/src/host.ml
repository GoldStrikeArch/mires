(* The browser API of the renderer, and what Preact keeps on its DOM nodes. The js_of_ocaml port has
   the same interface over its own bindings; the modules above it are shared. *)

type node
type event
type proxy
type text = string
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

external state : node -> state option = "_preact" [@@mel.get] [@@mel.return nullable]
external set_state : node -> state -> unit = "_preact" [@@mel.set]
external proxy : ((node -> event -> unit)[@mel.this]) -> proxy = "%identity"
external event_time : event -> int option = "_dispatched" [@@mel.get] [@@mel.return nullable]
external set_event_time : event -> int -> unit = "_dispatched" [@@mel.set]

let proxy listener = proxy (fun [@mel.this] node event -> listener node event)

external add_event_listener : node -> string -> proxy -> bool -> unit = "addEventListener" [@@mel.send]
external remove_event_listener : node -> string -> proxy -> bool -> unit = "removeEventListener" [@@mel.send]
external namespace_uri : node -> string = "namespaceURI" [@@mel.get]
external parent_node : node -> node option = "parentNode" [@@mel.get] [@@mel.return nullable]
external next_sibling : node -> node option = "nextSibling" [@@mel.get] [@@mel.return nullable]
external first_child : node -> node option = "firstChild" [@@mel.get] [@@mel.return nullable]
external data : node -> string = "data" [@@mel.get]
external set_data : node -> string -> unit = "data" [@@mel.set]
external remove : node -> unit = "remove" [@@mel.send]
external value : node -> string = "value" [@@mel.get]
external checked : node -> bool = "checked" [@@mel.get]
external has_property : node -> string -> bool = "has" [@@mel.scope "Reflect"]
external remove_attribute : node -> string -> unit = "removeAttribute" [@@mel.send]
external set_title : node -> string -> unit = "title" [@@mel.set]

let same_node (a : node) b = a == b

type document

external document : document = "document"
external owner_document : node -> document option = "ownerDocument" [@@mel.get] [@@mel.return nullable]
external create_text_node : document -> string -> node = "createTextNode" [@@mel.send]
external create_element_ns : document -> string -> string -> node -> node = "createElementNS" [@@mel.send]

let document_of node = Option.value (owner_document node) ~default:document
let create_text parent text = create_text_node (document_of parent) text

(* The parent doubles as the creation options, as in Preact. *)
let create_element parent namespace tag = create_element_ns (document_of parent) namespace tag parent

external node_type : node -> int = "nodeType" [@@mel.get]

let is_comment node = node_type node = 8

type move

external move : node -> move option = "moveBefore" [@@mel.get] [@@mel.return nullable]
external move_before : node -> node -> node Js.null -> unit = "moveBefore" [@@mel.send]
external insert_before : node -> node -> node Js.null -> unit = "insertBefore" [@@mel.send]

let can_move parent = Option.is_some (move parent)
let move_before parent node before = move_before parent node (Js.Null.fromOption before)
let insert_before parent node before = insert_before parent node (Js.Null.fromOption before)

external assign : node -> string -> 'primitive -> unit = "" [@@mel.set_index]
external set_attribute : node -> string -> 'primitive -> unit = "setAttribute" [@@mel.send]

let assign node name = function
  | String value -> assign node name value
  | Int value -> assign node name value
  | Bool value -> assign node name value
  | Null | Style _ | Handler _ -> ()

let set_attribute node name = function
  | String value -> set_attribute node name value
  | Int value -> set_attribute node name value
  | Bool value -> set_attribute node name value
  | Null | Style _ | Handler _ -> ()

type style

external style : node -> style = "style" [@@mel.get]
external set_css_text : style -> string -> unit = "cssText" [@@mel.set]
external set_custom_style : style -> string -> string -> unit = "setProperty" [@@mel.send]
external assign_style : style -> string -> string -> unit = "" [@@mel.set_index]

let set_css_text node css = set_css_text (style node) css
let set_custom_style node name value = set_custom_style (style node) name value
let assign_style node name value = assign_style (style node) name value

external target : event -> node = "target" [@@mel.get]

let target_value event = value (target event)
let text (string : string) : text = string
let same_text = String.equal

external code_unit : text -> int -> int = "charCodeAt" [@@mel.send]

let fold_code_units add initial text =
  let result = ref initial in
  for i = 0 to String.length text - 1 do
    result := add !result (code_unit text i)
  done;
  !result
