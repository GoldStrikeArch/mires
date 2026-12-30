(* What the driver uses of the page, beyond the renderer's own Host. *)
open Host

external create_element : string -> node = "createElement" [@@mel.scope "document"]
external body : node = "body" [@@mel.scope "document"]
external append_child : node -> node -> unit = "appendChild" [@@mel.send]
external query : node -> string -> node = "querySelector" [@@mel.send]
external query_all : node -> string -> node array = "querySelectorAll" [@@mel.send]
external children : node -> node array = "children" [@@mel.get]
external click : node -> unit = "click" [@@mel.send]
external is_connected : node -> bool = "isConnected" [@@mel.get]
external text_content : node -> text = "textContent" [@@mel.get]
external inner_html : node -> text = "innerHTML" [@@mel.get]
external node_name : node -> string = "nodeName" [@@mel.get]
external set_value : node -> string -> unit = "value" [@@mel.set]
external dispatch_event : node -> event -> bool = "dispatchEvent" [@@mel.send]

type event_init

external event_init : bubbles:bool -> unit -> event_init = "" [@@mel.obj]
external make_event : string -> event_init -> event = "Event" [@@mel.new]

let length = Array.length
let item nodes index = nodes.(index)

let append_container () =
  let container = create_element "div" in
  append_child body container;
  container

let type_text field text =
  set_value field (value field ^ text);
  ignore (dispatch_event field (make_event "input" (event_init ~bubbles:true ())))

type observer
type observer_init
type record

external observer_init :
  attributes:bool -> characterData:bool -> childList:bool -> subtree:bool -> unit -> observer_init = ""
[@@mel.obj]

external make_observer : (record array -> unit) -> observer = "MutationObserver" [@@mel.new]
external observe : observer -> node -> observer_init -> unit = "observe" [@@mel.send]
external take_records : observer -> record array = "takeRecords" [@@mel.send]
external disconnect : observer -> unit = "disconnect" [@@mel.send]
external record_type : record -> string = "type" [@@mel.get]
external record_target : record -> node = "target" [@@mel.get]
external added_nodes : record -> node array = "addedNodes" [@@mel.get]
external removed_nodes : record -> node array = "removedNodes" [@@mel.get]
external attribute_name : record -> string = "attributeName" [@@mel.get]

type mutation =
  | Child_list of { target : node; added : int; removed : int }
  | Attributes of { target : node; name : string }
  | Character_data of { target : node }

let mutation record =
  let target = record_target record in
  match record_type record with
  | "childList" ->
      Child_list
        { target; added = Array.length (added_nodes record); removed = Array.length (removed_nodes record) }
  | "attributes" -> Attributes { target; name = attribute_name record }
  | _ -> Character_data { target }

let observe node =
  let observer = make_observer ignore in
  observe observer node (observer_init ~attributes:true ~characterData:true ~childList:true ~subtree:true ());
  observer

let take_records observer = List.map mutation (Array.to_list (take_records observer))
