(* What the driver uses of the page, beyond the renderer's own Host. *)
open Js_of_ocaml

let element (node : Host.node) : Dom_html.element Js.t = Js.Unsafe.coerce node
let node (node : #Dom.node Js.t) : Host.node = Js.Unsafe.coerce node

type nodes = Host.node_js Dom.nodeList Js.t

let nodes (list : _ Js.t) : nodes = Js.Unsafe.coerce list
let length (nodes : nodes) = nodes##.length
let item (nodes : nodes) index = Js.Opt.get (nodes##item index) (fun () -> raise Not_found)

let append_container () =
  let container = Dom_html.createDiv Dom_html.document in
  Dom.appendChild Dom_html.document##.body container;
  node container

let query host selector =
  node (Js.Opt.get ((element host)##querySelector (Host.text selector)) (fun () -> raise Not_found))

let query_all host selector = nodes ((element host)##querySelectorAll (Host.text selector))

class type more_js = object
  method children : nodes Js.readonly_prop
  method isConnected : bool Js.t Js.readonly_prop
  method textContent : Host.text Js.readonly_prop
  method innerHTML : Host.text Js.readonly_prop
  method nodeName : Host.text Js.readonly_prop
  method dispatchEvent : Host.event -> bool Js.t Js.meth
end

let more (node : Host.node) : more_js Js.t = Js.Unsafe.coerce node
let children node = (more node)##.children
let is_connected node = Js.to_bool (more node)##.isConnected
let text_content node = (more node)##.textContent
let inner_html node = (more node)##.innerHTML
let node_name node = Js.to_string (more node)##.nodeName
let click node = (element node)##click

class type event_init = object
  method bubbles : bool Js.t Js.readonly_prop
end

let event : (Host.text -> event_init Js.t -> Host.event) Js.constr = Js.Unsafe.global##._Event

let type_text (field : Host.node) text =
  field##.value := field##.value##concat (Host.text text);
  let init = object%js val bubbles = Js._true end in
  ignore ((more field)##dispatchEvent (new%js event (Host.text "input") init))

type mutation =
  | Child_list of { target : Host.node; added : int; removed : int }
  | Attributes of { target : Host.node; name : string }
  | Character_data of { target : Host.node }

let mutation (record : MutationObserver.mutationRecord Js.t) =
  let target = node record##.target in
  match Js.to_string record##._type with
  | "childList" ->
      Child_list { target; added = record##.addedNodes##.length; removed = record##.removedNodes##.length }
  | "attributes" ->
      Attributes { target; name = Js.Opt.case record##.attributeName (Fun.const "") Js.to_string }
  | _ -> Character_data { target }

let observe host =
  MutationObserver.observe ~node:(element host)
    ~f:(fun _ _ -> ())
    ~child_list:true ~attributes:true ~character_data:true ~subtree:true ()

let take_records (observer : MutationObserver.mutationObserver Js.t) =
  List.map mutation (Array.to_list (Js.to_array observer##takeRecords))

let disconnect (observer : MutationObserver.mutationObserver Js.t) = observer##disconnect
