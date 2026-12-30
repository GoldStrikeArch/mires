(* element/Scene.ts: the elements in their z-order, deleted ones included, and the maps over them. *)

type t = {
  mutable elements : Element.t array;
  mutable by_id : Element.t Ordered_map.t;
  mutable visible : Element.t array;
  mutable visible_by_id : Element.t Ordered_map.t;
  mutable nonce : int;  (** a new number after every change *)
}

let trigger_update scene = scene.nonce <- Seeded.integer ()

let replace_all scene elements =
  Order.sync_invalid elements;
  scene.elements <- elements;
  scene.by_id <- Element.to_map elements;
  scene.visible <- Arrays.filter (fun (element : Element.t) -> not element.is_deleted) elements;
  scene.visible_by_id <- Element.to_map scene.visible;
  trigger_update scene

let create elements =
  let empty = Ordered_map.create () in
  let scene = { elements = [||]; by_id = empty; visible = [||]; visible_by_id = empty; nonce = 0 } in
  replace_all scene elements;
  scene

let insert_at scene element position =
  let { elements; _ } = scene in
  let elements = Array.concat [ Arrays.slice elements 0 position; [| element |]; Arrays.from elements position ] in
  Order.sync_moved elements (Element.to_map [| element |]);
  replace_all scene elements

let insert scene element = insert_at scene element (Array.length scene.elements)

let position_of scene id =
  Array.find_index (fun (element : Element.t) -> String.equal element.id id) scene.elements

let mutate scene (element : Element.t) update =
  let version = element.version in
  Update.mutate element update;
  if Ordered_map.mem scene.by_id element.id && element.version <> version then trigger_update scene
