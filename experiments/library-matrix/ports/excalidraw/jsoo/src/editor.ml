(* The pointer and menu actions of the editor over one scene, as in editor.mjs of the reference. Each
   returns the elements it hit or changed. *)

type t = {
  scene : Scene.t;
  random : Random.t;
  generator : Generator.t;
  spread : float;
  marquee : float;
  moves : int;
  mutable selection : Selection.t;
  mutable groups : int;
}

let hit_threshold = 10.

let create scene random generator ({ spread; marquee; moves; _ } : Input.t) =
  { scene; random; generator; spread; marquee; moves; selection = Selection.empty (); groups = 0 }

let select editor ids =
  editor.selection <- Selection.of_elements ids editor.scene.visible editor.selection

let clear_selection editor = select editor (Selection.ids_of [||])
let selected editor = Selection.elements editor.selection.element_ids editor.scene.visible

(* The selection, or a click on some element when there is none. *)
let grab editor =
  if Arrays.is_empty (selected editor) then
    select editor (Selection.ids_of [| Random.pick editor.random editor.scene.visible |]);
  selected editor

(* What pointer down keeps for the length of a gesture. *)
let originals editor = Element.to_map (Array.map Element.deep_copy editor.scene.visible)

let point_near_element { scene; random; spread; _ } =
  let x = Random.next random *. spread in
  let y = Random.next random *. spread in
  if Random.is_one_in random 4 then { Point.x; y }
  else
    let near = Random.pick random scene.visible in
    let x = near.x +. (((Random.next random *. 1.2) -. 0.1) *. near.width) in
    let y = near.y +. (((Random.next random *. 1.2) -. 0.1) *. near.height) in
    { x; y }

let click editor =
  let point = point_near_element editor in
  let hits = Arrays.filter (fun element -> Hit_test.hits element point ~threshold:hit_threshold) editor.scene.visible in
  let count = Array.length hits in
  let target =
    if count < 2 then Arrays.last hits
    else
      (* A hit in the margin of the top element gives way to the one below it. *)
      let top = hits.(count - 1) in
      Some (if Hit_test.hits top point ~threshold:(hit_threshold /. 2.) then top else hits.(count - 2))
  in
  let extend = Random.is_one_in editor.random 3 in
  (match target with
  | Some target ->
      let clicked = Selection.ids_of [| target |] in
      select editor (if extend then Selection.merge editor.selection.element_ids clicked else clicked)
  | None -> if not extend then clear_selection editor);
  hits

let marquee editor =
  let { random; spread; marquee; scene; _ } = editor in
  let x = Random.next random *. spread in
  let y = Random.next random *. spread in
  let width = Random.next random *. marquee in
  let height = Random.next random *. marquee in
  let box = Element.make ~id:"selection" ~kind:Selection ~x ~y ~width ~height () in
  select editor (Selection.ids_of (Selection.in_box box scene.visible));
  selected editor

let drag editor =
  let { random; scene; moves; _ } = editor in
  let elements = grab editor in
  let originals = originals editor in
  let grid_size = if Random.is_one_in random 4 then Some 20. else None in
  let offset = ref Point.origin in
  for _ = 1 to moves do
    let x = !offset.x +. ((Random.next random -. 0.5) *. 80.) in
    let y = !offset.y +. ((Random.next random -. 0.5) *. 80.) in
    offset := { x; y };
    Drag.move scene elements originals !offset grid_size
  done;
  elements

let transform editor apply =
  let { random; scene; moves; _ } = editor in
  let elements = grab editor in
  let originals = originals editor in
  let center = Box.middle (Element_bounds.common elements) in
  let discrete_angle = Random.is_one_in random 4 in
  let from_center = Random.is_one_in random 4 in
  let keep_ratio = Random.is_one_in random 3 in
  let options = { Handle.discrete_angle; from_center; keep_ratio } in
  for _ = 1 to moves do
    let x = center.x +. ((Random.next random -. 0.5) *. 600.) in
    let y = center.y +. ((Random.next random -. 0.5) *. 600.) in
    apply scene elements originals { Point.x; y } center options
  done;
  elements

let resize editor =
  let handle = Random.pick editor.random Handle.[| N; S; E; W; Ne; Nw; Se; Sw |] in
  transform editor (fun scene elements originals pointer _ options ->
      Resize_many.resize scene elements originals handle pointer options)

let rotate editor = transform editor Rotate.rotate

let is_one_group { selection; scene; _ } elements =
  match Selection.selected_groups selection with
  | [| group_id |] ->
      let members = Selection.ids_of (Selection.elements_in_group group_id scene.elements) in
      Array.for_all (fun (element : Element.t) -> String_table.mem members element.id) elements
  | _ -> false

let group editor =
  let { scene; _ } = editor in
  let elements = grab editor in
  if Array.length elements < 2 || is_one_group editor elements then [||]
  else begin
    let group_id = "g" ^ string_of_int editor.groups in
    editor.groups <- editor.groups + 1;
    let chosen = Selection.ids_of elements in
    let add_group (element : Element.t) =
      if String_table.mem chosen element.id then
        let group_ids = Array.append element.group_ids [| group_id |] in
        Update.apply { Update.none with group_ids = Some group_ids } element
      else element
    in
    let grouped = Array.map add_group scene.elements in
    (* The group takes the place of its highest element. *)
    let members = Selection.elements_in_group group_id grouped in
    let last = Arrays.find_last_index (Element.is_in_group group_id) grouped in
    let before =
      Arrays.filter
        (fun element -> not (Element.is_in_group group_id element))
        (Arrays.slice grouped 0 last)
    in
    let reordered = Array.concat [ before; members; Arrays.from grouped (last + 1) ] in
    Order.sync_moved reordered (Element.to_map members);
    Scene.replace_all scene reordered;
    editor.selection <- Selection.with_group editor.selection group_id scene.visible;
    selected editor
  end

let ungroup editor =
  let { scene; selection; _ } = editor in
  if Arrays.is_empty (Selection.selected_groups selection) then [||]
  else begin
    let elements = selected editor in
    let remove_groups (element : Element.t) =
      let group_ids = Arrays.filter (fun id -> not (Selection.has_group selection id)) element.group_ids in
      if Array.length group_ids = Array.length element.group_ids then element
      else Update.apply { Update.none with group_ids = Some group_ids } element
    in
    Scene.replace_all scene (Array.map remove_groups scene.elements);
    select editor selection.element_ids;
    elements
  end

let reorder editor =
  let { scene; random; _ } = editor in
  ignore (grab editor);
  (* One step is the common case: it is the one that makes the indices longer. *)
  let move, direction =
    match Random.below random 6 with
    | 0 | 2 -> (Zindex.move_by_one, Zindex.Left)
    | 1 | 3 -> (Zindex.move_by_one, Right)
    | 4 -> (Zindex.move_to_end, Left)
    | _ -> (Zindex.move_to_end, Right)
  in
  Scene.replace_all scene (move scene.elements editor.selection.element_ids direction);
  selected editor

let create_element editor =
  let { scene; random; generator; _ } = editor in
  let element = Generator.element generator in
  let selected = selected editor in
  (* Mostly right below the selection, which makes the indices longer; otherwise on top. *)
  let position =
    if Arrays.is_empty selected || Random.is_one_in random 8 then None
    else Scene.position_of scene selected.(0).id
  in
  (match position with
  | Some position -> Scene.insert_at scene element position
  | None -> Scene.insert scene element);
  select editor (Selection.ids_of [| element |]);
  [| element |]

(* Replaces the selected elements by changed ones. *)
let update editor change =
  let { scene; selection; _ } = editor in
  Scene.replace_all scene
    (Array.map
       (fun (element : Element.t) ->
         if String_table.mem selection.element_ids element.id then Update.apply (change element) element
         else element)
       scene.elements)

let restyle editor =
  let { random; _ } = editor in
  ignore (grab editor);
  (match Random.below random 3 with
  | 0 ->
      let background_color = Some (Random.pick random Generator.colors) in
      update editor (fun _ -> { Update.none with background_color })
  | 1 ->
      let stroke_width = Some (1 + Random.below random 4) in
      update editor (fun _ -> { Update.none with stroke_width })
  | _ ->
      let is_round = Random.is_one_in random 2 in
      update editor (fun { kind; _ } ->
          let roundness = if is_round then Generator.roundness_of kind else Sharp in
          { Update.none with roundness = Some roundness }));
  selected editor

let remove editor =
  let elements = grab editor in
  update editor (fun _ -> { Update.none with is_deleted = Some true });
  clear_selection editor;
  elements
