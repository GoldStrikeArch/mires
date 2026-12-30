(* The seeded program of libraries/excalidraw/program.mjs. *)

type detail = { elements : Element.t array; selection : string array }

type output = {
  counts : int array;
  hashes : int array;
  hash : int;
  visible : int;
  bounds : Box.t;
  history : int * int;
  detail : detail option;
}

type action =
  | Click
  | Marquee
  | Drag
  | Resize
  | Rotate
  | Group
  | Ungroup
  | Reorder
  | Create
  | Restyle
  | Remove
  | Undo
  | Redo

(* In the order of the weights. *)
let actions =
  [| Click; Marquee; Drag; Resize; Rotate; Group; Ungroup; Reorder; Create; Restyle; Remove; Undo; Redo |]

let next_action random weights total =
  let rec choose rest i = if rest >= weights.(i) then choose (rest - weights.(i)) (i + 1) else actions.(i) in
  choose (Random.below random total) 0

let travel (editor : Editor.t) has_moved =
  if has_moved then begin
    Editor.clear_selection editor;
    editor.scene.visible
  end
  else [||]

let perform action (editor : Editor.t) history =
  let record elements =
    History.record history;
    elements
  in
  match action with
  | Undo -> travel editor (History.undo history)
  | Redo -> travel editor (History.redo history)
  | Create -> record (Editor.create_element editor)
  | _ when Arrays.is_empty editor.scene.visible -> [||]
  | Click -> Editor.click editor
  | Marquee -> Editor.marquee editor
  | Drag -> record (Editor.drag editor)
  | Resize -> record (Editor.resize editor)
  | Rotate -> record (Editor.rotate editor)
  | Group -> record (Editor.group editor)
  | Ungroup -> record (Editor.ungroup editor)
  | Reorder -> record (Editor.reorder editor)
  | Restyle -> record (Editor.restyle editor)
  | Remove -> record (Editor.remove editor)

let run (input : Input.t) =
  Seeded.reseed input.seed;
  let random = Random.create input.seed in
  let generator = Generator.create random ~prefix:input.prefix ~spread:input.spread in
  let scene = Scene.create (Array.init input.shapes (fun _ -> Generator.element generator)) in
  let history = History.create scene in
  let editor = Editor.create scene random generator input in
  let total = Array.fold_left ( + ) 0 input.weights in
  let steps =
    Array.init input.steps (fun _ ->
        let elements = perform (next_action random input.weights total) editor history in
        (Array.length elements, Hash.placements elements))
  in
  let { Scene.elements; visible; _ } = scene in
  let selection () = Array.map (fun (element : Element.t) -> element.id) (Editor.selected editor) in
  {
    counts = Array.map fst steps;
    hashes = Array.map snd steps;
    hash = Hash.scene elements;
    visible = Array.length visible;
    bounds = Element_bounds.common visible;
    history = (Stack.length history.undo_stack, Stack.length history.redo_stack);
    detail = (if input.detail then Some { elements; selection = selection () } else None);
  }
