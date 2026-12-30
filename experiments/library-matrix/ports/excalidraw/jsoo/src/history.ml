(* Undo and redo over the element deltas, as in history.mjs of the reference, and the snapshots of
   element/store.ts that the deltas are made from. *)

type t = {
  scene : Scene.t;
  mutable snapshot : Element.t Ordered_map.t;
  undo_stack : Delta.changes Stack.t;
  redo_stack : Delta.changes Stack.t;
}

(* A snapshot of the elements that shares the copies of unchanged ones with the previous snapshot;
   the previous snapshot itself if nothing changed. *)
let capture previous elements =
  let changed = Ordered_map.create () in
  Ordered_map.iter_values
    (fun (element : Element.t) ->
      if not (Ordered_map.mem elements element.id) then
        Ordered_map.set changed element.id
          (Update.apply { Update.none with is_deleted = Some true } element))
    previous;
  Ordered_map.iter_values
    (fun (element : Element.t) ->
      match Ordered_map.find_opt previous element.id with
      | Some (before : Element.t) when before.version >= element.version -> ()
      | _ -> Ordered_map.set changed element.id element)
    elements;
  if Ordered_map.is_empty changed then previous
  else begin
    let snapshot = Ordered_map.create () in
    Ordered_map.iter_values
      (fun (element : Element.t) -> Ordered_map.set snapshot element.id element)
      previous;
    Ordered_map.iter_values
      (fun (element : Element.t) -> Ordered_map.set snapshot element.id (Element.deep_copy element))
      changed;
    snapshot
  end

let create (scene : Scene.t) =
  {
    scene;
    snapshot = capture (Ordered_map.create ()) scene.by_id;
    undo_stack = Stack.create ();
    redo_stack = Stack.create ();
  }

let record history =
  let next = capture history.snapshot history.scene.by_id in
  if next != history.snapshot then begin
    let changes = Delta.calculate history.snapshot next in
    history.snapshot <- next;
    if not (Delta.is_empty changes) then begin
      Stack.push (Delta.inverse changes) history.undo_stack;
      Stack.clear history.redo_stack
    end
  end

(* Goes through the entries of one stack until something shows, and puts their inverse on the other
   stack. *)
let travel history from target =
  let rec go elements =
    match Stack.pop_opt from with
    | None -> elements
    | Some changes ->
        let next, is_visible = Delta.apply changes elements in
        let snapshot = capture history.snapshot next in
        let latest = Delta.apply_latest changes history.snapshot snapshot in
        Stack.push (Delta.inverse (if Delta.is_empty latest then changes else latest)) target;
        history.snapshot <- snapshot;
        if is_visible then next else go next
  in
  (not (Stack.is_empty from))
  && begin
       Scene.replace_all history.scene (Ordered_map.values (go history.scene.by_id));
       true
     end

let undo history = travel history history.undo_stack history.redo_stack
let redo history = travel history history.redo_stack history.undo_stack
