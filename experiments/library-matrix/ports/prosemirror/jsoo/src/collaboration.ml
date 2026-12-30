(* Two authors who edit the same document at the same time. *)

(* Merges the steps that can be merged with the one before them. *)
let compress (entries : Author.entry Dynarray.t) =
  let merged = Dynarray.create () in
  Dynarray.iter
    (fun entry ->
      let step = Author.step_of entry in
      let last = Dynarray.find_last merged in
      match Option.bind last (fun last -> Step.merge last step) with
      | Some both -> Dynarray.set merged (Dynarray.length merged - 1) both
      | None -> Dynarray.add_last merged step)
    entries;
  merged

(* Moves the steps of one author over those of another, as prosemirror-collab does: undo them, apply the other steps,
   and apply what is left of them after mapping. A step mirrors the map that undid it. *)
let rebase (tr : Transform.t) (entries : Author.entry Dynarray.t) over =
  let count = Dynarray.length entries in
  for i = count - 1 downto 0 do
    Transform.step tr (Author.inverse_of (Dynarray.get entries i))
  done;
  Dynarray.iter (Transform.step tr) over;
  let rebased = Dynarray.create () in
  let rebase_entry i entry =
    let map_from = count - i in
    let mapped = Step.map (Mapping.slice tr.mapping map_from) (Author.step_of entry) in
    match Option.map (fun step -> (step, Transform.maybe_step tr step)) mapped with
    | Some (step, Applied _) ->
        Mapping.set_mirror tr.mapping (map_from - 1) (Transform.step_count tr - 1);
        Dynarray.add_last rebased step
    | Some (_, Failed _) | None -> ()
  in
  Dynarray.iteri rebase_entry entries;
  rebased

(* What one round of concurrent editing did. *)
type round = {
  first : int;
  sent : int;
  second : int;
  rebased : Step.t Dynarray.t;
  cursor : int;
  doc : Model.node;
  equal : bool;
}

(* The steps of the second author are rebased over those of the first. *)
let collaborate schema (editing : Editing.t) base burst =
  let first = Author.create base and second = Author.create base in
  for _ = 1 to burst do
    Editing.edit editing first
  done;
  for _ = 1 to burst do
    Editing.edit editing second
  done;
  let sent = Dynarray.map (fun step -> Step_json.of_json schema (Step_json.to_json step)) (compress first.log) in
  let tr = Transform.create second.doc in
  let rebased = rebase tr second.log sent in
  editing.hash <- Dynarray.fold_left Hash.step editing.hash rebased;
  let received = Transform.create first.doc in
  Dynarray.iter (Transform.step received) rebased;
  {
    first = Dynarray.length first.log;
    sent = Dynarray.length sent;
    second = Dynarray.length second.log;
    rebased;
    cursor = Mapping.map tr.mapping second.cursor;
    doc = tr.doc;
    equal = Fragment.equal_node received.doc tr.doc;
  }
