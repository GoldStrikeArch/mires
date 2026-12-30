(* An author's copy of the document, with a log of all its steps and a history that can be undone. *)

(* A step with the step that undoes it. *)
type entry = { step : Step.t; inverted : Step.t }

type t = {
  mutable doc : Model.node;
  mutable cursor : int;
  mutable anchors : int array;
  log : entry Dynarray.t;
  undoable : entry Dynarray.t;
  redoable : entry Dynarray.t;
}

let create doc =
  {
    doc;
    cursor = 0;
    anchors = [| 0; 0; 0; 0 |];
    log = Dynarray.create ();
    undoable = Dynarray.create ();
    redoable = Dynarray.create ();
  }

let step_of entry = entry.step
let inverse_of entry = entry.inverted

(* Applies up to [count] entries from the top of a history, and returns them in that order. *)
let replay tr history count direction =
  let length = Dynarray.length history in
  let entries = Dynarray.init (min count length) (fun i -> Dynarray.get history (length - 1 - i)) in
  Dynarray.iter (fun entry -> Transform.step tr (direction entry)) entries;
  entries

(* Moves replayed entries to the other history. *)
let move entries ~from ~onto =
  Dynarray.truncate from (Dynarray.length from - Dynarray.length entries);
  Dynarray.append onto entries
