(* Makes random edits, and keeps the running hash and the counts. *)

(* How often an operation was applied, had nothing to do, and was rejected. *)
type tally = { mutable applied : int; mutable idle : int; mutable rejected : int }

type t = {
  generator : Generator.t;
  mutable hash : int;
  rejections : Text.t Dynarray.t;
  tallies : tally array;
}

type operation = Command of Commands.t | Undo | Redo

(* The operations of an edit and their weights, in percent. *)
let operations =
  [|
    (Command Commands.type_text, 26);
    (Command Commands.backspace, 12);
    (Command Commands.delete_range, 6);
    (Command Commands.toggle_mark, 10);
    (Command Commands.split, 8);
    (Command Commands.join, 6);
    (Command Commands.wrap, 5);
    (Command Commands.lift, 5);
    (Command Commands.set_block_type, 5);
    (Command Commands.paste, 5);
    (Command Commands.insert_node, 3);
    (Command Commands.set_attrs, 3);
    (Command Commands.mark_node, 1);
    (Command Commands.move, 1);
    (Command Commands.raw, 2);
    (Undo, 1);
    (Redo, 1);
  |]

let create generator =
  let tally _ = { applied = 0; idle = 0; rejected = 0 } in
  { generator; hash = 0; rejections = Dynarray.create (); tallies = Array.map tally operations }

(* The library checks the nodes along the edges of a replacement only. When it closes an open node of a slice, the
   result can have invalid content, and undoing that step would fail later. *)
let validate doc (from, upto) =
  Node.nodes_between doc ~from ~upto (fun node _ _ ->
      Node_type.check_content node.node_type (Model.content node);
      true)

let map_anchor editing mapping from i anchor =
  let { Step_map.pos; deletion; _ } = Mapping.map_result mapping anchor ~assoc:(if i mod 2 = 1 then 1 else -1) in
  let flag bit set = if set then bit else 0 in
  let flags =
    flag 1 deletion.side
    + flag 2 (Step_map.deleted_before deletion)
    + flag 4 (Step_map.deleted_after deletion)
    + flag 8 deletion.across
  in
  editing.hash <- Hash.mix (Hash.mix editing.hash pos) flags;
  if deletion.side then from else pos

(* Makes the result of a transform the author's document, and returns the entries of its steps. *)
let commit editing (author : Author.t) (tr : Transform.t) from =
  let range = Transform.changed_range tr in
  Option.iter (validate tr.doc) range;
  let entry i step = { Author.step; inverted = Step.invert (Dynarray.get tr.docs i) step } in
  let entries = Dynarray.mapi entry tr.steps in
  let hash_entry hash { Author.step; inverted } = Hash.step (Hash.step hash step) inverted in
  let hash = Dynarray.fold_left hash_entry editing.hash entries in
  let hash_range hash ~old_start ~old_stop ~new_start ~new_stop =
    Array.fold_left Hash.mix hash [| old_start; old_stop; new_start; new_stop |]
  in
  editing.hash <- Step_map.fold hash_range hash (Dynarray.fold_left Step_map.compose Step_map.empty tr.mapping.maps);
  Dynarray.append author.log entries;
  author.anchors <- Array.mapi (map_anchor editing tr.mapping from) author.anchors;
  author.cursor <- Option.fold range ~none:from ~some:snd;
  let cursor_before = Mapping.map (Mapping.invert tr.mapping) author.cursor ~assoc:(-1) in
  editing.hash <- Hash.mix (Hash.mix editing.hash cursor_before) (Commands.size tr.doc);
  author.doc <- tr.doc;
  entries

(* Runs an operation, and returns whether it did anything. *)
let run editing (author : Author.t) operation (choice : Commands.choice) =
  let tr = Transform.create author.doc in
  let count = 1 + (choice.pick mod 16) in
  match operation with
  | Command command ->
      command editing.generator tr choice;
      let changed = Transform.is_changed tr in
      if changed then begin
        Dynarray.append author.undoable (commit editing author tr choice.from);
        Dynarray.clear author.redoable
      end;
      changed
  | Undo ->
      let entries = Author.replay tr author.undoable count Author.inverse_of in
      ignore (commit editing author tr choice.from);
      Author.move entries ~from:author.undoable ~onto:author.redoable;
      not (Dynarray.is_empty entries)
  | Redo ->
      let entries = Author.replay tr author.redoable count Author.step_of in
      ignore (commit editing author tr choice.from);
      Author.move entries ~from:author.redoable ~onto:author.undoable;
      not (Dynarray.is_empty entries)

let rec pick_operation roll i =
  let weight = snd operations.(i) in
  if roll < weight then i else pick_operation (roll - weight) (i + 1)

let edit editing (author : Author.t) =
  let random = editing.generator.random in
  let index = pick_operation (Random.below random 100) 0 in
  let jump = Random.next random in
  let at = Random.next random in
  let span = Random.next random in
  let far = Random.next random in
  let pick = Random.below random 0x10000 in
  let doc = author.doc in
  let near = author.cursor + int_of_float (at *. 41.) - 20 in
  let from =
    if jump < 0.2 then Commands.anywhere doc at else Commands.settle doc (max 0 (min (Commands.size doc) near))
  in
  let upto = Commands.after doc from (span *. span *. 24.) in
  let tally = editing.tallies.(index) in
  match run editing author (fst operations.(index)) { from; upto; span; far; pick } with
  | true -> tally.applied <- tally.applied + 1
  | false -> tally.idle <- tally.idle + 1
  | exception (Error.(Range_error message | Replace_error message | Validation_error message | Transform_error message))
    ->
      tally.rejected <- tally.rejected + 1;
      editing.hash <- Hash.text editing.hash message;
      Dynarray.add_last editing.rejections message
