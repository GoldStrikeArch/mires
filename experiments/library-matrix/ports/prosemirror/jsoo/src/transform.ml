(* A document with the steps that made it from an earlier one. *)

open Model

type t = {
  mutable doc : node;
  steps : Step.t Dynarray.t;
  docs : node Dynarray.t;  (** The documents before each step. *)
  mapping : Mapping.t;
}

let create doc = { doc; steps = Dynarray.create (); docs = Dynarray.create (); mapping = Mapping.create () }
let step_count tr = Dynarray.length tr.steps
let is_changed tr = step_count tr > 0

let maybe_step tr step =
  let outcome = Step.apply tr.doc step in
  (match outcome with
  | Applied doc ->
      Dynarray.add_last tr.docs tr.doc;
      Dynarray.add_last tr.steps step;
      Mapping.append_map tr.mapping (Step.to_map step);
      tr.doc <- doc
  | Failed _ -> ());
  outcome

(* Applies a step that must not fail. *)
let step tr step =
  match maybe_step tr step with Applied _ -> () | Failed message -> raise (Error.Transform_error message)

(* The smallest range of the current document that covers all changes. *)
let changed_range tr =
  let add changed map =
    let changed =
      Option.map (fun (from, upto) -> (Step_map.map map from, Step_map.map map upto ~assoc:(-1))) changed
    in
    Step_map.fold
      (fun changed ~old_start:_ ~old_stop:_ ~new_start ~new_stop ->
        match changed with
        | Some (from, upto) -> Some (min from new_start, max upto new_stop)
        | None -> Some (new_start, new_stop))
      changed map
  in
  Dynarray.fold_left add None tr.mapping.maps

let replace ?(slice = Slice.empty) tr from upto = Option.iter (step tr) (Fitter.replace_step tr.doc from upto slice)
let replace_with tr from upto node = replace tr from upto ~slice:(Slice.of_node node)
let delete tr from upto = replace tr from upto
let insert tr pos node = replace_with tr pos pos node
let set_node_attribute tr pos attr value = step tr (Attr { pos; attr; value })
let set_doc_attribute tr attr value = step tr (Doc_attr { attr; value })
let add_node_mark tr pos mark = step tr (Node_mark { change = Add; pos; mark })
let remove_node_mark tr pos mark = step tr (Node_mark { change = Remove; pos; mark })

(* Removes the marks of the node at [pos] that [select] chooses, the last first. *)
let remove_node_marks tr pos select =
  match Node.node_at tr.doc pos with
  | Some node ->
      let selected = Arrays.filter select node.marks in
      for i = Array.length selected - 1 downto 0 do
        remove_node_mark tr pos selected.(i)
      done
  | None -> Error.range "No node at position %d" pos
