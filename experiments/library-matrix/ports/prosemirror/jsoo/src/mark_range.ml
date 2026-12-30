(* Changes the marks on a range, and clears what a new parent does not allow. *)

open Model

let add (tr : Transform.t) from upto mark =
  let added = Dynarray.create () in
  Node.nodes_between tr.doc ~from ~upto (fun node pos parent ->
      let allowed (parent : node) = Node_type.allows_mark_type parent.node_type mark.mark_type in
      if is_inline node.node_type && (not (Mark.is_in_set mark node.marks)) && Option.fold parent ~none:false ~some:allowed
      then begin
        let step : Step.inline_mark =
          { change = Add; from = max pos from; upto = min (pos + node_size node) upto; mark }
        in
        Step.push_mark added step
      end;
      true);
  Dynarray.iter (fun step -> Transform.step tr (Inline_mark step)) added

(* A mark on a run of nodes. [last] numbers the last node of the run. *)
type run = { style : mark; from : int; mutable upto : int; mutable last : int }

(* The last element that [matches]. *)
let find_last matches elements =
  let rec find i =
    if i < 0 then None
    else
      let element = Dynarray.get elements i in
      if matches element then Some element else find (i - 1)
  in
  find (Dynarray.length elements - 1)

(* Removes the marks that [select] chooses. A run of nodes with the same mark becomes one step. *)
let remove (tr : Transform.t) from upto select =
  let runs = Dynarray.create () in
  let count = ref 0 in
  Node.nodes_between tr.doc ~from ~upto (fun node pos _ ->
      if is_inline node.node_type && is_atom node.node_type then begin
        incr count;
        let stop = min (pos + node_size node) upto in
        let continues style run = run.last = !count - 1 && Mark.equal style run.style in
        let remove style =
          match find_last (continues style) runs with
          | Some run ->
              run.upto <- stop;
              run.last <- !count
          | None -> Dynarray.add_last runs { style; from = max pos from; upto = stop; last = !count }
        in
        Array.iter remove (Arrays.filter select node.marks)
      end;
      true);
  let remove { style; from; upto; _ } = Transform.step tr (Inline_mark { change = Remove; from; upto; mark = style }) in
  Dynarray.iter remove runs

let is_newline text i =
  let unit = Text.unit_at text i in
  unit = Char.code '\n' || unit = Char.code '\r'

(* The line breaks in a text, with CR LF as one, as (start, stop). *)
let newlines text =
  let length = Text.length text in
  let is char i = i < length && Text.unit_at text i = Char.code char in
  let found = Dynarray.create () in
  let rec go i =
    if i < length then begin
      let stop = if is '\r' i && is '\n' (i + 1) then i + 2 else i + 1 in
      if is_newline text i then Dynarray.add_last found (i, stop);
      go stop
    end
  in
  go 0;
  found

(* Removes what a node of type [ty] cannot hold from the node at [pos], whose content is to match from [start]. *)
let clear_incompatible (tr : Transform.t) pos ty start ~clear_newlines =
  let replacements = Dynarray.create () in
  let clear_child (state, from) (child : node) =
    let upto = from + node_size child in
    match Content_match.match_type state child.node_type with
    | None ->
        Dynarray.add_last replacements (Step.replace from upto Slice.empty);
        (state, upto)
    | Some state ->
        Array.iter
          (fun mark ->
            if not (Node_type.allows_mark_type ty mark.mark_type) then
              Transform.step tr (Inline_mark { change = Remove; from; upto; mark }))
          child.marks;
        (match child.body with
        | Text text when clear_newlines && whitespace ty <> Pre ->
            let space =
              lazy
                (let marks = Node_type.allowed_marks ty child.marks in
                 Slice.of_node (Schema.text (schema_of ty) (Text.of_string " ") ~marks))
            in
            Dynarray.iter
              (fun (start, stop) ->
                Dynarray.add_last replacements (Step.replace (from + start) (from + stop) (Lazy.force space)))
              (newlines text)
        | _ -> ());
        (state, upto)
  in
  let node = Option.get (Node.node_at tr.doc pos) in
  let state, stop = Array.fold_left clear_child (start, pos + 1) (content node).nodes in
  if not state.valid_end then Transform.replace tr stop stop ~slice:(Slice.closed (Node_type.fill_to_end state));
  for i = Dynarray.length replacements - 1 downto 0 do
    Transform.step tr (Dynarray.get replacements i)
  done
