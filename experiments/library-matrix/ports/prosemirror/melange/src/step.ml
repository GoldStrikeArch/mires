(* Atomic changes of a document that can be inverted, mapped through other changes and serialized. *)

open Model

(* With [structure], a step fails when it would overwrite content, rather than only open and close tokens. *)
type replace = { from : int; upto : int; slice : Slice.t; structure : bool }

(* Replaces a range but keeps the part between [gap_from] and [gap_upto], which moves to [insert] in the slice. *)
type replace_around = {
  from : int;
  upto : int;
  gap_from : int;
  gap_upto : int;
  slice : Slice.t;
  insert : int;
  structure : bool;
}

type mark_change = Add | Remove

(* Changes one mark on the inline content of a range. *)
type inline_mark = { change : mark_change; from : int; upto : int; mark : mark }

type t =
  | Replace of replace
  | Replace_around of replace_around
  | Inline_mark of inline_mark
  | Mark_set of inline_mark array  (** Several mark steps that are applied as one. None of them moves a position. *)
  | Node_mark of { change : mark_change; pos : int; mark : mark }
  | Attr of { pos : int; attr : string; value : Json.t }
  | Doc_attr of { attr : string; value : Json.t }  (** Sets an attribute of the document node itself. *)

type outcome = Applied of node | Failed of Text.t

let replace ?(structure = false) from upto slice = Replace { from; upto; slice; structure }
let failed message = Failed (Text.of_string message)

let id = function
  | Replace _ -> "replace"
  | Replace_around _ -> "replaceAround"
  | Inline_mark { change = Add; _ } -> "addMark"
  | Inline_mark { change = Remove; _ } -> "removeMark"
  | Mark_set _ -> "markSet"
  | Node_mark { change = Add; _ } -> "addNodeMark"
  | Node_mark { change = Remove; _ } -> "removeNodeMark"
  | Attr _ -> "attr"
  | Doc_attr _ -> "docAttr"

let apply_replace doc from upto slice =
  match Replace.replace doc from upto slice with
  | doc -> Applied doc
  | exception Error.Replace_error message -> Failed message

(* Whether there is more than closing and opening tokens between two positions. *)
let content_between doc from upto =
  let start = Resolved_pos.resolve doc from in
  let children depth = content (Resolved_pos.node start depth) in
  let rec leave depth distance =
    if distance > 0 && depth > 0 && Resolved_pos.index_after start depth = Fragment.child_count (children depth) then
      leave (depth - 1) (distance - 1)
    else (depth, distance)
  in
  let rec enter next distance =
    distance > 0
    &&
    match next with
    | Some node when not (is_leaf node.node_type) -> enter (Fragment.first_child (content node)) (distance - 1)
    | _ -> true
  in
  let depth, distance = leave (Resolved_pos.depth start) (upto - from) in
  enter (Fragment.maybe_child (children depth) (Resolved_pos.index_after start depth)) distance

let rec map_inline change fragment parent =
  let map node =
    let inner = content node in
    let node = if inner.size > 0 then Fragment.copy node (map_inline change inner node) else node in
    if is_inline node.node_type then change node parent else node
  in
  Fragment.of_nodes (Array.map map fragment.nodes)

let change_marks change mark marks =
  match change with Add -> Mark.add_to_set mark marks | Remove -> Mark.remove_from_set mark marks

let apply_inline_mark doc { change; from; upto; mark } =
  let old = Slice.of_range doc from upto in
  let start = Resolved_pos.resolve doc from in
  let applies node (parent : node) =
    match change with
    | Add -> is_atom node.node_type && Node_type.allows_mark_type parent.node_type mark.mark_type
    | Remove -> true
  in
  let update (node : node) parent =
    if applies node parent then Node.with_marks node (change_marks change mark node.marks) else node
  in
  let parent = Resolved_pos.node start (Resolved_pos.shared_depth start upto) in
  apply_replace doc from upto { old with content = map_inline update old.content parent }

(* Replaces a node by [updated] without content; the content stays as the open end of the slice. *)
let replace_node doc pos updated =
  let open_end = if is_leaf updated.node_type then 0 else 1 in
  apply_replace doc pos (pos + 1) { (Slice.of_node updated) with open_end }

let with_attr { node_type; attrs; marks; _ } ?content attr value =
  match Node_type.create node_type ~attrs:(Name_map.set attr value attrs) ?content ~marks with
  | node -> Ok node
  | exception Error.Validation_error message -> Error message

let rec apply doc = function
  | Replace { from; upto; slice; structure } ->
      if structure && content_between doc from upto then failed "Structure replace would overwrite content"
      else apply_replace doc from upto slice
  | Replace_around { from; upto; gap_from; gap_upto; slice; insert; structure } -> (
      if structure && (content_between doc from gap_from || content_between doc gap_upto upto) then
        failed "Structure gap-replace would overwrite content"
      else
        let gap = Slice.of_range doc gap_from gap_upto in
        if gap.open_start > 0 || gap.open_end > 0 then failed "Gap is not a flat range"
        else
          match Slice.insert_at slice insert gap.content with
          | Some inserted -> apply_replace doc from upto inserted
          | None -> failed "Content does not fit in gap")
  | Inline_mark step -> apply_inline_mark doc step
  | Mark_set steps ->
      let apply_next outcome step =
        match outcome with Applied doc -> apply doc (Inline_mark step) | Failed _ -> outcome
      in
      Array.fold_left apply_next (Applied doc) steps
  | Node_mark { change; pos; mark } -> (
      match Node.node_at doc pos with
      | None -> failed "No node at mark step's position"
      | Some { node_type; attrs; marks; _ } ->
          replace_node doc pos (Node_type.create node_type ~attrs ~marks:(change_marks change mark marks)))
  | Attr { pos; attr; value } -> (
      match Node.node_at doc pos with
      | None -> failed "No node at attribute step's position"
      | Some node -> (
          match with_attr node attr value with Ok updated -> replace_node doc pos updated | Error message -> Failed message))
  | Doc_attr { attr; value } -> (
      match with_attr doc attr value ~content:(content doc) with
      | Ok updated -> Applied updated
      | Error message -> Failed message)

let to_map = function
  | Replace { from; upto; slice; _ } ->
      Step_map.of_ranges [| { start = from; old_size = upto - from; new_size = Slice.size slice } |]
  | Replace_around { from; upto; gap_from; gap_upto; slice; insert; _ } ->
      Step_map.of_ranges
        [|
          { start = from; old_size = gap_from - from; new_size = insert };
          { start = gap_upto; old_size = upto - gap_upto; new_size = Slice.size slice - insert };
        |]
  | Inline_mark _ | Mark_set _ | Node_mark _ | Attr _ | Doc_attr _ -> Step_map.empty

(* Adds a mark step, or extends the last one when the new one is of the same kind and starts at its end. *)
let push_mark steps (step : inline_mark) =
  match Dynarray.find_last steps with
  | Some last when last.upto = step.from && last.change = step.change && Mark.equal last.mark step.mark ->
      Dynarray.set steps (Dynarray.length steps - 1) { step with from = last.from }
  | _ -> Dynarray.add_last steps step

let invert_inline_mark doc { change; from; upto; mark } =
  let steps = Dynarray.create () in
  let push change from upto mark = push_mark steps { change; from; upto; mark } in
  Node.nodes_between doc ~from ~upto (fun node pos _ ->
      (if is_inline node.node_type && is_atom node.node_type then
         let from = max from pos and upto = min upto (pos + node_size node) in
         match change with
         | Remove -> if Mark.is_in_set mark node.marks then push Add from upto mark
         | Add ->
             let added = Mark.add_to_set mark node.marks in
             if not (Mark.same_set added node.marks) then begin
               push Remove from upto mark;
               Array.iter (fun old -> if not (Mark.is_in_set old added) then push Add from upto old) node.marks
             end);
      true);
  Dynarray.to_array steps

let invert_node_mark doc change pos mark =
  let marks = Option.map (fun (node : node) -> node.marks) (Node.node_at doc pos) in
  let node_mark change mark = Node_mark { change; pos; mark } in
  match (change, marks) with
  | Add, None -> node_mark Remove mark
  | Add, Some marks ->
      let added = Mark.add_to_set mark marks in
      if Array.length added <> Array.length marks then node_mark Remove mark
      else
        let replaced = Array.find_opt (fun old -> not (Mark.is_in_set old added)) marks in
        node_mark Add (Option.value replaced ~default:mark)
  | Remove, Some marks when Mark.is_in_set mark marks -> node_mark Add mark
  | Remove, _ -> node_mark Remove mark

(* The step that undoes a step; [doc] is the document before it. *)
let invert doc = function
  | Replace { from; upto; slice; _ } -> replace from (from + Slice.size slice) (Slice.of_range doc from upto)
  | Replace_around { from; upto; gap_from; gap_upto; slice; insert; structure } ->
      let gap = gap_upto - gap_from in
      let old = Slice.of_range doc from upto in
      Replace_around
        {
          from;
          upto = from + Slice.size slice + gap;
          gap_from = from + insert;
          gap_upto = from + insert + gap;
          slice = Slice.remove_between old (gap_from - from) (gap_upto - from);
          insert = gap_from - from;
          structure;
        }
  | Inline_mark step -> ( match invert_inline_mark doc step with [| only |] -> Inline_mark only | steps -> Mark_set steps)
  | Mark_set steps -> Mark_set (Arrays.concat_map (invert_inline_mark doc) steps)
  | Node_mark { change; pos; mark } -> invert_node_mark doc change pos mark
  | Attr { pos; attr; _ } ->
      let node = Option.get (Node.node_at doc pos) in
      Attr { pos; attr; value = Option.get (Name_map.find attr node.attrs) }
  | Doc_attr { attr; _ } -> Doc_attr { attr; value = Option.get (Name_map.find attr doc.attrs) }

let map_inline_mark mapping (step : inline_mark) =
  let from = Mapping.map mapping step.from and upto = Mapping.map mapping step.upto ~assoc:(-1) in
  if from >= upto then None else Some { step with from; upto }

(* Maps the position of a node. None if the node was deleted. *)
let map_node_position mapping pos =
  let { Step_map.pos; deletion; _ } = Mapping.map_result mapping pos in
  if Step_map.deleted_after deletion then None else Some pos

(* The step with its positions mapped, or None if its content was deleted. *)
let map mapping step =
  let map_range from upto =
    let upto = Mapping.map_result mapping upto ~assoc:(-1) in
    let from = Mapping.map_result mapping from in
    if from.deletion.across && upto.deletion.across then None else Some (from.pos, upto.pos)
  in
  let map_position pos update = Option.map update (map_node_position mapping pos) in
  match step with
  | Replace step ->
      map_range step.from step.upto |> Option.map (fun (from, upto) -> Replace { step with from; upto = max from upto })
  | Replace_around step ->
      Option.bind (map_range step.from step.upto) (fun (from, upto) ->
          let gap_from = if step.from = step.gap_from then from else Mapping.map mapping step.gap_from ~assoc:(-1) in
          let gap_upto = if step.upto = step.gap_upto then upto else Mapping.map mapping step.gap_upto in
          if gap_from < from || gap_upto > upto || gap_from > gap_upto then None
          else Some (Replace_around { step with from; upto; gap_from; gap_upto }))
  | Inline_mark step -> Option.map (fun step -> Inline_mark step) (map_inline_mark mapping step)
  | Mark_set steps -> (
      match Arrays.filter_map (map_inline_mark mapping) steps with [||] -> None | steps -> Some (Mark_set steps))
  | Node_mark step -> map_position step.pos (fun pos -> Node_mark { step with pos })
  | Attr step -> map_position step.pos (fun pos -> Attr { step with pos })
  | Doc_attr _ -> Some step

let join_slices (before : Slice.t) (after : Slice.t) =
  if Slice.size before + Slice.size after = 0 then Slice.empty
  else { after with content = Fragment.append before.content after.content; open_start = before.open_start }

(* One step with the effect of [a] and [b] after it, where that is simple. *)
let merge a b =
  match (a, b) with
  | Replace ({ structure = false; _ } as a), Replace ({ structure = false; _ } as b) ->
      if a.from + Slice.size a.slice = b.from && a.slice.open_end = 0 && b.slice.open_start = 0 then
        Some (replace a.from (a.upto + b.upto - b.from) (join_slices a.slice b.slice))
      else if b.upto = a.from && a.slice.open_start = 0 && b.slice.open_end = 0 then
        Some (replace b.from a.upto (join_slices b.slice a.slice))
      else None
  | Inline_mark a, Inline_mark b
    when a.change = b.change && Mark.equal a.mark b.mark && a.from <= b.upto && a.upto >= b.from ->
      Some (Inline_mark { a with from = min a.from b.from; upto = max a.upto b.upto })
  | _ -> None
