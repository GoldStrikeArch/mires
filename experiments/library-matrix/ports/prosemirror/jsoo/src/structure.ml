(* Changes to the block structure of a document, and the checks whether they are possible. *)

open Model

type specifier = { ty : node_type; attrs : attrs option }

let specifier ?attrs ty = { ty; attrs }
let depth = Resolved_pos.depth
let child_count node = Fragment.child_count (content node)

let around ?(insert = 1) tr ~from ~upto ~gap_from ~gap_upto slice =
  Transform.step tr (Replace_around { from; upto; gap_from; gap_upto; slice; insert; structure = true })

let can_cut node start stop =
  let count = child_count node in
  (start = 0 || Node.can_replace node start count) && (stop = count || Node.can_replace node 0 stop)

(* The depth that the content of a range can be lifted to. *)
let lift_target (range : Node_range.t) =
  let lifted =
    Fragment.cut_by_index
      (content (Node_range.parent range))
      (Node_range.start_index range) (Node_range.end_index range)
  in
  let rec search depth content_before content_after =
    let node = Resolved_pos.node range.from depth in
    let index = Resolved_pos.index range.from depth + content_before in
    let end_index = Resolved_pos.index_after range.upto depth - content_after in
    if depth < range.depth && Node.can_replace node index end_index ~replacement:lifted then Some depth
    else if depth = 0 || node.node_type.spec.isolating || not (can_cut node index end_index) then None
    else
      search (depth - 1)
        (if index > 0 then 1 else content_before)
        (if end_index < child_count node then 1 else content_after)
  in
  search range.depth 0 0

(* Moves the content of a range out of its parents up to depth [target], splitting them where needed. *)
let lift tr ({ from; upto; depth } as range : Node_range.t) target =
  let gap_from = Node_range.start range and gap_upto = Node_range.stop range in
  (* Returns the copies of the split parents, how many those are, and how many parents end at the range. *)
  let split_parents (at : Resolved_pos.t) splits =
    let rec go d copies opened closed =
      if d = target then (copies, opened, closed)
      else if opened > 0 || splits d then
        go (d - 1) (Fragment.of_node (Fragment.copy (Resolved_pos.node at d) copies)) (opened + 1) closed
      else go (d - 1) copies opened (closed + 1)
    in
    go depth Fragment.empty 0 0
  in
  let before, open_start, closed_before = split_parents from (fun d -> Resolved_pos.index from d > 0) in
  let after, open_end, closed_after =
    split_parents upto (fun d -> Resolved_pos.after upto (d + 1) < Resolved_pos.stop upto d)
  in
  around tr ~from:(gap_from - closed_before) ~upto:(gap_upto + closed_after) ~gap_from ~gap_upto
    { content = Fragment.append before after; open_start; open_end }
    ~insert:(before.size - open_start)

let find_wrapping_outside range ty =
  let parent = Node_range.parent range and start = Node_range.start_index range in
  match Content_match.find_wrapping (Node.content_match_at parent start) ty with
  | None -> None
  | Some around ->
      let outer = if Array.length around > 0 then around.(0) else ty in
      if Node.can_replace_with parent start (Node_range.end_index range) outer then Some around else None

let find_wrapping_inside range ty =
  let children = content (Node_range.parent range) and start = Node_range.start_index range in
  let first = Fragment.child children start in
  match Content_match.find_wrapping ty.content_match first.node_type with
  | None -> None
  | Some inside ->
      let last = if Array.length inside > 0 then inside.(Array.length inside - 1) else ty in
      let stop = Node_range.end_index range in
      if Node.ends_validly (Content_match.match_fragment last.content_match children ~start ~stop) then Some inside
      else None

(* The wrappers that let a node of type [ty] be put around a range, including that node. *)
let find_wrapping ?attrs range ty =
  match find_wrapping_outside range ty with
  | None -> None
  | Some around ->
      let wrappers inside = Array.concat [ Array.map specifier around; [| { ty; attrs } |]; Array.map specifier inside ] in
      Option.map wrappers (find_wrapping_inside range ty)

let wrap tr range wrappers =
  let wrap { ty; attrs } inner =
    if inner.size > 0 && not (Node.ends_validly (Content_match.match_fragment ty.content_match inner)) then
      Error.range "Wrapper type given to Transform.wrap does not form valid content of its parent wrapper";
    Fragment.of_node (Node_type.create ty ?attrs ~content:inner)
  in
  let content = Array.fold_right wrap wrappers Fragment.empty in
  let from = Node_range.start range and upto = Node_range.stop range in
  around tr ~from ~upto ~gap_from:from ~gap_upto:upto (Slice.closed content) ~insert:(Array.length wrappers)

(* What happens to line breaks when content moves between nodes that treat them differently. *)
type linebreaks = Unchanged | To_newlines | To_nodes

let linebreaks_into ty =
  match (schema_of ty).linebreak_replacement with
  | None -> Unchanged
  | Some replacement -> (
      let supported = Option.is_some (Content_match.match_type ty.content_match replacement) in
      match whitespace ty with
      | Pre when not supported -> To_newlines
      | Normal when supported -> To_nodes
      | Pre | Normal -> Unchanged)

let is_linebreak ty = Option.fold (schema_of ty).linebreak_replacement ~none:false ~some:(( == ) ty)

(* Calls [f] with each child of a node and its offset. *)
let iter_children node f =
  let visit offset child =
    f child offset;
    offset + node_size child
  in
  ignore (Array.fold_left visit 0 (content node).nodes)

let replace_newlines (tr : Transform.t) node pos map_from =
  let linebreak = Option.get (schema_of node.node_type).linebreak_replacement in
  iter_children node (fun child offset ->
      match child.body with
      | Children _ -> ()
      | Text text ->
          for i = 0 to Text.length text - 1 do
            if Mark_range.is_newline text i then
              let start = Mapping.map (Mapping.slice tr.mapping map_from) (pos + 1 + offset + i) in
              Transform.replace_with tr start (start + 1) (Node_type.create linebreak)
          done)

let replace_linebreaks (tr : Transform.t) node pos map_from =
  let newline = lazy (Schema.text (schema_of node.node_type) (Text.of_string "\n")) in
  iter_children node (fun child offset ->
      if is_linebreak child.node_type then
        let start = Mapping.map (Mapping.slice tr.mapping map_from) (pos + 1 + offset) in
        Transform.replace_with tr start (start + 1) (Lazy.force newline))

(* Puts the content between two positions in [updated], instead of in the node that it is in. *)
let replace_markup tr from upto updated =
  around tr ~from ~upto ~gap_from:(from + 1) ~gap_upto:(upto - 1) (Slice.of_node updated)

let can_change_type doc pos ty =
  let at = Resolved_pos.resolve doc pos in
  let index = Resolved_pos.parent_index at in
  Node.can_replace_with (Resolved_pos.parent at) index (index + 1) ty

let change_block_type ?attrs (tr : Transform.t) node pos ty map_from =
  let linebreaks = linebreaks_into ty in
  if linebreaks = To_newlines then replace_linebreaks tr node pos map_from;
  let start = Mapping.map (Mapping.slice tr.mapping map_from) pos in
  Mark_range.clear_incompatible tr start ty ty.content_match ~clear_newlines:(linebreaks = Unchanged);
  let mapping = Mapping.slice tr.mapping map_from in
  let updated = Node_type.create ty ?attrs ~marks:node.marks in
  replace_markup tr (Mapping.map mapping pos) (Mapping.map mapping (pos + node_size node)) updated;
  if linebreaks = To_nodes then replace_newlines tr node pos map_from

(* Changes the textblocks in a range to another type of textblock. *)
let set_block_type ?attrs (tr : Transform.t) from upto ty =
  if not (is_textblock ty) then Error.range "Type given to setBlockType should be a textblock";
  let map_from = Transform.step_count tr in
  Node.nodes_between tr.doc ~from ~upto (fun node pos _ ->
      let changes =
        is_textblock node.node_type
        && (not (Fragment.has_markup node ty ?attrs))
        && can_change_type tr.doc (Mapping.map (Mapping.slice tr.mapping map_from) pos) ty
      in
      if changes then change_block_type tr node pos ty map_from ?attrs;
      not changes)

(* Changes the type and attributes of the node at [pos]. *)
let set_node_markup ?attrs (tr : Transform.t) pos ty =
  match Node.node_at tr.doc pos with
  | None -> Error.range "No node at given position"
  | Some node ->
      let updated = Node_type.create ty ?attrs ~marks:node.marks in
      let stop = pos + node_size node in
      if is_leaf node.node_type then Transform.replace_with tr pos stop updated
      else if not (Node_type.valid_content ty (content node)) then
        Error.range "Invalid content for node type %s" ty.name
      else replace_markup tr pos stop updated

(* The specifier for a level of a split. [types_after] starts with the outermost. *)
let type_after types_after level =
  if level >= 0 && level < Array.length types_after then types_after.(level) else None

let type_or default = function Some { ty; _ } -> ty | None -> default

(* Whether the node at [pos] can be split [levels] levels up. *)
let can_split ?(levels = 1) ?(types_after = [||]) doc pos =
  let at = Resolved_pos.resolve doc pos in
  let base = depth at - levels in
  let rest node index = Fragment.cut_by_index (content node) index (child_count node) in
  let splits_inner () =
    let parent = Resolved_pos.parent at and index = Resolved_pos.parent_index at in
    let after = type_or parent.node_type (type_after types_after (Array.length types_after - 1)) in
    (not parent.node_type.spec.isolating)
    && Node.can_replace parent index (child_count parent)
    && Node_type.valid_content after (rest parent index)
  in
  let rec splits_at d =
    d = base
    ||
    let node = Resolved_pos.node at d and index = Resolved_pos.index at d in
    let level = d - base - 1 in
    (not node.node_type.spec.isolating)
    &&
    let after = type_or node.node_type (type_after types_after level) in
    let rest =
      match type_after types_after (level + 1) with
      | Some { ty; attrs } -> Fragment.replace_child (rest node index) 0 (Node_type.create ty ?attrs)
      | None -> rest node index
    in
    Node.can_replace node (index + 1) (child_count node) && Node_type.valid_content after rest && splits_at (d - 1)
  in
  let splits_base () =
    let index = Resolved_pos.index_after at base in
    let ty = type_or (Resolved_pos.node at (base + 1)).node_type (type_after types_after 0) in
    Node.can_replace_with (Resolved_pos.node at base) index index ty
  in
  base >= 0 && splits_inner () && splits_at (depth at - 1) && splits_base ()

let split ?(levels = 1) ?(types_after = [||]) (tr : Transform.t) pos =
  let at = Resolved_pos.resolve tr.doc pos in
  let rec go level before after =
    if level < 0 then Fragment.append before after
    else
      let node = Resolved_pos.node at (depth at - levels + 1 + level) in
      let after =
        match type_after types_after level with
        | Some { ty; attrs } -> Node_type.create ty ?attrs ~content:after
        | None -> Fragment.copy node after
      in
      go (level - 1) (Fragment.of_node (Fragment.copy node before)) (Fragment.of_node after)
  in
  let content = go (levels - 1) Fragment.empty Fragment.empty in
  Transform.step tr (Step.replace pos pos { content; open_start = levels; open_end = levels } ~structure:true)

let can_append_with_linebreaks (a : node) b =
  let text_type = (schema_of a.node_type).text_type in
  let append state (child : node) =
    let ty = if is_linebreak child.node_type then text_type else child.node_type in
    match Option.bind state (fun state -> Content_match.match_type state ty) with
    | Some _ as next when Node_type.allows_marks a.node_type child.marks -> next
    | _ -> None
  in
  let start = Some (Node.content_match_at a (child_count a)) in
  Node.ends_validly (Array.fold_left append start (content b).nodes)

let joinable before after =
  match (before, after) with
  | Some before, Some after -> (not (is_leaf before.node_type)) && can_append_with_linebreaks before after
  | _ -> false

let can_join doc pos =
  let at = Resolved_pos.resolve doc pos in
  let index = Resolved_pos.parent_index at in
  joinable (Resolved_pos.node_before at) (Resolved_pos.node_after at)
  && Node.can_replace (Resolved_pos.parent at) index (index + 1)

type direction = Before | After

(* The nearest position at or above [pos] where two blocks that are not textblocks can be joined: before the ancestors
   or after them. *)
let join_point doc pos direction =
  let at = Resolved_pos.resolve doc pos in
  let rec search d point =
    let node = Resolved_pos.node at d and index = Resolved_pos.index at d in
    let child = Fragment.maybe_child (content node) in
    let before, after, index =
      if d = depth at then (Resolved_pos.node_before at, Resolved_pos.node_after at, index)
      else
        let inner = Some (Resolved_pos.node at (d + 1)) in
        match direction with
        | After -> (inner, child (index + 1), index + 1)
        | Before -> (child (index - 1), inner, index)
    in
    let is_block_node = Option.fold before ~none:false ~some:(fun before -> not (is_textblock before.node_type)) in
    if is_block_node && joinable before after && Node.can_replace node index (index + 1) then Some point
    else if d = 0 then None
    else search (d - 1) (match direction with Before -> Resolved_pos.before at d | After -> Resolved_pos.after at d)
  in
  search (depth at) pos

(* Joins the blocks around [pos]. *)
let join (tr : Transform.t) pos =
  let before = Resolved_pos.resolve tr.doc (pos - 1) in
  let parent = Resolved_pos.parent before in
  let ty = parent.node_type in
  let linebreaks = if ty.inline_content then linebreaks_into ty else Unchanged in
  let before_parent at = Resolved_pos.before at (depth at) in
  let map_from = Transform.step_count tr in
  if linebreaks = To_newlines then begin
    let after = Resolved_pos.resolve tr.doc (pos + 1) in
    replace_linebreaks tr (Resolved_pos.parent after) (before_parent after) map_from
  end;
  if ty.inline_content then begin
    let state = Node.content_match_at parent (Resolved_pos.parent_index before) in
    Mark_range.clear_incompatible tr pos ty state ~clear_newlines:(linebreaks = Unchanged)
  end;
  let mapping = Mapping.slice tr.mapping map_from in
  let start = Mapping.map mapping (pos - 1) in
  Transform.step tr (Step.replace start (Mapping.map mapping (pos + 1) ~assoc:(-1)) Slice.empty ~structure:true);
  if linebreaks = To_nodes then begin
    let full = Resolved_pos.resolve tr.doc start in
    replace_newlines tr (Resolved_pos.parent full) (before_parent full) (Transform.step_count tr)
  end

type search = Found of int | Blocked | Exhausted

(* A position near [pos] where a node of type [ty] can be inserted, searching upwards at the edge of parents. *)
let insert_point doc pos ty =
  let at = Resolved_pos.resolve doc pos in
  let fits d index = Node.can_replace_with (Resolved_pos.node at d) index index ty in
  let rec before d =
    if d < 0 then Exhausted
    else
      let index = Resolved_pos.index at d in
      if fits d index then Found (Resolved_pos.before at (d + 1)) else if index > 0 then Blocked else before (d - 1)
  in
  let rec after d =
    if d < 0 then Exhausted
    else
      let index = Resolved_pos.index_after at d in
      if fits d index then Found (Resolved_pos.after at (d + 1))
      else if index < child_count (Resolved_pos.node at d) then Blocked
      else after (d - 1)
  in
  let d = depth at in
  if fits d (Resolved_pos.index at d) then Some pos
  else
    let from_start = if at.parent_offset = 0 then before (d - 1) else Exhausted in
    let at_end = at.parent_offset = (content (Resolved_pos.parent at)).size in
    match if from_start = Exhausted && at_end then after (d - 1) else from_start with
    | Found point -> Some point
    | Blocked | Exhausted -> None

(* Where a dropped slice goes: the closest position around [pos] that accepts it, if necessary wrapped. *)
let drop_point doc pos (slice : Slice.t) =
  let at = Resolved_pos.resolve doc pos in
  let dropped = Fitter.content_at slice.content slice.open_start in
  let fits node index ~wrapping =
    if wrapping then
      let first = Fragment.child dropped 0 in
      match Content_match.find_wrapping (Node.content_match_at node index) first.node_type with
      | Some wrappers when Array.length wrappers > 0 -> Node.can_replace_with node index index wrappers.(0)
      | Some _ | None -> false
    else Node.can_replace node index index ~replacement:dropped
  in
  let rec search d ~wrapping =
    if d < 0 then None
    else
      let node = Resolved_pos.node at d and index = Resolved_pos.index at d in
      let before () = if fits node index ~wrapping then Some (Resolved_pos.before at (d + 1)) else None in
      let after () = if fits node (index + 1) ~wrapping then Some (Resolved_pos.after at (d + 1)) else None in
      let first_of a b = match a () with Some _ as found -> found | None -> b () in
      let found =
        if d = depth at then if fits node index ~wrapping then Some at.pos else None
        else if at.pos * 2 <= Resolved_pos.start at (d + 1) + Resolved_pos.stop at (d + 1) then first_of before after
        else first_of after before
      in
      match found with Some _ -> found | None -> search (d - 1) ~wrapping
  in
  if slice.content.size = 0 then Some pos
  else
    match search (depth at) ~wrapping:false with
    | None when slice.open_start = 0 && Slice.size slice > 0 -> search (depth at) ~wrapping:true
    | found -> found
