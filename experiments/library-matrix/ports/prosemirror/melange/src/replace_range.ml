(* Replacements that can cover more than the given range, the way a user expects from an editor. *)

open Model

(* How far a replacement can reach out from the given range: over the whole nodes at a depth, or from before the node
   at a depth to the end of the range. *)
type target = Covering of int | From of int

let depth_of (Covering depth | From depth) = depth
let start_of at depth = Resolved_pos.start at depth
let is_isolating node = node.node_type.spec.isolating
let defines_content { spec; _ } = spec.defining || spec.defining_for_content

(* The depths at which the range covers the whole content of the nodes, the deepest first. *)
let covered_depths (from : Resolved_pos.t) (upto : Resolved_pos.t) =
  let depth_from = Resolved_pos.depth from and depth_upto = Resolved_pos.depth upto in
  let has_inline at = (Resolved_pos.parent at).node_type.inline_content in
  let siblings d =
    d = depth_from && d = depth_upto && has_inline from && has_inline upto && d > 0
    && start_of upto (d - 1) = start_of from d - 1
  in
  let is_edge d =
    start_of from d < from.pos - (depth_from - d)
    || Resolved_pos.stop upto d > upto.pos + (depth_upto - d)
    || is_isolating (Resolved_pos.node from d)
    || is_isolating (Resolved_pos.node upto d)
  in
  let covered = Dynarray.create () in
  let rec go d =
    if d >= 0 && not (is_edge d) then begin
      if start_of from d = start_of upto d || siblings d then Dynarray.add_last covered d;
      go (d - 1)
    end
  in
  go (min depth_from depth_upto);
  Dynarray.to_array covered

let is_isolated at below =
  let rec go d = d > below && (is_isolating (Resolved_pos.node at d) || go (d - 1)) in
  go (Resolved_pos.depth at)

(* The position before all nodes that a position is at the start of. *)
let leave_starts (at : Resolved_pos.t) =
  let rec go d pos = if d > 0 && pos = start_of at d then go (d - 1) (Resolved_pos.before at d) else pos in
  go (Resolved_pos.depth at) at.pos

let delete_covered tr (from : Resolved_pos.t) (upto : Resolved_pos.t) =
  let node = Resolved_pos.node from and index = Resolved_pos.index in
  let covered = covered_depths from upto in
  let rec find_covered i =
    if i = Array.length covered then None
    else
      let depth = covered.(i) and last = i = Array.length covered - 1 in
      if (last && depth = 0) || (node depth).node_type.content_match.valid_end then
        Some (start_of from depth, Resolved_pos.stop upto depth)
      else
        let above = depth - 1 in
        if depth > 0 && (last || Node.can_replace (node above) (index from above) (Resolved_pos.index_after upto above))
        then Some (Resolved_pos.before from depth, Resolved_pos.after upto depth)
        else find_covered (i + 1)
  in
  let depth_from = Resolved_pos.depth from and depth_upto = Resolved_pos.depth upto in
  let rec find_opened d =
    if d > min depth_from depth_upto then None
    else if
      from.pos - start_of from d = depth_from - d
      && upto.pos > Resolved_pos.stop from d
      && Resolved_pos.stop upto d - upto.pos <> depth_upto - d
      && start_of from (d - 1) = start_of upto (d - 1)
      && Node.can_replace (node (d - 1)) (index from (d - 1)) (index upto (d - 1))
    then Some (Resolved_pos.before from d, upto.pos)
    else find_opened (d + 1)
  in
  let start, stop =
    match find_covered 0 with
    | Some range -> range
    | None -> Option.value (find_opened 1) ~default:(from.pos, upto.pos)
  in
  Transform.delete tr start stop

(* Deletes a range, and the nodes around it that it covers. *)
let delete_range (tr : Transform.t) from upto =
  let start = Resolved_pos.resolve tr.doc from and stop = Resolved_pos.resolve tr.doc upto in
  let at_textblock_start (at : Resolved_pos.t) =
    is_textblock (Resolved_pos.parent at).node_type && at.parent_offset = 0
  in
  let inner_start at = start_of at (Resolved_pos.depth at) in
  let leaves_starts =
    at_textblock_start start && at_textblock_start stop
    && inner_start start <> inner_start stop
    &&
    let shared = Resolved_pos.shared_depth start upto in
    not (is_isolated start shared || is_isolated stop shared)
  in
  (* From the start of one textblock to the start of another: move out of the start of both. *)
  if leaves_starts then
    let resolve_outside at = Resolved_pos.resolve tr.doc (leave_starts at) in
    delete_covered tr (resolve_outside start) (resolve_outside stop)
  else delete_covered tr start stop

let rec close_fragment ?parent fragment depth old_open new_open =
  let fragment =
    if depth < old_open then
      let first = Fragment.child fragment 0 in
      let inner = close_fragment (content first) (depth + 1) old_open new_open ~parent:first in
      Fragment.replace_child fragment 0 (Fragment.copy first inner)
    else fragment
  in
  match parent with
  | Some parent when depth > new_open ->
      let state = Node.content_match_at parent 0 in
      let filled = Fragment.append (Option.get (Node_type.fill_before state fragment)) fragment in
      let state = Option.get (Content_match.match_fragment state filled) in
      Fragment.append filled (Node_type.fill_to_end state)
  | _ -> fragment

(* The targets of a replacement, and the preferred one: a covering depth that is not outside of a defining node. *)
let find_targets (from : Resolved_pos.t) upto =
  let depth_from = Resolved_pos.depth from in
  let covered = Arrays.filter (fun depth -> depth > 0) (covered_depths from upto) in
  let outside = From (depth_from + 1) in
  (* Adds the depths that [from] is at the start of behind the first target. *)
  let rec go depth pos targets preferred =
    let spec = (Resolved_pos.node from depth).node_type.spec in
    if depth = 0 || spec.defining || spec.defining_as_context || spec.isolating then (targets, preferred)
    else if Array.mem (Covering depth) targets then go (depth - 1) (pos - 1) targets (Covering depth)
    else if Resolved_pos.before from depth = pos then
      let others = Array.sub targets 1 (Array.length targets - 1) in
      go (depth - 1) (pos - 1) (Array.concat [ [| outside; From depth |]; others ]) preferred
    else go (depth - 1) (pos - 1) targets preferred
  in
  let targets = Array.append [| outside |] (Array.map (fun depth -> Covering depth) covered) in
  go depth_from (from.pos - 1) targets outside

(* The first nodes at each depth of the slice, and the depth to open it to: that of the defining textblocks directly
   above, possibly past a textblock that is not defining. *)
let find_preferred_depth (slice : Slice.t) context =
  let left_nodes = Dynarray.create () in
  let rec go fragment depth =
    if depth <= slice.open_start then begin
      let node = Fragment.first_child fragment in
      Dynarray.add_last left_nodes node;
      go (Option.fold node ~none:fragment ~some:content) (depth + 1)
    end
  in
  go slice.content 0;
  let rec search depth preferred =
    if depth < 0 then preferred
    else
      let node = Option.get (Dynarray.get left_nodes depth) in
      let defines = defines_content node.node_type in
      if defines && not (Fragment.same_markup node context) then search (depth - 1) depth
      else if defines || not (is_textblock node.node_type) then preferred
      else search (depth - 1) preferred
  in
  (left_nodes, search (slice.open_start - 1) slice.open_start)

(* Replaces larger and larger ranges, until something changes. *)
let replace_growing tr (from : Resolved_pos.t) (upto : Resolved_pos.t) slice targets =
  let start_steps = Transform.step_count tr in
  let rec attempt start stop i =
    if i >= 0 then begin
      Transform.replace tr start stop ~slice;
      if Transform.step_count tr = start_steps then
        match targets.(i) with
        | Covering depth -> attempt (Resolved_pos.before from depth) (Resolved_pos.after upto depth) (i - 1)
        | From _ -> attempt start stop (i - 1)
    end
  in
  attempt from.pos upto.pos (Array.length targets - 1)

let index_of value array =
  let rec go i = if array.(i) = value then i else go (i + 1) in
  go 0

let replace_targets tr (from : Resolved_pos.t) (upto : Resolved_pos.t) (slice : Slice.t) =
  let targets, preferred = find_targets from upto in
  let left_nodes, preferred_depth = find_preferred_depth slice (Resolved_pos.node from (depth_of preferred - 1)) in
  let count = Array.length targets in
  let preferred_index = index_of preferred targets in
  let accepts insert target =
    let depth = depth_of target - 1 in
    let index = Resolved_pos.index from depth in
    Node.can_replace_with (Resolved_pos.node from depth) index index insert.node_type ~marks:insert.marks
  in
  let rec find_target insert i =
    if i = count then None
    else
      let target = targets.((i + preferred_index) mod count) in
      if accepts insert target then Some target else find_target insert (i + 1)
  in
  (* Try each depth of the slice at each target, starting with the preferred ones. *)
  let rec find_depth i =
    if i < 0 then None
    else
      let depth = (i + preferred_depth + 1) mod (slice.open_start + 1) in
      match Option.bind (Dynarray.get left_nodes depth) (fun insert -> find_target insert 0) with
      | Some target -> Some (depth, target)
      | None -> find_depth (i - 1)
  in
  match find_depth slice.open_start with
  | None -> replace_growing tr from upto slice targets
  | Some (open_start, target) ->
      let content = close_fragment slice.content 0 slice.open_start open_start in
      let stop = match target with Covering depth -> Resolved_pos.after upto depth | From _ -> upto.pos in
      Transform.replace tr (Resolved_pos.before from (depth_of target)) stop ~slice:{ slice with content; open_start }

let replace_range (tr : Transform.t) from upto slice =
  if Slice.size slice = 0 then delete_range tr from upto
  else
    let start = Resolved_pos.resolve tr.doc from and stop = Resolved_pos.resolve tr.doc upto in
    if Fitter.fits_trivially start stop slice then Transform.step tr (Step.replace from upto slice)
    else replace_targets tr start stop slice

(* Replaces a range by a node, which goes next to its parent when [from] is at the edge of it. *)
let replace_range_with (tr : Transform.t) from upto node =
  let parent () = Resolved_pos.parent (Resolved_pos.resolve tr.doc from) in
  let point =
    if node.node_type.is_block && from = upto && (content (parent ())).size > 0 then
      Structure.insert_point tr.doc from node.node_type
    else None
  in
  let from, upto = match point with Some point -> (point, point) | None -> (from, upto) in
  replace_range tr from upto (Slice.of_node node)
