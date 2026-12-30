(* Places the content of a slice into the gap between two positions. The content of each node that is open on the left
   can be placed on its own: [frontier] holds the open nodes at the end of what has been [placed], starting with the
   ancestors of [from], and is at last joined to [upto]. What does not fit yet stays in [unplaced]; there, more nodes
   are opened, or dropped if that does not help. *)

open Model

(* An open node on the edge that content is placed at, and what it accepts next. *)
type open_node = { ty : node_type; mutable state : content_match }

type t = {
  from : Resolved_pos.t;
  upto : Resolved_pos.t;
  frontier : open_node Dynarray.t;
  mutable placed : fragment;
  mutable unplaced : Slice.t;
}

(* What makes content fit in a frontier node: nothing, nodes before it, or wrappers around it. *)
type adjustment = Fits | Inject of fragment | Wrap of node_type array

(* A place in the frontier for the content at [slice_depth]. *)
type place = { slice_depth : int; frontier_depth : int; parent : node option; adjustment : adjustment }

let depth fitter = Dynarray.length fitter.frontier - 1

let create from upto unplaced =
  let open_node depth =
    let node = Resolved_pos.node from depth in
    { ty = node.node_type; state = Node.content_match_at node (Resolved_pos.index_after from depth) }
  in
  let rec wrap placed depth =
    if depth = 0 then placed
    else wrap (Fragment.of_node (Fragment.copy (Resolved_pos.node from depth) placed)) (depth - 1)
  in
  let depth = Resolved_pos.depth from in
  { from; upto; frontier = Dynarray.init (depth + 1) open_node; placed = wrap Fragment.empty depth; unplaced }

let first_child fragment = Fragment.child fragment 0

let rec drop_from_fragment fragment depth count =
  if depth = 0 then Fragment.cut_by_index fragment count (Fragment.child_count fragment)
  else
    let first = first_child fragment in
    Fragment.replace_child fragment 0 (Fragment.copy first (drop_from_fragment (content first) (depth - 1) count))

let rec add_to_fragment fragment depth added =
  if depth = 0 then Fragment.append fragment added
  else
    let index = Fragment.child_count fragment - 1 in
    let last = Fragment.child fragment index in
    Fragment.replace_child fragment index (Fragment.copy last (add_to_fragment (content last) (depth - 1) added))

let rec content_at fragment depth =
  if depth = 0 then fragment else content_at (content (first_child fragment)) (depth - 1)

(* Fills in what is missing before the content of the nodes that are open at the start. *)
let rec close_node_start node open_start open_end =
  if open_start <= 0 then node
  else
    let children = content node in
    let children =
      if open_start = 1 then children
      else
        let open_end = if Fragment.child_count children = 1 then open_end - 1 else 0 in
        Fragment.replace_child children 0 (close_node_start (first_child children) (open_start - 1) open_end)
    in
    let start = node.node_type.content_match in
    let filled = Fragment.append (Option.get (Node_type.fill_before start children)) children in
    if open_end > 0 then Fragment.copy node filled
    else
      let state = Option.get (Content_match.match_fragment start filled) in
      Fragment.copy node (Fragment.append filled (Node_type.fill_to_end state))

(* What to add to an open node so that the content of [upto] at [depth] can follow, or with [after] only what comes
   after the child that [upto] is in. *)
let content_after_fits upto depth { ty; state } ~after =
  let node = Resolved_pos.node upto depth in
  let index = if after then Resolved_pos.index_after upto depth else Resolved_pos.index upto depth in
  let children = content node in
  let count = Fragment.child_count children in
  let rec allows_marks i =
    i = count || (Node_type.allows_marks ty (Fragment.child children i).marks && allows_marks (i + 1))
  in
  if index = count && not (Content_match.compatible_content ty node.node_type) then None
  else
    match Node_type.fill_before state children ~to_end:true ~start:index with
    | Some fit when allows_marks index -> Some fit
    | _ -> None

let open_frontier_node ?attrs ?content fitter ty =
  let top = Dynarray.get_last fitter.frontier in
  (* While closing there may be no match, as the fitted content was not counted; nothing reads it then. *)
  top.state <- Option.value (Content_match.match_type top.state ty) ~default:top.state;
  let node = Node_type.create ty ?attrs ?content in
  fitter.placed <- add_to_fragment fitter.placed (depth fitter) (Fragment.of_node node);
  Dynarray.add_last fitter.frontier { ty; state = ty.content_match }

let close_frontier_node fitter =
  let { state; _ } = Dynarray.pop_last fitter.frontier in
  let added = Node_type.fill_to_end state in
  if Fragment.child_count added > 0 then
    fitter.placed <- add_to_fragment fitter.placed (Dynarray.length fitter.frontier) added

let fit_at { ty; state } first parent ~wrapping =
  match (first, parent) with
  | Some first, _ when wrapping -> Option.map (fun types -> Wrap types) (Content_match.find_wrapping state first.node_type)
  | Some first, _ ->
      if Option.is_some (Content_match.match_type state first.node_type) then Some Fits
      else Option.map (fun fill -> Inject fill) (Node_type.fill_before state (Fragment.of_node first))
  | None, Some parent when (not wrapping) && Content_match.compatible_content ty parent.node_type -> Some Fits
  | None, _ -> None

let rec find_place fitter slice_depth ~wrapping =
  if slice_depth < 0 then None
  else
    let unplaced = fitter.unplaced.content in
    let parent = if slice_depth > 0 then Some (first_child (content_at unplaced (slice_depth - 1))) else None in
    let first = Fragment.first_child (Option.fold parent ~none:unplaced ~some:content) in
    (* When the parent itself would fit at a depth, its content does not belong further up. *)
    let parent_fits { state; _ } =
      Option.fold parent ~none:false ~some:(fun parent ->
          Option.is_some (Content_match.match_type state parent.node_type))
    in
    let rec search frontier_depth =
      if frontier_depth < 0 then None
      else
        let open_node = Dynarray.get fitter.frontier frontier_depth in
        match fit_at open_node first parent ~wrapping with
        | Some adjustment -> Some { slice_depth; frontier_depth; parent; adjustment }
        | None -> if parent_fits open_node then None else search (frontier_depth - 1)
    in
    match search (depth fitter) with
    | Some _ as found -> found
    | None -> find_place fitter (slice_depth - 1) ~wrapping

(* How deep the slice can be entered without breaking an isolating node. *)
let unisolated_depth (slice : Slice.t) =
  let rec go depth fragment open_end =
    if depth = slice.open_start then depth
    else
      let node = first_child fragment in
      let open_end = if Fragment.child_count fragment > 1 then 0 else open_end in
      if node.node_type.spec.isolating && open_end <= depth then depth else go (depth + 1) (content node) open_end
  in
  go 0 slice.content slice.open_end

(* Wrapping is only tried when there is no place without it. *)
let find_fittable fitter =
  match find_place fitter (unisolated_depth fitter.unplaced) ~wrapping:false with
  | Some _ as found -> found
  | None -> find_place fitter fitter.unplaced.open_start ~wrapping:true

(* How many nodes can be opened along one side of a fragment. *)
let rec open_depth side fragment =
  match side fragment with
  | Some child when not (is_atom child.node_type) -> 1 + open_depth side (content child)
  | _ -> 0

let open_more fitter =
  let ({ content; open_start; open_end } as slice : Slice.t) = fitter.unplaced in
  let opens = open_depth Fragment.first_child content > open_start in
  if opens then begin
    let opens_end = Slice.size slice > 1 && open_depth Fragment.last_child content > open_end in
    let open_end = if opens_end then open_end + 1 else open_end in
    fitter.unplaced <- { content; open_start = open_start + 1; open_end }
  end;
  opens

let drop_node fitter =
  let ({ content; open_start; open_end } as slice : Slice.t) = fitter.unplaced in
  let inner = content_at content open_start in
  fitter.unplaced <-
    (if Fragment.child_count inner <= 1 && open_start > 0 then
       let open_at_end = content.size - open_start <= open_start + inner.size in
       let depth = open_start - 1 in
       {
         content = drop_from_fragment content depth 1;
         open_start = depth;
         open_end = (if open_at_end then depth else open_end);
       }
     else { slice with content = drop_from_fragment content open_start 1 })

(* Opens the last of the added nodes, and [count] - 1 nodes at the end of it. *)
let rec open_added fitter node count =
  match node with
  | Some node when count > 0 ->
      let children = content node in
      let state = Node.content_match_at node (Fragment.child_count children) in
      Dynarray.add_last fitter.frontier { ty = node.node_type; state };
      open_added fitter (Fragment.last_child children) (count - 1)
  | _ -> ()

let place_nodes fitter { slice_depth; frontier_depth; parent; adjustment } =
  while depth fitter > frontier_depth do
    close_frontier_node fitter
  done;
  (match adjustment with Wrap types -> Array.iter (open_frontier_node fitter) types | Fits | Inject _ -> ());
  let slice = fitter.unplaced in
  let fragment = Option.fold parent ~none:slice.content ~some:content in
  let count = Fragment.child_count fragment in
  let open_start = slice.open_start - slice_depth in
  let target = Dynarray.get fitter.frontier frontier_depth in
  let added = Dynarray.create () in
  (match adjustment with
  | Inject fill ->
      target.state <- Option.get (Content_match.match_fragment target.state fill);
      Dynarray.append_array added fill.nodes
  | Fits | Wrap _ -> ());
  (* How many nodes stay open at the end of the fragment: zero for the parent only, less for nothing. *)
  let open_at_end = fragment.size + slice_depth - (slice.content.size - slice.open_end) in
  let rec take taken =
    let next = Fragment.maybe_child fragment taken in
    match Option.bind next (fun node -> Content_match.match_type target.state node.node_type) with
    | None -> taken
    | Some state ->
        let node = Option.get next in
        (* Drop empty open nodes. *)
        if taken = 0 && open_start > 0 && (content node).size = 0 then take 1
        else begin
          target.state <- state;
          let node = Node.with_marks node (Node_type.allowed_marks target.ty node.marks) in
          let open_start = if taken = 0 then open_start else 0 in
          let open_end = if taken = count - 1 then open_at_end else -1 in
          Dynarray.add_last added (close_node_start node open_start open_end);
          take (taken + 1)
        end
  in
  let taken = take 0 in
  let to_end = taken = count in
  let open_at_end = if to_end then open_at_end else -1 in
  let added = Fragment.of_nodes (Dynarray.to_array added) in
  fitter.placed <- add_to_fragment fitter.placed frontier_depth added;
  (* A node that was moved as a whole and is not open closes its frontier node. *)
  let same_type_as_top (parent : node) = parent.node_type == (Dynarray.get_last fitter.frontier).ty in
  if to_end && open_at_end < 0 && Option.fold parent ~none:false ~some:same_type_as_top && depth fitter > 0 then
    close_frontier_node fitter;
  open_added fitter (Fragment.last_child added) open_at_end;
  fitter.unplaced <-
    (if not to_end then
       { slice with content = drop_from_fragment slice.content slice_depth taken; open_start = slice_depth }
     else if slice_depth = 0 then Slice.empty
     else
       let depth = slice_depth - 1 in
       let open_end = if open_at_end < 0 then slice.open_end else depth in
       { content = drop_from_fragment slice.content depth 1; open_start = depth; open_end })

(* The depth at which the frontier can be joined to a position, what to add there, and the position to go on from. *)
let find_close_level fitter upto =
  let frontier = Dynarray.get fitter.frontier in
  let rec closes_above depth =
    depth < 0
    ||
    match content_after_fits upto depth (frontier depth) ~after:true with
    | Some fit -> Fragment.child_count fit = 0 && closes_above (depth - 1)
    | None -> false
  in
  let rec search level =
    if level < 0 then None
    else
      let inner = level + 1 in
      let depth = Resolved_pos.depth upto in
      let drop_inner = level < depth && Resolved_pos.stop upto inner = upto.pos + depth - inner in
      match content_after_fits upto level (frontier level) ~after:drop_inner with
      | Some fit when closes_above (level - 1) ->
          let move =
            if drop_inner then Resolved_pos.(resolve (doc upto) (after upto inner)) else upto
          in
          Some (level, fit, move)
      | _ -> search (level - 1)
  in
  search (min (depth fitter) (Resolved_pos.depth upto))

(* Where the inline content after [upto] ends, if it has to move into the frontier's textblock. *)
let must_move_inline ({ upto; _ } as fitter) =
  let top = Dynarray.get_last fitter.frontier in
  let depth_upto = Resolved_pos.depth upto in
  let joins_top () =
    depth_upto = depth fitter
    && match find_close_level fitter upto with Some (level, _, _) -> level = depth fitter | None -> false
  in
  let moves =
    is_textblock (Resolved_pos.parent upto).node_type
    && is_textblock top.ty
    && Option.is_some (content_after_fits upto depth_upto top ~after:false)
    && not (joins_top ())
  in
  let rec leave depth after =
    if depth > 1 && after = Resolved_pos.stop upto (depth - 1) then leave (depth - 1) (after + 1) else after
  in
  if moves then Some (leave depth_upto (Resolved_pos.after upto depth_upto)) else None

let close fitter upto =
  let close_at (level, fit, stop) =
    while depth fitter > level do
      close_frontier_node fitter
    done;
    if Fragment.child_count fit > 0 then fitter.placed <- add_to_fragment fitter.placed level fit;
    for depth = level + 1 to Resolved_pos.depth stop do
      let node = Resolved_pos.node stop depth in
      let start = Resolved_pos.index stop depth in
      let content = Node_type.fill_before node.node_type.content_match (content node) ~to_end:true ~start in
      open_frontier_node fitter node.node_type ~attrs:node.attrs ~content:(Option.get content)
    done;
    stop
  in
  Option.map close_at (find_close_level fitter upto)

(* Drops the nodes around the content that are open on both sides. *)
let rec close_sides content open_start open_end : Slice.t =
  if open_start > 0 && open_end > 0 && Fragment.child_count content = 1 then
    close_sides (Model.content (first_child content)) (open_start - 1) (open_end - 1)
  else { content; open_start; open_end }

let fit ({ from; upto; _ } as fitter) =
  while Slice.size fitter.unplaced > 0 do
    match find_fittable fitter with
    | Some place -> place_nodes fitter place
    | None -> if not (open_more fitter) then drop_node fitter
  done;
  (* Inline content after both the frontier and [upto] has to move into the frontier's textblock. The step is then a
     Replace_around, and the fitting goes on to the end of the textblock around [upto]. *)
  let move_inline = must_move_inline fitter in
  let depth_from = Resolved_pos.depth from in
  let placed_size = fitter.placed.size - depth fitter - depth_from in
  let target = Option.fold move_inline ~none:upto ~some:(Resolved_pos.resolve (Resolved_pos.doc from)) in
  Option.bind (close fitter target) (fun (stop : Resolved_pos.t) ->
      let slice = close_sides fitter.placed depth_from (Resolved_pos.depth stop) in
      match move_inline with
      | Some moved ->
          let gap_upto = Resolved_pos.stop upto (Resolved_pos.depth upto) in
          Some
            (Step.Replace_around
               { from = from.pos; upto = moved; gap_from = upto.pos; gap_upto; slice; insert = placed_size; structure = false })
      | None ->
          if Slice.size slice > 0 || from.pos <> upto.pos then Some (Step.replace from.pos stop.pos slice) else None)

let fits_trivially from upto (slice : Slice.t) =
  let start at = Resolved_pos.start at (Resolved_pos.depth at) in
  slice.open_start = 0 && slice.open_end = 0
  && start from = start upto
  && Node.can_replace (Resolved_pos.parent from) (Resolved_pos.parent_index from) (Resolved_pos.parent_index upto)
       ~replacement:slice.content

(* The step that replaces a range by the parts of a slice that fit there. None if nothing changes. *)
let replace_step doc from upto slice =
  if from = upto && Slice.size slice = 0 then None
  else
    let start = Resolved_pos.resolve doc from and stop = Resolved_pos.resolve doc upto in
    if fits_trivially start stop slice then Some (Step.replace from upto slice) else fit (create start stop slice)
