(* Replaces a part of a document by a slice, and joins the nodes that are open on both sides. *)

open Model

let check_join (main : node) (sub : node) =
  if not (Content_match.compatible_content sub.node_type main.node_type) then
    Error.replace "Cannot join %s onto %s" sub.node_type.name main.node_type.name

let joinable before after depth =
  let node = Resolved_pos.node before depth in
  check_join node (Resolved_pos.node after depth);
  node

let close (node : node) content =
  if not (Node_type.valid_content node.node_type content) then
    Error.replace "Invalid content for node %s" node.node_type.name;
  Fragment.copy node content

(* The functions below add the nodes of a new fragment to [nodes]. *)

let push_range nodes fragment first stop =
  for i = first to stop - 1 do
    Fragment.push nodes (Fragment.child fragment i)
  done

let push_text_before nodes (at : Resolved_pos.t) depth =
  if Resolved_pos.depth at = depth && Resolved_pos.text_offset at > 0 then
    Option.iter (Fragment.push nodes) (Resolved_pos.node_before at)

(* Adds the children of the node at [depth] that are before a position. *)
let push_before nodes at depth =
  push_range nodes (content (Resolved_pos.node at depth)) 0 (Resolved_pos.index at depth);
  push_text_before nodes at depth

(* Adds the children of the node at [depth] that are after a position, up to index [stop]. *)
let push_from nodes at depth fragment stop =
  let index = Resolved_pos.index at depth in
  if Resolved_pos.depth at > depth then push_range nodes fragment (index + 1) stop
  else if Resolved_pos.text_offset at > 0 then begin
    Option.iter (Fragment.push nodes) (Resolved_pos.node_after at);
    push_range nodes fragment (index + 1) stop
  end
  else push_range nodes fragment index stop

let push_after nodes at depth =
  let fragment = content (Resolved_pos.node at depth) in
  push_from nodes at depth fragment (Fragment.child_count fragment)

let push_between nodes start stop depth =
  push_from nodes start depth (content (Resolved_pos.node stop depth)) (Resolved_pos.index stop depth);
  push_text_before nodes stop depth

let rec replace_two_way from upto depth =
  let nodes = Dynarray.create () in
  push_before nodes from depth;
  if Resolved_pos.depth from > depth then begin
    let node = joinable from upto (depth + 1) in
    Fragment.push nodes (close node (replace_two_way from upto (depth + 1)))
  end;
  push_after nodes upto depth;
  Fragment.of_array (Dynarray.to_array nodes)

let rec replace_three_way from start stop upto depth =
  let inner = depth + 1 in
  let open_start = if Resolved_pos.depth from > depth then Some (joinable from start inner) else None in
  let open_end = if Resolved_pos.depth upto > depth then Some (joinable stop upto inner) else None in
  let nodes = Dynarray.create () in
  push_before nodes from depth;
  (match (open_start, open_end) with
  | Some left, Some right when Resolved_pos.index start depth = Resolved_pos.index stop depth ->
      check_join left right;
      Fragment.push nodes (close left (replace_three_way from start stop upto inner))
  | _ ->
      let join from upto node = Fragment.push nodes (close node (replace_two_way from upto inner)) in
      Option.iter (join from start) open_start;
      push_between nodes start stop depth;
      Option.iter (join stop upto) open_end);
  push_after nodes upto depth;
  Fragment.of_array (Dynarray.to_array nodes)

(* Wraps the slice in the ancestors it goes into, so that its ends resolve to the same depths. *)
let prepare_slice (slice : Slice.t) along =
  let extra = Resolved_pos.depth along - slice.open_start in
  let rec wrap node depth =
    if depth < 0 then node
    else wrap (Fragment.copy (Resolved_pos.node along depth) (Fragment.of_node node)) (depth - 1)
  in
  let node = wrap (Fragment.copy (Resolved_pos.node along extra) slice.content) (extra - 1) in
  ( Resolved_pos.resolve_uncached node (slice.open_start + extra),
    Resolved_pos.resolve_uncached node ((content node).size - slice.open_end - extra) )

let rec replace_outer (from : Resolved_pos.t) (upto : Resolved_pos.t) (slice : Slice.t) depth =
  let index = Resolved_pos.index from depth in
  let node = Resolved_pos.node from depth in
  if index = Resolved_pos.index upto depth && depth < Resolved_pos.depth from - slice.open_start then
    let inner = replace_outer from upto slice (depth + 1) in
    Fragment.copy node (Fragment.replace_child (content node) index inner)
  else if slice.content.size = 0 then close node (replace_two_way from upto depth)
  else if
    slice.open_start = 0 && slice.open_end = 0
    && Resolved_pos.depth from = depth
    && Resolved_pos.depth upto = depth
  then
    let before = Fragment.append (Fragment.cut (content node) 0 ~upto:from.parent_offset) slice.content in
    close node (Fragment.append before (Fragment.cut (content node) upto.parent_offset))
  else
    let start, stop = prepare_slice slice from in
    close node (replace_three_way from start stop upto depth)

let replace doc from upto (slice : Slice.t) =
  let from = Resolved_pos.resolve doc from and upto = Resolved_pos.resolve doc upto in
  let depth_from = Resolved_pos.depth from and depth_upto = Resolved_pos.depth upto in
  if slice.open_start > depth_from then Error.replace "Inserted content deeper than insertion position";
  if depth_from - slice.open_start <> depth_upto - slice.open_end then Error.replace "Inconsistent open depths";
  replace_outer from upto slice 0
