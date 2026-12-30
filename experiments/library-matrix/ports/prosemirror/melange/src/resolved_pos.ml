(* A position with the nodes around it. *)

open Model

(* An ancestor of a position, the index of the child it points at, and where that child starts. *)
type path_step = { node : node; index : int; offset : int }
type t = { pos : int; path : path_step array; parent_offset : int }

let resolve_uncached doc pos =
  if pos < 0 || pos > (content doc).size then Error.range "Position %d out of range" pos;
  let path = Dynarray.create () in
  let rec go node start parent_offset =
    let index, offset = Fragment.find_index (content node) parent_offset in
    let rest = parent_offset - offset in
    Dynarray.add_last path { node; index; offset = start + offset };
    let finish () = { pos; path = Dynarray.to_array path; parent_offset } in
    if rest = 0 then finish ()
    else
      let child = Fragment.child (content node) index in
      match child.body with Text _ -> finish () | Children _ -> go child (start + offset + 1) (rest - 1)
  in
  go doc 0 pos

(* The last positions that were resolved in a document. *)
type cache = { positions : t Dynarray.t; mutable oldest : int }

let capacity = 12
let caches : (node, cache) Weak_map.t = Weak_map.create ()

let cache_of doc =
  match Weak_map.find_opt caches doc with
  | Some cache -> cache
  | None ->
      let cache = { positions = Dynarray.create (); oldest = 0 } in
      Weak_map.set caches doc cache;
      cache

let resolve doc pos =
  let cache = cache_of doc in
  let rec find i =
    if i = Dynarray.length cache.positions then None
    else
      let known = Dynarray.get cache.positions i in
      if known.pos = pos then Some known else find (i + 1)
  in
  match find 0 with
  | Some known -> known
  | None ->
      let resolved = resolve_uncached doc pos in
      if Dynarray.length cache.positions < capacity then Dynarray.add_last cache.positions resolved
      else Dynarray.set cache.positions cache.oldest resolved;
      cache.oldest <- (cache.oldest + 1) mod capacity;
      resolved

let depth at = Array.length at.path - 1
let doc at = at.path.(0).node
let node at depth = at.path.(depth).node
let index at depth = at.path.(depth).index
let parent at = node at (depth at)
let parent_index at = index at (depth at)
let text_offset at = at.pos - at.path.(depth at).offset
let index_after at d = index at d + if d = depth at && text_offset at = 0 then 0 else 1
let start at depth = if depth = 0 then 0 else at.path.(depth - 1).offset + 1
let stop at depth = start at depth + (content (node at depth)).size

let before at d =
  if d = 0 then Error.range "There is no position before the top-level node";
  if d = depth at + 1 then at.pos else at.path.(d - 1).offset

let after at d =
  if d = 0 then Error.range "There is no position after the top-level node";
  if d = depth at + 1 then at.pos else at.path.(d - 1).offset + node_size (node at d)

let child_at at index = Fragment.maybe_child (content (parent at)) index

let node_after at =
  let offset = text_offset at in
  let child = child_at at (parent_index at) in
  if offset = 0 then child else Option.map (fun node -> Fragment.cut_node node offset (node_size node)) child

let node_before at =
  let offset = text_offset at in
  if offset = 0 then child_at at (parent_index at - 1)
  else Option.map (fun node -> Fragment.cut_node node 0 offset) (child_at at (parent_index at))

(* The marks that text typed here gets. *)
let marks at =
  let index = parent_index at in
  match (child_at at (index - 1), child_at at index) with
  | None, None -> no_marks
  | _, Some around when text_offset at > 0 -> around.marks
  | before, after ->
      let main, other = match before with Some main -> (main, after) | None -> (Option.get after, None) in
      let continues mark =
        mark.mark_type.mark_spec.inclusive
        || match other with Some (other : node) -> Mark.is_in_set mark other.marks | None -> false
      in
      Array.fold_left
        (fun marks mark -> if continues mark then marks else Mark.remove_from_set mark marks)
        main.marks main.marks

(* The deepest ancestor that [pos] is also in. *)
let shared_depth at pos =
  let rec go depth = if depth = 0 || (start at depth <= pos && stop at depth >= pos) then depth else go (depth - 1) in
  go (depth at)

let to_string at =
  let step i { index; _ } = Printf.sprintf "%s_%d" (node at (i + 1)).node_type.name index in
  let steps = Array.to_list (Array.mapi step (Array.sub at.path 0 (depth at))) in
  Printf.sprintf "%s:%d" (String.concat "/" steps) at.parent_offset
