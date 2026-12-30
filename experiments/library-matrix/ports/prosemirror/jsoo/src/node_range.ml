(* A flat range of siblings between two positions, at a depth that both share. *)

open Model

type t = { from : Resolved_pos.t; upto : Resolved_pos.t; depth : int }

let start range = Resolved_pos.before range.from (range.depth + 1)
let stop range = Resolved_pos.after range.upto (range.depth + 1)
let parent range = Resolved_pos.node range.from range.depth
let start_index range = Resolved_pos.index range.from range.depth
let end_index range = Resolved_pos.index_after range.upto range.depth

(* The range around two positions, in the closest ancestor that [accept] allows. As upstream, [accept] only counts when
   the positions are in order. *)
let rec around ?(accept = fun (_ : node) -> true) (from : Resolved_pos.t) (upto : Resolved_pos.t) =
  if upto.pos < from.pos then around upto from
  else
    let inside = (Resolved_pos.parent from).node_type.inline_content || from.pos = upto.pos in
    let rec go depth =
      if depth < 0 then None
      else if upto.pos <= Resolved_pos.stop from depth && accept (Resolved_pos.node from depth) then
        Some { from; upto; depth }
      else go (depth - 1)
    in
    go (Resolved_pos.depth from - if inside then 1 else 0)
