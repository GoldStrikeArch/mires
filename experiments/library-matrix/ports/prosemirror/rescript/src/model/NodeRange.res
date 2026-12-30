// A flat range of siblings between two positions, at a depth that both share.

type t = {from: ResolvedPos.t, to: ResolvedPos.t, depth: int}

let start = range => range.from->ResolvedPos.before(range.depth + 1)
let end = range => range.to->ResolvedPos.after(range.depth + 1)
let parent = range => range.from->ResolvedPos.node(range.depth)
let startIndex = range => range.from->ResolvedPos.index(range.depth)
let endIndex = range => range.to->ResolvedPos.indexAfter(range.depth)

/** The range around two positions, in the closest ancestor that `accept` allows. As upstream,
    `accept` only counts when the positions are in order. */
let rec around = (from: ResolvedPos.t, to: ResolvedPos.t, ~accept=_ => true) =>
  if to.pos < from.pos {
    around(to, from)
  } else {
    let isInside = ResolvedPos.parent(from).nodeType.inlineContent || from.pos == to.pos
    let rec go = depth =>
      if depth < 0 {
        None
      } else if to.pos <= from->ResolvedPos.end(depth) && accept(from->ResolvedPos.node(depth)) {
        Some({from, to, depth})
      } else {
        go(depth - 1)
      }
    go(ResolvedPos.depth(from) - (isInside ? 1 : 0))
  }
