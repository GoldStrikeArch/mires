// A piece cut out of a document. The nodes on its edges are open to the given depths.

open Model

type t = {content: fragment, openStart: int, openEnd: int}

let closed = content => {content, openStart: 0, openEnd: 0}
let empty = closed(Fragment.empty)
let fromNode = node => closed(Fragment.fromNode(node))
let size = slice => slice.content.size - slice.openStart - slice.openEnd

let between = (doc, from, to, ~includeParents=false) =>
  if from == to {
    empty
  } else {
    let start = doc->ResolvedPos.resolve(from)
    let end = doc->ResolvedPos.resolve(to)
    let depth = includeParents ? 0 : start->ResolvedPos.sharedDepth(to)
    let offset = start->ResolvedPos.start(depth)
    let content = start->ResolvedPos.node(depth)->content
    {
      content: content->Fragment.cut(from - offset, ~to=to - offset),
      openStart: ResolvedPos.depth(start) - depth,
      openEnd: ResolvedPos.depth(end) - depth,
    }
  }

/** The slice of a fragment that is as open as possible on both sides. */
let maxOpen = fragment => {
  let rec count = (fragment, side) =>
    switch side(fragment) {
    | Some(node) if !isLeaf(node.nodeType) => 1 + count(content(node), side)
    | _ => 0
    }
  {
    content: fragment,
    openStart: fragment->count(Fragment.firstChild),
    openEnd: fragment->count(Fragment.lastChild),
  }
}

let rec insertInto = (fragment, distance, insert, ~openStart, ~openEnd, ~parent=?) => {
  let (index, offset) = fragment->Fragment.findIndex(distance)
  switch fragment->Fragment.maybeChild(index) {
  | Some({body: Children(inner)} as child) if offset != distance =>
    inner
    ->insertInto(
      distance - offset - 1,
      insert,
      ~openStart=index == 0 ? openStart - 1 : 0,
      ~openEnd=index == Fragment.childCount(fragment) - 1 ? openEnd - 1 : 0,
      ~parent=child,
    )
    ->Option.map(inner => fragment->Fragment.replaceChild(index, child->Fragment.copy(inner)))
  | _ =>
    let fits =
      openStart > 0 ||
      openEnd > 0 ||
      parent->Option.mapOr(true, Node.canReplace(_, index, index, ~replacement=insert))
    fits
      ? Some(
          fragment
          ->Fragment.cut(0, ~to=distance)
          ->Fragment.append(insert)
          ->Fragment.append(fragment->Fragment.cut(distance)),
        )
      : None
  }
}

let insertAt = (slice, pos, fragment) =>
  slice.content
  ->insertInto(
    pos + slice.openStart,
    fragment,
    ~openStart=slice.openStart + 1,
    ~openEnd=slice.openEnd + 1,
  )
  ->Option.map(content => {...slice, content})

let rec removeRange = (fragment, from, to) => {
  let (index, offset) = fragment->Fragment.findIndex(from)
  let (indexTo, offsetTo) = fragment->Fragment.findIndex(to)
  switch fragment->Fragment.maybeChild(index) {
  | Some({body: Children(inner)} as child) if offset != from =>
    if index != indexTo {
      Errors.range("Removing non-flat range")
    }
    let start = offset + 1
    let inner = inner->removeRange(from - start, to - start)
    fragment->Fragment.replaceChild(index, child->Fragment.copy(inner))
  | _ =>
    switch fragment->Fragment.maybeChild(indexTo) {
    | Some({body: Children(_)}) if offsetTo != to => Errors.range("Removing non-flat range")
    | _ => ()
    }
    fragment->Fragment.cut(0, ~to=from)->Fragment.append(fragment->Fragment.cut(to))
  }
}

let removeBetween = (slice, from, to) => {
  ...slice,
  content: slice.content->removeRange(from + slice.openStart, to + slice.openStart),
}

let equal = (a, b) =>
  a.content->Fragment.equal(b.content) && a.openStart == b.openStart && a.openEnd == b.openEnd

let toString = ({content, openStart, openEnd}) =>
  `${Fragment.toString(content)}(${openStart->Int.toString},${openEnd->Int.toString})`

let toJson = ({content, openStart, openEnd}): JSON.t =>
  if content.size == 0 {
    Null
  } else {
    let json = dict{"content": Fragment.toJson(content)}
    if openStart > 0 {
      json->Dict.set("openStart", Number(openStart->Int.toFloat))
    }
    if openEnd > 0 {
      json->Dict.set("openEnd", Number(openEnd->Int.toFloat))
    }
    Object(json)
  }

let fromJson = (schema, json: option<JSON.t>) => {
  let depth = (json, name) =>
    switch json->Dict.get(name) {
    | None => 0
    | Some(JSON.Number(depth)) => depth->Float.toInt
    | Some(_) => Errors.range("Invalid input for Slice.fromJSON")
    }
  switch json {
  | None | Some(Null) => empty
  | Some(Object(json)) =>
    let openStart = json->depth("openStart")
    let openEnd = json->depth("openEnd")
    {content: schema->Node.fragmentFromJson(json->Dict.get("content")), openStart, openEnd}
  | Some(_) => Errors.range("Invalid input for Slice.fromJSON")
  }
}
