open Model

let empty = emptyFragment
let fromNode = node => {nodes: [node], size: nodeSize(node)}
let make = nodes => {nodes, size: nodes->Array.reduce(0, (size, node) => size + nodeSize(node))}
let childCount = fragment => fragment.nodes->Array.length

let child = (fragment, index) =>
  switch fragment.nodes->Array.get(index) {
  | Some(node) => node
  | None => Errors.range("Fragment.child: index out of range")
  }

let maybeChild = (fragment, index) => fragment.nodes->Array.get(index)
let firstChild = fragment => fragment.nodes->Array.get(0)
let lastChild = fragment => fragment.nodes->Array.last

let hasMarkup = (node: node, nodeType, ~attrs=?, ~marks=noMarks) =>
  node.nodeType === nodeType &&
  switch attrs->Option.orElse(nodeType.defaultAttrs) {
  | Some(attrs) => node.attrs->Attributes.equal(attrs)
  | None => node.attrs->Attributes.isEmpty
  } &&
  Mark.sameSet(node.marks, marks)

let sameMarkup = (a: node, b: node) => a->hasMarkup(b.nodeType, ~attrs=b.attrs, ~marks=b.marks)

/** The text node that two nodes join into, if both are text with the same marks. */
let joinText = (a: node, b: node) =>
  switch (a.body, b.body) {
  | (Text(before), Text(after)) if sameMarkup(a, b) => Some({...a, body: Text(before ++ after)})
  | _ => None
  }

/** Puts a node at the end of an array of nodes, or joins it with the text there. */
let push = (nodes, node) =>
  switch nodes->Array.last->Option.flatMap(joinText(_, node)) {
  | Some(joined) => nodes->Array.setUnsafe(nodes->Array.length - 1, joined)
  | None => nodes->Array.push(node)
  }

/** Joins adjacent text nodes with the same marks. */
let fromArray = nodes =>
  switch nodes {
  | [] => empty
  | _ =>
    let joined = []
    nodes->Array.forEach(push(joined, _))
    make(joined)
  }

let copy = (node: node, content) =>
  switch node.body {
  | Children(current) if current !== content => {...node, body: Children(content)}
  | Children(_) | Text(_) => node
  }

/** Calls `visit` with each node in the range, its position and its parent, if any. The children of
    a node are visited only if it returns true. */
let rec nodesBetween = (fragment, ~from, ~to, ~nodeStart=0, ~parent=?, visit) => {
  let pos = ref(0)
  let i = ref(0)
  while pos.contents < to {
    let node = fragment->child(i.contents)
    let end = pos.contents + nodeSize(node)
    if end > from && visit(node, nodeStart + pos.contents, parent) {
      let start = pos.contents + 1
      let inner = content(node)
      if inner.size > 0 {
        inner->nodesBetween(
          ~from=Math.Int.max(0, from - start),
          ~to=Math.Int.min(inner.size, to - start),
          ~nodeStart=nodeStart + start,
          ~parent=node,
          visit,
        )
      }
    }
    pos := end
    i := i.contents + 1
  }
}

let textBetween = (fragment, ~from, ~to, ~blockSeparator, ~leafText) => {
  let text = ref("")
  let first = ref(true)
  fragment->nodesBetween(~from, ~to, (node, pos, _) => {
    let {nodeType} = node
    let nodeText = switch node.body {
    | Text(text) => text->String.slice(~start=Math.Int.max(from, pos) - pos, ~end=to - pos)
    | Children(_) => isLeaf(nodeType) ? leafText : ""
    }
    let separates = (isLeaf(nodeType) && nodeText != "") || isTextblock(nodeType)
    if nodeType.isBlock && separates && blockSeparator != "" {
      if first.contents {
        first := false
      } else {
        text := text.contents ++ blockSeparator
      }
    }
    text := text.contents ++ nodeText
    true
  })
  text.contents
}

let append = (a, b) =>
  switch (lastChild(a), firstChild(b)) {
  | (_, None) => a
  | (None, _) => b
  | (Some(last), Some(first)) =>
    let nodes = a.nodes->Array.copy
    let rest = switch joinText(last, first) {
    | Some(joined) =>
      nodes->Array.setUnsafe(nodes->Array.length - 1, joined)
      b.nodes->Array.slice(~start=1)
    | None => b.nodes
    }
    {nodes: nodes->Array.concat(rest), size: a.size + b.size}
  }

let cutText = (node: node, text, from, to) =>
  from == 0 && to == text->String.length
    ? node
    : {...node, body: Text(text->String.slice(~start=from, ~end=to))}

let rec cut = (fragment, from, ~to=fragment.size) =>
  if from == 0 && to == fragment.size {
    fragment
  } else {
    let nodes = []
    let size = ref(0)
    if to > from {
      let pos = ref(0)
      let i = ref(0)
      while pos.contents < to {
        let node = fragment->child(i.contents)
        let end = pos.contents + nodeSize(node)
        if end > from {
          let node =
            pos.contents < from || end > to
              ? node->cutNode(from - pos.contents, to - pos.contents)
              : node
          nodes->Array.push(node)
          size := size.contents + nodeSize(node)
        }
        pos := end
        i := i.contents + 1
      }
    }
    {nodes, size: size.contents}
  }

/** Cuts a node at positions that are relative to its start, and can be outside of it. */
and cutNode = (node, from, to) =>
  switch node.body {
  | Text(text) => node->cutText(text, Math.Int.max(0, from), Math.Int.min(text->String.length, to))
  | Children(content) =>
    let to = Math.Int.min(content.size, to - 1)
    node->copy(content->cut(Math.Int.max(0, from - 1), ~to))
  }

let cutByIndex = (fragment, from, to) =>
  if from == to {
    empty
  } else if from == 0 && to == childCount(fragment) {
    fragment
  } else {
    make(fragment.nodes->Array.slice(~start=from, ~end=to))
  }

let replaceChild = (fragment, index, node) => {
  let current = fragment->child(index)
  if current === node {
    fragment
  } else {
    let nodes = fragment.nodes->Array.copy
    nodes->Array.setUnsafe(index, node)
    {nodes, size: fragment.size + nodeSize(node) - nodeSize(current)}
  }
}

let rec equal = (a, b) => a.nodes->Array.equal(b.nodes, equalNodes)

and equalNodes = (a: node, b: node) =>
  a === b ||
    (sameMarkup(a, b) &&
    switch (a.body, b.body) {
    | (Text(a), Text(b)) => a == b
    | (Children(a), Children(b)) => equal(a, b)
    | (Text(_) | Children(_), _) => false
    })

let rec innerToString = fragment => fragment.nodes->Array.map(nodeToString)->Array.join(", ")

and nodeToString = (node: node) => {
  let {name} = node.nodeType
  let text = switch node.body {
  | Text(text) => JSON.stringify(String(text))
  | Children(content) => content.size > 0 ? `${name}(${innerToString(content)})` : name
  }
  node.marks->Array.reduceRight(text, (inner, mark) => `${mark.markType.name}(${inner})`)
}

let toString = fragment => `<${innerToString(fragment)}>`

/** The index of the child at or after `pos`, and where it starts. */
let findIndex = (fragment, pos) =>
  if pos == 0 {
    (0, pos)
  } else if pos == fragment.size {
    (childCount(fragment), pos)
  } else if pos > fragment.size || pos < 0 {
    Errors.range(`Position ${pos->Int.toString} outside of fragment (${toString(fragment)})`)
  } else {
    let rec find = (i, start) => {
      let end = start + nodeSize(fragment->child(i))
      if end == pos {
        (i + 1, end)
      } else if end > pos {
        (i, start)
      } else {
        find(i + 1, end)
      }
    }
    find(0, 0)
  }

let rec toJson = (fragment): JSON.t =>
  switch fragment.nodes {
  | [] => Null
  | nodes => Array(nodes->Array.map(nodeToJson))
  }

and nodeToJson = (node): JSON.t => {
  let json = dict{"type": JSON.String(node.nodeType.name)}
  if !Attributes.isEmpty(node.attrs) {
    json->Dict.set("attrs", Object(node.attrs))
  }
  let content = content(node)
  if content.size > 0 {
    json->Dict.set("content", toJson(content))
  }
  if node.marks->Array.length > 0 {
    json->Dict.set("marks", Array(node.marks->Array.map(Mark.toJson)))
  }
  switch node.body {
  | Text(text) => json->Dict.set("text", String(text))
  | Children(_) => ()
  }
  Object(json)
}
