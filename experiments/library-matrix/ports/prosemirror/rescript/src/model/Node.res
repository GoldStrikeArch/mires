open Model

let contentMatchAt = (node: node, index) =>
  node.nodeType.contentMatch
  ->ContentMatch.matchFragment(content(node), ~end=index)
  ->Option.getOrThrow(~message="contentMatchAt: the node has invalid content")

let endsValidly = match =>
  switch match {
  | Some({validEnd}) => validEnd
  | None => false
  }

let canReplace = (node: node, from, to, ~replacement=Fragment.empty) =>
  node
  ->contentMatchAt(from)
  ->ContentMatch.matchFragment(replacement)
  ->Option.flatMap(ContentMatch.matchFragment(_, content(node), ~start=to))
  ->endsValidly && node.nodeType->NodeType.allowsContentMarks(replacement)

let canReplaceWith = (node: node, from, to, nodeType, ~marks=noMarks) =>
  node.nodeType->NodeType.allowsMarks(marks) &&
    node
    ->contentMatchAt(from)
    ->ContentMatch.matchType(nodeType)
    ->Option.flatMap(ContentMatch.matchFragment(_, content(node), ~start=to))
    ->endsValidly

let withMarks = (node: node, marks) => node.marks === marks ? node : {...node, marks}

let rec nodeAt = (node, pos) => {
  let (index, offset) = content(node)->Fragment.findIndex(pos)
  switch content(node)->Fragment.maybeChild(index) {
  | Some({body: Children(_)} as child) if offset != pos => child->nodeAt(pos - offset - 1)
  | found => found
  }
}

let nodesBetween = (node, ~from, ~to, visit) =>
  content(node)->Fragment.nodesBetween(~from, ~to, ~parent=node, visit)

let rangeHasMark = (node, ~from, ~to, markType) => {
  let found = ref(false)
  if to > from {
    node->nodesBetween(~from, ~to, (node, _, _) => {
      if markType->Mark.typeIsInSet(node.marks) {
        found := true
      }
      !found.contents
    })
  }
  found.contents
}

/** Throws when the node or one below it breaks the schema. */
let rec check = ({nodeType, attrs, marks} as node: node) => {
  let owner = nodeType.name
  nodeType->NodeType.checkContent(content(node))
  nodeType.attributes->Attributes.check(attrs, ~owner, ~kind="node")
  let copy = marks->Array.reduce(noMarks, (set, mark) => {
    let {name, attributes} = mark.markType
    attributes->Attributes.check(mark.attrs, ~owner=name, ~kind="mark")
    mark->Mark.addToSet(set)
  })
  if !Mark.sameSet(copy, marks) {
    let names = marks->Array.map(mark => mark.markType.name)->Array.join(",")
    Errors.range(`Invalid collection of marks for node ${owner}: ${names}`)
  }
  content(node).nodes->Array.forEach(check)
}

let rec fromJson = (schema, json: JSON.t) =>
  switch json {
  | Object(json) =>
    let marks = switch json->Dict.get("marks") {
    | None | Some(Null) => noMarks
    | Some(Array(marks)) => marks->Array.map(mark => schema->Mark.fromJson(Some(mark)))
    | Some(_) => Errors.range("Invalid mark data for Node.fromJSON")
    }
    if json->Dict.get("type") == Some(String("text")) {
      switch json->Dict.get("text") {
      | Some(String(text)) => schema->Schema.text(text, ~marks)
      | _ => Errors.range("Invalid text node in JSON")
      }
    } else {
      let content = schema->fragmentFromJson(json->Dict.get("content"))
      schema
      ->Schema.nodeType(Mark.nameFromJson(json))
      ->NodeType.create(~attrs=?Mark.attrsFromJson(json->Dict.get("attrs")), ~content, ~marks)
    }
  | _ => Errors.range("Invalid input for Node.fromJSON")
  }

and fragmentFromJson = (schema, json) =>
  switch json {
  | None | Some(JSON.Null) => Fragment.empty
  | Some(Array(nodes)) => nodes->Array.map(fromJson(schema, _))->Fragment.fromArray
  | Some(_) => Errors.range("Invalid input for Fragment.fromJSON")
  }
