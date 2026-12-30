open Model

let createAttrs = (nodeType, attrs) =>
  switch (attrs, nodeType.defaultAttrs) {
  | (None, Some(defaults)) => defaults
  | _ => nodeType.attributes->Attributes.compute(attrs, ~owner=nodeType.name)
  }

let create = (nodeType, ~attrs=?, ~content=Fragment.empty, ~marks=noMarks) => {
  if nodeType.isText {
    Errors.range("NodeType.create can't construct text nodes")
  }
  {
    nodeType,
    attrs: nodeType->createAttrs(attrs),
    marks: Mark.setFrom(marks),
    body: Children(content),
  }
}

let allowsMarkType = (nodeType, markType) =>
  switch nodeType.markSet {
  | None => true
  | Some(allowed) => allowed->Array.includes(markType)
  }

let allowsMarks = (nodeType, marks: array<mark>) =>
  nodeType.markSet->Option.isNone ||
    marks->Array.every(mark => nodeType->allowsMarkType(mark.markType))

let allowedMarks = (nodeType, marks: array<mark>) =>
  nodeType->allowsMarks(marks)
    ? marks
    : marks->Array.filter(mark => nodeType->allowsMarkType(mark.markType))

let allowsContentMarks = (nodeType, content) =>
  content.nodes->Array.every(node => nodeType->allowsMarks(node.marks))

let validContent = (nodeType, content) =>
  switch nodeType.contentMatch->ContentMatch.matchFragment(content) {
  | Some({validEnd: true}) => nodeType->allowsContentMarks(content)
  | _ => false
  }

let checkContent = (nodeType, content) =>
  if !(nodeType->validContent(content)) {
    let start = content->Fragment.toString->String.slice(~start=0, ~end=50)
    Errors.range(`Invalid content for node ${nodeType.name}: ${start}`)
  }

let createChecked = (nodeType, ~attrs=?, ~content=Fragment.empty) => {
  nodeType->checkContent(content)
  {nodeType, attrs: nodeType->createAttrs(attrs), marks: noMarks, body: Children(content)}
}

/** The nodes to insert before `after` so that it matches here, and up to a valid end with `toEnd`. */
let rec fillBefore = (match, after, ~toEnd=false, ~start=0) => {
  let seen = [match]
  let rec search = (match, types) =>
    switch match->ContentMatch.matchFragment(after, ~start) {
    | Some({validEnd}) if validEnd || !toEnd =>
      Some(
        types
        ->Array.map(nodeType => createAndFill(nodeType)->Option.getOrThrow)
        ->Fragment.fromArray,
      )
    | _ =>
      match.edges->Array.findMap(({accepts: nodeType, next}) =>
        if isGeneratable(nodeType) && !(seen->Array.includes(next)) {
          seen->Array.push(next)
          search(next, types->Array.concat([nodeType]))
        } else {
          None
        }
      )
    }
  search(match, [])
}

/** Makes a node with the content that its type requires. None if that is impossible. */
and createAndFill = nodeType => {
  let attrs = nodeType->createAttrs(None)
  nodeType.contentMatch
  ->fillBefore(Fragment.empty, ~toEnd=true)
  ->Option.map(content => {nodeType, attrs, marks: noMarks, body: Children(content)})
}

/** What to add after content that ends in `match`. */
let fillToEnd = match => match->fillBefore(Fragment.empty, ~toEnd=true)->Option.getOrThrow
