// The types of documents and schemas, which refer to each other, and what can be read off them.

type attrs = Attributes.values

type rec node = {nodeType: nodeType, attrs: attrs, marks: array<mark>, body: body}

@unboxed and body = Text(string) | Children(fragment)

/** The persistent list of a node's children. `size` counts the positions in it. */
and fragment = {
  nodes: array<node>,
  size: int,
}

and mark = {markType: markType, attrs: attrs}

/** The schema fills in the mutable fields when all types exist. */
and nodeType = {
  name: string,
  spec: Spec.node,
  schema: schema,
  attributes: Attributes.t,
  defaultAttrs: option<attrs>,
  groups: array<string>,
  isText: bool,
  isBlock: bool,
  mutable contentMatch: contentMatch,
  mutable inlineContent: bool,
  /** None for all marks. */
  mutable markSet: option<array<markType>>,
}

and markType = {
  name: string,
  rank: int,
  spec: Spec.mark,
  attributes: Attributes.t,
  /** Shared by all marks without attributes of their own. */
  mutable instance: option<mark>,
  mutable excluded: array<markType>,
}

/** A state of the automaton that a content expression compiles to. */
and contentMatch = {
  validEnd: bool,
  edges: array<edge>,
  /** The results of `findWrapping`. */
  wrappings: array<(nodeType, option<array<nodeType>>)>,
}

and edge = {accepts: nodeType, next: contentMatch}

and schema = {
  nodeTypes: Map.t<string, nodeType>,
  markTypes: Map.t<string, markType>,
  /** The inline leaf that stands for a line break in nodes that do not keep newlines. */
  mutable linebreakReplacement: option<nodeType>,
}

let emptyFragment = {nodes: [], size: 0}
let noMarks: array<mark> = []

let makeMatch = (~validEnd): contentMatch => {validEnd, edges: [], wrappings: []}

/** The match of all types without content: they are leaves. */
let emptyMatch = makeMatch(~validEnd=true)

let isInline = nodeType => !nodeType.isBlock
let isTextblock = nodeType => nodeType.isBlock && nodeType.inlineContent
let isLeaf = nodeType => nodeType.contentMatch === emptyMatch
let isAtom = nodeType => isLeaf(nodeType) || nodeType.spec.atom == Some(true)
let isCode = (nodeType: nodeType) => nodeType.spec.code == Some(true)
let isIsolating = (node: node) => node.nodeType.spec.isolating == Some(true)
let hasRequiredAttrs = (nodeType: nodeType) => nodeType.attributes->Attributes.hasRequired

/** Whether a node of this type can be made up to fill required content. */
let isGeneratable = nodeType => !(nodeType.isText || hasRequiredAttrs(nodeType))

let whitespace = (nodeType: nodeType) =>
  switch nodeType.spec.whitespace {
  | Some(whitespace) => whitespace
  | None => isCode(nodeType) ? Pre : Normal
  }

let content = (node: node) =>
  switch node.body {
  | Children(content) => content
  | Text(_) => emptyFragment
  }

let nodeSize = (node: node) =>
  switch node.body {
  | Text(text) => text->String.length
  | Children({size}) => isLeaf(node.nodeType) ? 1 : size + 2
  }
