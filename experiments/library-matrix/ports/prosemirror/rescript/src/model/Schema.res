open Model

let nodeType = (schema, name) =>
  switch schema.nodeTypes->Map.get(name) {
  | Some(nodeType) => nodeType
  | None => Errors.range(`Unknown node type: ${name}`)
  }

let markType = (schema, name) =>
  switch schema.markTypes->Map.get(name) {
  | Some(markType) => markType
  | None => Errors.range(`Unknown mark type: ${name}`)
  }

let text = (schema, text, ~marks=noMarks) => {
  if text == "" {
    Errors.range("Empty text nodes are not allowed")
  }
  let nodeType = schema->nodeType("text")
  {
    nodeType,
    attrs: nodeType->NodeType.createAttrs(None),
    marks: Mark.setFrom(marks),
    body: Text(text),
  }
}

let node = (schema, name, ~attrs=?, ~content=?) =>
  schema->nodeType(name)->NodeType.createChecked(~attrs?, ~content?)

let addNodeType = (schema, name, spec: Spec.node) => {
  let attributes = Attributes.fromSpecs(spec.attrs)
  let isText = name == "text"
  schema.nodeTypes->Map.set(
    name,
    {
      name,
      spec,
      schema,
      attributes,
      defaultAttrs: Attributes.defaults(attributes),
      groups: Spec.groups(spec.group),
      isText,
      isBlock: !(spec.inline == Some(true) || isText),
      contentMatch: emptyMatch,
      inlineContent: false,
      markSet: None,
    },
  )
}

let addMarkType = (schema, name, spec: Spec.mark, rank) => {
  let attributes = Attributes.fromSpecs(spec.attrs)
  let markType = {name, rank, spec, attributes, instance: None, excluded: []}
  markType.instance = Attributes.defaults(attributes)->Option.map(attrs => {markType, attrs})
  schema.markTypes->Map.set(name, markType)
}

let gatherMarks = (schema, names) =>
  names->Array.flatMap(name =>
    switch schema.markTypes->Map.get(name) {
    | Some(markType) => [markType]
    | None =>
      let types =
        schema.markTypes
        ->Map.values
        ->Array.fromIterator
        ->Array.filter(({spec}) => name == "_" || Spec.groups(spec.group)->Array.includes(name))
      if types->Array.length == 0 {
        Errors.range(`Unknown mark type: '${name}'`)
      }
      types
    }
  )

let make = (~nodes: dict<Spec.node>, ~marks: dict<Spec.mark>) => {
  let schema = {nodeTypes: Map.make(), markTypes: Map.make(), linebreakReplacement: None}
  nodes->Dict.forEachWithKey((spec, name) => schema->addNodeType(name, spec))
  marks
  ->Dict.toArray
  ->Array.forEachWithIndex(((name, spec), i) => schema->addMarkType(name, spec, i))

  // Types with the same content expression share its automaton.
  let matches = Map.make()
  let contentMatch = source =>
    switch matches->Map.get(source) {
    | Some(match) => match
    | None =>
      let match = ContentMatch.parse(source, schema.nodeTypes)
      matches->Map.set(source, match)
      match
    }
  schema.nodeTypes->Map.forEach(nodeType => {
    nodeType.contentMatch = contentMatch(nodeType.spec.content->Option.getOr(""))
    nodeType.inlineContent = ContentMatch.hasInlineContent(nodeType.contentMatch)
    if nodeType.spec.linebreakReplacement == Some(true) {
      schema.linebreakReplacement = Some(nodeType)
    }
    nodeType.markSet = switch nodeType.spec.marks {
    | Some("_") => None
    | None if nodeType.inlineContent => None
    | None | Some("") => Some([])
    | Some(names) => Some(schema->gatherMarks(names->String.split(" ")))
    }
  })
  schema.markTypes->Map.forEach(markType =>
    markType.excluded = switch markType.spec.excludes {
    | None => [markType]
    | Some("") => []
    | Some(names) => schema->gatherMarks(names->String.split(" "))
    }
  )
  schema
}
