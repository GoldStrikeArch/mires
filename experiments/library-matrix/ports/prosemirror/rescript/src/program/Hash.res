open Model

let mix = (hash, value) => Math.Int.imul(hash, 31) + value

let string = (hash, text) => {
  let hash = ref(hash)
  for i in 0 to text->String.length - 1 {
    hash := hash.contents->mix(text->String.charCodeAtUnsafe(i))
  }
  hash.contents
}

let value = (hash, value: JSON.t) =>
  switch value {
  | Number(value) => hash->mix(Float.toInt(value))
  | String(text) => hash->string(text)
  | _ => hash->mix(7)
  }

let attrs = (hash, attrs) => {
  let hash = ref(hash)
  attrs->Dict.forEachWithKey((attr, name) => hash := hash.contents->string(name)->value(attr))
  hash.contents
}

let mark = (hash, mark: mark) => hash->string(mark.markType.name)->attrs(mark.attrs)

let rec node = (hash, node: node) => {
  let hash = hash->string(node.nodeType.name)->attrs(node.attrs)
  let hash = node.marks->Array.reduce(hash, mark)
  switch node.body {
  | Text(text) => hash->string(text)
  | Children(content) => hash->fragment(content)
  }
}

and fragment = (hash, {nodes}) => nodes->Array.reduce(hash->mix(nodes->Array.length), node)

let slice = (hash, {content, openStart, openEnd}: Slice.t) =>
  hash->fragment(content)->mix(openStart)->mix(openEnd)

let range = (hash, {start, oldSize, newSize}: StepMap.range) =>
  hash->mix(start)->mix(oldSize)->mix(newSize)

let rec step = (hash, change: Step.t) => {
  let hash = Step.getMap(change).ranges->Array.reduce(hash->string(Step.id(change)), range)
  switch change {
  | Replace({from, to, slice: replaced}) | ReplaceAround({from, to, slice: replaced}) =>
    hash->slice(replaced)->mix(from)->mix(to)
  | InlineMark({from, to, mark: changed}) => hash->mark(changed)->mix(from)->mix(to)
  | MarkSet(steps) => steps->Array.reduce(hash, (hash, inner) => hash->step(InlineMark(inner)))
  | NodeMark({pos, mark: changed}) => hash->mark(changed)->mix(pos)
  | Attr({attr, value: changed}) | DocAttr({attr, value: changed}) =>
    hash->string(attr)->value(changed)
  }
}
