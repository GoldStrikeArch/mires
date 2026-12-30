// The ESTree JSON of the `detail` cases.

let number = value => JSON.Encode.int(value)

let position = ({line, column}: Ast.position) =>
  JSON.Encode.object(dict{"line": number(line), "column": number(column)})

let make = (typeName, {start, stop, loc, range}: Ast.span) => {
  let json = dict{
    "type": JSON.Encode.string(typeName),
    "start": number(start),
    "end": number(stop),
  }
  loc->Option.forEach(((first, last)) =>
    json->Dict.set("loc", JSON.Encode.object(dict{"start": position(first), "end": position(last)}))
  )
  range->Option.forEach(((start, stop)) =>
    json->Dict.set("range", JSON.Encode.array([number(start), number(stop)]))
  )
  json
}

let optional = (value, encode) => value->Option.mapOr(JSON.Encode.null, encode)

let addLiteral = (json, literal: Ast.literal) => {
  let value = switch literal {
  | Null | BigInt(_) | Regexp({isValid: false}) => JSON.Encode.null
  | Bool(value) => JSON.Encode.bool(value)
  | Number(value) => JSON.Encode.float(value)
  | String(value) => JSON.Encode.string(value)
  | Regexp({isValid: true}) => JSON.Encode.object(dict{})
  }
  json->Dict.set("value", value)
  switch literal {
  | BigInt(digits) => json->Dict.set("bigint", JSON.Encode.string(digits))
  | Regexp({pattern, flags}) =>
    let regex = dict{"pattern": JSON.Encode.string(pattern), "flags": JSON.Encode.string(flags)}
    json->Dict.set("regex", JSON.Encode.object(regex))
  | _ => ()
  }
}

let rec ofNode = ({desc, span}: Ast.node) => {
  let json = make(Ast.typeNames->Array.getUnsafe(Ast.ordinal(desc)), span)
  let add = (name, value) => json->Dict.set(name, value)
  Ast.fields(
    {
      text: (name, text) => add(name, JSON.Encode.string(text)),
      optionalText: (name, text) => add(name, optional(text, JSON.Encode.string)),
      flag: (name, flag) => add(name, JSON.Encode.bool(flag)),
      child: (name, node) => add(name, ofNode(node)),
      optionalChild: (name, node) => add(name, optional(node, ofNode)),
      list: (name, nodes) => add(name, JSON.Encode.array(nodes->Array.map(ofNode))),
      optionalList: (name, nodes) =>
        add(name, JSON.Encode.array(nodes->Array.map(node => optional(node, ofNode)))),
      literal: literal => addLiteral(json, literal),
    },
    desc,
  )
  JSON.Encode.object(json)
}

let ofComment = ({isBlock, text, span}: Ast.comment) => {
  let json = make(isBlock ? "Block" : "Line", span)
  json->Dict.set("value", JSON.Encode.string(text))
  JSON.Encode.object(json)
}
