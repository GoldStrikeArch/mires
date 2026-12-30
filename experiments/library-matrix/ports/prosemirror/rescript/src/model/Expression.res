// The parser of content expressions, such as `heading (paragraph | list)+`.

open Model

type rec t =
  | Choice(array<t>)
  | Sequence(array<t>)
  | Plus(t)
  | Star(t)
  | Optional(t)
  /** `max` is None for an open range. */
  | Range({min: int, max: option<int>, inner: t})
  | Name(nodeType)

type parser = {
  source: string,
  nodeTypes: Map.t<string, nodeType>,
  tokens: array<string>,
  mutable pos: int,
  /** Whether the names so far are inline nodes. */
  mutable inline: option<bool>,
}

let tokenize = source =>
  source
  ->String.splitByRegExp(/\s*(?=\b|\W|$)/)
  ->Array.keepSome
  ->Array.filter(token => token != "")

let fail = (source, message) => Errors.range(`${message} (in content expression '${source}')`)
let next = parser => parser.tokens->Array.get(parser.pos)
let advance = parser => parser.pos = parser.pos + 1

let eat = (parser, token) => {
  let found = next(parser) == Some(token)
  if found {
    advance(parser)
  }
  found
}

let single = (expressions, combine) =>
  switch expressions {
  | [only] => only
  | _ => combine(expressions)
  }

let parseNumber = parser => {
  let token = next(parser)->Option.getOr("undefined")
  switch /\D/->RegExp.test(token) ? None : token->Int.fromString {
  | Some(number) =>
    advance(parser)
    number
  | None => parser.source->fail(`Expected number, got '${token}'`)
  }
}

let parseRange = (parser, inner) => {
  let min = parseNumber(parser)
  let max = if !(parser->eat(",")) {
    Some(min)
  } else if next(parser) == Some("}") {
    None
  } else {
    Some(parseNumber(parser))
  }
  if !(parser->eat("}")) {
    parser.source->fail("Unclosed braced range")
  }
  Range({min, max, inner})
}

let resolveName = (parser, name) =>
  switch parser.nodeTypes->Map.get(name) {
  | Some(nodeType) => [nodeType]
  | None =>
    let types =
      parser.nodeTypes
      ->Map.values
      ->Array.fromIterator
      ->Array.filter(nodeType => nodeType.groups->Array.includes(name))
    if types->Array.length == 0 {
      parser.source->fail(`No node type or group '${name}' found`)
    }
    types
  }

let parseName = parser => {
  let token = next(parser)->Option.getOr("undefined")
  if /\W/->RegExp.test(token) {
    parser.source->fail(`Unexpected token '${token}'`)
  }
  let names =
    parser
    ->resolveName(token)
    ->Array.map(nodeType => {
      let inline = isInline(nodeType)
      if parser.inline->Option.getOr(inline) != inline {
        parser.source->fail("Mixing inline and block content")
      }
      parser.inline = Some(inline)
      Name(nodeType)
    })
  advance(parser)
  names->single(names => Choice(names))
}

let rec parseChoice = parser => {
  let options = [parseSequence(parser)]
  while parser->eat("|") {
    options->Array.push(parseSequence(parser))
  }
  options->single(options => Choice(options))
}

and parseSequence = parser => {
  let parts = [parseSubscript(parser)]
  let rec go = () =>
    switch next(parser) {
    | None | Some(")" | "|") => ()
    | Some(_) =>
      parts->Array.push(parseSubscript(parser))
      go()
    }
  go()
  parts->single(parts => Sequence(parts))
}

and parseSubscript = parser => {
  let rec go = expression =>
    if parser->eat("+") {
      go(Plus(expression))
    } else if parser->eat("*") {
      go(Star(expression))
    } else if parser->eat("?") {
      go(Optional(expression))
    } else if parser->eat("{") {
      go(parser->parseRange(expression))
    } else {
      expression
    }
  go(parseAtom(parser))
}

and parseAtom = parser =>
  if parser->eat("(") {
    let expression = parseChoice(parser)
    if !(parser->eat(")")) {
      parser.source->fail("Missing closing paren")
    }
    expression
  } else {
    parseName(parser)
  }

/** None for an empty expression. */
let parse = (source, nodeTypes) =>
  switch tokenize(source) {
  | [] => None
  | tokens =>
    let parser = {source, nodeTypes, tokens, pos: 0, inline: None}
    let expression = parseChoice(parser)
    if next(parser)->Option.isSome {
      source->fail("Unexpected trailing text")
    }
    Some(expression)
  }
