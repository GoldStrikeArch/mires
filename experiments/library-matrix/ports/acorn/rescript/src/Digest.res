// The digest: node counts by type and a hash over everything the walk reports.

type t = {
  mutable hash: int,
  mutable nodes: int,
  /** By the ordinals of the node types. */
  counts: array<int>,
}

// 0x811c9dc5 as a signed 32-bit integer.
let create = () => {
  hash: -2128831035,
  nodes: 0,
  counts: Array.make(~length=Ast.typeNames->Array.length, 0),
}

let mix = (d, value) => d.hash = Math.Int.imul(d.hash ^^^ value, 0x01000193)
let two32 = 4294967296.
let two53 = 9007199254740992.

// Mixes a whole number below 2^32.
let mixWord = (d, value) => mix(d, Float.toInt(value >= 2147483648. ? value -. two32 : value))

let mixText = (d, text) => {
  let length = String.length(text)
  for index in 0 to length - 1 {
    mix(d, text->String.charCodeAtUnsafe(index))
  }
  mix(d, length + 1)
}

let mixOptional = (d, value, mixSome) =>
  switch value {
  | None => mix(d, 0)
  | Some(value) => mixSome(d, value)
  }

let mixFlag = (d, flag) => mix(d, flag ? 1 : 0)

// Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be.
let mixNumber = (d, value) => {
  let rec mixScaled = (scaled, scale) =>
    if scaled >= two53 {
      mixScaled(scaled /. two32, scale + 1)
    } else if scaled > 0. && scaled < 1. {
      mixScaled(scaled *. two32, scale - 1)
    } else {
      let whole = Math.floor(scaled)
      mix(d, scale)
      mixWord(d, Math.floor(whole /. two32))
      mixWord(d, Float.mod(whole, two32))
      if scaled != whole {
        let high = (scaled -. whole) *. two32
        mixWord(d, Math.floor(high))
        mixWord(d, (high -. Math.floor(high)) *. two32)
      }
    }
  Float.isFinite(value) ? mixScaled(value, 0) : mix(d, -1)
}

let mixLiteral = (d, literal: Ast.literal) =>
  switch literal {
  | Null => mix(d, 0)
  | Bool(value) =>
    mix(d, 1)
    mixFlag(d, value)
  | Number(value) =>
    mix(d, 2)
    mixNumber(d, value)
  | String(value) =>
    mix(d, 3)
    mixText(d, value)
  | BigInt(digits) =>
    mix(d, 4)
    mixText(d, digits)
  | Regexp({pattern, flags, isValid}) =>
    mix(d, 5)
    mixText(d, pattern)
    mixText(d, flags)
    mixFlag(d, isValid)
  }

let mixSpan = (d, {start, stop, loc, range}: Ast.span) => {
  mix(d, start)
  mix(d, stop)
  loc->Option.forEach((({line, column}, last)) => {
    mix(d, line)
    mix(d, column)
    mix(d, last.line)
    mix(d, last.column)
  })
  range->Option.forEach(((start, stop)) => {
    mix(d, start)
    mix(d, stop)
  })
}

let mixList = (d, items, mixItem) => {
  mix(d, items->Array.length)
  items->Array.forEach(item => mixItem(d, item))
}

let mixTree = (d, node) => {
  let rec mixNode = (d, {desc, span}: Ast.node) => {
    let ordinal = Ast.ordinal(desc)
    d.nodes = d.nodes + 1
    d.counts->Array.setUnsafe(ordinal, d.counts->Array.getUnsafe(ordinal) + 1)
    mix(d, ordinal + 1)
    mixSpan(d, span)
    Ast.fields(sink, desc)
  }
  and sink: Ast.sink = {
    text: (_, text) => mixText(d, text),
    optionalText: (_, text) => mixOptional(d, text, mixText),
    flag: (_, flag) => mixFlag(d, flag),
    child: (_, node) => mixNode(d, node),
    optionalChild: (_, node) => mixOptional(d, node, mixNode),
    list: (_, nodes) => mixList(d, nodes, mixNode),
    optionalList: (_, nodes) => mixList(d, nodes, (d, node) => mixOptional(d, node, mixNode)),
    literal: literal => mixLiteral(d, literal),
  }
  mixNode(d, node)
}

let mixComment = (d, {isBlock, text, span}: Ast.comment) => {
  mixFlag(d, isBlock)
  mixSpan(d, span)
  mixText(d, text)
}

// The node types that occur, with their counts.
let types = d => {
  let types = Dict.make()
  d.counts->Array.forEachWithIndex((count, ordinal) =>
    if count > 0 {
      types->Dict.set(Ast.typeNames->Array.getUnsafe(ordinal), count)
    }
  )
  types
}
