// Parsing binding patterns.

open State
open Tokenizer
open Grammar

let parseSpread = (~errors=?, p) => {
  let mark = mark(p)
  next(p)
  let argument = parseMaybeAssign(~errors?, p)
  finishNode(p, mark, SpreadElement(argument))
}

let rec parseRestBinding = (p: State.t) => {
  let mark = mark(p)
  next(p)
  if p.ecmaVersion == 6 && p.token != Name {
    unexpected(p)
  }
  let argument = parseBindingAtom(p)
  finishNode(p, mark, RestElement(argument))
}

and parseBindingAtom = p =>
  switch p.token {
  | BracketL if p.ecmaVersion >= 6 =>
    let mark = mark(p)
    next(p)
    let elements = parseBindingList(
      p,
      BracketR,
      ~allowTrailingComma=true,
      ~element=element => Some(element),
      ~hole=Some(None),
    )
    finishNode(p, mark, ArrayPattern(elements))
  | BraceL if p.ecmaVersion >= 6 => parseObj(p, ~isPattern=true)
  | _ => parseIdent(p, ~liberal=false)
  }

// Only array patterns have a `hole`.
and parseBindingList: 'a. (
  State.t,
  Token.t,
  ~allowTrailingComma: bool,
  ~element: Ast.node => 'a,
  ~hole: option<'a>,
) => array<'a> = (p, close, ~allowTrailingComma, ~element, ~hole) => {
  let elements = []
  let rec parse = () =>
    if !eat(p, close) {
      if elements->Array.length > 0 {
        expect(p, Comma)
      }
      switch hole {
      | Some(hole) if p.token == Comma =>
        elements->Array.push(hole)
        parse()
      | _ if allowTrailingComma && afterTrailingComma(p, close) => ()
      | _ if p.token == Ellipsis =>
        elements->Array.push(element(parseRestBinding(p)))
        if p.token == Comma {
          raiseAt(p, p.start, "Comma is not permitted after the rest element")
        }
        expect(p, close)
      | _ =>
        elements->Array.push(element(parseMaybeDefault(p, mark(p))))
        parse()
      }
    }
  parse()
  elements
}

// Parses a binding with its default value, if it has one.
and parseMaybeDefault = (p, mark) => {
  let left = parseBindingAtom(p)
  parseDefault(p, mark, left)
}

// Parses the default value of `left`, if there is one.
and parseDefault = (p, mark, left) =>
  if p.ecmaVersion >= 6 && eat(p, Eq) {
    let right = parseMaybeAssign(p)
    finishNode(p, mark, AssignmentPattern({left, right}))
  } else {
    left
  }
