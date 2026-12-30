// Object literals and patterns.

open State
open Tokenizer
open Grammar

// The name of a property or class element.
type key = {key: Ast.node, computed: bool}

let isNamed = ({key, computed}, name) =>
  !computed &&
  switch key.desc {
  | Identifier(text) | Literal({value: String(text)}) => text == name
  | _ => false
  }

let parsePropertyName = p =>
  if p.ecmaVersion >= 6 && eat(p, BracketL) {
    let key = parseMaybeAssign(p)
    expect(p, BracketR)
    {key, computed: true}
  } else {
    let key = switch p.token {
    | Num | String => parseLiteral(p)
    | _ => parseIdent(p)
    }
    {key, computed: false}
  }

// Checks the parameters of a getter or setter.
let checkAccessorParams = (p, kind, value: Ast.node) =>
  switch (kind, value.desc) {
  | ("get", FunctionExpression({params})) if params->Array.length > 0 =>
    raiseAt(p, value.span.start, "getter should have no params")
  | ("set", FunctionExpression({params: [{desc: RestElement(_), span}]})) =>
    raiseAt(p, span.start, "Setter cannot use rest params")
  | ("set", FunctionExpression({params})) if params->Array.length != 1 =>
    raiseAt(p, value.span.start, "setter should have exactly one param")
  | _ => ()
  }

// Properties defined twice

type definitions = {mutable init: bool, mutable get: bool, mutable set: bool}

// What an object literal has defined so far. The names are used before ES2015, where no property may
// be defined twice.
type propertyHash = {mutable proto: bool, names: Map.t<string, definitions>}

let checkProto = (p, errors, hash, key: Ast.node) => {
  if hash.proto {
    switch errors {
    | None => raiseAt(p, key.span.start, "Redefinition of __proto__ property")
    | Some(errors) =>
      if errors.doubleProto < 0 {
        errors.doubleProto = key.span.start
      }
    }
  }
  hash.proto = true
}

let checkRedefinition = (p, hash, kind, key: Ast.node, name) => {
  let other = switch hash.names->Map.get(name) {
  | Some(definitions) => definitions
  | None =>
    let definitions = {init: false, get: false, set: false}
    hash.names->Map.set(name, definitions)
    definitions
  }

  let isRedefinition = switch kind {
  | "init" => (p.strict && other.init) || other.get || other.set
  | "get" => other.init || other.get
  | _ => other.init || other.set
  }

  if isRedefinition {
    raiseAt(p, key.span.start, "Redefinition of property")
  }
  switch kind {
  | "init" => other.init = true
  | "get" => other.get = true
  | _ => other.set = true
  }
}

let checkPropClash = (p, errors, hash, property: Ast.node) =>
  switch property.desc {
  | Property({kind, key}) if p.ecmaVersion < 6 =>
    switch key.desc {
    | Identifier(name) | Literal({value: String(name)}) =>
      checkRedefinition(p, hash, kind, key, name)
    | Literal({value: Number(value)}) =>
      checkRedefinition(p, hash, kind, key, Float.toString(value))
    | _ => ()
    }
  | Property({kind: "init", isMethod: false, shorthand: false, computed, key})
    if isNamed({key, computed}, "__proto__") =>
    checkProto(p, errors, hash, key)
  | _ => ()
  }

// Properties

let parseRestOrSpreadProperty = (~errors=?, p, mark, ~isPattern) =>
  if isPattern {
    let argument = parseIdent(p, ~liberal=false)
    if p.token == Comma {
      raiseAt(p, p.start, "Comma is not permitted after the rest element")
    }
    finishNode(p, mark, RestElement(argument))
  } else {
    let argument = parseMaybeAssign(~errors?, p)
    switch errors {
    | Some(errors) if p.token == Comma && errors.trailingComma < 0 => errors.trailingComma = p.start
    | _ => ()
    }
    finishNode(p, mark, SpreadElement(argument))
  }

// Whether the name just read is the modifier of the name that follows on the same line.
let isAsyncProp = (p, name) => {
  let startsName = switch p.token {
  | Name | Num | String | BracketL => true
  | Star => p.ecmaVersion >= 9
  | token => Token.isKeyword(token)
  }

  switch name {
  | {key: {desc: Identifier("async")}, computed: false} => startsName && !hasLineBreakBeforeToken(p)
  | _ => false
  }
}

let parseGetterSetter = (p, kind): Ast.desc => {
  let {key, computed} = parsePropertyName(p)
  let value = Functions.parseMethod(p, ~isGenerator=false, ~isAsync=false)
  checkAccessorParams(p, kind, value)
  Property({kind, isMethod: false, shorthand: false, computed, key, value})
}

// `mark` is the start of the value, which is the name itself.
let parseShorthand = (~errors=?, p, mark: mark, key: Ast.node, name, ~isPattern): Ast.desc => {
  checkUnreserved(p, key)
  if name == "await" && p.awaitIdentPos == 0 {
    p.awaitIdentPos = mark.at
  }
  let value = switch errors {
  | _ if isPattern => Bindings.parseDefault(p, mark, key)
  | Some(errors) if p.token == Eq =>
    if errors.shorthandAssign < 0 {
      errors.shorthandAssign = p.start
    }
    Bindings.parseDefault(p, mark, key)
  | _ => key
  }

  Property({kind: "init", isMethod: false, shorthand: true, computed: false, key, value})
}

let parsePropertyValue = (
  ~errors=?,
  p,
  mark,
  name,
  ~isPattern,
  ~isGenerator,
  ~isAsync,
  ~containsEsc,
): Ast.desc => {
  let {key, computed} = name
  let isSpecial = isGenerator || isAsync
  if isSpecial && p.token == Colon {
    unexpected(p)
  }
  if eat(p, Colon) {
    let value = isPattern
      ? Bindings.parseMaybeDefault(p, State.mark(p))
      : parseMaybeAssign(~errors?, p)

    Property({kind: "init", isMethod: false, shorthand: false, computed, key, value})
  } else if p.ecmaVersion >= 6 && p.token == ParenL {
    if isPattern {
      unexpected(p)
    }
    let value = Functions.parseMethod(p, ~isGenerator, ~isAsync)
    Property({kind: "init", isMethod: true, shorthand: false, computed, key, value})
  } else {
    let endsProperty = switch p.token {
    | Comma | BraceR | Eq => true
    | _ => false
    }
    switch key.desc {
    | Identifier(("get" | "set") as kind)
      if !(computed || isPattern || containsEsc || p.ecmaVersion < 5 || endsProperty) =>
      if isSpecial {
        unexpected(p)
      }
      parseGetterSetter(p, kind)
    | Identifier(name) if p.ecmaVersion >= 6 && !computed =>
      if isSpecial {
        unexpected(p)
      }
      parseShorthand(~errors?, p, mark, key, name, ~isPattern)
    | _ => unexpected(p)
    }
  }
}

let parseProperty = (~errors=?, p, ~isPattern) => {
  let mark = mark(p)
  if p.ecmaVersion >= 9 && eat(p, Ellipsis) {
    parseRestOrSpreadProperty(~errors?, p, mark, ~isPattern)
  } else {
    // The start of a shorthand value. An object that cannot become a pattern has none.
    let valueMark = isPattern || Option.isSome(errors) ? mark : {at: 0, atLoc: None}
    let sawStar = p.ecmaVersion >= 6 && !isPattern && eat(p, Star)
    let containsEsc = p.containsEsc
    let name = parsePropertyName(p)
    let isAsync =
      !(isPattern || containsEsc || sawStar) && p.ecmaVersion >= 8 && isAsyncProp(p, name)

    let isGenerator = sawStar || (isAsync && p.ecmaVersion >= 9 && eat(p, Star))
    let name = isAsync ? parsePropertyName(p) : name
    let property = parsePropertyValue(
      ~errors?,
      p,
      valueMark,
      name,
      ~isPattern,
      ~isGenerator,
      ~isAsync,
      ~containsEsc,
    )

    finishNode(p, mark, property)
  }
}

// Parses an object, which turns out to be a pattern if an assignment follows.
let parseObj = (p, ~isPattern, errors) => {
  let mark = mark(p)
  let hash = {proto: false, names: Map.make()}
  let properties = []
  let rec parse = () =>
    if !eat(p, BraceR) {
      if properties->Array.length > 0 {
        expect(p, Comma)
      }
      let isEnd =
        properties->Array.length > 0 && p.ecmaVersion >= 5 && afterTrailingComma(p, BraceR)
      if !isEnd {
        let property = parseProperty(~errors?, p, ~isPattern)
        if !isPattern {
          checkPropClash(p, errors, hash, property)
        }
        properties->Array.push(property)
        parse()
      }
    }
  next(p)
  parse()
  finishNode(p, mark, isPattern ? ObjectPattern(properties) : ObjectExpression(properties))
}
