// Class declarations and expressions, and private names.

open State
open Tokenizer
open Grammar
open Objects

// Private names

let areAccessorPair = (first, second) =>
  switch (first, second) {
  | (Getter, Setter)
  | (Setter, Getter)
  | (StaticGetter, StaticSetter)
  | (StaticSetter, StaticGetter) => true
  | _ => false
  }

let declarePrivateName = (p, declared, key: Ast.node, name, kind) =>
  switch declared->Map.get(name) {
  | None => declared->Map.set(name, kind)
  | Some(current) if areAccessorPair(current, kind) => declared->Map.set(name, Other)
  | Some(_) => raiseAt(p, key.span.start, "Identifier '#" ++ name ++ "' has already been declared")
  }

let declareElement = (p, {declared}, element: Ast.node) =>
  switch element.desc {
  | MethodDefinition({kind, isStatic, key: {desc: PrivateIdentifier(name)} as key}) =>
    let kind = switch kind {
    | "get" => isStatic ? StaticGetter : Getter
    | "set" => isStatic ? StaticSetter : Setter
    | _ => Other
    }

    declarePrivateName(p, declared, key, name, kind)
  | PropertyDefinition({key: {desc: PrivateIdentifier(name)} as key}) =>
    declarePrivateName(p, declared, key, name, Other)
  | _ => ()
  }

// Passes the names this class did not declare on to the class around it.
let exitClassBody = p => {
  let names = pop(p.privateNameStack)
  let parent = p.privateNameStack->Array.last
  names.used->Array.forEach(((name, span)) =>
    if !(names.declared->Map.has(name)) {
      switch parent {
      | Some(parent) => parent.used->Array.push((name, span))
      | None => raiseUndeclared(p, name, span)
      }
    }
  )
}

// Elements

let isClassElementNameStart = p =>
  switch p.token {
  | Name | PrivateId | Num | String | BracketL => true
  | token => Token.isKeyword(token)
  }

let parseClassElementName = p =>
  if p.token != PrivateId {
    parsePropertyName(p)
  } else {
    if p.value == "constructor" {
      raiseAt(p, p.start, "Classes can't have an element named '#constructor'")
    }
    {key: parsePrivateIdent(p), computed: false}
  }

let parseClassMethod = (
  p,
  mark,
  name,
  kind,
  ~isStatic,
  ~isGenerator,
  ~isAsync,
  ~constructorAllowsSuper,
) => {
  let raiseHere = message => raiseAt(p, name.key.span.start, message)
  let isConstructor = !isStatic && isNamed(name, "constructor")
  if isConstructor {
    if kind != "method" {
      raiseHere("Constructor can't have get/set modifier")
    }
    if isGenerator {
      raiseHere("Constructor can't be a generator")
    }
    if isAsync {
      raiseHere("Constructor can't be an async method")
    }
  } else if isStatic && isNamed(name, "prototype") {
    raiseHere("Classes may not have a static property named prototype")
  }
  let allowDirectSuper = isConstructor && constructorAllowsSuper
  let value = Functions.parseMethod(p, ~isGenerator, ~isAsync, ~allowDirectSuper)
  checkAccessorParams(p, kind, value)
  let kind = isConstructor ? "constructor" : kind
  finishNode(
    p,
    mark,
    MethodDefinition({kind, isStatic, computed: name.computed, key: name.key, value}),
  )
}

let parseClassField = (p, mark, name, ~isStatic) => {
  let raiseHere = message => raiseAt(p, name.key.span.start, message)
  if isNamed(name, "constructor") {
    raiseHere("Classes can't have a field named 'constructor'")
  }
  if isStatic && isNamed(name, "prototype") {
    raiseHere("Classes can't have a static field named 'prototype'")
  }
  let value = if eat(p, Eq) {
    Scopes.enter(p, Scope.classFieldInit ||| Scope.super)
    let value = parseMaybeAssign(p)
    Scopes.exit(p)
    Some(value)
  } else {
    None
  }

  semicolon(p)
  finishNode(p, mark, PropertyDefinition({isStatic, computed: name.computed, key: name.key, value}))
}

// Parses `static { .. }` after its opening brace.
let parseClassStaticBlock = (p, mark) => {
  let body = Functions.withFreshLabels(p, () => {
    Scopes.enter(p, Scope.classStaticBlock ||| Scope.super)
    let body = Functions.parseStatements(p)
    next(p)
    Scopes.exit(p)
    body
  })

  finishNode(p, mark, StaticBlock(body))
}

// Parses an element whose modifiers were read. A modifier that no name follows is itself the name
// `keyName`.
let parseClassMember = (
  p,
  mark,
  ~keyName=?,
  kind,
  ~isStatic,
  ~isGenerator,
  ~isAsync,
  ~constructorAllowsSuper,
) => {
  let name = switch keyName {
  | None => parseClassElementName(p)
  | Some(name) =>
    // The name is the token just read.
    let mark = {at: p.lastTokStart, atLoc: p.lastTokStartLoc}
    {key: finishNode(p, mark, Identifier(name)), computed: false}
  }

  if p.ecmaVersion < 13 || p.token == ParenL || kind != "method" || isGenerator || isAsync {
    parseClassMethod(
      p,
      mark,
      name,
      kind,
      ~isStatic,
      ~isGenerator,
      ~isAsync,
      ~constructorAllowsSuper,
    )
  } else {
    parseClassField(p, mark, name, ~isStatic)
  }
}

let parseClassElement = (p, ~constructorAllowsSuper) => {
  let mark = mark(p)
  let sawStatic = eatContextual(p, "static")
  if sawStatic && p.ecmaVersion >= 13 && eat(p, BraceL) {
    parseClassStaticBlock(p, mark)
  } else {
    let startsName = () => isClassElementNameStart(p)
    let isStatic = sawStatic && (startsName() || p.token == Star)
    let parseMember = (~keyName=?, kind, ~isGenerator, ~isAsync) =>
      parseClassMember(
        p,
        mark,
        ~keyName?,
        kind,
        ~isStatic,
        ~isGenerator,
        ~isAsync,
        ~constructorAllowsSuper,
      )
    if sawStatic && !isStatic {
      parseMember(~keyName="static", "method", ~isGenerator=false, ~isAsync=false)
    } else {
      let sawAsync = p.ecmaVersion >= 8 && eatContextual(p, "async")
      let isAsync = sawAsync && (startsName() || p.token == Star) && !canInsertSemicolon(p)
      if sawAsync && !isAsync {
        parseMember(~keyName="async", "method", ~isGenerator=false, ~isAsync=false)
      } else {
        let isGenerator = (p.ecmaVersion >= 9 || !isAsync) && eat(p, Star)
        let kind = p.value
        if !(isAsync || isGenerator) && (eatContextual(p, "get") || eatContextual(p, "set")) {
          startsName()
            ? parseMember(kind, ~isGenerator, ~isAsync)
            : parseMember(~keyName=kind, "method", ~isGenerator, ~isAsync)
        } else {
          parseMember("method", ~isGenerator, ~isAsync)
        }
      }
    }
  }
}

// Classes

// Parses a class after its name: the superclass and the body.
let parseClassTail = (p, ~oldStrict) => {
  let superClass = eat(p, Extends) ? Some(parseExprSubscripts(p, No)) : None
  let names = {declared: Map.make(), used: []}
  p.privateNameStack->Array.push(names)
  let mark = mark(p)
  let constructorAllowsSuper = Option.isSome(superClass)
  let elements = []
  let rec parse = (~hadConstructor) =>
    if p.token != BraceR {
      if eat(p, Semi) {
        parse(~hadConstructor)
      } else {
        let element = parseClassElement(p, ~constructorAllowsSuper)
        elements->Array.push(element)
        switch element.desc {
        | MethodDefinition({kind: "constructor"}) =>
          if hadConstructor {
            raiseAt(p, element.span.start, "Duplicate constructor in the same class")
          }
          parse(~hadConstructor=true)
        | _ =>
          declareElement(p, names, element)
          parse(~hadConstructor)
        }
      }
    }
  expect(p, BraceL)
  parse(~hadConstructor=false)
  p.strict = oldStrict
  next(p)
  let body = finishNode(p, mark, ClassBody(elements))
  exitClassBody(p)
  (superClass, body)
}

// Parses the name of a class after its keyword, and begins strict mode.
let parseClassId = (p, binding) => {
  next(p)
  p.strict = true
  if p.token == Name {
    let id = parseIdent(p, ~liberal=false)
    Assignable.checkLvalSimple(p, ~binding, id)
    Some(id)
  } else {
    None
  }
}

let parseClassDeclaration = (p, mark, ~nullableId) => {
  let oldStrict = p.strict
  let id = parseClassId(p, Lexical)
  if Option.isNone(id) && !nullableId {
    unexpected(p)
  }
  let (superClass, body) = parseClassTail(p, ~oldStrict)
  finishNode(p, mark, ClassDeclaration({id, superClass, body}))
}

let parseClassExpression = (p, mark) => {
  let oldStrict = p.strict
  let id = parseClassId(p, Outside)
  let (superClass, body) = parseClassTail(p, ~oldStrict)
  finishNode(p, mark, ClassExpression({id, superClass, body}))
}
