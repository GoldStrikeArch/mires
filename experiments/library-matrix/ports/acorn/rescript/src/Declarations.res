// Variable declarations, and the `for` statements that may start with one.

open State
open Tokenizer
open Grammar

// Looking ahead

// The end of the identifier-like word at `start`, whose first character is not checked.
let wordEnd = (p, start) => {
  let rec search = stop => {
    let code = fullCodeAt(p, stop)
    stop > start && !Chars.isIdentifierChar(code) ? stop : search(stop + Text.width(code))
  }

  search(start)
}

let isWordPart = code => Chars.isIdentifierChar(code) || code == ('\\' :> int)

// Whether the word at `next` can be the name that a contextual keyword declares.
let isDeclaredWord = (~isForUsing=false, p, next) => {
  let stop = wordEnd(p, next)
  isAt(p, stop, '\\') ||
  switch Text.sub(p.input, next, stop) {
  | "in" | "instanceof" => false
  | "of" if isForUsing =>
    // `for (using of = ..` declares the name `of`.
    let afterOf = skipSpaceFrom(p, stop)
    isAt(p, afterOf, '=') && !(isAt(p, afterOf + 1, '=') || isAt(p, afterOf + 1, '>'))
  | _ => true
  }
}

// Whether `let` starts a declaration. `isBody` is set in single-statement positions, where only
// `let [` is certainly not an identifier.
let isLet = (~isBody=false, p) =>
  p.ecmaVersion >= 6 &&
  isContextual(p, "let") && {
    let next = skipSpaceFrom(p, p.pos)
    isAt(p, next, '[') ||
    isAt(p, next, '\\') ||
    (!isBody &&
    (isAt(p, next, '{') ||
    (Chars.isIdentifierStart(fullCodeAt(p, next)) && isDeclaredWord(p, next))))
  }

// Whether `async` is followed by `function` on the same line.
let isAsyncFunction = p =>
  p.ecmaVersion >= 8 &&
  isContextual(p, "async") && {
    let next = skipSpaceFrom(p, p.pos)
    !hasLineBreakBetween(p, p.pos, next) &&
    p.input->String.startsWithFrom("function", next) &&
    !isWordPart(fullCodeAt(p, next + 8))
  }

type using = Using | AwaitUsing

let usingKeyword = x =>
  switch x {
  | Using => "using"
  | AwaitUsing => "await using"
  }

// Whether the `using` that ends at `stop` declares a name.
let usingDeclares = (p, stop, ~isFor, using) => {
  let next = skipSpaceFrom(p, stop)
  let code = fullCodeAt(p, next)
  !hasLineBreakBetween(p, stop, next) &&
  (Chars.isIdentifierStart(code) || code == ('\\' :> int)) &&
  isDeclaredWord(p, next, ~isForUsing=isFor && using == Using)
}

let isUsingKeyword = (p, ~isFor, using) =>
  p.ecmaVersion >= 17 &&
    switch using {
    | Using => isContextual(p, "using") && usingDeclares(p, p.pos, ~isFor, using)
    | AwaitUsing =>
      isContextual(p, "await") && {
        let next = skipSpaceFrom(p, p.pos)
        let stop = next + 5
        !hasLineBreakBetween(p, p.pos, next) &&
        p.input->String.startsWithFrom("using", next) &&
        stop != String.length(p.input) &&
        !isWordPart(fullCodeAt(p, stop)) &&
        usingDeclares(p, stop, ~isFor, using)
      }
    }

// The `using` or `await using` declaration that starts here, if one does.
let usingKind = (p, ~isFor) =>
  if isUsingKeyword(p, ~isFor, Using) {
    Some(Using)
  } else if isUsingKeyword(p, ~isFor, AwaitUsing) {
    Some(AwaitUsing)
  } else {
    None
  }

let isOf = p => p.ecmaVersion >= 6 && isContextual(p, "of")

// Declarations

type declarationKind = Var | Let | Const | Resource(using)

let kindName = x =>
  switch x {
  | Var => "var"
  | Let => "let"
  | Const => "const"
  | Resource(using) => usingKeyword(using)
  }

let parseDeclarator = (p, ~isFor, kind) => {
  let mark = mark(p)
  let id = switch kind {
  | Resource(_) => parseIdent(p, ~liberal=false)
  | _ => Bindings.parseBindingAtom(p)
  }
  Assignable.checkLvalPattern(p, id, ~binding=kind == Var ? Var : Lexical)
  let isSimple = switch id.desc {
  | Identifier(_) => true
  | _ => false
  }
  let needsInit =
    !isSimple ||
    switch kind {
    | Var | Let => false
    | Const | Resource(_) => true
    }
  let init = if eat(p, Eq) {
    Some(parseMaybeAssign(p, ~forInit=isFor ? Yes : No))
  } else {
    if needsInit && !(isFor && (p.token == In || isOf(p))) {
      raiseAt(
        p,
        p.lastTokStop,
        isSimple
          ? "Missing initializer in " ++ kindName(kind) ++ " declaration"
          : "Complex binding patterns require an initialization value",
      )
    }
    None
  }

  finishNode(p, mark, VariableDeclarator({id, init}))
}

// Parses the declarators after the keyword.
let parseVar = (p, ~isFor, kind) => {
  let declarations = [parseDeclarator(p, ~isFor, kind)]
  while eat(p, Comma) {
    declarations->Array.push(parseDeclarator(p, ~isFor, kind))
  }
  Ast.VariableDeclaration({kind: kindName(kind), declarations})
}

let parseVarStatement = (p, mark, kind, ~isBody) => {
  if isBody && kind != Var {
    unexpected(p)
  }
  next(p)
  let declaration = parseVar(p, ~isFor=false, kind)
  semicolon(p)
  finishNode(p, mark, declaration)
}

// Loops

let parseLoopBody = p => {
  let body = parseStatement(p, OtherBody)
  Scopes.exit(p)
  p.labels->Array.pop->ignore
  body
}

let parseFor = (p, mark, init) => {
  expect(p, Semi)
  let test = p.token == Semi ? None : Some(parseExpression(p))
  expect(p, Semi)
  let update = p.token == ParenR ? None : Some(parseExpression(p))
  expect(p, ParenR)
  let body = parseLoopBody(p)
  finishNode(p, mark, ForStatement({init, test, update, body}))
}

let parseForIn = (p, mark, left: Ast.node, ~isAwait) => {
  let isForIn = p.token == In
  next(p)
  switch left.desc {
  | VariableDeclaration({kind, declarations: [{desc: VariableDeclarator({id, init: Some(_)})}]}) =>
    let isSimple = switch id.desc {
    | Identifier(_) => true
    | _ => false
    }

    // ES2017 allows `for (var name = value in object)` in sloppy mode.
    if !(isForIn && p.ecmaVersion >= 8 && !p.strict && kind == "var" && isSimple) {
      raiseAt(
        p,
        left.span.start,
        (isForIn ? "for-in" : "for-of") ++ " loop variable declaration may not have an initializer",
      )
    }
  | _ => ()
  }
  let right = isForIn ? parseExpression(p) : parseMaybeAssign(p)
  expect(p, ParenR)
  let body = parseLoopBody(p)
  finishNode(
    p,
    mark,
    isForIn ? ForInStatement({left, right, body}) : ForOfStatement({isAwait, left, right, body}),
  )
}

// `awaitAt` is the position of the `await` in `for await`.
let parseForAfterDeclaration = (p, mark, initMark, kind, awaitAt) => {
  let declaration = parseVar(p, ~isFor=true, kind)
  let init = finishNode(p, initMark, declaration)
  let rejectAwait = () => awaitAt->Option.forEach(awaitAt => unexpectedAt(p, awaitAt))
  switch declaration {
  | VariableDeclaration({declarations: [{desc: VariableDeclarator({init: value})}]})
    if p.token == In || isOf(p) =>
    if p.token == In {
      switch (kind, value) {
      | (Resource(_), None) =>
        raiseAt(p, p.start, "Using declaration is not allowed in for-in loops")
      | _ => ()
      }
      rejectAwait()
    }
    parseForIn(p, mark, init, ~isAwait=Option.isSome(awaitAt))
  | _ =>
    rejectAwait()
    parseFor(p, mark, Some(init))
  }
}

let parseForAfterExpression = (p, mark, initMark, awaitAt) => {
  let startsWithLet = isContextual(p, "let")
  let containsEsc = p.containsEsc
  let errors = noErrors()
  let init = Option.isSome(awaitAt)
    ? parseExprSubscripts(p, ~errors, Await)
    : parseExpression(p, ~errors, ~forInit=Yes)

  let isForIn = p.token == In
  if isForIn || isOf(p) {
    let start = init.span.start
    switch awaitAt {
    | Some(awaitAt) =>
      if isForIn {
        unexpectedAt(p, awaitAt)
      }
    | None =>
      // `for (async of` could start an arrow function.
      let isAsync = start == initMark.at && !containsEsc && isIdentifier(init, "async")
      if !isForIn && p.ecmaVersion >= 8 && isAsync {
        unexpected(p)
      }
    }
    if startsWithLet && !isForIn {
      raiseAt(p, start, "The left-hand side of a for-of loop may not start with 'let'.")
    }
    let left = Assignable.toAssignable(p, ~errors, ~isBinding=false, init)
    Assignable.checkLvalPattern(p, left)
    parseForIn(p, mark, left, ~isAwait=Option.isSome(awaitAt))
  } else {
    checkExpressionErrors(p, errors)
    awaitAt->Option.forEach(awaitAt => unexpectedAt(p, awaitAt))
    parseFor(p, mark, Some(init))
  }
}

// Tells apart `for (init; test; update)`, `for (left in right)` and `for (left of right)`.
let parseForStatement = (p, mark) => {
  next(p)
  let isAwait = p.ecmaVersion >= 9 && Scopes.canAwait(p) && eatContextual(p, "await")
  let awaitAt = isAwait ? Some(p.lastTokStart) : None
  p.labels->Array.push({name: None, kind: Some(Loop), statementStart: 0})
  Scopes.enter(p, 0)
  expect(p, ParenL)
  let initMark = State.mark(p)
  let parseDeclared = kind => parseForAfterDeclaration(p, mark, initMark, kind, awaitAt)
  switch p.token {
  | Semi =>
    awaitAt->Option.forEach(awaitAt => unexpectedAt(p, awaitAt))
    parseFor(p, mark, None)
  | Var =>
    next(p)
    parseDeclared(Var)
  | Const =>
    next(p)
    parseDeclared(Const)
  | _ if isLet(p) =>
    next(p)
    parseDeclared(Let)
  | _ =>
    switch usingKind(p, ~isFor=true) {
    | None => parseForAfterExpression(p, mark, initMark, awaitAt)
    | Some(using) =>
      next(p)
      if using == AwaitUsing {
        if !Scopes.canAwait(p) {
          raiseAt(p, p.start, "Await using cannot appear outside of async function")
        }
        next(p)
      }
      parseDeclared(Resource(using))
    }
  }
}
