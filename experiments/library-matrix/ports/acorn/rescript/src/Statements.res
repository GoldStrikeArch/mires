// Statements.

open State
open Tokenizer
open Grammar

// Labels

// Runs `parse` inside a statement that `break` or `continue` can target.
let withLabel = (p, label, parse) => {
  p.labels->Array.push(label)
  let result = parse()
  p.labels->Array.pop->ignore
  result
}

let unnamed = kind => {name: None, kind: Some(kind), statementStart: 0}

let parseBreakContinueStatement = (p, mark) => {
  let isBreak = p.token == Break
  next(p)
  let label = if eat(p, Semi) || canInsertSemicolon(p) {
    None
  } else {
    if p.token != Name {
      unexpected(p)
    }
    let label = parseIdent(p)
    semicolon(p)
    Some(label)
  }

  let isTarget = ({name, kind}) =>
    switch label {
    | None => kind == Some(Loop) || (isBreak && Option.isSome(kind))
    | Some({desc: Identifier(target)}) => name == Some(target) && (isBreak || kind == Some(Loop))
    | Some(_) => false
    }

  if !(p.labels->Array.some(isTarget)) {
    raiseAt(p, mark.at, isBreak ? "Unsyntactic break" : "Unsyntactic continue")
  }
  finishNode(p, mark, isBreak ? BreakStatement(label) : ContinueStatement(label))
}

let parseLabeledStatement = (p, mark, label: Ast.node, name, context) => {
  if p.labels->Array.some(other => other.name == Some(name)) {
    raiseAt(p, label.span.start, "Label '" ++ name ++ "' is already declared")
  }
  let kind = if Token.isLoop(p.token) {
    Some(Loop)
  } else if p.token == Switch {
    Some(Switch)
  } else {
    None
  }

  // Labels in a row all name the statement after the last one.
  let rec update = index =>
    switch p.labels[index] {
    | Some(outer) if outer.statementStart == mark.at =>
      outer.statementStart = p.start
      outer.kind = kind
      update(index - 1)
    | _ => ()
    }
  update(p.labels->Array.length - 1)
  let bodyContext = switch context {
  | Block | LabelBody => LabelBody
  | IfBody | OtherBody => OtherBody
  }
  let body = withLabel(p, {name: Some(name), kind, statementStart: p.start}, () =>
    parseStatement(p, bodyContext)
  )

  finishNode(p, mark, LabeledStatement({label, body}))
}

// Statements with a keyword

let parseBlock = p => Functions.finishBlock(p, Functions.parseBlock(p))
let parseLoopBody = p => withLabel(p, unnamed(Loop), () => parseStatement(p, OtherBody))

let parseDoStatement = (p, mark) => {
  next(p)
  let body = parseLoopBody(p)
  expect(p, While)
  let test = parseParenExpression(p)
  p.ecmaVersion >= 6 ? ignore(eat(p, Semi)) : semicolon(p)
  finishNode(p, mark, DoWhileStatement({body, test}))
}

let parseWhileStatement = (p, mark) => {
  next(p)
  let test = parseParenExpression(p)
  let body = parseLoopBody(p)
  finishNode(p, mark, WhileStatement({test, body}))
}

let parseFunctionStatement = (p, mark, ~isAsync, ~isDeclaration) => {
  next(p)
  Functions.parseFunction(p, mark, isDeclaration ? Declaration : Hanging, ~isAsync)
}

let parseIfStatement = (p, mark) => {
  next(p)
  let test = parseParenExpression(p)
  let consequent = parseStatement(p, IfBody)
  let alternate = eat(p, Else) ? Some(parseStatement(p, IfBody)) : None
  finishNode(p, mark, IfStatement({test, consequent, alternate}))
}

let parseReturnStatement = (p, mark) => {
  if !Scopes.inFunction(p) {
    raiseAt(p, mark.at, "'return' outside of function")
  }
  next(p)
  let argument = if eat(p, Semi) || canInsertSemicolon(p) {
    None
  } else {
    let argument = parseExpression(p)
    semicolon(p)
    Some(argument)
  }

  finishNode(p, mark, ReturnStatement(argument))
}

let parseCaseStatements = p => {
  let statements = []
  while p.token != BraceR && p.token != Case && p.token != Default {
    statements->Array.push(parseStatement(p, Block))
  }
  statements
}

let parseCases = p => {
  let cases = []
  let sawDefault = ref(false)
  while p.token != BraceR {
    let mark = mark(p)
    let isDefault = p.token == Default
    if !isDefault && p.token != Case {
      unexpected(p)
    }
    next(p)
    if isDefault {
      if sawDefault.contents {
        raiseAt(p, p.lastTokStart, "Multiple default clauses")
      }
      sawDefault := true
    }
    let test = isDefault ? None : Some(parseExpression(p))
    expect(p, Colon)
    let consequent = parseCaseStatements(p)
    cases->Array.push(finishNode(p, mark, SwitchCase({test, consequent})))
  }
  cases
}

let parseSwitchStatement = (p, mark) => {
  next(p)
  let discriminant = parseParenExpression(p)
  expect(p, BraceL)
  let cases = withLabel(p, unnamed(Switch), () => {
    Scopes.enter(p, Scope.switchBody)
    let cases = parseCases(p)
    Scopes.exit(p)
    next(p)
    cases
  })

  finishNode(p, mark, SwitchStatement({discriminant, cases}))
}

let parseThrowStatement = (p, mark) => {
  next(p)
  if hasLineBreakBeforeToken(p) {
    raiseAt(p, p.lastTokStop, "Illegal newline after throw")
  }
  let argument = parseExpression(p)
  semicolon(p)
  finishNode(p, mark, ThrowStatement(argument))
}

let parseCatchParam = p => {
  let param = Bindings.parseBindingAtom(p)
  let isSimple = switch param.desc {
  | Identifier(_) => true
  | _ => false
  }
  Scopes.enter(p, isSimple ? Scope.simpleCatch : 0)
  Assignable.checkLvalPattern(p, param, ~binding=isSimple ? SimpleCatch : Lexical)
  expect(p, ParenR)
  param
}

let parseCatchClause = p => {
  let mark = mark(p)
  next(p)
  let param = if eat(p, ParenL) {
    Some(parseCatchParam(p))
  } else {
    if p.ecmaVersion < 10 {
      unexpected(p)
    }
    Scopes.enter(p, 0)
    None
  }

  let body = Functions.finishBlock(p, Functions.parseBlock(p, ~createsScope=false))
  Scopes.exit(p)
  finishNode(p, mark, CatchClause({param, body}))
}

let parseTryStatement = (p, mark) => {
  next(p)
  let block = parseBlock(p)
  let handler = p.token == Catch ? Some(parseCatchClause(p)) : None
  let finalizer = eat(p, Finally) ? Some(parseBlock(p)) : None
  if Option.isNone(handler) && Option.isNone(finalizer) {
    raiseAt(p, mark.at, "Missing catch or finally clause")
  }
  finishNode(p, mark, TryStatement({block, handler, finalizer}))
}

let parseWithStatement = (p, mark) => {
  if p.strict {
    raiseAt(p, mark.at, "'with' in strict mode")
  }
  next(p)
  let obj = parseParenExpression(p)
  let body = parseStatement(p, OtherBody)
  finishNode(p, mark, WithStatement({obj, body}))
}

// Statements without one

let parseExpressionStatement = (p, mark, expression) => {
  semicolon(p)
  finishNode(p, mark, ExpressionStatement({expression, directive: None}))
}

let parseModuleStatement = (p, mark, exports) => {
  let isExpression =
    p.ecmaVersion > 10 &&
    p.token == Import && {
      let next = skipSpaceFrom(p, p.pos)
      isAt(p, next, '(') || isAt(p, next, '.')
    }

  if isExpression {
    parseExpressionStatement(p, mark, parseExpression(p))
  } else {
    switch exports {
    | None => raiseAt(p, mark.at, "'import' and 'export' may only appear at the top level")
    | Some(_) if !p.inModule =>
      raiseAt(p, mark.at, "'import' and 'export' may appear only with 'sourceType: module'")
    | Some(exports) =>
      p.token == Import ? Modules.parseImport(p, mark) : Modules.parseExport(p, mark, exports)
    }
  }
}

let parseUsingStatement = (p, mark, using: Declarations.using, ~isBody) => {
  if !Scopes.allowUsing(p) {
    raiseAt(
      p,
      mark.at,
      "Using declaration cannot appear in the top level when source type is `script` or in the bare case statement",
    )
  }
  if isBody {
    raiseAt(p, mark.at, "Using declaration is not allowed in single-statement positions")
  }
  if using == AwaitUsing {
    if !Scopes.canAwait(p) {
      raiseAt(p, mark.at, "Await using cannot appear outside of async function")
    }
    next(p)
  }
  Declarations.parseVarStatement(p, mark, Resource(using), ~isBody)
}

// Parses the statements that start with a name or an expression.
let parseOtherStatement = (p, mark, context) => {
  let isBody = context != Block
  if Declarations.isAsyncFunction(p) {
    if isBody {
      unexpected(p)
    }
    next(p)
    parseFunctionStatement(p, mark, ~isAsync=true, ~isDeclaration=true)
  } else {
    switch Declarations.usingKind(p, ~isFor=false) {
    | Some(using) => parseUsingStatement(p, mark, using, ~isBody)
    | None =>
      let startsWithName = p.token == Name
      let expression = parseExpression(p)
      switch expression.desc {
      | Identifier(name) if startsWithName && eat(p, Colon) =>
        parseLabeledStatement(p, mark, expression, name, context)
      | _ => parseExpressionStatement(p, mark, expression)
      }
    }
  }
}

// `exports` holds the names exported so far, at the top level only.
let parseStatement = (p, context, exports) => {
  let mark = mark(p)
  let isBody = context != Block
  p.statementStart = mark.at
  if Declarations.isLet(p, ~isBody) {
    Declarations.parseVarStatement(p, mark, Let, ~isBody)
  } else {
    switch p.token {
    | Break | Continue => parseBreakContinueStatement(p, mark)
    | Debugger =>
      next(p)
      semicolon(p)
      finishNode(p, mark, DebuggerStatement)
    | Do => parseDoStatement(p, mark)
    | For => Declarations.parseForStatement(p, mark)
    | Function =>
      let isAllowed = !isBody || (!p.strict && context != OtherBody)
      if !isAllowed && p.ecmaVersion >= 6 {
        unexpected(p)
      }
      parseFunctionStatement(p, mark, ~isAsync=false, ~isDeclaration=!isBody)
    | Class =>
      if isBody {
        unexpected(p)
      }
      Classes.parseClassDeclaration(p, mark, ~nullableId=false)
    | If => parseIfStatement(p, mark)
    | Return => parseReturnStatement(p, mark)
    | Switch => parseSwitchStatement(p, mark)
    | Throw => parseThrowStatement(p, mark)
    | Try => parseTryStatement(p, mark)
    | Const => Declarations.parseVarStatement(p, mark, Const, ~isBody)
    | Var => Declarations.parseVarStatement(p, mark, Var, ~isBody)
    | While => parseWhileStatement(p, mark)
    | With => parseWithStatement(p, mark)
    | BraceL => parseBlock(p)
    | Semi =>
      next(p)
      finishNode(p, mark, EmptyStatement)
    | Export | Import => parseModuleStatement(p, mark, exports)
    | _ => parseOtherStatement(p, mark, context)
    }
  }
}
