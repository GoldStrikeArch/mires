// Member accesses, calls and the atoms they apply to.

open State
open Tokenizer
open Grammar

// Parses the elements of an array or the arguments of a call. Only arrays have a `hole`.
let parseExprList = (~errors=?, p, close, ~allowTrailingComma, ~element, ~hole) => {
  let elements = []
  let rec parse = () =>
    if !eat(p, close) {
      let isFirst = elements->Array.length == 0
      if !isFirst {
        expect(p, Comma)
      }
      if isFirst || !(allowTrailingComma && afterTrailingComma(p, close)) {
        switch hole {
        | Some(hole) if p.token == Comma => elements->Array.push(hole)
        | _ if p.token == Ellipsis =>
          elements->Array.push(element(Bindings.parseSpread(~errors?, p)))
          switch errors {
          | Some(errors) if p.token == Comma && errors.trailingComma < 0 =>
            errors.trailingComma = p.start
          | _ => ()
          }
        | _ => elements->Array.push(element(parseMaybeAssign(~errors?, p)))
        }
        parse()
      }
    }
  parse()
  elements
}

let parseArguments = (~errors=?, p) =>
  parseExprList(
    ~errors?,
    p,
    ParenR,
    ~allowTrailingComma=p.ecmaVersion >= 8,
    ~element=argument => argument,
    ~hole=None,
  )

let parseConstant = (p, value) => {
  let mark = mark(p)
  let raw = Token.keyword(p.token)->Option.getOr("")
  next(p)
  finishNode(p, mark, Literal({value, raw}))
}

let parseSuper = p => {
  let mark = mark(p)
  if !Scopes.allowSuper(p) {
    raiseAt(p, mark.at, "'super' keyword outside a method")
  }
  next(p)
  switch p.token {
  | ParenL if !Scopes.allowDirectSuper(p) =>
    raiseAt(p, mark.at, "super() call outside constructor of a subclass")
  | Dot | BracketL | ParenL => ()
  // `super` must be followed by a call or a member access.
  | _ => unexpected(p)
  }
  finishNode(p, mark, Super)
}

// Parses a name, an arrow function with one bare parameter, or an async function.
let parseNameOrArrow = (p, forInit) => {
  let mark = mark(p)
  let canBeArrow = p.potentialArrowAt == mark.at
  let containsEsc = p.containsEsc
  let id = parseIdent(p, ~liberal=false)
  let isAsync = p.ecmaVersion >= 8 && !containsEsc && isIdentifier(id, "async")
  if isAsync && p.token == Function && !canInsertSemicolon(p) {
    Context.replace(p, FunctionExpr)
    next(p)
    Functions.parseFunction(p, mark, Expression, ~isAsync=true)
  } else if !canBeArrow || canInsertSemicolon(p) {
    id
  } else if eat(p, Arrow) {
    Functions.parseArrowExpression(p, mark, [id], ~isAsync=false, forInit)
  } else if isAsync && p.token == Name && !(p.potentialArrowInForAwait && isContextual(p, "of")) {
    let param = parseIdent(p, ~liberal=false)
    if canInsertSemicolon(p) || !eat(p, Arrow) {
      unexpected(p)
    }
    Functions.parseArrowExpression(p, mark, [param], ~isAsync=true, forInit)
  } else {
    id
  }
}

type parenthesized = {
  expressions: array<Ast.node>,
  endsWithComma: bool,
  spreadStart: option<int>,
}

// Parses up to the closing parenthesis, which is left.
let parseParenthesized = (p, errors) => {
  let expressions = []
  let rec parse = () =>
    if p.token == ParenR {
      {expressions, endsWithComma: false, spreadStart: None}
    } else {
      if expressions->Array.length > 0 {
        expect(p, Comma)
      }
      if p.ecmaVersion >= 8 && p.token == ParenR {
        {expressions, endsWithComma: true, spreadStart: None}
      } else if p.token == Ellipsis {
        let spreadStart = Some(p.start)
        expressions->Array.push(Bindings.parseRestBinding(p))
        if p.token == Comma {
          raiseAt(p, p.start, "Comma is not permitted after the rest element")
        }
        {expressions, endsWithComma: false, spreadStart}
      } else {
        expressions->Array.push(parseMaybeAssign(p, ~errors))
        parse()
      }
    }
  parse()
}

// Parses a parenthesized expression or an arrow function with parenthesized parameters.
let parseParenAndDistinguishExpression = (p, ~canBeArrow, forInit) =>
  if p.ecmaVersion < 6 {
    parseParenExpression(p)
  } else {
    let outer = mark(p)
    next(p)
    let inner = mark(p)
    let errors = noErrors()

    // The position of the identifier `await` stays as it is, for an async arrow around this.
    let oldYieldPos = p.yieldPos
    let oldAwaitPos = p.awaitPos
    p.yieldPos = 0
    p.awaitPos = 0
    let {expressions, endsWithComma, spreadStart} = parseParenthesized(p, errors)
    let innerStop = p.lastTokStop
    let innerStopLoc = p.lastTokStopLoc
    expect(p, ParenR)
    if canBeArrow && !canInsertSemicolon(p) && eat(p, Arrow) {
      checkPatternErrors(p, errors, ~isAssign=false)
      checkYieldAwaitInDefaultParams(p)
      p.yieldPos = oldYieldPos
      p.awaitPos = oldAwaitPos
      Functions.parseArrowExpression(p, outer, expressions, ~isAsync=false, forInit)
    } else {
      if expressions->Array.length == 0 || endsWithComma {
        unexpectedAt(p, p.lastTokStart)
      }
      spreadStart->Option.forEach(start => unexpectedAt(p, start))
      checkExpressionErrors(p, errors)
      if oldYieldPos != 0 {
        p.yieldPos = oldYieldPos
      }
      if oldAwaitPos != 0 {
        p.awaitPos = oldAwaitPos
      }
      switch expressions {
      | [expression] => expression
      | _ => {desc: SequenceExpression(expressions), span: span(p, inner, innerStop, innerStopLoc)}
      }
    }
  }

// Templates

let parseTemplateElement = (p, ~isTagged) => {
  let mark = mark(p)
  let isInvalid = p.token == InvalidTemplate
  if isInvalid && !isTagged {
    raiseAt(p, mark.at, "Bad escape sequence in untagged template literal")
  }
  let raw = Text.normalizeLineBreaks(isInvalid ? p.value : Text.sub(p.input, p.start, p.stop))
  let cooked = isInvalid ? None : Some(p.value)
  next(p)
  let isTail = p.token == BackQuote
  (finishNode(p, mark, TemplateElement({raw, cooked, isTail})), isTail)
}

let parseTemplate = (p, ~isTagged) => {
  let mark = mark(p)
  let quasis = []
  let expressions = []
  let rec parse = () => {
    let (element, isTail) = parseTemplateElement(p, ~isTagged)
    quasis->Array.push(element)
    if !isTail {
      if p.token == Eof {
        raiseAt(p, p.pos, "Unterminated template literal")
      }
      expect(p, DollarBraceL)
      expressions->Array.push(parseExpression(p))
      expect(p, BraceR)
      parse()
    }
  }
  next(p)
  parse()
  next(p)
  finishNode(p, mark, TemplateLiteral({quasis, expressions}))
}

// `import`

// Parses the name after the dot of `import.meta` or `new.target`, and tells if it has an escape.
let parseMetaProperty = (p, mark, keyword, name) => {
  let meta = finishNode(p, mark, Identifier(keyword))
  next(p)
  let containsEsc = p.containsEsc
  let property = parseIdent(p)
  if !isIdentifier(property, name) {
    raiseAt(
      p,
      property.span.start,
      "The only valid meta property for " ++ keyword ++ " is '" ++ keyword ++ "." ++ name ++ "'",
    )
  }
  if containsEsc {
    raiseAt(p, mark.at, "'" ++ keyword ++ "." ++ name ++ "' must not contain escaped characters")
  }
  Ast.MetaProperty({meta, property})
}

let parseImportOptions = p => {
  expect(p, Comma)
  if afterTrailingComma(p, ParenR) {
    None
  } else {
    let options = parseMaybeAssign(p)
    if !eat(p, ParenR) {
      expect(p, Comma)
      if !afterTrailingComma(p, ParenR) {
        unexpected(p)
      }
    }
    Some(options)
  }
}

let parseDynamicImport = (p, mark) => {
  next(p)
  let source = parseMaybeAssign(p)
  let options = if eat(p, ParenR) {
    None
  } else if p.ecmaVersion >= 16 {
    parseImportOptions(p)
  } else {
    let errorPos = p.start
    if eat(p, Comma) && eat(p, ParenR) {
      raiseAt(p, errorPos, "Trailing comma is not allowed in import()")
    } else {
      unexpectedAt(p, errorPos)
    }
  }

  finishNode(p, mark, ImportExpression({source, options}))
}

let parseExprImport = (p, ~forNew) => {
  let mark = mark(p)
  if p.containsEsc {
    raiseAt(p, mark.at, "Escape sequence in keyword import")
  }
  next(p)
  switch p.token {
  | ParenL if !forNew => parseDynamicImport(p, mark)
  | Dot =>
    let desc = parseMetaProperty(p, mark, "import", "meta")
    if !p.inModule {
      raiseAt(p, mark.at, "Cannot use 'import.meta' outside a module")
    }
    finishNode(p, mark, desc)
  | _ => unexpected(p)
  }
}

// Atoms and subscripts

let rec parseExprAtom = (~errors=?, ~forNew=false, p, forInit) => {
  // The tokenizer took the start of a regular expression for a division.
  if p.token == Slash {
    Literals.readRegexp(p)
  }
  let mark = mark(p)
  switch p.token {
  | Super => parseSuper(p)
  | This =>
    next(p)
    finishNode(p, mark, ThisExpression)
  | Name => parseNameOrArrow(p, forInit)
  | Regexp | Num | String => parseLiteral(p)
  | Null => parseConstant(p, Null)
  | True => parseConstant(p, Bool(true))
  | False => parseConstant(p, Bool(false))
  | ParenL =>
    let canBeArrow = p.potentialArrowAt == mark.at
    let expression = parseParenAndDistinguishExpression(p, ~canBeArrow, forInit)
    errors->Option.forEach(errors => {
      let isTarget = switch expression.desc {
      | Identifier(_) | MemberExpression(_) => true
      | _ => false
      }

      if errors.parenthesizedAssign < 0 && !isTarget {
        errors.parenthesizedAssign = mark.at
      }
      if errors.parenthesizedBind < 0 {
        errors.parenthesizedBind = mark.at
      }
    })
    expression
  | BracketL =>
    next(p)
    let elements = parseExprList(
      ~errors?,
      p,
      BracketR,
      ~allowTrailingComma=true,
      ~element=element => Some(element),
      ~hole=Some(None),
    )
    finishNode(p, mark, ArrayExpression(elements))
  | BraceL =>
    Context.replace(p, BraceExpr)
    parseObj(~errors?, p, ~isPattern=false)
  | Function =>
    next(p)
    Functions.parseFunction(p, mark, Expression, ~isAsync=false)
  | Class => Classes.parseClassExpression(p, mark)
  | New => parseNew(p)
  | BackQuote => parseTemplate(p, ~isTagged=false)
  | Import if p.ecmaVersion >= 11 => parseExprImport(p, ~forNew)
  | _ => unexpected(p)
  }
}

// Parses `new` with its callee, whose calls belong to the arguments, or `new.target`.
and parseNew = p => {
  let outer = mark(p)
  if p.containsEsc {
    raiseAt(p, outer.at, "Escape sequence in keyword new")
  }
  next(p)
  if p.ecmaVersion >= 6 && p.token == Dot {
    let desc = parseMetaProperty(p, outer, "new", "target")
    if !Scopes.allowNewDotTarget(p) {
      raiseAt(p, outer.at, "'new.target' can only be used in functions and class static block")
    }
    finishNode(p, outer, desc)
  } else {
    let inner = mark(p)
    let atom = parseExprAtom(p, No, ~forNew=true)
    let callee: Ast.node = parseSubscripts(p, inner, atom, ~noCalls=true, No)
    if isSuper(callee) {
      raiseAt(p, inner.at, "Invalid use of 'super'")
    }
    let args = eat(p, ParenL) ? parseArguments(p) : []
    finishNode(p, outer, NewExpression({callee, args}))
  }
}

and parseSubscripts = (p, mark, atom: Ast.node, ~noCalls, forInit) => {
  // `async(..)` with nothing but the name before the parenthesis may be an arrow function.
  let maybeAsyncArrow =
    p.ecmaVersion >= 8 &&
    switch atom.desc {
    | Identifier("async") => true
    | _ => false
    } &&
    p.lastTokStop == atom.span.stop &&
    atom.span.stop - atom.span.start == 5 &&
    p.potentialArrowAt == atom.span.start &&
    !canInsertSemicolon(p)

  let rec parse = (base, ~maybeAsyncArrow, ~optionalChained) =>
    switch parseSubscript(p, mark, base, ~noCalls, ~maybeAsyncArrow, ~optionalChained, forInit) {
    | None if optionalChained => finishNode(p, mark, ChainExpression(base))
    | None => base
    | Some(element: Ast.node) =>
      switch element.desc {
      | ArrowFunctionExpression(_) => element
      | MemberExpression({optional: true}) | CallExpression({optional: true}) =>
        parse(element, ~maybeAsyncArrow=false, ~optionalChained=true)
      | _ => parse(element, ~maybeAsyncArrow=false, ~optionalChained)
      }
    }

  parse(atom, ~maybeAsyncArrow, ~optionalChained=false)
}

// Parses one member access, call or template after `base`, if there is one.
and parseSubscript = (
  p,
  mark,
  base: Ast.node,
  ~noCalls,
  ~maybeAsyncArrow,
  ~optionalChained,
  forInit,
) => {
  let optional = p.ecmaVersion >= 11 && eat(p, QuestionDot)
  if noCalls && optional {
    raiseAt(p, p.lastTokStart, "Optional chaining cannot appear in the callee of new expressions")
  }
  let computed = eat(p, BracketL)
  if computed || optional && p.token != ParenL && p.token != BackQuote || eat(p, Dot) {
    let property = if computed {
      let property = parseExpression(p)
      expect(p, BracketR)
      property
    } else if p.token == PrivateId && !isSuper(base) {
      parsePrivateIdent(p)
    } else {
      parseIdent(p)
    }

    Some(finishNode(p, mark, MemberExpression({obj: base, property, computed, optional})))
  } else if !noCalls && eat(p, ParenL) {
    let maybeAsyncArrow = maybeAsyncArrow && !optional
    Some(parseCall(p, mark, base, ~maybeAsyncArrow, ~optional, forInit))
  } else if p.token == BackQuote {
    if optional || optionalChained {
      raiseAt(
        p,
        p.start,
        "Optional chaining cannot appear in the tag of tagged template expressions",
      )
    }
    let quasi = parseTemplate(p, ~isTagged=true)
    Some(finishNode(p, mark, TaggedTemplateExpression({tag: base, quasi})))
  } else {
    None
  }
}

// Parses the arguments of a call, or the rest of an async arrow function.
and parseCall = (p, mark, callee, ~maybeAsyncArrow, ~optional, forInit) => {
  let errors = noErrors()
  let oldYieldPos = p.yieldPos
  let oldAwaitPos = p.awaitPos
  let oldAwaitIdentPos = p.awaitIdentPos
  p.yieldPos = 0
  p.awaitPos = 0
  p.awaitIdentPos = 0
  let args = parseArguments(p, ~errors)
  if maybeAsyncArrow && !canInsertSemicolon(p) && eat(p, Arrow) {
    checkPatternErrors(p, errors, ~isAssign=false)
    checkYieldAwaitInDefaultParams(p)
    if p.awaitIdentPos > 0 {
      raiseAt(p, p.awaitIdentPos, "Cannot use 'await' as identifier inside an async function")
    }
    p.yieldPos = oldYieldPos
    p.awaitPos = oldAwaitPos
    p.awaitIdentPos = oldAwaitIdentPos
    Functions.parseArrowExpression(p, mark, args, ~isAsync=true, forInit)
  } else {
    checkExpressionErrors(p, errors)
    if oldYieldPos != 0 {
      p.yieldPos = oldYieldPos
    }
    if oldAwaitPos != 0 {
      p.awaitPos = oldAwaitPos
    }
    if oldAwaitIdentPos != 0 {
      p.awaitIdentPos = oldAwaitIdentPos
    }
    finishNode(p, mark, CallExpression({callee, args, optional}))
  }
}

let endsWithParen = p => Text.sub(p.input, p.lastTokStart, p.lastTokStop) == ")"

// After a complete expression, what was detected inside it is valid or an error.
let settleErrors = (p, errors, atom: Ast.node, result: Ast.node) =>
  if result.span.stop > atom.span.stop {
    let start = result.span.start
    checkExpressionErrors(p, errors)
    if errors.parenthesizedAssign >= start {
      errors.parenthesizedAssign = -1
    }
    if errors.parenthesizedBind >= start {
      errors.parenthesizedBind = -1
    }
    if errors.trailingComma >= start {
      errors.trailingComma = -1
    }
  }

let parseExprSubscripts = (p, errors, forInit) => {
  let mark = mark(p)
  let parseRest = (atom: Ast.node) =>
    switch atom.desc {
    | ArrowFunctionExpression(_) if !endsWithParen(p) => None
    | _ => Some(parseSubscripts(p, mark, atom, ~noCalls=false, forInit))
    }

  switch errors {
  | None =>
    let atom = parseExprAtom(p, forInit)
    parseRest(atom)->Option.getOr(atom)
  | Some(errors) =>
    let oldDoubleProto = errors.doubleProto and oldShorthandAssign = errors.shorthandAssign
    errors.doubleProto = -1
    errors.shorthandAssign = -1
    let atom = parseExprAtom(p, ~errors, forInit)
    switch parseRest(atom) {
    | None => atom
    | Some(result) =>
      settleErrors(p, errors, atom, result)
      if oldDoubleProto > -1 {
        errors.doubleProto = oldDoubleProto
      }
      if oldShorthandAssign > -1 {
        errors.shorthandAssign = oldShorthandAssign
      }
      result
    }
  }
}
