// Expressions down to unary operators. Everything that binds tighter is in subscripts.ml.

open State
open Tokenizer
open Grammar

// Whether the expression is an arrow function without parentheses around it.
let isBareArrow = (expression: Ast.node, mark) =>
  switch expression.desc {
  | ArrowFunctionExpression(_) => expression.span.start == mark.at
  | _ => false
  }

// Unary operators

let rec isPrivateFieldAccess = (node: Ast.node) =>
  switch node.desc {
  | MemberExpression({property: {desc: PrivateIdentifier(_)}}) => true
  | ChainExpression(expression) => isPrivateFieldAccess(expression)
  | _ => false
  }

let buildBinary = (p, mark, left, right: Ast.node, operator, ~isLogical) => {
  switch right.desc {
  | PrivateIdentifier(_) =>
    raiseAt(p, right.span.start, "Private identifier can only be left side of binary expression")
  | _ => ()
  }
  finishNode(
    p,
    mark,
    isLogical
      ? LogicalExpression({operator, left, right})
      : BinaryExpression({operator, left, right}),
  )
}

let rec parsePostfix = (p, mark, argument) =>
  if p.token == IncDec && !canInsertSemicolon(p) {
    let operator = p.value
    Assignable.checkLvalSimple(p, argument)
    next(p)
    parsePostfix(
      p,
      mark,
      finishNode(p, mark, UpdateExpression({operator, prefix: false, argument})),
    )
  } else {
    argument
  }

// `isOperand` is set below another unary operator, which `**` may not follow, and
// `isUpdateOperand` directly below `++` or `--`.
let rec parseMaybeUnary = (~errors=?, ~isOperand=false, ~isUpdateOperand=false, p, forInit) => {
  let mark = mark(p)
  if isContextual(p, "await") && Scopes.canAwait(p) {
    let expression = parseAwait(p, forInit)
    parsePower(p, mark, expression, forInit, ~isUpdateOperand, ~sawUnary=true)
  } else if Token.isPrefix(p.token) {
    let expression: Ast.node = parsePrefix(~errors?, p, forInit)
    let isUnary = switch expression.desc {
    | UnaryExpression(_) => true
    | _ => false
    }
    parsePower(p, mark, expression, forInit, ~isUpdateOperand, ~sawUnary=isOperand || isUnary)
  } else if p.token == PrivateId && !isOperand {
    if forInit != No || p.privateNameStack->Array.length == 0 {
      unexpected(p)
    }
    let name = parsePrivateIdent(p)

    // Only `#name in object` starts with a private name.
    if p.token != In {
      unexpected(p)
    }
    parsePower(p, mark, name, forInit, ~isUpdateOperand, ~sawUnary=false)
  } else {
    let expression = parseExprSubscripts(~errors?, p, forInit)
    switch errors {
    | Some(errors) if hasExpressionErrors(errors) => expression
    | _ =>
      let left = parsePostfix(p, mark, expression)
      parsePower(p, mark, left, forInit, ~isUpdateOperand, ~sawUnary=isOperand)
    }
  }
}

// Parses `**` and its right operand after `left`, if they are there.
and parsePower = (p, mark, left, forInit, ~isUpdateOperand, ~sawUnary) =>
  if isUpdateOperand || isBareArrow(left, mark) || !eat(p, StarStar) {
    left
  } else {
    if sawUnary {
      unexpectedAt(p, p.lastTokStart)
    }
    let right = parseMaybeUnary(p, forInit)
    buildBinary(p, mark, left, right, "**", ~isLogical=false)
  }

and parsePrefix = (~errors=?, p, forInit) => {
  let mark = mark(p)
  let isUpdate = p.token == IncDec
  let operator = p.value
  next(p)
  let argument = parseMaybeUnary(p, forInit, ~isOperand=true, ~isUpdateOperand=isUpdate)
  errors->Option.forEach(errors => checkExpressionErrors(p, errors))
  if isUpdate {
    Assignable.checkLvalSimple(p, argument)
    finishNode(p, mark, UpdateExpression({operator, prefix: true, argument}))
  } else {
    if operator == "delete" {
      switch argument.desc {
      | Identifier(_) if p.strict => raiseAt(p, mark.at, "Deleting local variable in strict mode")
      | _ => ()
      }
      if isPrivateFieldAccess(argument) {
        raiseAt(p, mark.at, "Private fields can not be deleted")
      }
    }
    finishNode(p, mark, UnaryExpression({operator, argument}))
  }
}

and parseAwait = (p, forInit) => {
  let mark = mark(p)
  if p.awaitPos == 0 {
    p.awaitPos = mark.at
  }
  next(p)
  let argument = parseMaybeUnary(p, forInit, ~isOperand=true)
  finishNode(p, mark, AwaitExpression(argument))
}

// Binary operators

// Parses the operators after `left` that bind tighter than `minPrecedence`.
let rec parseExprOp = (p, mark, left, minPrecedence, forInit) =>
  switch Token.binop(p.token) {
  | Some(precedence) if precedence > minPrecedence && (forInit == No || p.token != In) =>
    let first = p.token
    let isLogical = first == LogicalOr || first == LogicalAnd
    let isCoalesce = first == Coalesce
    let operator = p.value
    next(p)
    let rightMark = State.mark(p)
    let operand = parseMaybeUnary(p, forInit)
    // `??` takes operands like `&&`, so that a mix of the two is noticed below.
    let rightPrecedence = isCoalesce ? Token.logicalAndPrecedence : precedence
    let right = parseExprOp(p, rightMark, operand, rightPrecedence, forInit)
    let node = buildBinary(p, mark, left, right, operator, ~isLogical=isLogical || isCoalesce)
    let isMixed =
      (isLogical && p.token == Coalesce) ||
        (isCoalesce && (p.token == LogicalOr || p.token == LogicalAnd))

    if isMixed {
      raiseAt(
        p,
        p.start,
        "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses",
      )
    }
    parseExprOp(p, mark, node, minPrecedence, forInit)
  | _ => left
  }

let parseExprOps = (p, errors, forInit) => {
  let mark = mark(p)
  let expression = parseMaybeUnary(p, ~errors, forInit)
  hasExpressionErrors(errors) || isBareArrow(expression, mark)
    ? expression
    : parseExprOp(p, mark, expression, -1, forInit)
}

let parseMaybeConditional = (p, errors, forInit) => {
  let mark = mark(p)
  let test = parseExprOps(p, errors, forInit)
  if hasExpressionErrors(errors) || isBareArrow(test, mark) || !eat(p, Question) {
    test
  } else {
    let consequent = parseMaybeAssign(p)
    expect(p, Colon)
    let alternate = parseMaybeAssign(p, ~forInit)
    finishNode(p, mark, ConditionalExpression({test, consequent, alternate}))
  }
}

// Assignments

let parseYield = (p, forInit) => {
  let mark = mark(p)
  if p.yieldPos == 0 {
    p.yieldPos = mark.at
  }
  next(p)
  if p.token == Semi || canInsertSemicolon(p) || (p.token != Star && !Token.startsExpr(p.token)) {
    finishNode(p, mark, YieldExpression({delegate: false, argument: None}))
  } else {
    let delegate = eat(p, Star)
    let argument = Some(parseMaybeAssign(p, ~forInit))
    finishNode(p, mark, YieldExpression({delegate, argument}))
  }
}

// Parses an assignment from its operator on.
let parseAssignment = (p, mark, errors, ~ownsErrors, target: Ast.node, forInit) => {
  let operator = p.value
  let isPlain = p.token == Eq
  let left = isPlain ? Assignable.toAssignable(p, ~errors, ~isBinding=false, target) : target
  if !ownsErrors {
    errors.parenthesizedAssign = -1
    errors.trailingComma = -1

    // What was detected inside this expression is valid now.
    if errors.shorthandAssign >= left.span.start {
      errors.shorthandAssign = -1
    }
    if errors.doubleProto >= left.span.start {
      errors.doubleProto = -1
    }
  }
  isPlain ? Assignable.checkLvalPattern(p, left) : Assignable.checkLvalSimple(p, left)
  next(p)
  let right = parseMaybeAssign(p, ~forInit)
  finishNode(p, mark, AssignmentExpression({operator, left, right}))
}

let parseAssign = (p, forInit, outerErrors) => {
  let ownsErrors = Option.isNone(outerErrors)
  let errors = switch outerErrors {
  | Some(errors) => errors
  | None => noErrors()
  }
  let oldParenAssign = errors.parenthesizedAssign
  let oldTrailingComma = errors.trailingComma
  let oldDoubleProto = errors.doubleProto
  errors.parenthesizedAssign = -1
  errors.trailingComma = -1
  let mark = mark(p)
  if p.token == ParenL || p.token == Name {
    p.potentialArrowAt = mark.at
    p.potentialArrowInForAwait = forInit == Await
  }
  let left = parseMaybeConditional(p, errors, forInit)
  let expression = if Token.isAssign(p.token) {
    let assignment = parseAssignment(p, mark, errors, ~ownsErrors, left, forInit)
    if oldDoubleProto > -1 {
      errors.doubleProto = oldDoubleProto
    }
    assignment
  } else {
    if ownsErrors {
      checkExpressionErrors(p, errors)
    }
    left
  }

  if oldTrailingComma > -1 {
    errors.trailingComma = oldTrailingComma
  }
  if oldParenAssign > -1 {
    errors.parenthesizedAssign = oldParenAssign
  }
  expression
}

let parseMaybeAssign = (p, forInit, outerErrors) => {
  let isYield = isContextual(p, "yield")
  if isYield && Scopes.inGenerator(p) {
    parseYield(p, forInit)
  } else {
    // The tokenizer takes `yield` for the operator.
    if isYield {
      p.exprAllowed = false
    }
    parseAssign(p, forInit, outerErrors)
  }
}
