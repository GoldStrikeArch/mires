// The token context stack. It decides whether a slash starts a regular expression and whether a
// brace opens a block, without help from the parser.

open State

let isExpr = x =>
  switch x {
  | BraceExpr | ParenExpr | Template | FunctionExpr | GeneratorExpr => true
  | BraceStat | BraceTemplate | ParenStat | FunctionStat | GeneratorStat => false
  }

let isFunction = x =>
  switch x {
  | FunctionStat | FunctionExpr | GeneratorStat | GeneratorExpr => true
  | _ => false
  }

let current = p => last(p.context)
let push = (p, context) => p.context->Array.push(context)
let pop = p => pop(p.context)
let replace = (p, context) => p.context->Array.setUnsafe(Array.length(p.context) - 1, context)

let braceIsBlock = (p, prev: Token.t) =>
  switch (current(p), prev) {
  | (FunctionExpr | FunctionStat, _) => true
  | (BraceStat, Colon) => true
  | (BraceExpr, Colon) => false
  | (_, Return) => hasLineBreakBeforeToken(p)
  | (_, Name) if p.exprAllowed => hasLineBreakBeforeToken(p)
  | (_, Else | Semi | Eof | ParenR | Arrow) => true
  | (context, BraceL) => context == BraceStat
  | (_, Var | Const | Name) => false
  | _ => !p.exprAllowed
  }

let inGeneratorContext = p => {
  let rec search = i =>
    i >= 1 &&
      switch p.context->Array.getUnsafe(i) {
      | GeneratorStat | GeneratorExpr => true
      | FunctionStat | FunctionExpr => false
      | _ => search(i - 1)
      }

  search(Array.length(p.context) - 1)
}

let isFunctionExpression = (p, prev: Token.t) =>
  Token.beforeExpr(prev) &&
  switch prev {
  | Else => false
  | Semi => current(p) == ParenStat
  | Return => !hasLineBreakBeforeToken(p)
  | Colon | BraceL => current(p) != BraceStat
  | _ => true
  }

let closeBracket = p =>
  if Array.length(p.context) == 1 {
    p.exprAllowed = true
  } else {
    let closed = pop(p)
    let closed = closed == BraceStat && isFunction(current(p)) ? pop(p) : closed
    p.exprAllowed = !isExpr(closed)
  }

// Updates the stack after a token of type `p.token` was read behind one of type `prev`.
let update = (p, prev: Token.t) => {
  let afterDot = prev == Dot || prev == QuestionDot
  if afterDot && Token.isKeyword(p.token) {
    p.exprAllowed = false
  } else {
    switch p.token {
    | ParenR | BraceR => closeBracket(p)
    | BraceL =>
      push(p, braceIsBlock(p, prev) ? BraceStat : BraceExpr)
      p.exprAllowed = true
    | DollarBraceL =>
      push(p, BraceTemplate)
      p.exprAllowed = true
    | ParenL =>
      push(
        p,
        switch prev {
        | If | For | With | While => ParenStat
        | _ => ParenExpr
        },
      )
      p.exprAllowed = true
    // Whether an expression may follow stays as it was.
    | IncDec => ()
    | Function | Class =>
      push(p, isFunctionExpression(p, prev) ? FunctionExpr : FunctionStat)
      p.exprAllowed = false
    | Colon =>
      if isFunction(current(p)) {
        ignore(pop(p))
      }
      p.exprAllowed = true
    | BackQuote =>
      current(p) == Template ? ignore(pop(p)) : push(p, Template)
      p.exprAllowed = false
    | Star =>
      if prev == Function {
        replace(p, current(p) == FunctionExpr ? GeneratorExpr : GeneratorStat)
      }
      p.exprAllowed = true
    | Name =>
      p.exprAllowed =
        p.ecmaVersion >= 6 &&
        !afterDot &&
        ((p.value == "of" && !p.exprAllowed) || (p.value == "yield" && inGeneratorContext(p)))
    | token => p.exprAllowed = Token.beforeExpr(token)
    }
  }
}
