// The parser state.

type options = {
  /** 3, 5, 6 for ES2015 and so on. */
  ecmaVersion: int,
  inModule: bool,
  locations: bool,
  ranges: bool,
  comments: bool,
}

// Whether a bracket or function belongs to a statement or an expression.
type context =
  | BraceStat
  | BraceExpr
  | BraceTemplate
  | ParenStat
  | ParenExpr
  | Template
  | FunctionStat
  | FunctionExpr
  | GeneratorStat
  | GeneratorExpr

type labelKind = Loop | Switch

type label = {
  /** None for the label a loop or switch statement sets itself. */
  name: option<string>,
  mutable kind: option<labelKind>,
  mutable statementStart: int,
}

// A getter and a setter may share a private name if both or neither are static.
type privateElement = Getter | Setter | StaticGetter | StaticSetter | Other

// The private names a class body declares, and those it uses.
type privateNames = {
  declared: Map.t<string, privateElement>,
  used: array<(string, Ast.span)>,
}

// Positions of what is valid in a pattern or in an expression but not in both, or -1.
type destructuringErrors = {
  mutable shorthandAssign: int,
  mutable trailingComma: int,
  mutable parenthesizedAssign: int,
  mutable parenthesizedBind: int,
  mutable doubleProto: int,
}

// Whether `in` ends the expression, as in the head of a `for` loop.
type forInit = No | Yes | Await

// The statement whose single-statement body is being parsed. `Block` is a statement list, where
// declarations are allowed, and `Other_body` a loop, `with`, or a label inside one of the others.
type statementContext = Block | IfBody | LabelBody | OtherBody

type exports = Set.t<string>

type rec t = {
  options: options,
  ecmaVersion: int,
  inModule: bool,
  input: string,
  grammar: grammar,
  keywords: Set.t<string>,
  reservedWords: ReservedWords.t,
  mutable pos: int,
  mutable curLine: int,
  mutable lineStart: int,
  /** Whether the last word had an escape in it. */
  mutable containsEsc: bool,
  // The current token. `value` is the text of a word, operator, string or template element, and
  // `literal` the value of a number, string or regular expression.
  mutable token: Token.t,
  mutable value: string,
  mutable literal: Ast.literal,
  mutable start: int,
  mutable stop: int,
  mutable startLoc: option<Ast.position>,
  mutable stopLoc: option<Ast.position>,
  // The previous token.
  mutable lastTokStart: int,
  mutable lastTokStop: int,
  mutable lastTokStartLoc: option<Ast.position>,
  mutable lastTokStopLoc: option<Ast.position>,
  // Tell a regular expression from a division, and a block from an object.
  context: array<context>,
  mutable exprAllowed: bool,
  mutable inTemplateElement: bool,
  mutable strict: bool,
  // Where a parenthesis or a name could start an arrow function.
  mutable potentialArrowAt: int,
  mutable potentialArrowInForAwait: bool,
  mutable statementStart: int,
  // Where `yield`, `await` and the identifier `await` were seen, or 0, for the functions they turn
  // out to be parameters of.
  mutable yieldPos: int,
  mutable awaitPos: int,
  mutable awaitIdentPos: int,
  /** The innermost last. */
  mutable labels: array<label>,
  // Exported names without a declaration so far, with their positions.
  undefinedExports: Map.t<string, int>,
  scopeStack: array<Scope.t>,
  privateNameStack: array<privateNames>,
  comments: array<Ast.comment>,
}

// The entry points of the grammar that modules below them call. ReScript modules cannot depend on
// each other in a cycle, so the calls go through the state.
and grammar = {
  statement: (t, statementContext, option<exports>) => Ast.node,
  maybeAssign: (t, forInit, option<destructuringErrors>) => Ast.node,
  exprSubscripts: (t, option<destructuringErrors>, forInit) => Ast.node,
  obj: (t, ~isPattern: bool, option<destructuringErrors>) => Ast.node,
}

exception SyntaxError({message: string, pos: int, loc: Ast.position, raisedAt: int})

// Characters

let codeAt = (p, index) => Text.codeAt(p.input, index)
let fullCodeAt = (p, index) => Text.fullCodeAt(p.input, index)
let isAt = (p, index, char) => Text.isAt(p.input, index, char)

// The stacks are never empty where these are used.
let last = stack => stack->Array.getUnsafe(stack->Array.length - 1)
let pop = stack => stack->Array.pop->Option.getUnsafe

// Errors and positions

let lineInfo = (p, offset) => {
  let rec search = (line, lineStart) => {
    let next = Chars.nextLineBreak(p.input, lineStart, offset)
    if next < 0 {
      {Ast.line, column: offset - lineStart}
    } else {
      search(line + 1, next)
    }
  }

  search(1, 0)
}

let raiseAt = (p, pos, message) => {
  let loc = lineInfo(p, pos)
  let message = message ++ " (" ++ Int.toString(loc.line) ++ ":" ++ Int.toString(loc.column) ++ ")"
  throw(
    SyntaxError({
      message,
      pos,
      loc,
      raisedAt: p.pos,
    }),
  )
}

let unexpectedAt = (p, pos) => raiseAt(p, pos, "Unexpected token")
let unexpected = p => unexpectedAt(p, p.start)

let curPosition = p =>
  if p.options.locations {
    Some({
      Ast.line: p.curLine,
      column: p.pos - p.lineStart,
    })
  } else {
    None
  }

// Nodes

// Where a node starts.
type mark = {at: int, atLoc: option<Ast.position>}

let mark = p => {at: p.start, atLoc: p.startLoc}

let span = (p, mark, stop, stopLoc): Ast.span => {
  let loc = switch (mark.atLoc, stopLoc) {
  | (Some(startLoc), Some(stopLoc)) => Some(startLoc, stopLoc)
  | _ => None
  }

  {
    start: mark.at,
    stop,
    loc,
    range: p.options.ranges ? Some(mark.at, stop) : None,
  }
}

let finishNode = (p, mark, desc): Ast.node => {
  desc,
  span: span(p, mark, p.lastTokStop, p.lastTokStopLoc),
}

let isIdentifier = (node: Ast.node, name) =>
  switch node.desc {
  | Identifier(text) => text == name
  | _ => false
  }

let isSuper = (node: Ast.node) =>
  switch node.desc {
  | Super => true
  | _ => false
  }

// Lookahead

// The end of the white space and comments at `index`.
let skipSpaceFrom = (p, index) => Lookahead.spaceEnd(~inModule=p.inModule, p.input, index)
let hasLineBreakBetween = (p, from, until) => Lookahead.hasLineBreak(p.input, from, until)
let hasLineBreakBeforeToken = p => hasLineBreakBetween(p, p.lastTokStop, p.start)
let isContextual = (p, name) => p.token == Token.Name && p.value == name && !p.containsEsc

let canInsertSemicolon = p =>
  p.token == Token.Eof || p.token == Token.BraceR || hasLineBreakBeforeToken(p)

// Destructuring errors

let noErrors = () => {
  shorthandAssign: -1,
  trailingComma: -1,
  parenthesizedAssign: -1,
  parenthesizedBind: -1,
  doubleProto: -1,
}

let hasExpressionErrors = errors => errors.shorthandAssign >= 0 || errors.doubleProto >= 0

let checkPatternErrors = (p, errors, ~isAssign) => {
  if errors.trailingComma > -1 {
    raiseAt(p, errors.trailingComma, "Comma is not permitted after the rest element")
  }
  let parens = isAssign ? errors.parenthesizedAssign : errors.parenthesizedBind
  if parens > -1 {
    raiseAt(p, parens, isAssign ? "Assigning to rvalue" : "Parenthesized pattern")
  }
}

let checkExpressionErrors = (p, errors) => {
  if errors.shorthandAssign >= 0 {
    raiseAt(
      p,
      errors.shorthandAssign,
      "Shorthand property assignments are valid only in destructuring patterns",
    )
  }
  if errors.doubleProto >= 0 {
    raiseAt(p, errors.doubleProto, "Redefinition of __proto__ property")
  }
}

let checkYieldAwaitInDefaultParams = p => {
  if p.yieldPos != 0 && (p.awaitPos == 0 || p.yieldPos < p.awaitPos) {
    raiseAt(p, p.yieldPos, "Yield expression cannot be a default value")
  }
  if p.awaitPos != 0 {
    raiseAt(p, p.awaitPos, "Await expression cannot be a default value")
  }
}
