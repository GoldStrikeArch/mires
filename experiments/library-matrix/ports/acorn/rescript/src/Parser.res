// The entry of the parser.

open State

let grammar = {
  statement: Statements.parseStatement,
  maybeAssign: Expressions.parseMaybeAssign,
  exprSubscripts: Subscripts.parseExprSubscripts,
  obj: Objects.parseObj,
}

let create = (options: options, input) => {
  let {ecmaVersion, inModule} = options
  let startLoc = options.locations ? Some({Ast.line: 1, column: 0}) : None
  {
    options,
    ecmaVersion,
    inModule,
    input,
    grammar,
    keywords: ReservedWords.keywords(~ecmaVersion, ~inModule),
    reservedWords: ReservedWords.make(~ecmaVersion, ~inModule),
    pos: 0,
    curLine: 1,
    lineStart: 0,
    containsEsc: false,
    token: Eof,
    value: "",
    literal: Null,
    start: 0,
    stop: 0,
    startLoc,
    stopLoc: startLoc,
    lastTokStart: 0,
    lastTokStop: 0,
    lastTokStartLoc: startLoc,
    lastTokStopLoc: startLoc,
    context: [BraceStat],
    exprAllowed: true,
    inTemplateElement: false,
    strict: false,
    potentialArrowAt: -1,
    potentialArrowInForAwait: false,
    statementStart: 0,
    yieldPos: 0,
    awaitPos: 0,
    awaitIdentPos: 0,
    labels: [],
    undefinedExports: Map.make(),
    scopeStack: [],
    privateNameStack: [],
    comments: [],
  }
}

let parseTopLevel = (p, mark) => {
  let exports = Set.make()
  let statements = []
  while p.token != Eof {
    statements->Array.push(Grammar.parseStatement(p, Block, ~exports))
  }
  p.undefinedExports->Map.forEachWithKey((pos, name) =>
    raiseAt(p, pos, "Export '" ++ name ++ "' is not defined")
  )
  let body = Functions.adaptDirectivePrologue(p, statements)
  Tokenizer.next(p)
  finishNode(p, mark, Program({sourceType: p.inModule ? "module" : "script", body}))
}

let parse = p => {
  Scopes.enter(p, Scope.top)
  p.strict = p.inModule || Functions.strictDirective(p, 0)
  if p.ecmaVersion >= 14 && p.input->String.startsWithFrom("#!", 0) {
    Tokenizer.skipLineComment(p, 2)
  }
  let mark = mark(p)
  Tokenizer.nextToken(p)
  parseTopLevel(p, mark)
}
