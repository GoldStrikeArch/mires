// What every part of the grammar uses: the entry points behind `State.grammar`, names and
// literals.

open State
open Tokenizer

// `errors` collects what is only valid in a pattern. Without it the caller knows that the expression
// is not going to be a pattern, and the errors are reported at once.

let parseStatement = (~exports=?, p, context) => p.grammar.statement(p, context, exports)
let parseMaybeAssign = (~forInit=No, ~errors=?, p) => p.grammar.maybeAssign(p, forInit, errors)
let parseExprSubscripts = (~errors=?, p, forInit) => p.grammar.exprSubscripts(p, errors, forInit)
let parseObj = (~errors=?, p, ~isPattern) => p.grammar.obj(p, ~isPattern, errors)

let parseExpression = (~forInit=?, ~errors=?, p) => {
  let mark = mark(p)
  let expression = parseMaybeAssign(~forInit?, ~errors?, p)
  if p.token == Comma {
    let expressions = [expression]
    while eat(p, Comma) {
      expressions->Array.push(parseMaybeAssign(~forInit?, ~errors?, p))
    }
    finishNode(p, mark, SequenceExpression(expressions))
  } else {
    expression
  }
}

let parseParenExpression = p => {
  expect(p, ParenL)
  let expression = parseExpression(p)
  expect(p, ParenR)
  expression
}

// Parses `{ item, item }` with an optional trailing comma.
let parseBracedList = (p, parseItem) => {
  let items = []
  let rec parse = () =>
    if !eat(p, BraceR) {
      if items->Array.length > 0 {
        expect(p, Comma)
      }
      if items->Array.length == 0 || !afterTrailingComma(p, BraceR) {
        items->Array.push(parseItem(p))
        parse()
      }
    }
  expect(p, BraceL)
  parse()
  items
}

// Identifiers

// Checks that a name is not reserved where it is used.
let checkUnreserved = (p, node: Ast.node) =>
  switch node.desc {
  | Identifier(name) =>
    let raiseHere = message => raiseAt(p, node.span.start, message)
    if Scopes.inGenerator(p) && name == "yield" {
      raiseHere("Cannot use 'yield' as identifier inside a generator")
    }
    if Scopes.inAsync(p) && name == "await" {
      raiseHere("Cannot use 'await' as identifier inside an async function")
    }
    // `arguments:` is a label.
    let isLabel = node.span.start == p.statementStart && p.token == Colon
    let isArguments = name == "arguments" && !isLabel
    if Scopes.inClassFieldInit(p) && isArguments {
      raiseHere("Cannot use 'arguments' in class field initializer")
    }
    if Scopes.inClassStaticBlock(p) && (isArguments || name == "await") {
      raiseHere("Cannot use " ++ name ++ " in class static initialization block")
    }
    if p.keywords->Set.has(name) {
      raiseHere("Unexpected keyword '" ++ name ++ "'")
    }
    let isEscapedInEs5 =
      p.ecmaVersion < 6 && Text.sub(p.input, node.span.start, node.span.stop)->String.includes("\\")

    if !isEscapedInEs5 && p.reservedWords->ReservedWords.has(~strict=p.strict, name) {
      if !Scopes.inAsync(p) && name == "await" {
        raiseHere("Cannot use keyword 'await' outside an async function")
      } else {
        raiseHere("The keyword '" ++ name ++ "' is reserved")
      }
    }
  | _ => ()
  }

// The text of the current keyword, which is used as a name.
let keywordAsName = p =>
  switch Token.keyword(p.token) {
  | None => unexpected(p)
  | Some(name) =>
    // The tokenizer opened a context for a class or function, unless the last token was a dot.
    switch p.token {
    | Class | Function =>
      switch Text.sub(p.input, p.lastTokStart, p.lastTokStop) {
      | "." | "?." => ()
      | _ => ignore(Context.pop(p))
      }
    | _ => ()
    }
    p.token = Name
    name
  }

// Parses an identifier. A `liberal` one may be any word, as after a dot.
let parseIdent = (~liberal=true, p) => {
  let mark = mark(p)
  let name = p.token == Name ? p.value : keywordAsName(p)
  next(p, ~keywordIsName=liberal)
  let id = finishNode(p, mark, Identifier(name))
  if !liberal {
    checkUnreserved(p, id)
    if name == "await" && p.awaitIdentPos == 0 {
      p.awaitIdentPos = mark.at
    }
  }
  id
}

let raiseUndeclared = (p, name, span: Ast.span) =>
  raiseAt(p, span.start, "Private field '#" ++ name ++ "' must be declared in an enclosing class")

// Parses `#name`, which a class around it must declare in the end.
let parsePrivateIdent = p => {
  let mark = mark(p)
  if p.token != PrivateId {
    unexpected(p)
  }
  let name = p.value
  next(p)
  let id = finishNode(p, mark, PrivateIdentifier(name))
  switch p.privateNameStack->Array.last {
  | Some(names) => names.used->Array.push((name, id.span))
  | None => raiseUndeclared(p, name, id.span)
  }
  id
}

// Literals

// Parses the number, string or regular expression that is the current token.
let parseLiteral = p => {
  let mark = mark(p)
  let desc = Ast.Literal({value: p.literal, raw: Text.sub(p.input, p.start, p.stop)})
  next(p)
  finishNode(p, mark, desc)
}
