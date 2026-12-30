// Functions, methods and arrow functions, with the blocks that are their bodies.

open State
open Tokenizer
open Grammar

// Blocks

let parseStatements = p => {
  let statements = []
  while p.token != BraceR {
    statements->Array.push(parseStatement(p, Block))
  }
  statements
}

// `exitStrict` ends the strict mode of a function body before the token after it is read.
let parseBlock = (~createsScope=true, ~exitStrict=false, p) => {
  let mark = mark(p)
  expect(p, BraceL)
  if createsScope {
    Scopes.enter(p, 0)
  }
  let body = parseStatements(p)
  if exitStrict {
    p.strict = false
  }
  next(p)
  if createsScope {
    Scopes.exit(p)
  }
  (mark, body)
}

let finishBlock = (p, (mark, body)) => finishNode(p, mark, BlockStatement(body))

// Runs `parse` without the labels around it.
let withFreshLabels = (p, parse) => {
  let oldLabels = p.labels
  p.labels = []
  let result = parse()
  p.labels = oldLabels
  result
}

// Directives

// Whether `in` or `instanceof` is at `pos`.
let isKeywordOperatorAt = (p, pos) => {
  let rec wordEnd = stop => {
    let code = fullCodeAt(p, stop)
    stop < pos + 11 && Chars.isIdentifierChar(code) ? wordEnd(stop + Text.width(code)) : stop
  }

  let stop = wordEnd(pos + 1)
  switch Text.sub(p.input, pos, stop) {
  | "in" | "instanceof" => !isAt(p, stop, '\\')
  | _ => false
  }
}

// Whether the text after a directive's string cannot continue the expression.
let endsDirective = (p, stringStop) => {
  let stop = skipSpaceFrom(p, stringStop)
  let onNextLine = () => hasLineBreakBetween(p, stringStop, stop)
  if stop == String.length(p.input) {
    true
  } else {
    switch Text.toChar(codeAt(p, stop)) {
    | ';' | '}' => true
    | '(' | '`' | '.' | '[' | '/' | '*' | '%' | '<' | '>' | '=' | ',' | '?' | '^' | '&' => false
    | ('+' | '-') as char => isAt(p, stop + 1, char) && onNextLine()
    | '!' => !isAt(p, stop + 1, '=') && onNextLine()
    | 'i' => !isKeywordOperatorAt(p, stop) && onNextLine()
    | _ => onNextLine()
    }
  }
}

// Whether a `"use strict"` directive is in the prologue at `from`.
let rec strictDirective = (p, from) =>
  p.ecmaVersion >= 5 && {
      let start = skipSpaceFrom(p, from)
      switch Lookahead.stringLiteralEnd(p.input, start) {
      | None => false
      | Some(stop) =>
        if Text.sub(p.input, start + 1, stop - 1) == "use strict" {
          endsDirective(p, stop)
        } else {
          let next = skipSpaceFrom(p, stop)
          strictDirective(p, isAt(p, next, ';') ? next + 1 : next)
        }
      }
    }

// Marks the leading string statements of a program or function body as directives.
let adaptDirectivePrologue = (p, statements: array<Ast.node>) => {
  let rec adapt = index =>
    switch statements[index] {
    | Some(
        {
          desc: ExpressionStatement({
            expression: {desc: Literal({value: String(_), raw}), span} as expression,
          }),
        } as node,
      ) if p.ecmaVersion >= 5 && span.start == node.span.start =>
      // A parenthesized string starts after its statement.
      let directive = Some(Text.sub(raw, 1, String.length(raw) - 1))
      statements[index] = {...node, desc: ExpressionStatement({expression, directive})}
      adapt(index + 1)
    | _ => ()
    }
  adapt(0)
  statements
}

// Functions

// Where a function appears. `Hanging` is the body of an `if` or a label, which declares nothing.
// After `export default` the name is optional.
type kind = Expression | Declaration | Hanging | ExportDefault

let isSimpleParamList = params =>
  params->Array.every((param: Ast.node) =>
    switch param.desc {
    | Identifier(_) => true
    | _ => false
    }
  )

let checkParams = (p, params, ~allowDuplicates) => {
  let names = allowDuplicates ? None : Some(Set.make())
  params->Array.forEach(param => Assignable.checkLvalInnerPattern(p, ~binding=Var, ~names?, param))
}

// Checks the parameters too: a directive in the body decides the mode they are read in.
let parseFunctionBody = (~id=?, ~isArrow=false, ~isMethod=false, p, start, params) => {
  let oldStrict = p.strict
  let isSimple = isSimpleParamList(params)
  let nonSimple = p.ecmaVersion >= 7 && !isSimple
  let useStrict = (!oldStrict || nonSimple) && strictDirective(p, p.stop)
  if useStrict && nonSimple {
    raiseAt(p, start, "Illegal 'use strict' directive in function with non-simple parameter list")
  }
  withFreshLabels(p, () => {
    if useStrict {
      p.strict = true
    }
    let isSloppyFunction = !(oldStrict || useStrict || isArrow || isMethod)
    checkParams(p, params, ~allowDuplicates=isSloppyFunction && isSimple)
    if p.strict {
      id->Option.forEach(id => Assignable.checkLvalSimple(p, ~binding=Outside, id))
    }
    let (mark, body) = parseBlock(p, ~createsScope=false, ~exitStrict=useStrict && !oldStrict)
    let body = finishBlock(p, (mark, adaptDirectivePrologue(p, body)))
    Scopes.exit(p)
    body
  })
}

// Runs `parse` with no `yield` or `await` seen so far, and restores what was seen after it.
let withFreshPositions = (p, parse) => {
  let oldYieldPos = p.yieldPos
  let oldAwaitPos = p.awaitPos
  let oldAwaitIdentPos = p.awaitIdentPos
  p.yieldPos = 0
  p.awaitPos = 0
  p.awaitIdentPos = 0
  let result = parse()
  p.yieldPos = oldYieldPos
  p.awaitPos = oldAwaitPos
  p.awaitIdentPos = oldAwaitIdentPos
  result
}

let parseFunctionParams = p => {
  expect(p, ParenL)
  let params = Bindings.parseBindingList(
    p,
    ParenR,
    ~allowTrailingComma=p.ecmaVersion >= 8,
    ~element=param => param,
    ~hole=None,
  )

  checkYieldAwaitInDefaultParams(p)
  params
}

// Parses a function after its keyword.
let parseFunction = (p, mark, kind, ~isAsync) => {
  let allowGenerator = p.ecmaVersion >= 9 || (p.ecmaVersion >= 6 && !isAsync)
  if allowGenerator && p.token == Star && kind == Hanging {
    unexpected(p)
  }
  let isGenerator = allowGenerator && eat(p, Star)
  let declaredId = if kind == Expression || (kind == ExportDefault && p.token != Name) {
    None
  } else {
    let id = parseIdent(p, ~liberal=false)
    let isSpecial = p.strict || isGenerator || isAsync
    let binding = isSpecial ? Scopes.strictFunctionBinding(p) : Function
    if kind != Hanging {
      Assignable.checkLvalSimple(p, ~binding, id)
    }
    Some(id)
  }

  let (id, params, body) = withFreshPositions(p, () => {
    Scopes.enter(p, Scope.functionFlags(~isAsync, ~isGenerator))
    let id =
      kind == Expression && p.token == Name ? Some(parseIdent(p, ~liberal=false)) : declaredId

    let params = parseFunctionParams(p)
    (id, params, parseFunctionBody(p, ~id?, mark.at, params))
  })

  let func = {Ast.id, isGenerator, isAsync, hasExpressionBody: false, params, body}
  finishNode(p, mark, kind == Expression ? FunctionExpression(func) : FunctionDeclaration(func))
}

// Parses the parameters and body of an object or class method.
let parseMethod = (~allowDirectSuper=false, p, ~isGenerator, ~isAsync) => {
  let mark = mark(p)
  let (params, body) = withFreshPositions(p, () => {
    let flags = Scope.functionFlags(~isAsync, ~isGenerator) ||| Scope.super
    Scopes.enter(p, allowDirectSuper ? flags ||| Scope.directSuper : flags)
    let params = parseFunctionParams(p)
    (params, parseFunctionBody(p, mark.at, params, ~isMethod=true))
  })

  finishNode(
    p,
    mark,
    FunctionExpression({id: None, isGenerator, isAsync, hasExpressionBody: false, params, body}),
  )
}

// Parses an arrow function after its arrow. The parameters were parsed as expressions.
let parseArrowExpression = (p, mark, params, ~isAsync, forInit) =>
  withFreshPositions(p, () => {
    Scopes.enter(p, Scope.functionFlags(~isAsync, ~isGenerator=false) ||| Scope.arrow)
    let params = Assignable.toAssignableParams(p, params)
    let hasExpressionBody = p.token != BraceL
    let body = if hasExpressionBody {
      let body = parseMaybeAssign(p, ~forInit)
      checkParams(p, params, ~allowDuplicates=false)
      Scopes.exit(p)
      body
    } else {
      parseFunctionBody(p, mark.at, params, ~isArrow=true)
    }

    finishNode(
      p,
      mark,
      ArrowFunctionExpression({
        id: None,
        isGenerator: false,
        isAsync,
        hasExpressionBody,
        params,
        body,
      }),
    )
  })
