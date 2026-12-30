// Import and export declarations.

open State
open Tokenizer
open Grammar

// The name of an `import` or `export` specifier, or of an attribute.
let specifierName = (p, node: Ast.node) =>
  switch node.desc {
  | Identifier(name) | Literal({value: String(name)}) => name
  | _ => unexpectedAt(p, node.span.start)
  }

let parseModuleSource = p => p.token == String ? parseLiteral(p) : unexpected(p)

let parseModuleExportName = p =>
  if p.ecmaVersion < 13 || p.token != String {
    parseIdent(p)
  } else {
    let literal = parseLiteral(p)
    if Text.hasLoneSurrogate(specifierName(p, literal)) {
      raiseAt(p, literal.span.start, "An export name cannot include a lone surrogate.")
    }
    literal
  }

// Parses `with { type: "json" }`, if it is there.
let parseWithClause = p =>
  if p.ecmaVersion < 16 || !eat(p, With) {
    []
  } else {
    let names = Set.make()
    parseBracedList(p, p => {
      let mark = mark(p)
      let key = p.token == String ? parseLiteral(p) : parseIdent(p)
      expect(p, Colon)
      let value = parseModuleSource(p)
      let attribute = finishNode(p, mark, ImportAttribute({key, value}))
      let name = specifierName(p, key)
      if names->Set.has(name) {
        raiseAt(p, key.span.start, "Duplicate attribute key '" ++ name ++ "'")
      }
      names->Set.add(name)
      attribute
    })
  }

// Exports

let checkExport = (p, exports, name, pos) => {
  if exports->Set.has(name) {
    raiseAt(p, pos, "Duplicate export '" ++ name ++ "'")
  }
  exports->Set.add(name)
}

let rec checkPatternExport = (p, exports, pattern: Ast.node) =>
  switch pattern.desc {
  | Identifier(name) => checkExport(p, exports, name, pattern.span.start)
  | ObjectPattern(properties) =>
    properties->Array.forEach(property => checkPatternExport(p, exports, property))
  | ArrayPattern(elements) =>
    elements->Array.forEach(element =>
      element->Option.forEach(element => checkPatternExport(p, exports, element))
    )
  | Property({value}) => checkPatternExport(p, exports, value)
  | AssignmentPattern({left}) => checkPatternExport(p, exports, left)
  | RestElement(argument) => checkPatternExport(p, exports, argument)
  | _ => ()
  }

let checkDeclarationExport = (p, exports, declaration: Ast.node) =>
  switch declaration.desc {
  | VariableDeclaration({declarations}) =>
    declarations->Array.forEach((declarator: Ast.node) =>
      switch declarator.desc {
      | VariableDeclarator({id}) => checkPatternExport(p, exports, id)
      | _ => ()
      }
    )
  | FunctionDeclaration({id: Some(id)}) | ClassDeclaration({id: Some(id)}) =>
    checkPatternExport(p, exports, id)
  | _ => ()
  }

let parseExportAllDeclaration = (p, mark, exports) => {
  let exported = if p.ecmaVersion >= 11 && eatContextual(p, "as") {
    let name = parseModuleExportName(p)
    checkExport(p, exports, specifierName(p, name), p.lastTokStart)
    Some(name)
  } else {
    None
  }

  expectContextual(p, "from")
  let source = parseModuleSource(p)
  let attributes = parseWithClause(p)
  semicolon(p)
  finishNode(p, mark, ExportAllDeclaration({exported, source, attributes}))
}

let parseExportDefaultDeclaration = p => {
  let mark = mark(p)
  let isAsync = Declarations.isAsyncFunction(p)
  switch p.token {
  | Class => Classes.parseClassDeclaration(p, mark, ~nullableId=true)
  | token if token == Function || isAsync =>
    next(p)
    if isAsync {
      next(p)
    }
    Functions.parseFunction(p, mark, ExportDefault, ~isAsync)
  | _ =>
    let declaration = parseMaybeAssign(p)
    semicolon(p)
    declaration
  }
}

let shouldParseExportStatement = p =>
  switch p.token {
  | Var | Const | Class | Function => true
  | _ => Declarations.isLet(p) || Declarations.isAsyncFunction(p)
  }

let parseExportSpecifier = (p, exports) => {
  let mark = mark(p)
  let local = parseModuleExportName(p)
  let exported = eatContextual(p, "as") ? parseModuleExportName(p) : local
  checkExport(p, exports, specifierName(p, exported), exported.span.start)
  finishNode(p, mark, ExportSpecifier({local, exported}))
}

// Checks a name that is exported from this module itself.
let checkLocalSpecifier = (p, specifier: Ast.node) =>
  switch specifier.desc {
  | ExportSpecifier({local: {desc: Identifier(name), span} as local}) =>
    checkUnreserved(p, local)
    Scopes.checkLocalExport(p, name, span.start)
  | ExportSpecifier({local}) =>
    raiseAt(
      p,
      local.span.start,
      "A string literal cannot be used as an exported binding without `from`.",
    )
  | _ => ()
  }

let parseExportSpecifiers = (p, mark, exports) => {
  let specifiers = parseBracedList(p, p => parseExportSpecifier(p, exports))
  let (source, attributes) = if eatContextual(p, "from") {
    let source = parseModuleSource(p)
    (Some(source), parseWithClause(p))
  } else {
    specifiers->Array.forEach(specifier => checkLocalSpecifier(p, specifier))
    (None, [])
  }

  semicolon(p)
  finishNode(p, mark, ExportNamedDeclaration({declaration: None, specifiers, source, attributes}))
}

let parseExport = (p, mark, exports) => {
  next(p)
  if eat(p, Star) {
    parseExportAllDeclaration(p, mark, exports)
  } else if eat(p, Default) {
    checkExport(p, exports, "default", p.lastTokStart)
    let declaration = parseExportDefaultDeclaration(p)
    finishNode(p, mark, ExportDefaultDeclaration(declaration))
  } else if shouldParseExportStatement(p) {
    let declaration = parseStatement(p, Block)
    checkDeclarationExport(p, exports, declaration)
    finishNode(
      p,
      mark,
      ExportNamedDeclaration({
        declaration: Some(declaration),
        specifiers: [],
        source: None,
        attributes: [],
      }),
    )
  } else {
    parseExportSpecifiers(p, mark, exports)
  }
}

// Imports

let parseImportBinding = p => {
  let local = parseIdent(p, ~liberal=false)
  Assignable.checkLvalSimple(p, local, ~binding=Lexical)
  local
}

let parseImportDefaultSpecifier = p => {
  let mark = mark(p)
  let local = parseImportBinding(p)
  finishNode(p, mark, ImportDefaultSpecifier(local))
}

let parseImportNamespaceSpecifier = p => {
  let mark = mark(p)
  next(p)
  expectContextual(p, "as")
  let local = parseImportBinding(p)
  finishNode(p, mark, ImportNamespaceSpecifier(local))
}

let parseImportSpecifier = p => {
  let mark = mark(p)
  let imported = parseModuleExportName(p)
  let local = if eatContextual(p, "as") {
    parseImportBinding(p)
  } else {
    checkUnreserved(p, imported)
    Assignable.checkLvalSimple(p, imported, ~binding=Lexical)
    imported
  }

  finishNode(p, mark, ImportSpecifier({imported, local}))
}

let parseImportSpecifiers = p => {
  let specifiers = p.token == Name ? [parseImportDefaultSpecifier(p)] : []
  if specifiers->Array.length == 0 || eat(p, Comma) {
    if p.token == Star {
      specifiers->Array.push(parseImportNamespaceSpecifier(p))
    } else {
      specifiers->Array.pushMany(parseBracedList(p, parseImportSpecifier))
    }
  }
  specifiers
}

let parseImport = (p, mark) => {
  next(p)
  let specifiers = if p.token == String {
    []
  } else {
    let specifiers = parseImportSpecifiers(p)
    expectContextual(p, "from")
    specifiers
  }

  let source = parseModuleSource(p)
  let attributes = parseWithClause(p)
  semicolon(p)
  finishNode(p, mark, ImportDeclaration({specifiers, source, attributes}))
}
