// Import and export declarations.

package acorn

import scala.collection.IndexedSeq as Seq
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js

trait Modules:
  self: Parser =>

  import options.{ecmaVersion, inModule}

  /** The name of an `import` or `export` specifier, or of an attribute. */
  private def specifierName(node: Node): String = node match
    case Identifier(name) => name
    case Literal(LiteralValue.Text(name), _) => name
    case _ => throw IllegalArgumentException("a specifier is an identifier or a string")

  // Exports

  def parseExport(start: Int, startLoc: Option[Position], exports: Exports): Node =
    next()
    if eat(Token.Star) then parseExportAllDeclaration(start, startLoc, exports)
    else if eat(Token.Default) then
      checkExport(exports, "default", lastTokStart)
      finishNode(ExportDefaultDeclaration(parseExportDefaultDeclaration()), start, startLoc)
    else if shouldParseExportStatement then
      val declaration = parseStatement(StatementContext.Block)
      declaration match
        case VariableDeclaration(_, declarations) => for declarator <- declarations do checkPatternExport(exports, declarator.id)
        case FunctionDeclaration(id, _, _, _, _) => for id <- id do checkExport(exports, id.name, id.start)
        case ClassDeclaration(id, _, _) => for id <- id do checkExport(exports, id.name, id.start)
        case _ =>
      finishNode(ExportNamedDeclaration(Some(declaration), Seq.empty, None, Seq.empty), start, startLoc)
    else
      val specifiers = parseBracedList(parseExportSpecifier(exports))
      val source = Option.when(eatContextual("from"))(parseModuleSource())
      val attributes = if source.isDefined then parseWithClause() else Seq.empty
      if source.isEmpty then
        for ExportSpecifier(local, _) <- specifiers do
          local match
            case local: Identifier =>
              checkUnreserved(local)
              checkLocalExport(local)
            case _ => raise(local.start, "A string literal cannot be used as an exported binding without `from`.")
      semicolon()
      finishNode(ExportNamedDeclaration(None, specifiers, source, attributes), start, startLoc)

  private def parseExportAllDeclaration(start: Int, startLoc: Option[Position], exports: Exports): Node =
    val exported = Option.when(ecmaVersion >= 11 && eatContextual("as")) {
      val name = parseModuleExportName()
      checkExport(exports, specifierName(name), lastTokStart)
      name
    }
    expectContextual("from")
    val source = parseModuleSource()
    val attributes = parseWithClause()
    semicolon()
    finishNode(ExportAllDeclaration(exported, source, attributes), start, startLoc)

  private def parseModuleSource(): Node = if token == Token.String then parseLiteral() else unexpected()

  private def shouldParseExportStatement: Boolean = token match
    case Token.Var | Token.Const | Token.Class | Token.Function => true
    case _ => isLet() || isAsyncFunction

  private def parseExportDefaultDeclaration(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val isAsync = isAsyncFunction
    if token == Token.Function || isAsync then
      next()
      if isAsync then next()
      parseFunction(start, startLoc, FunctionKind.ExportDefault, isAsync)
    else if token == Token.Class then parseClassDeclaration(start, startLoc, nullableId = true)
    else
      val declaration = parseMaybeAssign()
      semicolon()
      declaration

  private def checkExport(exports: Exports, name: String, pos: Int): Unit =
    if !exports.add(name) then raise(pos, s"Duplicate export '$name'")

  private def checkPatternExport(exports: Exports, pattern: Node): Unit = pattern match
    case Identifier(name) => checkExport(exports, name, pattern.start)
    case ObjectPattern(properties) => for property <- properties do checkPatternExport(exports, property)
    case ArrayPattern(elements) => for element <- elements; pattern <- element do checkPatternExport(exports, pattern)
    case property: Property => checkPatternExport(exports, property.value)
    case AssignmentPattern(left, _) => checkPatternExport(exports, left)
    case RestElement(argument) => checkPatternExport(exports, argument)
    case _ =>

  private def parseExportSpecifier(exports: Exports): ExportSpecifier =
    val (start, startLoc) = (this.start, this.startLoc)
    val local = parseModuleExportName()
    val exported = if eatContextual("as") then parseModuleExportName() else local
    checkExport(exports, specifierName(exported), exported.start)
    finishNode(ExportSpecifier(local, exported), start, startLoc)

  /** Parses `{ item, item }` with an optional trailing comma. */
  private def parseBracedList[T <: Node](parseItem: => T): Seq[T] =
    val nodes = ArrayBuffer.empty[T]
    expect(Token.BraceL)
    while !eat(Token.BraceR) && !(nodes.nonEmpty && isListEnd()) do nodes += parseItem
    nodes

  /** Eats the comma between two items, and the closing brace if it follows. */
  private def isListEnd(): Boolean =
    expect(Token.Comma)
    afterTrailingComma(Token.BraceR)

  // Imports

  def parseImport(start: Int, startLoc: Option[Position]): Node =
    next()
    val specifiers =
      if token == Token.String then Seq.empty
      else
        val specifiers = parseImportSpecifiers()
        expectContextual("from")
        specifiers
    val source = parseModuleSource()
    val attributes = parseWithClause()
    semicolon()
    finishNode(ImportDeclaration(specifiers, source, attributes), start, startLoc)

  private def parseImportSpecifiers(): Seq[Node] =
    val nodes = ArrayBuffer.empty[Node]
    if token == Token.Name then nodes += parseImportDefaultSpecifier()
    if nodes.isEmpty || eat(Token.Comma) then
      if token == Token.Star then nodes += parseImportNamespaceSpecifier() else nodes ++= parseBracedList(parseImportSpecifier())
    nodes

  private def parseImportBinding(): Node =
    val local = parseIdent(liberal = false)
    checkLValSimple(local, Some(Binding.Lexical))
    local

  private def parseImportDefaultSpecifier(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    finishNode(ImportDefaultSpecifier(parseImportBinding()), start, startLoc)

  private def parseImportNamespaceSpecifier(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    next()
    expectContextual("as")
    finishNode(ImportNamespaceSpecifier(parseImportBinding()), start, startLoc)

  private def parseImportSpecifier(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val imported = parseModuleExportName()
    val local =
      if eatContextual("as") then parseIdent(liberal = false)
      else
        checkUnreserved(imported)
        imported
    checkLValSimple(local, Some(Binding.Lexical))
    finishNode(ImportSpecifier(imported, local), start, startLoc)

  /** Parses `with { type: "json" }`, if it is there. */
  private def parseWithClause(): Seq[Node] =
    if ecmaVersion < 16 || !eat(Token.With) then Seq.empty
    else
      val attributeKeys = mutable.HashSet.empty[String]
      parseBracedList {
        val attribute = parseImportAttribute()
        val name = specifierName(attribute.key)
        if !attributeKeys.add(name) then raise(attribute.key.start, s"Duplicate attribute key '$name'")
        attribute
      }

  private def parseImportAttribute(): ImportAttribute =
    val (start, startLoc) = (this.start, this.startLoc)
    val key = if token == Token.String then parseLiteral() else parseIdent()
    expect(Token.Colon)
    val value = parseModuleSource()
    finishNode(ImportAttribute(key, value), start, startLoc)

  private def parseModuleExportName(): Node =
    if ecmaVersion < 13 || token != Token.String then parseIdent()
    else
      val literal = parseLiteral()
      if Modules.loneSurrogate.test(specifierName(literal)) then
        raise(literal.start, "An export name cannot include a lone surrogate.")
      literal

object Modules:
  private val loneSurrogate = js.RegExp("(?:[\\uD800-\\uDBFF](?![\\uDC00-\\uDFFF])|(?:[^\\uD800-\\uDBFF]|^)[\\uDC00-\\uDFFF])")
