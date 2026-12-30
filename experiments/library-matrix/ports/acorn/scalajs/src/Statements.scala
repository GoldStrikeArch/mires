// Statements.

package acorn

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** The statement whose single-statement body is being parsed. Block is a statement list, where
  * declarations are allowed, and Other a loop, `with`, or a label inside one of the others.
  */
enum StatementContext:
  case Block, If, Label, Other

/** The names a module has exported so far. */
type Exports = mutable.Set[String]

trait Statements:
  self: Parser =>

  import options.{ecmaVersion, inModule}

  def parseTopLevel(start: Int, startLoc: Option[Position]): Program =
    val exports: Exports = mutable.HashSet.empty
    val body = ArrayBuffer.empty[Node]
    while token != Token.Eof do body += parseStatement(StatementContext.Block, Some(exports))
    if inModule then for (name, pos) <- undefinedExports.headOption do raise(pos, s"Export '$name' is not defined")
    adaptDirectivePrologue(body)
    next()
    finishNode(Program(if inModule then "module" else "script", body), start, startLoc)

  /** `exports` is present at the top level only. */
  def parseStatement(context: StatementContext, exports: Option[Exports] = None): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    statementStart = start
    val isBody = context != StatementContext.Block
    if isLet(isBody) then parseVarStatement(start, startLoc, "let", isBody)
    else
      token match
        case Token.Break | Token.Continue => parseBreakContinueStatement(start, startLoc)
        case Token.Debugger =>
          next()
          semicolon()
          finishNode(DebuggerStatement(), start, startLoc)
        case Token.Do => parseDoStatement(start, startLoc)
        case Token.For => parseForStatement(start, startLoc)
        case Token.Function =>
          val allowed = context == StatementContext.Block || !strict && context != StatementContext.Other
          if !allowed && ecmaVersion >= 6 then unexpected()
          parseFunctionStatement(start, startLoc, isAsync = false, isDeclaration = !isBody)
        case Token.Class =>
          if isBody then unexpected()
          parseClassDeclaration(start, startLoc, nullableId = false)
        case Token.If => parseIfStatement(start, startLoc)
        case Token.Return => parseReturnStatement(start, startLoc)
        case Token.Switch => parseSwitchStatement(start, startLoc)
        case Token.Throw => parseThrowStatement(start, startLoc)
        case Token.Try => parseTryStatement(start, startLoc)
        case Token.Const | Token.Var => parseVarStatement(start, startLoc, value, isBody)
        case Token.While => parseWhileStatement(start, startLoc)
        case Token.With => parseWithStatement(start, startLoc)
        case Token.BraceL => parseBlock(start, startLoc)
        case Token.Semi =>
          next()
          finishNode(EmptyStatement(), start, startLoc)
        case Token.Export | Token.Import => parseModuleStatement(start, startLoc, exports)
        case _ => parseOtherStatement(start, startLoc, context)

  private def parseModuleStatement(start: Int, startLoc: Option[Position], exports: Option[Exports]): Node =
    def isExpression = codeAt(skipSpaceFrom(pos)) match
      case '(' | '.' => true
      case _ => false
    if ecmaVersion > 10 && token == Token.Import && isExpression then parseExpressionStatement(start, startLoc, parseExpression())
    else
      val names = exports.getOrElse(raise(start, "'import' and 'export' may only appear at the top level"))
      if !inModule then raise(start, "'import' and 'export' may appear only with 'sourceType: module'")
      if token == Token.Import then parseImport(start, startLoc) else parseExport(start, startLoc, names)

  /** Parses the statements that start with a name or an expression. */
  private def parseOtherStatement(start: Int, startLoc: Option[Position], context: StatementContext): Node =
    val isBody = context != StatementContext.Block
    if isAsyncFunction then
      if isBody then unexpected()
      next()
      parseFunctionStatement(start, startLoc, isAsync = true, isDeclaration = true)
    else
      usingKind(isFor = false) match
        case Some(kind) => parseUsingStatement(start, startLoc, kind, isBody)
        case None =>
          val startsWithName = token == Token.Name
          parseExpression() match
            case label: Identifier if startsWithName && eat(Token.Colon) => parseLabeledStatement(start, startLoc, label, context)
            case expression => parseExpressionStatement(start, startLoc, expression)

  private def parseUsingStatement(start: Int, startLoc: Option[Position], kind: String, isBody: Boolean): Node =
    if !allowUsing then
      raise(start, "Using declaration cannot appear in the top level when source type is `script` or in the bare case statement")
    if isBody then raise(start, "Using declaration is not allowed in single-statement positions")
    if kind == "await using" then
      if !canAwait then raise(start, "Await using cannot appear outside of async function")
      next()
    next()
    val declarations = parseVar(isFor = false, kind)
    semicolon()
    finishNode(VariableDeclaration(kind, declarations), start, startLoc)

  private def parseBreakContinueStatement(start: Int, startLoc: Option[Position]): Node =
    val isBreak = token == Token.Break
    next()
    val label =
      if eat(Token.Semi) || canInsertSemicolon then None
      else
        if token != Token.Name then unexpected()
        val id = parseIdent()
        semicolon()
        Some(id)
    val hasTarget = labels.exists { target =>
      val matches = if label.isEmpty then target.kind.isDefined else target.name == label.map(_.name)
      matches && (isBreak || target.kind.contains(LabelKind.Loop))
    }
    if !hasTarget then raise(start, if isBreak then "Unsyntactic break" else "Unsyntactic continue")
    finishNode(if isBreak then BreakStatement(label) else ContinueStatement(label), start, startLoc)

  /** Runs `parse` where unlabeled jumps refer to the statement being parsed. */
  private def withLabel[T](kind: LabelKind)(parse: => T): T =
    labels += Label(None, Some(kind))
    val result = parse
    exitLabel()
    result

  def exitLabel(): Unit = labels.dropRightInPlace(1)

  private def parseDoStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    val body = withLabel(LabelKind.Loop)(parseStatement(StatementContext.Other))
    expect(Token.While)
    val test = parseParenExpression()
    if ecmaVersion >= 6 then eat(Token.Semi) else semicolon()
    finishNode(DoWhileStatement(body, test), start, startLoc)

  private def parseIfStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    val test = parseParenExpression()
    val consequent = parseStatement(StatementContext.If)
    val alternate = Option.when(eat(Token.Else))(parseStatement(StatementContext.If))
    finishNode(IfStatement(test, consequent, alternate), start, startLoc)

  private def parseReturnStatement(start: Int, startLoc: Option[Position]): Node =
    if !inFunction then raise(start, "'return' outside of function")
    next()
    val argument =
      if eat(Token.Semi) || canInsertSemicolon then None
      else
        val expression = parseExpression()
        semicolon()
        Some(expression)
    finishNode(ReturnStatement(argument), start, startLoc)

  private def parseSwitchStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    val discriminant = parseParenExpression()
    val cases = ArrayBuffer.empty[Node]
    expect(Token.BraceL)
    withLabel(LabelKind.Switch) {
      enterScope(Scope.Switch)
      var sawDefault = false
      while token != Token.BraceR do
        val isDefault = token == Token.Default
        cases += parseSwitchCase(isDefault && sawDefault)
        sawDefault ||= isDefault
      exitScope()
      next()
    }
    finishNode(SwitchStatement(discriminant, cases), start, startLoc)

  private def parseSwitchCase(isSecondDefault: Boolean): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val isCase = token == Token.Case
    if !isCase && token != Token.Default then unexpected()
    next()
    if isSecondDefault then raise(lastTokStart, "Multiple default clauses")
    val test = Option.when(isCase)(parseExpression())
    expect(Token.Colon)
    val consequent = ArrayBuffer.empty[Node]
    while token != Token.BraceR && token != Token.Case && token != Token.Default do
      consequent += parseStatement(StatementContext.Block)
    finishNode(SwitchCase(test, consequent), start, startLoc)

  private def parseThrowStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    if hasLineBreakBeforeToken then raise(lastTokEnd, "Illegal newline after throw")
    val argument = parseExpression()
    semicolon()
    finishNode(ThrowStatement(argument), start, startLoc)

  private def parseTryStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    val block = parseBlock(this.start, this.startLoc)
    val handler = Option.when(token == Token.Catch)(parseCatchClause())
    val finalizer = Option.when(eat(Token.Finally))(parseBlock(this.start, this.startLoc))
    if handler.isEmpty && finalizer.isEmpty then raise(start, "Missing catch or finally clause")
    finishNode(TryStatement(block, handler, finalizer), start, startLoc)

  private def parseCatchClause(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    next()
    val param =
      if eat(Token.ParenL) then
        val pattern = parseBindingAtom()
        val isSimple = pattern.isInstanceOf[Identifier]
        enterScope(if isSimple then Scope.SimpleCatch else 0)
        checkLValPattern(pattern, Some(if isSimple then Binding.SimpleCatch else Binding.Lexical))
        expect(Token.ParenR)
        Some(pattern)
      else
        if ecmaVersion < 10 then unexpected()
        enterScope(0)
        None
    val body = parseBlock(this.start, this.startLoc, createsScope = false)
    exitScope()
    finishNode(CatchClause(param, body), start, startLoc)

  private def parseWhileStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    val test = parseParenExpression()
    val body = withLabel(LabelKind.Loop)(parseStatement(StatementContext.Other))
    finishNode(WhileStatement(test, body), start, startLoc)

  private def parseWithStatement(start: Int, startLoc: Option[Position]): Node =
    if strict then raise(start, "'with' in strict mode")
    next()
    val target = parseParenExpression()
    val body = parseStatement(StatementContext.Other)
    finishNode(WithStatement(target, body), start, startLoc)

  private def parseLabeledStatement(start: Int, startLoc: Option[Position], label: Identifier, context: StatementContext): Node =
    if labels.exists(_.name.contains(label.name)) then raise(label.start, s"Label '${label.name}' is already declared")
    val kind =
      if token.isLoop then Some(LabelKind.Loop) else if token == Token.Switch then Some(LabelKind.Switch) else None
    // Labels in a row all name the statement after the last one.
    for outer <- labels.reverseIterator.takeWhile(_.statementStart == start) do
      outer.statementStart = this.start
      outer.kind = kind
    labels += Label(Some(label.name), kind, this.start)
    val bodyContext = context match
      case StatementContext.Block | StatementContext.Label => StatementContext.Label
      case StatementContext.If | StatementContext.Other => StatementContext.Other
    val body = parseStatement(bodyContext)
    exitLabel()
    finishNode(LabeledStatement(label, body), start, startLoc)

  private def parseExpressionStatement(start: Int, startLoc: Option[Position], expression: Node): Node =
    semicolon()
    finishNode(ExpressionStatement(expression), start, startLoc)

  /** Parses statements up to the closing brace, which stays the current token. */
  private def parseStatementList(): ArrayBuffer[Node] =
    val body = ArrayBuffer.empty[Node]
    while token != Token.BraceR do body += parseStatement(StatementContext.Block)
    body

  /** `exitStrict` ends the strict mode of a function body before the token after it is read. */
  def parseBlock(start: Int, startLoc: Option[Position], createsScope: Boolean = true, exitStrict: Boolean = false): BlockStatement =
    expect(Token.BraceL)
    if createsScope then enterScope(0)
    val body = parseStatementList()
    if exitStrict then strict = false
    next()
    if createsScope then exitScope()
    finishNode(BlockStatement(body), start, startLoc)

  /** Parses `static { .. }` after its opening brace. */
  def parseClassStaticBlock(start: Int, startLoc: Option[Position]): StaticBlock =
    val oldLabels = labels
    labels = ArrayBuffer.empty
    enterScope(Scope.ClassStaticBlock | Scope.Super)
    val body = parseStatementList()
    next()
    exitScope()
    labels = oldLabels
    finishNode(StaticBlock(body), start, startLoc)

  private def parseFunctionStatement(start: Int, startLoc: Option[Position], isAsync: Boolean, isDeclaration: Boolean): Node =
    next()
    parseFunction(start, startLoc, if isDeclaration then FunctionKind.Declaration else FunctionKind.Hanging, isAsync)

  /** Marks the leading string statements of a program or function body as directives. */
  def adaptDirectivePrologue(statements: collection.Seq[Node]): Unit =
    // A parenthesized string starts after its statement.
    def mark(statement: Node): Boolean = statement match
      case directive @ ExpressionStatement(literal @ Literal(LiteralValue.Text(_), raw)) if literal.start == statement.start =>
        directive.directive = Some(raw.substring(1, raw.length - 1))
        true
      case _ => false
    if ecmaVersion >= 5 then statements.forall(mark)
