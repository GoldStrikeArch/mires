// Variable declarations, and the `for` statements that may start with one.

package acorn

import scala.collection.mutable.ArrayBuffer

trait Declarations:
  self: Parser =>

  import options.ecmaVersion

  // Looking ahead

  /** The end of the identifier-like word at `start`. */
  private def wordEnd(start: Int): Int =
    var end = start + unitsOf(fullCodeAt(start))
    while isIdentifierChar(fullCodeAt(end)) do end += unitsOf(fullCodeAt(end))
    end

  private def isWordPart(code: Int): Boolean = isIdentifierChar(code) || code == '\\'

  /** Whether the word at `start` is `in` or `instanceof`, which continue an expression. */
  private def isOperatorWord(start: Int, end: Int): Boolean = input.substring(start, end) match
    case "in" | "instanceof" => true
    case _ => false

  /** Whether `let` starts a declaration. `isBody` is set in single-statement positions, where only
    * `let [` is certainly not an identifier.
    */
  def isLet(isBody: Boolean = false): Boolean =
    ecmaVersion >= 6 && isContextual("let") && {
      val next = skipSpaceFrom(pos)
      fullCodeAt(next) match
        case '[' | '\\' => true
        case _ if isBody => false
        case '{' => true
        case code if isIdentifierStart(code) =>
          val end = wordEnd(next)
          codeAt(end) == '\\' || !isOperatorWord(next, end)
        case _ => false
    }

  /** Whether `async` is followed by `function` on the same line. */
  def isAsyncFunction: Boolean =
    ecmaVersion >= 8 && isContextual("async") && {
      val next = skipSpaceFrom(pos)
      !hasLineBreak(pos, next) && input.startsWith("function", next) && !isWordPart(fullCodeAt(next + 8))
    }

  private def isUsingKeyword(isFor: Boolean): Boolean =
    val next = skipSpaceFrom(pos)
    !hasLineBreak(pos, next) && startsUsingBinding(next, isFor)

  private def isAwaitUsingKeyword(isFor: Boolean): Boolean =
    val using = skipSpaceFrom(pos)
    val usingEnd = using + 5
    !hasLineBreak(pos, using) && input.startsWith("using", using) && usingEnd != input.length
      && !isWordPart(fullCodeAt(usingEnd)) && {
        val next = skipSpaceFrom(usingEnd)
        !hasLineBreak(usingEnd, next) && startsUsingBinding(next, isFor = false)
      }

  /** Whether a name that a `using` declaration can bind starts at `next`. */
  private def startsUsingBinding(next: Int, isFor: Boolean): Boolean =
    val code = fullCodeAt(next)
    (isIdentifierStart(code) || code == '\\') && {
      val end = wordEnd(next)
      if codeAt(end) == '\\' then true
      else if isFor && input.substring(next, end) == "of" then
        val afterOf = skipSpaceFrom(end)
        val following = codeAt(afterOf + 1)
        codeAt(afterOf) == '=' && following != '=' && following != '>'
      else !isOperatorWord(next, end)
    }

  /** The kind of the `using` or `await using` declaration that starts here, if one does. */
  def usingKind(isFor: Boolean): Option[String] =
    if ecmaVersion < 17 then None
    else if isContextual("using") && isUsingKeyword(isFor) then Some("using")
    else if isContextual("await") && isAwaitUsingKeyword(isFor) then Some("await using")
    else None

  private def isOf: Boolean = ecmaVersion >= 6 && isContextual("of")

  private def isUsing(kind: String): Boolean = kind == "using" || kind == "await using"

  // Declarations

  def parseVarStatement(start: Int, startLoc: Option[Position], kind: String, isBody: Boolean): Node =
    if isBody && kind != "var" then unexpected()
    next()
    val declarations = parseVar(isFor = false, kind)
    semicolon()
    finishNode(VariableDeclaration(kind, declarations), start, startLoc)

  /** Parses the declarators after the keyword. */
  def parseVar(isFor: Boolean, kind: String): ArrayBuffer[VariableDeclarator] =
    val declarations = ArrayBuffer(parseVariableDeclarator(isFor, kind))
    while eat(Token.Comma) do declarations += parseVariableDeclarator(isFor, kind)
    declarations

  private def parseVariableDeclarator(isFor: Boolean, kind: String): VariableDeclarator =
    val (start, startLoc) = (this.start, this.startLoc)
    val id = if isUsing(kind) then parseIdent(liberal = false) else parseBindingAtom()
    checkLValPattern(id, Some(if kind == "var" then Binding.Var else Binding.Lexical))
    val init = Option.when(eat(Token.Eq))(parseMaybeAssign(if isFor then ForInit.Yes else ForInit.No))
    val isSimple = id.isInstanceOf[Identifier]
    if init.isEmpty && !(isSimple && (kind == "var" || kind == "let")) && !(isFor && (token == Token.In || isOf)) then
      raise(
        lastTokEnd,
        if isSimple then s"Missing initializer in $kind declaration"
        else "Complex binding patterns require an initialization value",
      )
    finishNode(VariableDeclarator(id, init), start, startLoc)

  // Loops

  /** Tells apart `for (init; test; update)`, `for (left in right)` and `for (left of right)`. */
  def parseForStatement(start: Int, startLoc: Option[Position]): Node =
    next()
    val awaitAt = Option.when(ecmaVersion >= 9 && canAwait && eatContextual("await"))(lastTokStart)
    labels += Label(None, Some(LabelKind.Loop))
    enterScope(0)
    expect(Token.ParenL)
    val (initStart, initStartLoc) = (this.start, this.startLoc)
    def parseDeclaration(kind: String): Node =
      val declarations = parseVar(isFor = true, kind)
      val init = finishNode(VariableDeclaration(kind, declarations), initStart, initStartLoc)
      parseForAfterDeclaration(start, startLoc, init, awaitAt)
    if token == Token.Semi then
      awaitAt.foreach(unexpected)
      parseFor(start, startLoc, None)
    else if token == Token.Var || token == Token.Const || isLet() then
      val kind = value
      next()
      parseDeclaration(kind)
    else
      val startsWithLet = isContextual("let")
      usingKind(isFor = true) match
        case Some(kind) =>
          next()
          if kind == "await using" then
            if !canAwait then raise(this.start, "Await using cannot appear outside of async function")
            next()
          parseDeclaration(kind)
        case None => parseForAfterExpression(start, startLoc, startsWithLet, awaitAt)

  private def parseForAfterExpression(start: Int, startLoc: Option[Position], startsWithLet: Boolean, awaitAt: Option[Int]): Node =
    val initStart = this.start
    val containsEsc = this.containsEsc
    val errors = DestructuringErrors()
    val init =
      if awaitAt.isDefined then parseExprSubscripts(Some(errors), ForInit.Await) else parseExpression(ForInit.Yes, Some(errors))
    val isForOf = token != Token.In && isOf
    if token == Token.In || isForOf then
      if token == Token.In then awaitAt.foreach(unexpected)
      else if awaitAt.isEmpty && ecmaVersion >= 8 then
        // `for (async of` could start an arrow function.
        init match
          case Identifier("async") if init.start == initStart && !containsEsc => unexpected()
          case _ =>
      if startsWithLet && isForOf then raise(init.start, "The left-hand side of a for-of loop may not start with 'let'.")
      val left = toAssignable(init, isBinding = false, Some(errors))
      checkLValPattern(left)
      parseForIn(start, startLoc, left, awaitAt.isDefined)
    else
      checkExpressionErrors(errors)
      awaitAt.foreach(unexpected)
      parseFor(start, startLoc, Some(init))

  private def parseForAfterDeclaration(
      start: Int,
      startLoc: Option[Position],
      init: VariableDeclaration,
      awaitAt: Option[Int],
  ): Node =
    if (token == Token.In || isOf) && init.declarations.length == 1 then
      if token == Token.In then
        if isUsing(init.kind) && init.declarations(0).init.isEmpty then
          raise(this.start, "Using declaration is not allowed in for-in loops")
        awaitAt.foreach(unexpected)
      parseForIn(start, startLoc, init, awaitAt.isDefined)
    else
      awaitAt.foreach(unexpected)
      parseFor(start, startLoc, Some(init))

  private def parseFor(start: Int, startLoc: Option[Position], init: Option[Node]): Node =
    expect(Token.Semi)
    val test = Option.when(token != Token.Semi)(parseExpression())
    expect(Token.Semi)
    val update = Option.when(token != Token.ParenR)(parseExpression())
    expect(Token.ParenR)
    val body = parseLoopBody()
    finishNode(ForStatement(init, test, update, body), start, startLoc)

  private def parseLoopBody(): Node =
    val body = parseStatement(StatementContext.Other)
    exitScope()
    exitLabel()
    body

  private def parseForIn(start: Int, startLoc: Option[Position], init: Node, isAwait: Boolean): Node =
    val isForIn = token == Token.In
    next()
    init match
      case VariableDeclaration(kind, declarations) if declarations(0).init.isDefined =>
        // ES2017 allows `for (var name = value in object)` in sloppy mode.
        val allowed = isForIn && ecmaVersion >= 8 && !strict && kind == "var" && declarations(0).id.isInstanceOf[Identifier]
        if !allowed then
          raise(init.start, s"${if isForIn then "for-in" else "for-of"} loop variable declaration may not have an initializer")
      case _ =>
    val right = if isForIn then parseExpression() else parseMaybeAssign()
    expect(Token.ParenR)
    val body = parseLoopBody()
    finishNode(if isForIn then ForInStatement(init, right, body) else ForOfStatement(isAwait, init, right, body), start, startLoc)
