// Member accesses, calls and the atoms they apply to.

package acorn

import scala.collection.mutable.ArrayBuffer

trait Subscripts:
  self: Parser =>

  import options.{ecmaVersion, inModule}

  def parseExprSubscripts(errors: Option[DestructuringErrors], forInit: ForInit): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val oldDoubleProto = errors.fold(-1)(_.doubleProto)
    val oldShorthandAssign = errors.fold(-1)(_.shorthandAssign)
    for errors <- errors do
      errors.doubleProto = -1
      errors.shorthandAssign = -1
    val atom = parseExprAtom(errors, forInit)
    if atom.isInstanceOf[ArrowFunctionExpression] && input.substring(lastTokStart, lastTokEnd) != ")" then atom
    else
      val result = parseSubscripts(atom, start, startLoc, noCalls = false, forInit)
      for errors <- errors do
        if result.end > atom.end then
          checkExpressionErrors(errors)
          if errors.parenthesizedAssign >= result.start then errors.parenthesizedAssign = -1
          if errors.parenthesizedBind >= result.start then errors.parenthesizedBind = -1
          if errors.trailingComma >= result.start then errors.trailingComma = -1
        if oldDoubleProto > -1 then errors.doubleProto = oldDoubleProto
        if oldShorthandAssign > -1 then errors.shorthandAssign = oldShorthandAssign
      result

  private def parseSubscripts(atom: Node, start: Int, startLoc: Option[Position], noCalls: Boolean, forInit: ForInit): Node =
    // `async(..)` with nothing but the name before the parenthesis may be an arrow function.
    val maybeAsyncArrow = atom match
      case Identifier("async") =>
        ecmaVersion >= 8 && lastTokEnd == atom.end && !canInsertSemicolon && atom.end - atom.start == 5
        && potentialArrowAt == atom.start
      case _ => false
    @annotation.tailrec
    def from(base: Node, maybeAsyncArrow: Boolean, optionalChained: Boolean): Node =
      val element = parseSubscript(base, start, startLoc, noCalls, maybeAsyncArrow, optionalChained, forInit)
      val isChained = optionalChained || (element match
        case MemberExpression(_, _, _, optional) => optional
        case CallExpression(_, _, optional) => optional
        case _ => false
      )
      if (element ne base) && !element.isInstanceOf[ArrowFunctionExpression] then from(element, false, isChained)
      else if isChained then finishNode(ChainExpression(element), start, startLoc)
      else element
    from(atom, maybeAsyncArrow, optionalChained = false)

  /** Parses one member access, call or template after `base`, or returns it as it is. */
  private def parseSubscript(
      base: Node,
      start: Int,
      startLoc: Option[Position],
      noCalls: Boolean,
      maybeAsyncArrow: Boolean,
      optionalChained: Boolean,
      forInit: ForInit,
  ): Node =
    val optional = ecmaVersion >= 11 && eat(Token.QuestionDot)
    if noCalls && optional then raise(lastTokStart, "Optional chaining cannot appear in the callee of new expressions")
    val computed = eat(Token.BracketL)
    if computed || optional && token != Token.ParenL && token != Token.BackQuote || eat(Token.Dot) then
      val property =
        if computed then
          val property = parseExpression()
          expect(Token.BracketR)
          property
        else if token == Token.PrivateId && !base.isInstanceOf[Super] then parsePrivateIdent()
        else parseIdent()
      finishNode(MemberExpression(base, property, computed, optional), start, startLoc)
    else if !noCalls && eat(Token.ParenL) then parseCall(base, start, startLoc, maybeAsyncArrow && !optional, optional, forInit)
    else if token == Token.BackQuote then
      if optional || optionalChained then
        raise(this.start, "Optional chaining cannot appear in the tag of tagged template expressions")
      finishNode(TaggedTemplateExpression(base, parseTemplate(isTagged = true)), start, startLoc)
    else base

  /** Parses the arguments of a call, or the rest of an async arrow function. */
  private def parseCall(
      callee: Node,
      start: Int,
      startLoc: Option[Position],
      maybeAsyncArrow: Boolean,
      optional: Boolean,
      forInit: ForInit,
  ): Node =
    val errors = DestructuringErrors()
    val (oldYieldPos, oldAwaitPos, oldAwaitIdentPos) = (yieldPos, awaitPos, awaitIdentPos)
    yieldPos = 0
    awaitPos = 0
    awaitIdentPos = 0
    val arguments = parseArguments(Some(errors))
    if maybeAsyncArrow && !canInsertSemicolon && eat(Token.Arrow) then
      checkPatternErrors(errors, isAssign = false)
      checkYieldAwaitInDefaultParams()
      if awaitIdentPos > 0 then raise(awaitIdentPos, "Cannot use 'await' as identifier inside an async function")
      yieldPos = oldYieldPos
      awaitPos = oldAwaitPos
      awaitIdentPos = oldAwaitIdentPos
      parseArrowExpression(start, startLoc, arguments, isAsync = true, forInit)
    else
      checkExpressionErrors(errors)
      if oldYieldPos != 0 then yieldPos = oldYieldPos
      if oldAwaitPos != 0 then awaitPos = oldAwaitPos
      if oldAwaitIdentPos != 0 then awaitIdentPos = oldAwaitIdentPos
      finishNode(CallExpression(callee, arguments, optional), start, startLoc)

  private def parseArguments(errors: Option[DestructuringErrors] = None): ArrayBuffer[Node] =
    parseExprList(Token.ParenR, allowTrailingComma = ecmaVersion >= 8, errors, identity, hole = None)

  /** Parses the elements of an array or the arguments of a call. Only arrays have a `hole`. */
  private def parseExprList[E](
      close: Token,
      allowTrailingComma: Boolean,
      errors: Option[DestructuringErrors],
      element: Node => E,
      hole: Option[E],
  ): ArrayBuffer[E] =
    val elements = ArrayBuffer.empty[E]
    def isEnd(): Boolean =
      expect(Token.Comma)
      allowTrailingComma && afterTrailingComma(close)
    while !eat(close) && !(elements.nonEmpty && isEnd()) do
      if hole.nonEmpty && token == Token.Comma then elements ++= hole
      else if token == Token.Ellipsis then
        elements += element(parseSpread(errors))
        if token == Token.Comma then for errors <- errors if errors.trailingComma < 0 do errors.trailingComma = start
      else elements += element(parseMaybeAssign(ForInit.No, errors))
    elements

  // Atoms

  private def parseExprAtom(errors: Option[DestructuringErrors], forInit: ForInit, forNew: Boolean = false): Node =
    // The tokenizer took the start of a regular expression for a division.
    if token == Token.Slash then readRegexp()
    val (start, startLoc) = (this.start, this.startLoc)
    token match
      case Token.Super => parseSuper()
      case Token.This =>
        next()
        finishNode(ThisExpression(), start, startLoc)
      case Token.Name => parseNameOrArrow(forInit)
      case Token.Regexp | Token.Num | Token.String => parseLiteral()
      case Token.Null => parseConstant(LiteralValue.Null)
      case Token.True => parseConstant(LiteralValue.Bool(true))
      case Token.False => parseConstant(LiteralValue.Bool(false))
      case Token.ParenL =>
        val expression = parseParenAndDistinguishExpression(potentialArrowAt == start, forInit)
        for errors <- errors do
          val isTarget = expression.isInstanceOf[Identifier] || expression.isInstanceOf[MemberExpression]
          if errors.parenthesizedAssign < 0 && !isTarget then errors.parenthesizedAssign = start
          if errors.parenthesizedBind < 0 then errors.parenthesizedBind = start
        expression
      case Token.BracketL =>
        next()
        val elements = parseExprList(Token.BracketR, allowTrailingComma = true, errors, Option(_), hole = Some(None))
        finishNode(ArrayExpression(elements), start, startLoc)
      case Token.BraceL =>
        overrideContext(TokContext.BraceExpr)
        parseObj(isPattern = false, errors)
      case Token.Function =>
        next()
        parseFunction(start, startLoc, FunctionKind.Expression, isAsync = false)
      case Token.Class => parseClassExpression(start, startLoc)
      case Token.New => parseNew()
      case Token.BackQuote => parseTemplate(isTagged = false)
      case Token.Import if ecmaVersion >= 11 => parseExprImport(forNew)
      case _ => unexpected()

  private def parseSuper(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    if !allowSuper then raise(start, "'super' keyword outside a method")
    next()
    // `super` must be followed by a call or a member access.
    token match
      case Token.ParenL if !allowDirectSuper => raise(start, "super() call outside constructor of a subclass")
      case Token.Dot | Token.BracketL | Token.ParenL => finishNode(Super(), start, startLoc)
      case _ => unexpected()

  /** Parses a name, an arrow function with one bare parameter, or an async function. */
  private def parseNameOrArrow(forInit: ForInit): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val canBeArrow = potentialArrowAt == start
    val containsEsc = this.containsEsc
    val id = parseIdent(liberal = false)
    val isAsync = ecmaVersion >= 8 && !containsEsc && id.name == "async"
    if isAsync && !canInsertSemicolon && token == Token.Function then
      overrideContext(TokContext.FunctionExpr)
      next()
      parseFunction(start, startLoc, FunctionKind.Expression, isAsync = true)
    else if !canBeArrow || canInsertSemicolon then id
    else if eat(Token.Arrow) then parseArrowExpression(start, startLoc, ArrayBuffer(id), isAsync = false, forInit)
    else if isAsync && token == Token.Name && !(potentialArrowInForAwait && isContextual("of")) then
      val param = parseIdent(liberal = false)
      if canInsertSemicolon || !eat(Token.Arrow) then unexpected()
      parseArrowExpression(start, startLoc, ArrayBuffer(param), isAsync = true, forInit)
    else id

  /** Parses the number, string or regular expression that is the current token. */
  def parseLiteral(): Literal =
    val (start, startLoc) = (this.start, this.startLoc)
    val node = Literal(literal, input.substring(start, end))
    next()
    finishNode(node, start, startLoc)

  private def parseConstant(value: LiteralValue): Literal =
    val (start, startLoc) = (this.start, this.startLoc)
    val raw = token.keyword.getOrElse("")
    next()
    finishNode(Literal(value, raw), start, startLoc)

  /** Parses a parenthesized expression or an arrow function with parenthesized parameters. */
  private def parseParenAndDistinguishExpression(canBeArrow: Boolean, forInit: ForInit): Node =
    if ecmaVersion < 6 then parseParenExpression()
    else
      val (start, startLoc) = (this.start, this.startLoc)
      next()
      val (innerStart, innerStartLoc) = (this.start, this.startLoc)
      val expressions = ArrayBuffer.empty[Node]
      val errors = DestructuringErrors()
      // The position of the identifier `await` stays as it is, for an async arrow around this.
      val (oldYieldPos, oldAwaitPos) = (yieldPos, awaitPos)
      yieldPos = 0
      awaitPos = 0
      var lastIsComma = false
      var spreadStart = Option.empty[Int]
      while token != Token.ParenR && !lastIsComma && spreadStart.isEmpty do
        if expressions.nonEmpty then expect(Token.Comma)
        if ecmaVersion >= 8 && token == Token.ParenR then lastIsComma = true
        else if token == Token.Ellipsis then
          spreadStart = Some(this.start)
          expressions += parseRestBinding()
          if token == Token.Comma then raise(this.start, "Comma is not permitted after the rest element")
        else expressions += parseMaybeAssign(ForInit.No, Some(errors))
      val (innerEnd, innerEndLoc) = (lastTokEnd, lastTokEndLoc)
      expect(Token.ParenR)
      if canBeArrow && !canInsertSemicolon && eat(Token.Arrow) then
        checkPatternErrors(errors, isAssign = false)
        checkYieldAwaitInDefaultParams()
        yieldPos = oldYieldPos
        awaitPos = oldAwaitPos
        parseArrowExpression(start, startLoc, expressions, isAsync = false, forInit)
      else
        if expressions.isEmpty || lastIsComma then unexpected(lastTokStart)
        spreadStart.foreach(unexpected)
        checkExpressionErrors(errors)
        if oldYieldPos != 0 then yieldPos = oldYieldPos
        if oldAwaitPos != 0 then awaitPos = oldAwaitPos
        if expressions.length == 1 then expressions(0)
        else finishNodeAt(SequenceExpression(expressions), innerStart, innerStartLoc, innerEnd, innerEndLoc)

  // `import` and `new`

  private def parseExprImport(forNew: Boolean): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    if containsEsc then raise(start, "Escape sequence in keyword import")
    next()
    if token == Token.ParenL && !forNew then parseDynamicImport(start, startLoc)
    else if token == Token.Dot then
      val (property, containsEsc) = parseMetaProperty(start, startLoc, "import")
      if property.property != Identifier("meta") then
        raise(property.property.start, "The only valid meta property for import is 'import.meta'")
      if containsEsc then raise(start, "'import.meta' must not contain escaped characters")
      if !inModule then raise(start, "Cannot use 'import.meta' outside a module")
      property
    else unexpected()

  /** Parses the name after the dot of `import.meta` or `new.target`, and tells if it has an escape. */
  private def parseMetaProperty(start: Int, startLoc: Option[Position], keyword: String): (MetaProperty, Boolean) =
    val meta = finishNode(Identifier(keyword), start, startLoc)
    next()
    val containsEsc = this.containsEsc
    val property = parseIdent()
    (finishNode(MetaProperty(meta, property), start, startLoc), containsEsc)

  private def parseDynamicImport(start: Int, startLoc: Option[Position]): Node =
    next()
    val source = parseMaybeAssign()
    val options =
      if eat(Token.ParenR) then None
      else if ecmaVersion >= 16 then parseImportOptions()
      else
        val errorPos = this.start
        if eat(Token.Comma) && eat(Token.ParenR) then raise(errorPos, "Trailing comma is not allowed in import()")
        unexpected(errorPos)
    finishNode(ImportExpression(source, options), start, startLoc)

  private def parseImportOptions(): Option[Node] =
    expect(Token.Comma)
    Option.when(!afterTrailingComma(Token.ParenR)) {
      val options = parseMaybeAssign()
      if !eat(Token.ParenR) then
        expect(Token.Comma)
        if !afterTrailingComma(Token.ParenR) then unexpected()
      options
    }

  /** Parses `new` with its callee, whose calls belong to the arguments, or `new.target`. */
  private def parseNew(): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    if containsEsc then raise(start, "Escape sequence in keyword new")
    next()
    if ecmaVersion >= 6 && token == Token.Dot then
      val (property, containsEsc) = parseMetaProperty(start, startLoc, "new")
      if property.property != Identifier("target") then
        raise(property.property.start, "The only valid meta property for new is 'new.target'")
      if containsEsc then raise(start, "'new.target' must not contain escaped characters")
      if !allowNewDotTarget then raise(start, "'new.target' can only be used in functions and class static block")
      property
    else
      val (calleeStart, calleeStartLoc) = (this.start, this.startLoc)
      val atom = parseExprAtom(None, ForInit.No, forNew = true)
      val callee = parseSubscripts(atom, calleeStart, calleeStartLoc, noCalls = true, ForInit.No)
      if callee.isInstanceOf[Super] then raise(calleeStart, "Invalid use of 'super'")
      val arguments = if eat(Token.ParenL) then parseArguments() else ArrayBuffer.empty
      finishNode(NewExpression(callee, arguments), start, startLoc)

  // Templates

  private def parseTemplate(isTagged: Boolean): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    next()
    val expressions = ArrayBuffer.empty[Node]
    val quasis = ArrayBuffer(parseTemplateElement(isTagged))
    while !quasis.last.tail do
      if token == Token.Eof then raise(pos, "Unterminated template literal")
      expect(Token.DollarBraceL)
      expressions += parseExpression()
      expect(Token.BraceR)
      quasis += parseTemplateElement(isTagged)
    next()
    finishNode(TemplateLiteral(quasis, expressions), start, startLoc)

  private def parseTemplateElement(isTagged: Boolean): TemplateElement =
    val (start, startLoc) = (this.start, this.startLoc)
    val isInvalid = token == Token.InvalidTemplate
    if isInvalid && !isTagged then raise(start, "Bad escape sequence in untagged template literal")
    val raw = (if isInvalid then value else input.substring(start, end)).replace("\r\n", "\n").replace('\r', '\n')
    val cooked = Option.when(!isInvalid)(value)
    next()
    finishNode(TemplateElement(raw, cooked, tail = token == Token.BackQuote), start, startLoc)
