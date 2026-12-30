// Expressions down to unary operators, and identifiers. Everything that binds tighter is in
// Subscripts.scala.

package acorn

import scala.collection.mutable.ArrayBuffer

trait Expressions:
  self: Parser =>

  import options.ecmaVersion

  // `errors` collects what is only valid in a pattern. Without it the caller knows that the expression
  // is not going to be a pattern, and the errors are reported at once.

  def parseExpression(forInit: ForInit = ForInit.No, errors: Option[DestructuringErrors] = None): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val expression = parseMaybeAssign(forInit, errors)
    if token != Token.Comma then expression
    else
      val expressions = ArrayBuffer(expression)
      while eat(Token.Comma) do expressions += parseMaybeAssign(forInit, errors)
      finishNode(SequenceExpression(expressions), start, startLoc)

  def parseParenExpression(): Node =
    expect(Token.ParenL)
    val expression = parseExpression()
    expect(Token.ParenR)
    expression

  def parseMaybeAssign(forInit: ForInit = ForInit.No, outerErrors: Option[DestructuringErrors] = None): Node =
    val isYield = isContextual("yield")
    if isYield && inGenerator then parseYield(forInit)
    else
      // The tokenizer takes `yield` for the operator.
      if isYield then exprAllowed = false
      val errors = outerErrors.getOrElse(DestructuringErrors())
      val oldParenAssign = errors.parenthesizedAssign
      val oldTrailingComma = errors.trailingComma
      val oldDoubleProto = errors.doubleProto
      errors.parenthesizedAssign = -1
      errors.trailingComma = -1

      val (start, startLoc) = (this.start, this.startLoc)
      if token == Token.ParenL || token == Token.Name then
        potentialArrowAt = start
        potentialArrowInForAwait = forInit == ForInit.Await
      val left = parseMaybeConditional(forInit, errors)
      val expression =
        if token.isAssign then
          val assignment = parseAssignment(left, errors, outerErrors.isEmpty, forInit)
          if oldDoubleProto > -1 then errors.doubleProto = oldDoubleProto
          finishNode(assignment, start, startLoc)
        else
          if outerErrors.isEmpty then checkExpressionErrors(errors)
          left
      if oldTrailingComma > -1 then errors.trailingComma = oldTrailingComma
      if oldParenAssign > -1 then errors.parenthesizedAssign = oldParenAssign
      expression

  /** Parses an assignment from its operator on. */
  private def parseAssignment(target: Node, errors: DestructuringErrors, ownsErrors: Boolean, forInit: ForInit): AssignmentExpression =
    val operator = value
    val isPlain = token == Token.Eq
    val left = if isPlain then toAssignable(target, isBinding = false, Some(errors)) else target
    if !ownsErrors then
      errors.parenthesizedAssign = -1
      errors.trailingComma = -1
      // What was detected inside this expression is valid now.
      if errors.shorthandAssign >= left.start then errors.shorthandAssign = -1
      if errors.doubleProto >= left.start then errors.doubleProto = -1
    if isPlain then checkLValPattern(left) else checkLValSimple(left)
    next()
    AssignmentExpression(operator, left, parseMaybeAssign(forInit))

  /** Whether the expression is an arrow function without parentheses around it. */
  private def isBareArrow(expression: Node, start: Int): Boolean =
    expression.isInstanceOf[ArrowFunctionExpression] && expression.start == start

  private def parseMaybeConditional(forInit: ForInit, errors: DestructuringErrors): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val test = parseExprOps(forInit, errors)
    if errors.hasExpressionErrors || isBareArrow(test, start) || !eat(Token.Question) then test
    else
      val consequent = parseMaybeAssign()
      expect(Token.Colon)
      val alternate = parseMaybeAssign(forInit)
      finishNode(ConditionalExpression(test, consequent, alternate), start, startLoc)

  // Binary operators

  private def parseExprOps(forInit: ForInit, errors: DestructuringErrors): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    val expression = parseMaybeUnary(Some(errors), forInit = forInit)
    if errors.hasExpressionErrors || isBareArrow(expression, start) then expression
    else parseExprOp(expression, start, startLoc, -1, forInit)

  /** Parses the operators after `left` that bind tighter than `minPrecedence`. */
  @annotation.tailrec
  private def parseExprOp(left: Node, start: Int, startLoc: Option[Position], minPrecedence: Int, forInit: ForInit): Node =
    token.binop match
      case Some(precedence) if precedence > minPrecedence && (forInit == ForInit.No || token != Token.In) =>
        val node = parseBinary(left, start, startLoc, precedence, forInit)
        parseExprOp(node, start, startLoc, minPrecedence, forInit)
      case _ => left

  /** Parses one binary expression from its operator on. */
  private def parseBinary(left: Node, start: Int, startLoc: Option[Position], precedence: Int, forInit: ForInit): Node =
    val isLogical = token == Token.LogicalOr || token == Token.LogicalAnd
    val isCoalesce = token == Token.Coalesce
    // `??` takes operands like `&&`, so that a mix of the two is noticed below.
    val rightPrecedence = if isCoalesce then Token.LogicalAnd.binop.getOrElse(precedence) else precedence
    val operator = value
    next()
    val (rightStart, rightStartLoc) = (this.start, this.startLoc)
    val operand = parseMaybeUnary(None, forInit = forInit)
    val right = parseExprOp(operand, rightStart, rightStartLoc, rightPrecedence, forInit)
    val node = buildBinary(start, startLoc, left, right, operator, isLogical || isCoalesce)
    if isLogical && token == Token.Coalesce || isCoalesce && (token == Token.LogicalOr || token == Token.LogicalAnd) then
      raise(this.start, "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses")
    node

  private def buildBinary(start: Int, startLoc: Option[Position], left: Node, right: Node, operator: String, isLogical: Boolean): Node =
    if right.isInstanceOf[PrivateIdentifier] then
      raise(right.start, "Private identifier can only be left side of binary expression")
    finishNode(
      if isLogical then LogicalExpression(operator, left, right) else BinaryExpression(operator, left, right),
      start,
      startLoc,
    )

  // Unary operators

  /** `isOperand` is set below another unary operator, which `**` may not follow, and
    * `isUpdateOperand` directly below `++` or `--`.
    */
  private def parseMaybeUnary(
      errors: Option[DestructuringErrors],
      isOperand: Boolean = false,
      isUpdateOperand: Boolean = false,
      forInit: ForInit,
  ): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    def power(left: Node, sawUnary: Boolean): Node =
      if isUpdateOperand || isBareArrow(left, start) || !eat(Token.StarStar) then left
      else
        if sawUnary then unexpected(lastTokStart)
        val right = parseMaybeUnary(None, forInit = forInit)
        buildBinary(start, startLoc, left, right, "**", isLogical = false)
    if isContextual("await") && canAwait then power(parseAwait(forInit), sawUnary = true)
    else if token.prefix then
      val expression = finishNode(parsePrefix(start, errors, forInit), start, startLoc)
      power(expression, sawUnary = isOperand || expression.isInstanceOf[UnaryExpression])
    else if !isOperand && token == Token.PrivateId then
      if forInit != ForInit.No || privateNameStack.isEmpty then unexpected()
      val name = parsePrivateIdent()
      // Only `#name in object` starts with a private name.
      if token != Token.In then unexpected()
      power(name, sawUnary = false)
    else
      val expression = parseExprSubscripts(errors, forInit)
      if errors.exists(_.hasExpressionErrors) then expression else power(parsePostfix(expression, start, startLoc), isOperand)

  private def parsePrefix(start: Int, errors: Option[DestructuringErrors], forInit: ForInit): Node =
    val isUpdate = token == Token.IncDec
    val operator = value
    next()
    val argument = parseMaybeUnary(None, isOperand = true, isUpdateOperand = isUpdate, forInit = forInit)
    errors.foreach(checkExpressionErrors)
    if isUpdate then
      checkLValSimple(argument)
      UpdateExpression(operator, prefix = true, argument)
    else
      if operator == "delete" then
        if strict && argument.isInstanceOf[Identifier] then raise(start, "Deleting local variable in strict mode")
        if isPrivateFieldAccess(argument) then raise(start, "Private fields can not be deleted")
      UnaryExpression(operator, argument)

  @annotation.tailrec
  private def parsePostfix(argument: Node, start: Int, startLoc: Option[Position]): Node =
    if token != Token.IncDec || canInsertSemicolon then argument
    else
      val operator = value
      checkLValSimple(argument)
      next()
      parsePostfix(finishNode(UpdateExpression(operator, prefix = false, argument), start, startLoc), start, startLoc)

  @annotation.tailrec
  private def isPrivateFieldAccess(node: Node): Boolean = node match
    case MemberExpression(_, _: PrivateIdentifier, _, _) => true
    case ChainExpression(expression) => isPrivateFieldAccess(expression)
    case _ => false

  private def parseYield(forInit: ForInit): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    if yieldPos == 0 then yieldPos = start
    next()
    val hasArgument = token != Token.Semi && !canInsertSemicolon && (token == Token.Star || token.startsExpr)
    val delegate = hasArgument && eat(Token.Star)
    val argument = Option.when(hasArgument)(parseMaybeAssign(forInit))
    finishNode(YieldExpression(delegate, argument), start, startLoc)

  private def parseAwait(forInit: ForInit): Node =
    val (start, startLoc) = (this.start, this.startLoc)
    if awaitPos == 0 then awaitPos = start
    next()
    val argument = parseMaybeUnary(None, isOperand = true, forInit = forInit)
    finishNode(AwaitExpression(argument), start, startLoc)

  // Identifiers

  /** Parses an identifier. A `liberal` one may be any word, as after a dot. */
  def parseIdent(liberal: Boolean = true): Identifier =
    val (start, startLoc) = (this.start, this.startLoc)
    val name = if token == Token.Name then value else keywordAsName()
    next(liberal)
    val id = finishNode(Identifier(name), start, startLoc)
    if !liberal then
      checkUnreserved(id)
      if name == "await" && awaitIdentPos == 0 then awaitIdentPos = start
    id

  /** Turns the current keyword into a name. */
  private def keywordAsName(): String =
    val name = token.keyword.getOrElse(unexpected())
    // The tokenizer opened a context for a class or function, unless the last token was a dot.
    if token == Token.Class || token == Token.Function then
      input.substring(lastTokStart, lastTokEnd) match
        case "." | "?." =>
        case _ => popContext()
    token = Token.Name
    name

  /** Checks that a name is not reserved where it is used. */
  def checkUnreserved(node: Node): Unit = node match
    case Identifier(name) =>
      val start = node.start
      if inGenerator && name == "yield" then raise(start, "Cannot use 'yield' as identifier inside a generator")
      if inAsync && name == "await" then raise(start, "Cannot use 'await' as identifier inside an async function")
      // `arguments:` is a label.
      val isArguments = name == "arguments" && !(start == statementStart && token == Token.Colon)
      if inClassFieldInit && isArguments then raise(start, "Cannot use 'arguments' in class field initializer")
      if inClassStaticBlock && (isArguments || name == "await") then
        raise(start, s"Cannot use $name in class static initialization block")
      if keywords.contains(name) then raise(start, s"Unexpected keyword '$name'")
      val isEscapedInEs5 = ecmaVersion < 6 && input.substring(start, node.end).contains('\\')
      if !isEscapedInEs5 && reservedWords.contains(name, strict) then
        if !inAsync && name == "await" then raise(start, "Cannot use keyword 'await' outside an async function")
        raise(start, s"The keyword '$name' is reserved")
    case _ =>
