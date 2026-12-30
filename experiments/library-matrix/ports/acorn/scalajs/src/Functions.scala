// Functions, methods and arrow functions.

package acorn

import scala.collection.IndexedSeq as Seq
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** Where a function appears. Hanging is the body of an `if` or a label, which declares nothing. After
  * `export default` the name is optional.
  */
enum FunctionKind:
  case Expression, Declaration, Hanging, ExportDefault

trait Functions:
  self: Parser =>

  import options.ecmaVersion

  /** Runs `parse` with fresh `yield` and `await` positions and restores the old ones. */
  private def withFreshPositions[T](parse: => T): T =
    val (oldYieldPos, oldAwaitPos, oldAwaitIdentPos) = (yieldPos, awaitPos, awaitIdentPos)
    yieldPos = 0
    awaitPos = 0
    awaitIdentPos = 0
    val result = parse
    yieldPos = oldYieldPos
    awaitPos = oldAwaitPos
    awaitIdentPos = oldAwaitIdentPos
    result

  /** Parses a function after its keyword. */
  def parseFunction(start: Int, startLoc: Option[Position], kind: FunctionKind, isAsync: Boolean): Node =
    val generator = (ecmaVersion >= 9 || ecmaVersion >= 6 && !isAsync) && {
      if token == Token.Star && kind == FunctionKind.Hanging then unexpected()
      eat(Token.Star)
    }
    val isStatement = kind != FunctionKind.Expression
    val statementId = Option.when(isStatement && (kind != FunctionKind.ExportDefault || token == Token.Name)) {
      val id = parseIdent(liberal = false)
      if kind != FunctionKind.Hanging then
        checkLValSimple(id, Some(if strict || generator || isAsync then strictFunctionBinding else Binding.Function))
      id
    }
    val function = withFreshPositions {
      enterScope(Scope.functionFlags(isAsync, generator))
      val id = if isStatement || token != Token.Name then statementId else Some(parseIdent(liberal = false))
      val params = parseFunctionParams()
      val (body, _) = parseFunctionBody(start, id, params)
      if isStatement then FunctionDeclaration(id, generator, isAsync, params, body)
      else FunctionExpression(id, generator, isAsync, params, body)
    }
    finishNode(function, start, startLoc)

  private def parseFunctionParams(): Seq[Node] =
    expect(Token.ParenL)
    val params = parseBindingList(Token.ParenR, allowTrailingComma = ecmaVersion >= 8, identity, hole = None)
    checkYieldAwaitInDefaultParams()
    params

  /** Parses the parameters and body of an object or class method. */
  def parseMethod(isGenerator: Boolean, isAsync: Boolean, allowDirectSuper: Boolean = false): FunctionExpression =
    val (start, startLoc) = (this.start, this.startLoc)
    val function = withFreshPositions {
      enterScope(Scope.functionFlags(isAsync, isGenerator) | Scope.Super | (if allowDirectSuper then Scope.DirectSuper else 0))
      val params = parseFunctionParams()
      val (body, _) = parseFunctionBody(start, None, params, isMethod = true)
      FunctionExpression(None, isGenerator, isAsync, params, body)
    }
    finishNode(function, start, startLoc)

  /** Parses an arrow function after its arrow. The parameters were parsed as expressions. */
  def parseArrowExpression(
      start: Int,
      startLoc: Option[Position],
      params: ArrayBuffer[Node],
      isAsync: Boolean,
      forInit: ForInit,
  ): Node =
    val function = withFreshPositions {
      enterScope(Scope.functionFlags(isAsync, isGenerator = false) | Scope.Arrow)
      for i <- params.indices do params(i) = toAssignable(params(i), isBinding = true)
      checkLastBinding(params.lastOption, isBinding = true)
      val (body, isExpression) = parseFunctionBody(start, None, params, isArrow = true, forInit = forInit)
      ArrowFunctionExpression(isAsync, params, body, isExpression)
    }
    finishNode(function, start, startLoc)

  /** Returns the body and whether it is an expression. Checks the parameters too: a directive in the
    * body decides the mode they are read in.
    */
  private def parseFunctionBody(
      start: Int,
      id: Option[Identifier],
      params: Seq[Node],
      isArrow: Boolean = false,
      isMethod: Boolean = false,
      forInit: ForInit = ForInit.No,
  ): (Node, Boolean) =
    if isArrow && token != Token.BraceL then
      val body = parseMaybeAssign(forInit)
      checkParams(params, allowDuplicates = false)
      exitScope()
      (body, true)
    else
      val oldStrict = strict
      val nonSimple = ecmaVersion >= 7 && !isSimpleParamList(params)
      val useStrict = (!oldStrict || nonSimple) && strictDirective(end)
      if useStrict && nonSimple then raise(start, "Illegal 'use strict' directive in function with non-simple parameter list")
      val oldLabels = labels
      labels = ArrayBuffer.empty
      if useStrict then strict = true
      checkParams(params, !oldStrict && !useStrict && !isArrow && !isMethod && isSimpleParamList(params))
      if strict then id.foreach(checkLValSimple(_, Some(Binding.Outside)))
      val body = parseBlock(this.start, this.startLoc, createsScope = false, exitStrict = useStrict && !oldStrict)
      adaptDirectivePrologue(body.body)
      labels = oldLabels
      exitScope()
      (body, false)

  private def isSimpleParamList(params: Seq[Node]): Boolean = params.forall(_.isInstanceOf[Identifier])

  private def checkParams(params: Seq[Node], allowDuplicates: Boolean): Unit =
    val nameHash = Option.when(!allowDuplicates)(mutable.HashSet.empty[String])
    for param <- params do checkLValInnerPattern(param, Some(Binding.Var), nameHash)
