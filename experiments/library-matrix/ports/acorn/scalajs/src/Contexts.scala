// The token context stack. It decides whether a slash starts a regular expression and whether a
// brace opens a block, without help from the parser.

package acorn

/** Stat and Expr tell whether the bracket or function belongs to a statement or an expression. */
enum TokContext(val isExpr: Boolean, val isFunction: Boolean = false, val isGenerator: Boolean = false):
  case BraceStat extends TokContext(false)
  case BraceExpr extends TokContext(true)
  case BraceTemplate extends TokContext(false)
  case ParenStat extends TokContext(false)
  case ParenExpr extends TokContext(true)
  case Template extends TokContext(true)
  case FunctionStat extends TokContext(false, isFunction = true)
  case FunctionExpr extends TokContext(true, isFunction = true)
  case GeneratorStat extends TokContext(false, isFunction = true, isGenerator = true)
  case GeneratorExpr extends TokContext(true, isFunction = true, isGenerator = true)

trait Contexts:
  self: Parser =>

  import TokContext.*

  def curContext: TokContext = context(context.length - 1)

  def overrideContext(tokenContext: TokContext): Unit = context(context.length - 1) = tokenContext

  def popContext(): TokContext = context.remove(context.length - 1)

  private def braceIsBlock(prevType: Token): Boolean =
    val parent = curContext
    if parent == FunctionExpr || parent == FunctionStat then true
    else if prevType == Token.Colon && (parent == BraceStat || parent == BraceExpr) then !parent.isExpr
    else if prevType == Token.Return || prevType == Token.Name && exprAllowed then hasLineBreakBeforeToken
    else
      prevType match
        case Token.Else | Token.Semi | Token.Eof | Token.ParenR | Token.Arrow => true
        case Token.BraceL => parent == BraceStat
        case Token.Var | Token.Const | Token.Name => false
        case _ => !exprAllowed

  private def inGeneratorContext: Boolean =
    val index = context.lastIndexWhere(_.isFunction)
    index > 0 && context(index).isGenerator

  private def isFunctionExpression(prevType: Token): Boolean =
    prevType.beforeExpr && prevType != Token.Else
      && !(prevType == Token.Semi && curContext != ParenStat)
      && !(prevType == Token.Return && hasLineBreakBeforeToken)
      && !((prevType == Token.Colon || prevType == Token.BraceL) && curContext == BraceStat)

  def updateContext(prevType: Token): Unit =
    val afterDot = prevType == Token.Dot || prevType == Token.QuestionDot
    if afterDot && token.keyword.isDefined then exprAllowed = false
    else
      token match
        case Token.ParenR | Token.BraceR => closeBracket()
        case Token.BraceL =>
          context += (if braceIsBlock(prevType) then BraceStat else BraceExpr)
          exprAllowed = true
        case Token.DollarBraceL =>
          context += BraceTemplate
          exprAllowed = true
        case Token.ParenL =>
          prevType match
            case Token.If | Token.For | Token.With | Token.While => context += ParenStat
            case _ => context += ParenExpr
          exprAllowed = true
        case Token.IncDec => // Whether an expression may follow stays as it was.
        case Token.Function | Token.Class =>
          context += (if isFunctionExpression(prevType) then FunctionExpr else FunctionStat)
          exprAllowed = false
        case Token.Colon =>
          if curContext.isFunction then popContext()
          exprAllowed = true
        case Token.BackQuote =>
          if curContext == Template then popContext() else context += Template
          exprAllowed = false
        case Token.Star =>
          if prevType == Token.Function then overrideContext(if curContext == FunctionExpr then GeneratorExpr else GeneratorStat)
          exprAllowed = true
        case Token.Name =>
          exprAllowed = options.ecmaVersion >= 6 && !afterDot
            && (value == "of" && !exprAllowed || value == "yield" && inGeneratorContext)
        case _ => exprAllowed = token.beforeExpr

  private def closeBracket(): Unit =
    if context.length == 1 then exprAllowed = true
    else
      val out = popContext()
      val outermost = if out == BraceStat && curContext.isFunction then popContext() else out
      exprAllowed = !outermost.isExpr
