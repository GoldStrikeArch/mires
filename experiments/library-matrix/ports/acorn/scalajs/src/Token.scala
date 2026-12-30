// Token types.

package acorn

/** `beforeExpr` tells that an expression may follow, so that a slash starts a regular expression.
  * `startsExpr` tells that the token can start an expression, or continue one like the inside of a
  * string. `binop` is the precedence of a binary operator.
  */
enum Token(
    val keyword: Option[String] = None,
    val beforeExpr: Boolean = false,
    val startsExpr: Boolean = false,
    val isLoop: Boolean = false,
    val isAssign: Boolean = false,
    val prefix: Boolean = false,
    val binop: Option[Int] = None,
):
  case Num extends Token(startsExpr = true)
  case Regexp extends Token(startsExpr = true)
  case String extends Token(startsExpr = true)
  case Name extends Token(startsExpr = true)
  case PrivateId extends Token(startsExpr = true)
  case Eof extends Token()

  case BracketL extends Token(beforeExpr = true, startsExpr = true)
  case BracketR extends Token()
  case BraceL extends Token(beforeExpr = true, startsExpr = true)
  case BraceR extends Token()
  case ParenL extends Token(beforeExpr = true, startsExpr = true)
  case ParenR extends Token()
  case Comma extends Token(beforeExpr = true)
  case Semi extends Token(beforeExpr = true)
  case Colon extends Token(beforeExpr = true)
  case Dot extends Token()
  case Question extends Token(beforeExpr = true)
  case QuestionDot extends Token()
  case Arrow extends Token(beforeExpr = true)
  case Template extends Token()
  case InvalidTemplate extends Token()
  case Ellipsis extends Token(beforeExpr = true)
  case BackQuote extends Token(startsExpr = true)
  case DollarBraceL extends Token(beforeExpr = true, startsExpr = true)

  case Eq extends Token(beforeExpr = true, isAssign = true)
  case Assign extends Token(beforeExpr = true, isAssign = true)
  case IncDec extends Token(startsExpr = true, prefix = true)
  case Prefix extends Token(beforeExpr = true, startsExpr = true, prefix = true)
  case LogicalOr extends Token(beforeExpr = true, binop = Some(1))
  case LogicalAnd extends Token(beforeExpr = true, binop = Some(2))
  case BitwiseOr extends Token(beforeExpr = true, binop = Some(3))
  case BitwiseXor extends Token(beforeExpr = true, binop = Some(4))
  case BitwiseAnd extends Token(beforeExpr = true, binop = Some(5))
  case Equality extends Token(beforeExpr = true, binop = Some(6))
  case Relational extends Token(beforeExpr = true, binop = Some(7))
  case BitShift extends Token(beforeExpr = true, binop = Some(8))
  case PlusMin extends Token(beforeExpr = true, startsExpr = true, prefix = true, binop = Some(9))
  case Modulo extends Token(beforeExpr = true, binop = Some(10))
  case Star extends Token(beforeExpr = true, binop = Some(10))
  case Slash extends Token(beforeExpr = true, binop = Some(10))
  case StarStar extends Token(beforeExpr = true)
  case Coalesce extends Token(beforeExpr = true, binop = Some(1))

  case Break extends Token(Some("break"))
  case Case extends Token(Some("case"), beforeExpr = true)
  case Catch extends Token(Some("catch"))
  case Continue extends Token(Some("continue"))
  case Debugger extends Token(Some("debugger"))
  case Default extends Token(Some("default"), beforeExpr = true)
  case Do extends Token(Some("do"), isLoop = true, beforeExpr = true)
  case Else extends Token(Some("else"), beforeExpr = true)
  case Finally extends Token(Some("finally"))
  case For extends Token(Some("for"), isLoop = true)
  case Function extends Token(Some("function"), startsExpr = true)
  case If extends Token(Some("if"))
  case Return extends Token(Some("return"), beforeExpr = true)
  case Switch extends Token(Some("switch"))
  case Throw extends Token(Some("throw"), beforeExpr = true)
  case Try extends Token(Some("try"))
  case Var extends Token(Some("var"))
  case Const extends Token(Some("const"))
  case While extends Token(Some("while"), isLoop = true)
  case With extends Token(Some("with"))
  case New extends Token(Some("new"), beforeExpr = true, startsExpr = true)
  case This extends Token(Some("this"), startsExpr = true)
  case Super extends Token(Some("super"), startsExpr = true)
  case Class extends Token(Some("class"), startsExpr = true)
  case Extends extends Token(Some("extends"), beforeExpr = true)
  case Export extends Token(Some("export"))
  case Import extends Token(Some("import"), startsExpr = true)
  case Null extends Token(Some("null"), startsExpr = true)
  case True extends Token(Some("true"), startsExpr = true)
  case False extends Token(Some("false"), startsExpr = true)
  case In extends Token(Some("in"), beforeExpr = true, binop = Some(7))
  case Instanceof extends Token(Some("instanceof"), beforeExpr = true, binop = Some(7))
  case Typeof extends Token(Some("typeof"), beforeExpr = true, prefix = true, startsExpr = true)
  case Void extends Token(Some("void"), beforeExpr = true, prefix = true, startsExpr = true)
  case Delete extends Token(Some("delete"), beforeExpr = true, prefix = true, startsExpr = true)

object Token:
  val ofKeyword: Map[String, Token] = (for token <- values; keyword <- token.keyword yield keyword -> token).toMap

  private val keywords = ofKeyword.keySet
  private val es5Only = keywords -- Set("const", "class", "extends", "export", "import", "super")
  private val es5Module = es5Only ++ Set("export", "import")

  /** The keywords of an edition. */
  def keywordsOf(ecmaVersion: Int, inModule: Boolean): Set[String] =
    if ecmaVersion >= 6 then keywords else if inModule then es5Module else es5Only
