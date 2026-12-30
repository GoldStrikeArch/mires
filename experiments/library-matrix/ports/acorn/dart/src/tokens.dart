// Token types.

/// [beforeExpr] tells that an expression may follow, so that a slash starts a regular expression.
/// [startsExpr] tells that the token can start an expression, or continue one like the inside of a
/// string. [binop] is the precedence of a binary operator.
enum Token {
  num(startsExpr: true),
  regexp(startsExpr: true),
  string(startsExpr: true),
  name_(startsExpr: true),
  privateId(startsExpr: true),
  eof(),

  bracketL(beforeExpr: true, startsExpr: true),
  bracketR(),
  braceL(beforeExpr: true, startsExpr: true),
  braceR(),
  parenL(beforeExpr: true, startsExpr: true),
  parenR(),
  comma(beforeExpr: true),
  semi(beforeExpr: true),
  colon(beforeExpr: true),
  dot(),
  question(beforeExpr: true),
  questionDot(),
  arrow(beforeExpr: true),
  template(),
  invalidTemplate(),
  ellipsis(beforeExpr: true),
  backQuote(startsExpr: true),
  dollarBraceL(beforeExpr: true, startsExpr: true),

  eq(beforeExpr: true, isAssign: true),
  assign(beforeExpr: true, isAssign: true),
  incDec(startsExpr: true, prefix: true),
  prefix_(beforeExpr: true, startsExpr: true, prefix: true),
  logicalOr(beforeExpr: true, binop: 1),
  logicalAnd(beforeExpr: true, binop: logicalAndPrecedence),
  bitwiseOr(beforeExpr: true, binop: 3),
  bitwiseXor(beforeExpr: true, binop: 4),
  bitwiseAnd(beforeExpr: true, binop: 5),
  equality(beforeExpr: true, binop: 6),
  relational(beforeExpr: true, binop: 7),
  bitShift(beforeExpr: true, binop: 8),
  plusMin(beforeExpr: true, startsExpr: true, prefix: true, binop: 9),
  modulo(beforeExpr: true, binop: 10),
  star(beforeExpr: true, binop: 10),
  slash(beforeExpr: true, binop: 10),
  starStar(beforeExpr: true),
  coalesce(beforeExpr: true, binop: 1),

  break_(keyword: 'break'),
  case_(keyword: 'case', beforeExpr: true),
  catch_(keyword: 'catch'),
  continue_(keyword: 'continue'),
  debugger_(keyword: 'debugger'),
  default_(keyword: 'default', beforeExpr: true),
  do_(keyword: 'do', isLoop: true, beforeExpr: true),
  else_(keyword: 'else', beforeExpr: true),
  finally_(keyword: 'finally'),
  for_(keyword: 'for', isLoop: true),
  function_(keyword: 'function', startsExpr: true),
  if_(keyword: 'if'),
  return_(keyword: 'return', beforeExpr: true),
  switch_(keyword: 'switch'),
  throw_(keyword: 'throw', beforeExpr: true),
  try_(keyword: 'try'),
  var_(keyword: 'var'),
  const_(keyword: 'const'),
  while_(keyword: 'while', isLoop: true),
  with_(keyword: 'with'),
  new_(keyword: 'new', beforeExpr: true, startsExpr: true),
  this_(keyword: 'this', startsExpr: true),
  super_(keyword: 'super', startsExpr: true),
  class_(keyword: 'class', startsExpr: true),
  extends_(keyword: 'extends', beforeExpr: true),
  export_(keyword: 'export'),
  import_(keyword: 'import', startsExpr: true),
  null_(keyword: 'null', startsExpr: true),
  true_(keyword: 'true', startsExpr: true),
  false_(keyword: 'false', startsExpr: true),
  in_(keyword: 'in', beforeExpr: true, binop: 7),
  instanceof_(keyword: 'instanceof', beforeExpr: true, binop: 7),
  typeof_(keyword: 'typeof', beforeExpr: true, prefix: true, startsExpr: true),
  void_(keyword: 'void', beforeExpr: true, prefix: true, startsExpr: true),
  delete_(keyword: 'delete', beforeExpr: true, prefix: true, startsExpr: true);

  const Token({
    this.keyword,
    this.beforeExpr = false,
    this.startsExpr = false,
    this.isLoop = false,
    this.isAssign = false,
    this.prefix = false,
    this.binop,
  });

  final String? keyword;
  final bool beforeExpr;
  final bool startsExpr;
  final bool isLoop;
  final bool isAssign;
  final bool prefix;
  final int? binop;

  static const logicalAndPrecedence = 2;

  static final ofKeyword = {
    for (final token in values)
      if (token.keyword case final keyword?) keyword: token,
  };

  static final _keywords = ofKeyword.keys.toSet();
  static final _es5Keywords = _keywords.difference(const {'const', 'class', 'extends', 'export', 'import', 'super'});
  static final _es5ModuleKeywords = {..._es5Keywords, 'export', 'import'};

  /// The keywords of an edition.
  static Set<String> keywords(int ecmaVersion, {required bool inModule}) {
    if (ecmaVersion >= 6) return _keywords;
    return inModule ? _es5ModuleKeywords : _es5Keywords;
  }
}
