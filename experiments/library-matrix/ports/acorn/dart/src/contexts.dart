// The token context stack. It decides whether a slash starts a regular expression and whether a
// brace opens a block, without help from the parser.

import 'parser.dart';
import 'tokens.dart';

/// `Stat` and `Expr` tell whether the bracket or function belongs to a statement or an expression.
enum TokContext {
  braceStat(isExpr: false),
  braceExpr(isExpr: true),
  braceTemplate(isExpr: false),
  parenStat(isExpr: false),
  parenExpr(isExpr: true),
  template(isExpr: true),
  functionStat(isExpr: false, isFunction: true),
  functionExpr(isExpr: true, isFunction: true),
  generatorStat(isExpr: false, isFunction: true, isGenerator: true),
  generatorExpr(isExpr: true, isFunction: true, isGenerator: true);

  const TokContext({required this.isExpr, this.isFunction = false, this.isGenerator = false});

  final bool isExpr;
  final bool isFunction;
  final bool isGenerator;
}

extension Contexts on Parser {
  TokContext get curContext => context.last;

  void overrideContext(TokContext tokenContext) => context.last = tokenContext;

  bool _braceIsBlock(Token prevType) {
    final parent = curContext;
    if (parent == TokContext.functionExpr || parent == TokContext.functionStat) return true;
    if (prevType == Token.colon && (parent == TokContext.braceStat || parent == TokContext.braceExpr)) {
      return !parent.isExpr;
    }
    if (prevType == Token.return_ || prevType == Token.name_ && exprAllowed) return hasLineBreakBeforeToken;
    return switch (prevType) {
      Token.else_ || Token.semi || Token.eof || Token.parenR || Token.arrow => true,
      Token.braceL => parent == TokContext.braceStat,
      Token.var_ || Token.const_ || Token.name_ => false,
      _ => !exprAllowed,
    };
  }

  bool get _inGeneratorContext {
    for (var i = context.length - 1; i >= 1; i--) {
      if (context[i].isFunction) return context[i].isGenerator;
    }
    return false;
  }

  bool _isFunctionExpression(Token prevType) =>
      prevType.beforeExpr &&
      prevType != Token.else_ &&
      !(prevType == Token.semi && curContext != TokContext.parenStat) &&
      !(prevType == Token.return_ && hasLineBreakBeforeToken) &&
      !((prevType == Token.colon || prevType == Token.braceL) && curContext == TokContext.braceStat);

  void updateContext(Token prevType) {
    final afterDot = prevType == Token.dot || prevType == Token.questionDot;
    if (afterDot && type.keyword != null) {
      exprAllowed = false;
      return;
    }
    switch (type) {
      case Token.parenR || Token.braceR:
        if (context.length == 1) {
          exprAllowed = true;
          return;
        }
        var out = context.removeLast();
        if (out == TokContext.braceStat && curContext.isFunction) out = context.removeLast();
        exprAllowed = !out.isExpr;
      case Token.braceL:
        context.add(_braceIsBlock(prevType) ? TokContext.braceStat : TokContext.braceExpr);
        exprAllowed = true;
      case Token.dollarBraceL:
        context.add(TokContext.braceTemplate);
        exprAllowed = true;
      case Token.parenL:
        final isStatement = const {Token.if_, Token.for_, Token.with_, Token.while_}.contains(prevType);
        context.add(isStatement ? TokContext.parenStat : TokContext.parenExpr);
        exprAllowed = true;
      case Token.incDec:
        // Whether an expression may follow stays as it was.
        break;
      case Token.function_ || Token.class_:
        context.add(_isFunctionExpression(prevType) ? TokContext.functionExpr : TokContext.functionStat);
        exprAllowed = false;
      case Token.colon:
        if (curContext.isFunction) context.removeLast();
        exprAllowed = true;
      case Token.backQuote:
        curContext == TokContext.template ? context.removeLast() : context.add(TokContext.template);
        exprAllowed = false;
      case Token.star:
        if (prevType == Token.function_) {
          overrideContext(curContext == TokContext.functionExpr ? TokContext.generatorExpr : TokContext.generatorStat);
        }
        exprAllowed = true;
      case Token.name_:
        exprAllowed =
            ecmaVersion >= 6 && !afterDot && (value == 'of' && !exprAllowed || value == 'yield' && _inGeneratorContext);
      default:
        exprAllowed = type.beforeExpr;
    }
  }
}
