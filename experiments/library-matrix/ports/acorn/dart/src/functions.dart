// Functions, methods and arrow functions.

import 'ast.dart';
import 'expressions.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'statements.dart';
import 'tokens.dart';

/// Where a function appears. [hanging] is the body of an `if` or a label, which declares nothing.
/// After `export default` the name is optional.
enum FunctionKind { expression, declaration, hanging, exportDefault }

bool _isSimpleParamList(List<Node> params) => params.every((param) => param is Identifier);

extension Functions on Parser {
  /// Runs [parse] with no `yield` or `await` seen so far, and restores what was seen after it.
  T _withFreshPositions<T>(T Function() parse) {
    final oldYieldPos = yieldPos;
    final oldAwaitPos = awaitPos;
    final oldAwaitIdentPos = awaitIdentPos;
    yieldPos = awaitPos = awaitIdentPos = 0;
    final result = parse();
    yieldPos = oldYieldPos;
    awaitPos = oldAwaitPos;
    awaitIdentPos = oldAwaitIdentPos;
    return result;
  }

  /// Parses a function after its keyword.
  Node parseFunction(int start, Position? startLoc, FunctionKind kind, {required bool isAsync}) {
    var isGenerator = false;
    if (ecmaVersion >= 9 || ecmaVersion >= 6 && !isAsync) {
      if (type == Token.star && kind == FunctionKind.hanging) unexpected();
      isGenerator = eat(Token.star);
    }
    Identifier? id;
    final isStatement = kind != FunctionKind.expression;
    if (isStatement && !(kind == FunctionKind.exportDefault && type != Token.name_)) {
      id = parseIdent(liberal: false);
      if (kind != FunctionKind.hanging) {
        checkLValSimple(id, strict || isGenerator || isAsync ? strictFunctionBinding : Binding.function);
      }
    }
    final (params, body) = _withFreshPositions(() {
      enterScope(functionFlags(isAsync: isAsync, isGenerator: isGenerator));
      if (!isStatement && type == Token.name_) id = parseIdent(liberal: false);
      final params = _parseFunctionParams();
      return (params, _parseFunctionBody(start, id, params));
    });
    final node = isStatement
        ? FunctionDeclaration(id, params, body, isGenerator: isGenerator, isAsync: isAsync)
        : FunctionExpression(id, params, body, isGenerator: isGenerator, isAsync: isAsync);
    return finishNode(node, start, startLoc);
  }

  List<Node> _parseFunctionParams() {
    expect(Token.parenL);
    final params = <Node>[];
    parseBindingList(params, Token.parenR, allowEmpty: false, allowTrailingComma: ecmaVersion >= 8);
    checkYieldAwaitInDefaultParams();
    return params;
  }

  /// Parses the parameters and body of an object or class method.
  FunctionExpression parseMethod({required bool isGenerator, required bool isAsync, bool allowDirectSuper = false}) {
    final start = this.start;
    final startLoc = this.startLoc;
    final (params, body) = _withFreshPositions(() {
      final flags = functionFlags(isAsync: isAsync, isGenerator: isGenerator);
      enterScope(flags | scopeSuper | (allowDirectSuper ? scopeDirectSuper : 0));
      final params = _parseFunctionParams();
      return (params, _parseFunctionBody(start, null, params, isMethod: true));
    });
    return finishNode(
      FunctionExpression(null, params, body, isGenerator: isGenerator, isAsync: isAsync),
      start,
      startLoc,
    );
  }

  /// Parses an arrow function after its arrow. The parameters were parsed as expressions.
  Node parseArrowExpression(
    int start,
    Position? startLoc,
    List<Node?> params,
    ForInit forInit, {
    required bool isAsync,
  }) => _withFreshPositions(() {
    enterScope(functionFlags(isAsync: isAsync) | scopeArrow);
    final patterns = toAssignableParams(params);
    final hasExpressionBody = type != Token.braceL;
    final body = hasExpressionBody
        ? _parseExpressionBody(patterns, forInit)
        : _parseFunctionBody(start, null, patterns, isArrow: true);
    return finishNode(
      ArrowFunctionExpression(patterns, body, isAsync: isAsync, hasExpressionBody: hasExpressionBody),
      start,
      startLoc,
    );
  });

  Node _parseExpressionBody(List<Node> params, ForInit forInit) {
    final body = parseMaybeAssign(forInit);
    _checkParams(params, allowDuplicates: false);
    exitScope();
    return body;
  }

  /// Checks the parameters too: a directive in the body decides the mode they are read in.
  BlockStatement _parseFunctionBody(
    int start,
    Identifier? id,
    List<Node> params, {
    bool isArrow = false,
    bool isMethod = false,
  }) {
    final oldStrict = strict;
    final nonSimple = ecmaVersion >= 7 && !_isSimpleParamList(params);
    var useStrict = false;
    if (!oldStrict || nonSimple) {
      useStrict = strictDirective(end);
      if (useStrict && nonSimple) {
        raise(start, "Illegal 'use strict' directive in function with non-simple parameter list");
      }
    }
    final oldLabels = labels;
    labels = [];
    if (useStrict) strict = true;
    _checkParams(
      params,
      allowDuplicates: !oldStrict && !useStrict && !isArrow && !isMethod && _isSimpleParamList(params),
    );
    if (strict && id != null) checkLValSimple(id, Binding.outside);
    final body = parseBlock(this.start, startLoc, createsScope: false, exitStrict: useStrict && !oldStrict);
    adaptDirectivePrologue(body.body);
    labels = oldLabels;
    exitScope();
    return body;
  }

  void _checkParams(List<Node> params, {required bool allowDuplicates}) {
    final names = <String>{};
    for (final param in params) {
      checkLValInnerPattern(param, Binding.var_, allowDuplicates ? null : names);
    }
  }
}
