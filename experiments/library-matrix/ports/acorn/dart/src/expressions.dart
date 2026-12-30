// Expressions down to unary operators, and identifiers. Everything that binds tighter is in
// subscripts.dart.

import 'ast.dart';
import 'classes.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'subscripts.dart';
import 'tokenizer.dart';
import 'tokens.dart';

/// Whether the expression is an arrow function without parentheses around it.
bool _isBareArrow(Node expression, int start) => expression is ArrowFunctionExpression && expression.start == start;

bool _isPrivateFieldAccess(Node node) => switch (node) {
  MemberExpression(property: PrivateIdentifier()) => true,
  ChainExpression(:final expression) => _isPrivateFieldAccess(expression),
  _ => false,
};

extension Expressions on Parser {
  // `errors` collects what is only valid in a pattern. Without it the caller knows that the expression
  // is not going to be a pattern, and the errors are reported at once.

  Node parseExpression([ForInit forInit = ForInit.no, DestructuringErrors? errors]) {
    final start = this.start;
    final startLoc = this.startLoc;
    final expression = parseMaybeAssign(forInit, errors);
    if (type != Token.comma) return expression;
    final expressions = [expression];
    while (eat(Token.comma)) {
      expressions.add(parseMaybeAssign(forInit, errors));
    }
    return finishNode(SequenceExpression(expressions), start, startLoc);
  }

  Node parseParenExpression() {
    expect(Token.parenL);
    final expression = parseExpression();
    expect(Token.parenR);
    return expression;
  }

  Node parseMaybeAssign([ForInit forInit = ForInit.no, DestructuringErrors? outerErrors]) {
    if (isContextual('yield')) {
      if (inGenerator) return _parseYield(forInit);
      // The tokenizer takes `yield` for the operator.
      exprAllowed = false;
    }
    final ownsErrors = outerErrors == null;
    final errors = outerErrors ?? DestructuringErrors();
    final oldParenAssign = errors.parenthesizedAssign;
    final oldTrailingComma = errors.trailingComma;
    final oldDoubleProto = errors.doubleProto;
    errors.parenthesizedAssign = -1;
    errors.trailingComma = -1;

    final start = this.start;
    final startLoc = this.startLoc;
    if (type == Token.parenL || type == Token.name_) {
      potentialArrowAt = start;
      potentialArrowInForAwait = forInit == ForInit.await_;
    }
    var left = _parseMaybeConditional(forInit, errors);
    if (type.isAssign) {
      final operator = value;
      final isPlain = type == Token.eq;
      if (isPlain) left = toAssignable(left, isBinding: false, errors: errors);
      if (!ownsErrors) {
        errors.parenthesizedAssign = -1;
        errors.trailingComma = -1;
        // What was detected inside this expression is valid now.
        if (errors.shorthandAssign >= left.start) errors.shorthandAssign = -1;
        if (errors.doubleProto >= left.start) errors.doubleProto = -1;
      }
      isPlain ? checkLValPattern(left) : checkLValSimple(left);
      next();
      final right = parseMaybeAssign(forInit);
      if (oldDoubleProto > -1) errors.doubleProto = oldDoubleProto;
      left = finishNode(AssignmentExpression(operator, left, right), start, startLoc);
    } else if (ownsErrors) {
      checkExpressionErrors(errors);
    }
    if (oldTrailingComma > -1) errors.trailingComma = oldTrailingComma;
    if (oldParenAssign > -1) errors.parenthesizedAssign = oldParenAssign;
    return left;
  }

  Node _parseMaybeConditional(ForInit forInit, DestructuringErrors errors) {
    final start = this.start;
    final startLoc = this.startLoc;
    final test = _parseExprOps(forInit, errors);
    if (errors.hasExpressionErrors || _isBareArrow(test, start) || !eat(Token.question)) return test;
    final consequent = parseMaybeAssign();
    expect(Token.colon);
    final alternate = parseMaybeAssign(forInit);
    return finishNode(ConditionalExpression(test, consequent, alternate), start, startLoc);
  }

  // Binary operators

  Node _parseExprOps(ForInit forInit, DestructuringErrors errors) {
    final start = this.start;
    final startLoc = this.startLoc;
    final expression = _parseMaybeUnary(errors, forInit);
    if (errors.hasExpressionErrors || _isBareArrow(expression, start)) return expression;
    return _parseExprOp(expression, start, startLoc, -1, forInit);
  }

  /// Parses the operators after [left] that bind tighter than [minPrecedence].
  Node _parseExprOp(Node left, int start, Position? startLoc, int minPrecedence, ForInit forInit) {
    final precedence = type.binop;
    if (precedence == null || forInit != ForInit.no && type == Token.in_ || precedence <= minPrecedence) return left;
    final isLogical = type == Token.logicalOr || type == Token.logicalAnd;
    final isCoalesce = type == Token.coalesce;
    final operator = value;
    next();
    final rightStart = this.start;
    final rightStartLoc = this.startLoc;
    final operand = _parseMaybeUnary(null, forInit);
    // `??` takes operands like `&&`, so that a mix of the two is noticed below.
    final rightPrecedence = isCoalesce ? Token.logicalAndPrecedence : precedence;
    final right = _parseExprOp(operand, rightStart, rightStartLoc, rightPrecedence, forInit);
    final node = _buildBinary(start, startLoc, left, right, operator, isLogical: isLogical || isCoalesce);
    if (isLogical && type == Token.coalesce || isCoalesce && (type == Token.logicalOr || type == Token.logicalAnd)) {
      raise(this.start, 'Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses');
    }
    return _parseExprOp(node, start, startLoc, minPrecedence, forInit);
  }

  Node _buildBinary(int start, Position? startLoc, Node left, Node right, String operator, {required bool isLogical}) {
    if (right is PrivateIdentifier) {
      raise(right.start, 'Private identifier can only be left side of binary expression');
    }
    final node = isLogical ? LogicalExpression(operator, left, right) : BinaryExpression(operator, left, right);
    return finishNode(node, start, startLoc);
  }

  // Unary operators

  /// [isOperand] is set below another unary operator, which `**` may not follow, and
  /// [isUpdateOperand] directly below `++` or `--`.
  Node _parseMaybeUnary(
    DestructuringErrors? errors,
    ForInit forInit, {
    bool isOperand = false,
    bool isUpdateOperand = false,
  }) {
    final start = this.start;
    final startLoc = this.startLoc;
    var sawUnary = isOperand;
    Node expression;
    if (isContextual('await') && canAwait) {
      expression = _parseAwait(forInit);
      sawUnary = true;
    } else if (type.prefix) {
      expression = _parsePrefix(errors, forInit);
      if (expression is UnaryExpression) sawUnary = true;
    } else if (!isOperand && type == Token.privateId) {
      if (forInit != ForInit.no || privateNameStack.isEmpty) unexpected();
      expression = parsePrivateIdent();
      // Only `#name in object` starts with a private name.
      if (type != Token.in_) unexpected();
    } else {
      expression = parseExprSubscripts(errors, forInit);
      if (errors != null && errors.hasExpressionErrors) return expression;
      while (type == Token.incDec && !canInsertSemicolon) {
        final operator = value;
        checkLValSimple(expression);
        next();
        expression = finishNode(UpdateExpression(operator, false, expression), start, startLoc);
      }
    }
    if (isUpdateOperand || _isBareArrow(expression, start) || !eat(Token.starStar)) return expression;
    if (sawUnary) unexpected(lastTokStart);
    final right = _parseMaybeUnary(null, forInit);
    return _buildBinary(start, startLoc, expression, right, '**', isLogical: false);
  }

  Node _parsePrefix(DestructuringErrors? errors, ForInit forInit) {
    final start = this.start;
    final startLoc = this.startLoc;
    final isUpdate = type == Token.incDec;
    final operator = value;
    next();
    final argument = _parseMaybeUnary(null, forInit, isOperand: true, isUpdateOperand: isUpdate);
    if (errors != null) checkExpressionErrors(errors);
    if (isUpdate) {
      checkLValSimple(argument);
      return finishNode(UpdateExpression(operator, true, argument), start, startLoc);
    }
    if (operator == 'delete') {
      if (strict && argument is Identifier) raise(start, 'Deleting local variable in strict mode');
      if (_isPrivateFieldAccess(argument)) raise(start, 'Private fields can not be deleted');
    }
    return finishNode(UnaryExpression(operator, argument), start, startLoc);
  }

  Node _parseYield(ForInit forInit) {
    final start = this.start;
    final startLoc = this.startLoc;
    if (yieldPos == 0) yieldPos = start;
    next();
    if (type == Token.semi || canInsertSemicolon || type != Token.star && !type.startsExpr) {
      return finishNode(YieldExpression(false, null), start, startLoc);
    }
    final delegate = eat(Token.star);
    return finishNode(YieldExpression(delegate, parseMaybeAssign(forInit)), start, startLoc);
  }

  Node _parseAwait(ForInit forInit) {
    final start = this.start;
    final startLoc = this.startLoc;
    if (awaitPos == 0) awaitPos = start;
    next();
    final argument = _parseMaybeUnary(null, forInit, isOperand: true);
    return finishNode(AwaitExpression(argument), start, startLoc);
  }

  // Identifiers

  /// Parses an identifier. A [liberal] one may be any word, as after a dot.
  Identifier parseIdent({bool liberal = true}) {
    final start = this.start;
    final startLoc = this.startLoc;
    final name = type == Token.name_ ? value : _keywordAsName();
    next(keywordIsName: liberal);
    final id = finishNode(Identifier(name), start, startLoc);
    if (!liberal) {
      checkUnreserved(id);
      if (name == 'await' && awaitIdentPos == 0) awaitIdentPos = start;
    }
    return id;
  }

  /// Turns the current keyword into a name.
  String _keywordAsName() {
    final name = type.keyword ?? unexpected();
    // The tokenizer opened a context for a class or function, unless the last token was a dot.
    if (type == Token.class_ || type == Token.function_) {
      final lastToken = input.substring(lastTokStart, lastTokEnd);
      if (lastToken != '.' && lastToken != '?.') context.removeLast();
    }
    type = Token.name_;
    return name;
  }

  /// Checks that a name is not reserved where it is used.
  void checkUnreserved(Node node) {
    if (node is! Identifier) return;
    final name = node.name;
    if (inGenerator && name == 'yield') {
      raise(node.start, "Cannot use 'yield' as identifier inside a generator");
    }
    if (inAsync && name == 'await') {
      raise(node.start, "Cannot use 'await' as identifier inside an async function");
    }
    // `arguments:` is a label.
    final isArguments = name == 'arguments' && !(node.start == statementStart && type == Token.colon);
    if (inClassFieldInit && isArguments) raise(node.start, "Cannot use 'arguments' in class field initializer");
    if (inClassStaticBlock && (isArguments || name == 'await')) {
      raise(node.start, 'Cannot use $name in class static initialization block');
    }
    if (keywords.contains(name)) raise(node.start, "Unexpected keyword '$name'");
    if (ecmaVersion < 6 && input.substring(node.start, node.end).contains(r'\')) return;
    if (reservedWords.contains(name, strict: strict)) {
      if (!inAsync && name == 'await') {
        raise(node.start, "Cannot use keyword 'await' outside an async function");
      }
      raise(node.start, "The keyword '$name' is reserved");
    }
  }
}
