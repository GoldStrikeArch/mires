// Statements.

import 'ast.dart';
import 'char_codes.dart';
import 'classes.dart';
import 'declarations.dart';
import 'expressions.dart';
import 'functions.dart';
import 'modules.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'tokenizer.dart';
import 'tokens.dart';

/// The statement whose single-statement body is being parsed. [block] is a statement list, where
/// declarations are allowed, and [other] a loop, `with`, or a label inside one of the others.
enum StatementContext { block, if_, label, other }

extension Statements on Parser {
  Program parseTopLevel(int start, Position? startLoc) {
    final exports = <String>{};
    final body = <Node>[];
    while (type != Token.eof) {
      body.add(parseStatement(StatementContext.block, exports));
    }
    if (inModule) {
      for (final MapEntry(key: name, value: pos) in undefinedExports.entries) {
        raise(pos, "Export '$name' is not defined");
      }
    }
    adaptDirectivePrologue(body);
    next();
    return finishNode(Program(inModule ? 'module' : 'script', body), start, startLoc);
  }

  /// [exports] holds the names exported so far, at the top level only.
  Node parseStatement(StatementContext context, [Set<String>? exports]) {
    final start = this.start;
    final startLoc = this.startLoc;
    statementStart = start;
    final isBody = context != StatementContext.block;
    if (isLet(isBody: isBody)) return parseVarStatement(start, startLoc, 'let', isBody: isBody);
    switch (type) {
      case Token.break_ || Token.continue_:
        return _parseBreakContinueStatement(start, startLoc);
      case Token.debugger_:
        next();
        semicolon();
        return finishNode(DebuggerStatement(), start, startLoc);
      case Token.do_:
        return _parseDoStatement(start, startLoc);
      case Token.for_:
        return parseForStatement(start, startLoc);
      case Token.function_:
        final allowed = context == StatementContext.block || !strict && context != StatementContext.other;
        if (!allowed && ecmaVersion >= 6) unexpected();
        return _parseFunctionStatement(start, startLoc, isAsync: false, isDeclaration: !isBody);
      case Token.class_:
        if (isBody) unexpected();
        return parseClassDeclaration(start, startLoc, nullableId: false);
      case Token.if_:
        return _parseIfStatement(start, startLoc);
      case Token.return_:
        return _parseReturnStatement(start, startLoc);
      case Token.switch_:
        return _parseSwitchStatement(start, startLoc);
      case Token.throw_:
        return _parseThrowStatement(start, startLoc);
      case Token.try_:
        return _parseTryStatement(start, startLoc);
      case Token.const_ || Token.var_:
        return parseVarStatement(start, startLoc, value, isBody: isBody);
      case Token.while_:
        return _parseWhileStatement(start, startLoc);
      case Token.with_:
        return _parseWithStatement(start, startLoc);
      case Token.braceL:
        return parseBlock(start, startLoc);
      case Token.semi:
        next();
        return finishNode(EmptyStatement(), start, startLoc);
      case Token.export_ || Token.import_:
        return _parseModuleStatement(start, startLoc, exports);
      default:
        return _parseOtherStatement(start, startLoc, context);
    }
  }

  Node _parseModuleStatement(int start, Position? startLoc, Set<String>? exports) {
    if (ecmaVersion > 10 && type == Token.import_) {
      final next = codeAt(skipSpaceFrom(pos));
      if (next == $openParen || next == $dot) return _parseExpressionStatement(start, startLoc, parseExpression());
    }
    if (exports == null) raise(start, "'import' and 'export' may only appear at the top level");
    if (!inModule) raise(start, "'import' and 'export' may appear only with 'sourceType: module'");
    return type == Token.import_ ? parseImport(start, startLoc) : parseExport(start, startLoc, exports);
  }

  /// Parses the statements that start with a name or an expression.
  Node _parseOtherStatement(int start, Position? startLoc, StatementContext context) {
    final isBody = context != StatementContext.block;
    if (isAsyncFunction) {
      if (isBody) unexpected();
      next();
      return _parseFunctionStatement(start, startLoc, isAsync: true, isDeclaration: true);
    }
    if (usingKind(isFor: false) case final kind?) {
      if (!allowUsing) {
        raise(
          start,
          'Using declaration cannot appear in the top level when source type is `script` or in the bare case statement',
        );
      }
      if (isBody) raise(start, 'Using declaration is not allowed in single-statement positions');
      if (kind == 'await using') {
        if (!canAwait) raise(start, 'Await using cannot appear outside of async function');
        next();
      }
      next();
      final declarations = parseVar(kind, isFor: false);
      semicolon();
      return finishNode(VariableDeclaration(kind, declarations), start, startLoc);
    }
    final startsWithName = type == Token.name_;
    final expression = parseExpression();
    if (startsWithName && expression is Identifier && eat(Token.colon)) {
      return _parseLabeledStatement(start, startLoc, expression, context);
    }
    return _parseExpressionStatement(start, startLoc, expression);
  }

  Node _parseBreakContinueStatement(int start, Position? startLoc) {
    final isBreak = type == Token.break_;
    next();
    Identifier? id;
    if (!eat(Token.semi) && !canInsertSemicolon) {
      if (type != Token.name_) unexpected();
      id = parseIdent();
      semicolon();
    }
    final hasTarget = labels.any(
      (label) => (id == null ? label.kind != null : label.name == id.name) && (isBreak || label.kind == LabelKind.loop),
    );
    if (!hasTarget) raise(start, isBreak ? 'Unsyntactic break' : 'Unsyntactic continue');
    return finishNode(isBreak ? BreakStatement(id) : ContinueStatement(id), start, startLoc);
  }

  Node _parseDoStatement(int start, Position? startLoc) {
    next();
    labels.add(Label(null, LabelKind.loop));
    final body = parseStatement(StatementContext.other);
    labels.removeLast();
    expect(Token.while_);
    final test = parseParenExpression();
    ecmaVersion >= 6 ? eat(Token.semi) : semicolon();
    return finishNode(DoWhileStatement(body, test), start, startLoc);
  }

  Node _parseIfStatement(int start, Position? startLoc) {
    next();
    final test = parseParenExpression();
    final consequent = parseStatement(StatementContext.if_);
    final alternate = eat(Token.else_) ? parseStatement(StatementContext.if_) : null;
    return finishNode(IfStatement(test, consequent, alternate), start, startLoc);
  }

  Node _parseReturnStatement(int start, Position? startLoc) {
    if (!inFunction) raise(start, "'return' outside of function");
    next();
    Node? argument;
    if (!eat(Token.semi) && !canInsertSemicolon) {
      argument = parseExpression();
      semicolon();
    }
    return finishNode(ReturnStatement(argument), start, startLoc);
  }

  Node _parseSwitchStatement(int start, Position? startLoc) {
    next();
    final discriminant = parseParenExpression();
    final cases = <Node>[];
    expect(Token.braceL);
    labels.add(Label(null, LabelKind.switch_));
    enterScope(scopeSwitch);
    var sawDefault = false;
    while (type != Token.braceR) {
      final caseStart = this.start;
      final caseStartLoc = this.startLoc;
      final isCase = type == Token.case_;
      if (!isCase && type != Token.default_) unexpected();
      next();
      if (!isCase) {
        if (sawDefault) raise(lastTokStart, 'Multiple default clauses');
        sawDefault = true;
      }
      final test = isCase ? parseExpression() : null;
      expect(Token.colon);
      final consequent = <Node>[];
      while (type != Token.braceR && type != Token.case_ && type != Token.default_) {
        consequent.add(parseStatement(StatementContext.block));
      }
      cases.add(finishNode(SwitchCase(test, consequent), caseStart, caseStartLoc));
    }
    exitScope();
    next();
    labels.removeLast();
    return finishNode(SwitchStatement(discriminant, cases), start, startLoc);
  }

  Node _parseThrowStatement(int start, Position? startLoc) {
    next();
    if (hasLineBreakBeforeToken) raise(lastTokEnd, 'Illegal newline after throw');
    final argument = parseExpression();
    semicolon();
    return finishNode(ThrowStatement(argument), start, startLoc);
  }

  Node _parseTryStatement(int start, Position? startLoc) {
    next();
    final block = parseBlock(this.start, this.startLoc);
    final handler = type == Token.catch_ ? _parseCatchClause() : null;
    final finalizer = eat(Token.finally_) ? parseBlock(this.start, this.startLoc) : null;
    if (handler == null && finalizer == null) raise(start, 'Missing catch or finally clause');
    return finishNode(TryStatement(block, handler, finalizer), start, startLoc);
  }

  Node _parseCatchClause() {
    final start = this.start;
    final startLoc = this.startLoc;
    next();
    Node? param;
    if (eat(Token.parenL)) {
      param = parseBindingAtom();
      final isSimple = param is Identifier;
      enterScope(isSimple ? scopeSimpleCatch : 0);
      checkLValPattern(param, isSimple ? Binding.simpleCatch : Binding.lexical);
      expect(Token.parenR);
    } else {
      if (ecmaVersion < 10) unexpected();
      enterScope(0);
    }
    final body = parseBlock(this.start, this.startLoc, createsScope: false);
    exitScope();
    return finishNode(CatchClause(param, body), start, startLoc);
  }

  Node _parseWhileStatement(int start, Position? startLoc) {
    next();
    final test = parseParenExpression();
    labels.add(Label(null, LabelKind.loop));
    final body = parseStatement(StatementContext.other);
    labels.removeLast();
    return finishNode(WhileStatement(test, body), start, startLoc);
  }

  Node _parseWithStatement(int start, Position? startLoc) {
    if (strict) raise(start, "'with' in strict mode");
    next();
    final object = parseParenExpression();
    final body = parseStatement(StatementContext.other);
    return finishNode(WithStatement(object, body), start, startLoc);
  }

  Node _parseLabeledStatement(int start, Position? startLoc, Identifier id, StatementContext context) {
    if (labels.any((label) => label.name == id.name)) raise(id.start, "Label '${id.name}' is already declared");
    final kind = type.isLoop ? LabelKind.loop : (type == Token.switch_ ? LabelKind.switch_ : null);
    // Labels in a row all name the statement after the last one.
    for (final label in labels.reversed.takeWhile((label) => label.statementStart == start)) {
      label.statementStart = this.start;
      label.kind = kind;
    }
    labels.add(Label(id.name, kind, this.start));
    final isPlain = context == StatementContext.block || context == StatementContext.label;
    final body = parseStatement(isPlain ? StatementContext.label : StatementContext.other);
    labels.removeLast();
    return finishNode(LabeledStatement(id, body), start, startLoc);
  }

  Node _parseExpressionStatement(int start, Position? startLoc, Node expression) {
    semicolon();
    return finishNode(ExpressionStatement(expression), start, startLoc);
  }

  /// [exitStrict] ends the strict mode of a function body before the token after it is read.
  BlockStatement parseBlock(int start, Position? startLoc, {bool createsScope = true, bool exitStrict = false}) {
    final body = <Node>[];
    expect(Token.braceL);
    if (createsScope) enterScope(0);
    while (type != Token.braceR) {
      body.add(parseStatement(StatementContext.block));
    }
    if (exitStrict) strict = false;
    next();
    if (createsScope) exitScope();
    return finishNode(BlockStatement(body), start, startLoc);
  }

  /// Parses `static { .. }` after its opening brace.
  StaticBlock parseClassStaticBlock(int start, Position? startLoc) {
    final body = <Node>[];
    final oldLabels = labels;
    labels = [];
    enterScope(scopeClassStaticBlock | scopeSuper);
    while (type != Token.braceR) {
      body.add(parseStatement(StatementContext.block));
    }
    next();
    exitScope();
    labels = oldLabels;
    return finishNode(StaticBlock(body), start, startLoc);
  }

  Node _parseFunctionStatement(int start, Position? startLoc, {required bool isAsync, required bool isDeclaration}) {
    next();
    return parseFunction(
      start,
      startLoc,
      isDeclaration ? FunctionKind.declaration : FunctionKind.hanging,
      isAsync: isAsync,
    );
  }

  /// Marks the leading string statements of a program or function body as directives.
  void adaptDirectivePrologue(List<Node> statements) {
    if (ecmaVersion < 5) return;
    for (final statement in statements) {
      // A parenthesized string starts after its statement.
      if (statement case ExpressionStatement(expression: Literal(value: StringValue(), :final raw, :final start))
          when start == statement.start) {
        statement.directive = raw.substring(1, raw.length - 1);
      } else {
        return;
      }
    }
  }
}
