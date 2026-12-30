// Member accesses, calls and the atoms they apply to.

import 'ast.dart';
import 'classes.dart';
import 'contexts.dart';
import 'expressions.dart';
import 'functions.dart';
import 'literals.dart';
import 'objects.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'tokenizer.dart';
import 'tokens.dart';

final _carriageReturn = RegExp(r'\r\n?');

extension Subscripts on Parser {
  Node parseExprSubscripts(DestructuringErrors? errors, ForInit forInit) {
    final start = this.start;
    final startLoc = this.startLoc;
    final oldDoubleProto = errors?.doubleProto ?? -1;
    final oldShorthandAssign = errors?.shorthandAssign ?? -1;
    errors
      ?..doubleProto = -1
      ..shorthandAssign = -1;
    final atom = _parseExprAtom(errors, forInit);
    if (atom is ArrowFunctionExpression && input.substring(lastTokStart, lastTokEnd) != ')') return atom;
    final result = _parseSubscripts(atom, start, startLoc, forInit, noCalls: false);
    if (errors != null) {
      if (result.end > atom.end) {
        checkExpressionErrors(errors);
        if (errors.parenthesizedAssign >= result.start) errors.parenthesizedAssign = -1;
        if (errors.parenthesizedBind >= result.start) errors.parenthesizedBind = -1;
        if (errors.trailingComma >= result.start) errors.trailingComma = -1;
      }
      if (oldDoubleProto > -1) errors.doubleProto = oldDoubleProto;
      if (oldShorthandAssign > -1) errors.shorthandAssign = oldShorthandAssign;
    }
    return result;
  }

  Node _parseSubscripts(Node atom, int start, Position? startLoc, ForInit forInit, {required bool noCalls}) {
    // `async(..)` with nothing but the name before the parenthesis may be an arrow function.
    var maybeAsyncArrow =
        ecmaVersion >= 8 &&
        atom is Identifier &&
        atom.name == 'async' &&
        lastTokEnd == atom.end &&
        !canInsertSemicolon &&
        atom.end - atom.start == 5 &&
        potentialArrowAt == atom.start;
    var optionalChained = false;
    var base = atom;
    while (true) {
      final element = _parseSubscript(
        base,
        start,
        startLoc,
        forInit,
        noCalls: noCalls,
        maybeAsyncArrow: maybeAsyncArrow,
        optionalChained: optionalChained,
      );
      if (element case MemberExpression(optional: true) || CallExpression(optional: true)) optionalChained = true;
      if (identical(element, base) || element is ArrowFunctionExpression) {
        return optionalChained ? finishNode(ChainExpression(element), start, startLoc) : element;
      }
      base = element;
      maybeAsyncArrow = false;
    }
  }

  /// Parses one member access, call or template after [base], or returns it as it is.
  Node _parseSubscript(
    Node base,
    int start,
    Position? startLoc,
    ForInit forInit, {
    required bool noCalls,
    required bool maybeAsyncArrow,
    required bool optionalChained,
  }) {
    final optional = ecmaVersion >= 11 && eat(Token.questionDot);
    if (noCalls && optional) {
      raise(lastTokStart, 'Optional chaining cannot appear in the callee of new expressions');
    }
    final computed = eat(Token.bracketL);
    if (computed || optional && type != Token.parenL && type != Token.backQuote || eat(Token.dot)) {
      final Node property;
      if (computed) {
        property = parseExpression();
        expect(Token.bracketR);
      } else if (type == Token.privateId && base is! Super) {
        property = parsePrivateIdent();
      } else {
        property = parseIdent();
      }
      return finishNode(MemberExpression(base, property, computed, optional), start, startLoc);
    }
    if (!noCalls && eat(Token.parenL)) {
      return _parseCall(
        base,
        start,
        startLoc,
        forInit,
        maybeAsyncArrow: maybeAsyncArrow && !optional,
        optional: optional,
      );
    }
    if (type == Token.backQuote) {
      if (optional || optionalChained) {
        raise(this.start, 'Optional chaining cannot appear in the tag of tagged template expressions');
      }
      return finishNode(TaggedTemplateExpression(base, _parseTemplate(isTagged: true)), start, startLoc);
    }
    return base;
  }

  /// Parses the arguments of a call, or the rest of an async arrow function.
  Node _parseCall(
    Node callee,
    int start,
    Position? startLoc,
    ForInit forInit, {
    required bool maybeAsyncArrow,
    required bool optional,
  }) {
    final errors = DestructuringErrors();
    final oldYieldPos = yieldPos;
    final oldAwaitPos = awaitPos;
    final oldAwaitIdentPos = awaitIdentPos;
    yieldPos = awaitPos = awaitIdentPos = 0;
    final arguments = _parseExprList(
      Token.parenR,
      allowTrailingComma: ecmaVersion >= 8,
      allowEmpty: false,
      errors: errors,
    );
    if (maybeAsyncArrow && !canInsertSemicolon && eat(Token.arrow)) {
      checkPatternErrors(errors, isAssign: false);
      checkYieldAwaitInDefaultParams();
      if (awaitIdentPos > 0) {
        raise(awaitIdentPos, "Cannot use 'await' as identifier inside an async function");
      }
      yieldPos = oldYieldPos;
      awaitPos = oldAwaitPos;
      awaitIdentPos = oldAwaitIdentPos;
      return parseArrowExpression(start, startLoc, arguments, forInit, isAsync: true);
    }
    checkExpressionErrors(errors);
    if (oldYieldPos != 0) yieldPos = oldYieldPos;
    if (oldAwaitPos != 0) awaitPos = oldAwaitPos;
    if (oldAwaitIdentPos != 0) awaitIdentPos = oldAwaitIdentPos;
    return finishNode(CallExpression(callee, arguments, optional), start, startLoc);
  }

  /// Parses the elements of an array or the arguments of a call. Only arrays allow empty ones.
  List<Node?> _parseExprList(
    Token close, {
    required bool allowTrailingComma,
    required bool allowEmpty,
    DestructuringErrors? errors,
  }) {
    final elements = <Node?>[];
    while (!eat(close)) {
      if (elements.isNotEmpty) {
        expect(Token.comma);
        if (allowTrailingComma && afterTrailingComma(close)) break;
      }
      if (allowEmpty && type == Token.comma) {
        elements.add(null);
      } else if (type == Token.ellipsis) {
        elements.add(parseSpread(errors));
        if (errors != null && type == Token.comma && errors.trailingComma < 0) errors.trailingComma = start;
      } else {
        elements.add(parseMaybeAssign(ForInit.no, errors));
      }
    }
    return elements;
  }

  // Atoms

  Node _parseExprAtom(DestructuringErrors? errors, ForInit forInit, {bool forNew = false}) {
    // The tokenizer took the start of a regular expression for a division.
    if (type == Token.slash) readRegexp();
    final start = this.start;
    final startLoc = this.startLoc;
    switch (type) {
      case Token.super_:
        return _parseSuper();
      case Token.this_:
        next();
        return finishNode(ThisExpression(), start, startLoc);
      case Token.name_:
        return _parseNameOrArrow(forInit);
      case Token.regexp || Token.num || Token.string:
        return parseLiteral();
      case Token.null_:
        return _parseConstant(const NullValue());
      case Token.true_:
        return _parseConstant(const BoolValue(true));
      case Token.false_:
        return _parseConstant(const BoolValue(false));
      case Token.parenL:
        final expression = _parseParenAndDistinguishExpression(forInit, canBeArrow: potentialArrowAt == start);
        if (errors != null) {
          if (errors.parenthesizedAssign < 0 && expression is! Identifier && expression is! MemberExpression) {
            errors.parenthesizedAssign = start;
          }
          if (errors.parenthesizedBind < 0) errors.parenthesizedBind = start;
        }
        return expression;
      case Token.bracketL:
        next();
        final elements = _parseExprList(Token.bracketR, allowTrailingComma: true, allowEmpty: true, errors: errors);
        return finishNode(ArrayExpression(elements), start, startLoc);
      case Token.braceL:
        overrideContext(TokContext.braceExpr);
        return parseObj(isPattern: false, errors: errors);
      case Token.function_:
        next();
        return parseFunction(start, startLoc, FunctionKind.expression, isAsync: false);
      case Token.class_:
        return parseClassExpression(start, startLoc);
      case Token.new_:
        return _parseNew();
      case Token.backQuote:
        return _parseTemplate(isTagged: false);
      case Token.import_ when ecmaVersion >= 11:
        return _parseExprImport(forNew: forNew);
      default:
        unexpected();
    }
  }

  Node _parseSuper() {
    final start = this.start;
    final startLoc = this.startLoc;
    if (!allowSuper) raise(start, "'super' keyword outside a method");
    next();
    if (type == Token.parenL && !allowDirectSuper) {
      raise(start, 'super() call outside constructor of a subclass');
    }
    // `super` must be followed by a call or a member access.
    if (type != Token.dot && type != Token.bracketL && type != Token.parenL) unexpected();
    return finishNode(Super(), start, startLoc);
  }

  /// Parses a name, an arrow function with one bare parameter, or an async function.
  Node _parseNameOrArrow(ForInit forInit) {
    final start = this.start;
    final startLoc = this.startLoc;
    final canBeArrow = potentialArrowAt == start;
    final containsEsc = this.containsEsc;
    final id = parseIdent(liberal: false);
    final isAsync = ecmaVersion >= 8 && !containsEsc && id.name == 'async';
    if (isAsync && !canInsertSemicolon && type == Token.function_) {
      overrideContext(TokContext.functionExpr);
      next();
      return parseFunction(start, startLoc, FunctionKind.expression, isAsync: true);
    }
    if (canBeArrow && !canInsertSemicolon) {
      if (eat(Token.arrow)) return parseArrowExpression(start, startLoc, [id], forInit, isAsync: false);
      if (isAsync && type == Token.name_ && !(potentialArrowInForAwait && isContextual('of'))) {
        final param = parseIdent(liberal: false);
        if (canInsertSemicolon || !eat(Token.arrow)) unexpected();
        return parseArrowExpression(start, startLoc, [param], forInit, isAsync: true);
      }
    }
    return id;
  }

  /// Parses the number, string or regular expression that is the current token.
  Literal parseLiteral() {
    final start = this.start;
    final startLoc = this.startLoc;
    final node = Literal(literal, input.substring(start, end));
    next();
    return finishNode(node, start, startLoc);
  }

  Literal _parseConstant(LiteralValue constant) {
    final start = this.start;
    final startLoc = this.startLoc;
    final node = Literal(constant, type.keyword!);
    next();
    return finishNode(node, start, startLoc);
  }

  /// Parses a parenthesized expression or an arrow function with parenthesized parameters.
  Node _parseParenAndDistinguishExpression(ForInit forInit, {required bool canBeArrow}) {
    if (ecmaVersion < 6) return parseParenExpression();
    final start = this.start;
    final startLoc = this.startLoc;
    next();
    final innerStart = this.start;
    final innerStartLoc = this.startLoc;
    final expressions = <Node>[];
    final errors = DestructuringErrors();
    // The position of the identifier `await` stays as it is, for an async arrow around this.
    final oldYieldPos = yieldPos;
    final oldAwaitPos = awaitPos;
    yieldPos = awaitPos = 0;
    var lastIsComma = false;
    int? spreadStart;
    while (type != Token.parenR) {
      if (expressions.isNotEmpty) expect(Token.comma);
      if (ecmaVersion >= 8 && type == Token.parenR) {
        lastIsComma = true;
        break;
      }
      if (type == Token.ellipsis) {
        spreadStart = this.start;
        expressions.add(parseRestBinding());
        if (type == Token.comma) raise(this.start, 'Comma is not permitted after the rest element');
        break;
      }
      expressions.add(parseMaybeAssign(ForInit.no, errors));
    }
    final innerEnd = lastTokEnd;
    final innerEndLoc = lastTokEndLoc;
    expect(Token.parenR);
    if (canBeArrow && !canInsertSemicolon && eat(Token.arrow)) {
      checkPatternErrors(errors, isAssign: false);
      checkYieldAwaitInDefaultParams();
      yieldPos = oldYieldPos;
      awaitPos = oldAwaitPos;
      return parseArrowExpression(start, startLoc, expressions, forInit, isAsync: false);
    }
    if (expressions.isEmpty || lastIsComma) unexpected(lastTokStart);
    if (spreadStart != null) unexpected(spreadStart);
    checkExpressionErrors(errors);
    if (oldYieldPos != 0) yieldPos = oldYieldPos;
    if (oldAwaitPos != 0) awaitPos = oldAwaitPos;
    if (expressions.length == 1) return expressions[0];
    return finishNodeAt(SequenceExpression(expressions), innerStart, innerStartLoc, innerEnd, innerEndLoc);
  }

  // `import` and `new`

  Node _parseExprImport({required bool forNew}) {
    final start = this.start;
    final startLoc = this.startLoc;
    if (this.containsEsc) raise(start, 'Escape sequence in keyword import');
    next();
    if (type == Token.parenL && !forNew) return _parseDynamicImport(start, startLoc);
    if (type != Token.dot) unexpected();
    final meta = finishNode(Identifier('import'), start, startLoc);
    next();
    final containsEsc = this.containsEsc;
    final property = parseIdent();
    if (property.name != 'meta') {
      raise(property.start, "The only valid meta property for import is 'import.meta'");
    }
    if (containsEsc) raise(start, "'import.meta' must not contain escaped characters");
    if (!inModule) raise(start, "Cannot use 'import.meta' outside a module");
    return finishNode(MetaProperty(meta, property), start, startLoc);
  }

  Node _parseDynamicImport(int start, Position? startLoc) {
    next();
    final source = parseMaybeAssign();
    Node? options;
    if (!eat(Token.parenR)) {
      if (ecmaVersion >= 16) {
        options = _parseImportOptions();
      } else {
        final errorPos = this.start;
        if (eat(Token.comma) && eat(Token.parenR)) raise(errorPos, 'Trailing comma is not allowed in import()');
        unexpected(errorPos);
      }
    }
    return finishNode(ImportExpression(source, options), start, startLoc);
  }

  Node? _parseImportOptions() {
    expect(Token.comma);
    if (afterTrailingComma(Token.parenR)) return null;
    final options = parseMaybeAssign();
    if (!eat(Token.parenR)) {
      expect(Token.comma);
      if (!afterTrailingComma(Token.parenR)) unexpected();
    }
    return options;
  }

  /// Parses `new` with its callee, whose calls belong to the arguments, or `new.target`.
  Node _parseNew() {
    final start = this.start;
    final startLoc = this.startLoc;
    if (this.containsEsc) raise(start, 'Escape sequence in keyword new');
    next();
    if (ecmaVersion >= 6 && type == Token.dot) {
      final meta = finishNode(Identifier('new'), start, startLoc);
      next();
      final containsEsc = this.containsEsc;
      final property = parseIdent();
      if (property.name != 'target') {
        raise(property.start, "The only valid meta property for new is 'new.target'");
      }
      if (containsEsc) raise(start, "'new.target' must not contain escaped characters");
      if (!allowNewDotTarget) {
        raise(start, "'new.target' can only be used in functions and class static block");
      }
      return finishNode(MetaProperty(meta, property), start, startLoc);
    }
    final calleeStart = this.start;
    final calleeStartLoc = this.startLoc;
    final atom = _parseExprAtom(null, ForInit.no, forNew: true);
    final callee = _parseSubscripts(atom, calleeStart, calleeStartLoc, ForInit.no, noCalls: true);
    if (callee is Super) raise(calleeStart, "Invalid use of 'super'");
    final arguments = eat(Token.parenL)
        ? _parseExprList(Token.parenR, allowTrailingComma: ecmaVersion >= 8, allowEmpty: false)
        : const <Node>[];
    return finishNode(NewExpression(callee, arguments), start, startLoc);
  }

  // Templates

  Node _parseTemplate({required bool isTagged}) {
    final start = this.start;
    final startLoc = this.startLoc;
    next();
    final expressions = <Node>[];
    final quasis = [_parseTemplateElement(isTagged: isTagged)];
    while (!quasis.last.tail) {
      if (type == Token.eof) raise(pos, 'Unterminated template literal');
      expect(Token.dollarBraceL);
      expressions.add(parseExpression());
      expect(Token.braceR);
      quasis.add(_parseTemplateElement(isTagged: isTagged));
    }
    next();
    return finishNode(TemplateLiteral(quasis, expressions), start, startLoc);
  }

  TemplateElement _parseTemplateElement({required bool isTagged}) {
    final start = this.start;
    final startLoc = this.startLoc;
    final isInvalid = type == Token.invalidTemplate;
    if (isInvalid && !isTagged) raise(start, 'Bad escape sequence in untagged template literal');
    final raw = (isInvalid ? value : input.substring(start, end)).replaceAll(_carriageReturn, '\n');
    final cooked = isInvalid ? null : value;
    next();
    return finishNode(TemplateElement(raw, cooked, type == Token.backQuote), start, startLoc);
  }
}
