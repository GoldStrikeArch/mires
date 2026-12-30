// Variable declarations, and the `for` statements that may start with one.

import 'ast.dart';
import 'char_codes.dart';
import 'chars.dart';
import 'expressions.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'statements.dart';
import 'subscripts.dart';
import 'tokenizer.dart';
import 'tokens.dart';

bool _isWordPart(int code) => isIdentifierChar(code) || code == $backslash;

bool _isUsing(String kind) => kind == 'using' || kind == 'await using';

extension Declarations on Parser {
  // Looking ahead

  /// The end of the identifier-like word at [start].
  int _wordEnd(int start) {
    var end = start;
    int code;
    do {
      end += unitsOf(fullCodeAt(end));
      code = fullCodeAt(end);
    } while (isIdentifierChar(code));
    return end;
  }

  /// Whether `let` starts a declaration. [isBody] is set in single-statement positions, where only
  /// `let [` is certainly not an identifier.
  bool isLet({bool isBody = false}) {
    if (ecmaVersion < 6 || !isContextual('let')) return false;
    final next = skipSpaceFrom(pos);
    final code = fullCodeAt(next);
    if (code == $openBracket || code == $backslash) return true;
    if (isBody) return false;
    if (code == $openBrace) return true;
    if (!isIdentifierStart(code)) return false;
    final end = _wordEnd(next);
    if (codeAt(end) == $backslash) return true;
    final word = input.substring(next, end);
    return word != 'in' && word != 'instanceof';
  }

  /// Whether `async` is followed by `function` on the same line.
  bool get isAsyncFunction {
    if (ecmaVersion < 8 || !isContextual('async')) return false;
    final next = skipSpaceFrom(pos);
    return !hasLineBreak(pos, next) && input.startsWith('function', next) && !_isWordPart(fullCodeAt(next + 8));
  }

  bool _isUsingKeyword({required bool isAwaitUsing, required bool isFor}) {
    if (ecmaVersion < 17 || !isContextual(isAwaitUsing ? 'await' : 'using')) return false;
    var next = skipSpaceFrom(pos);
    if (hasLineBreak(pos, next)) return false;
    if (isAwaitUsing) {
      final usingEnd = next + 5;
      if (!input.startsWith('using', next) || usingEnd == input.length || _isWordPart(fullCodeAt(usingEnd))) {
        return false;
      }
      next = skipSpaceFrom(usingEnd);
      if (hasLineBreak(usingEnd, next)) return false;
    }
    final code = fullCodeAt(next);
    if (!isIdentifierStart(code) && code != $backslash) return false;
    final end = _wordEnd(next);
    if (codeAt(end) == $backslash) return true;
    final word = input.substring(next, end);
    if (isFor && !isAwaitUsing && word == 'of') {
      final afterOf = skipSpaceFrom(end);
      final following = codeAt(afterOf + 1);
      return codeAt(afterOf) == $equal && following != $equal && following != $greaterThan;
    }
    return word != 'in' && word != 'instanceof';
  }

  /// The kind of the `using` or `await using` declaration that starts here, if one does.
  String? usingKind({required bool isFor}) {
    if (_isUsingKeyword(isAwaitUsing: false, isFor: isFor)) return 'using';
    if (_isUsingKeyword(isAwaitUsing: true, isFor: isFor)) return 'await using';
    return null;
  }

  bool get _isOf => ecmaVersion >= 6 && isContextual('of');

  // Declarations

  Node parseVarStatement(int start, Position? startLoc, String kind, {required bool isBody}) {
    if (isBody && kind != 'var') unexpected();
    next();
    final declarations = parseVar(kind, isFor: false);
    semicolon();
    return finishNode(VariableDeclaration(kind, declarations), start, startLoc);
  }

  /// Parses the declarators after the keyword.
  List<VariableDeclarator> parseVar(String kind, {required bool isFor}) {
    final declarations = <VariableDeclarator>[];
    do {
      final start = this.start;
      final startLoc = this.startLoc;
      final id = _isUsing(kind) ? parseIdent(liberal: false) : parseBindingAtom();
      checkLValPattern(id, kind == 'var' ? Binding.var_ : Binding.lexical);
      Node? init;
      if (eat(Token.eq)) {
        init = parseMaybeAssign(isFor ? ForInit.yes : ForInit.no);
      } else if (id is! Identifier || kind != 'var' && kind != 'let') {
        if (!(isFor && (type == Token.in_ || _isOf))) {
          raise(
            lastTokEnd,
            id is Identifier
                ? 'Missing initializer in $kind declaration'
                : 'Complex binding patterns require an initialization value',
          );
        }
      }
      declarations.add(finishNode(VariableDeclarator(id, init), start, startLoc));
    } while (eat(Token.comma));
    return declarations;
  }

  // Loops

  /// Tells apart `for (init; test; update)`, `for (left in right)` and `for (left of right)`.
  Node parseForStatement(int start, Position? startLoc) {
    next();
    final awaitAt = ecmaVersion >= 9 && canAwait && eatContextual('await') ? lastTokStart : -1;
    labels.add(Label(null, LabelKind.loop));
    enterScope(0);
    expect(Token.parenL);
    if (type == Token.semi) {
      if (awaitAt > -1) unexpected(awaitAt);
      return _parseFor(start, startLoc, null);
    }
    final initStart = this.start;
    final initStartLoc = this.startLoc;
    final startsLet = isLet();
    if (type == Token.var_ || type == Token.const_ || startsLet) {
      final kind = startsLet ? 'let' : value;
      next();
      return _parseForAfterDeclaration(start, startLoc, initStart, initStartLoc, kind, awaitAt);
    }
    final startsWithLet = isContextual('let');
    if (usingKind(isFor: true) case final kind?) {
      next();
      if (kind == 'await using') {
        if (!canAwait) raise(this.start, 'Await using cannot appear outside of async function');
        next();
      }
      return _parseForAfterDeclaration(start, startLoc, initStart, initStartLoc, kind, awaitAt);
    }
    final containsEsc = this.containsEsc;
    final errors = DestructuringErrors();
    final init = awaitAt > -1 ? parseExprSubscripts(errors, ForInit.await_) : parseExpression(ForInit.yes, errors);
    final isForOf = type != Token.in_ && _isOf;
    if (type == Token.in_ || isForOf) {
      if (awaitAt > -1) {
        if (type == Token.in_) unexpected(awaitAt);
      } else if (isForOf && ecmaVersion >= 8) {
        // `for (async of` could start an arrow function.
        if (init.start == initStart && !containsEsc && init is Identifier && init.name == 'async') unexpected();
      }
      if (startsWithLet && isForOf) {
        raise(init.start, "The left-hand side of a for-of loop may not start with 'let'.");
      }
      final left = toAssignable(init, isBinding: false, errors: errors);
      checkLValPattern(left);
      return _parseForIn(start, startLoc, left, isAwait: awaitAt > -1);
    }
    checkExpressionErrors(errors);
    if (awaitAt > -1) unexpected(awaitAt);
    return _parseFor(start, startLoc, init);
  }

  Node _parseForAfterDeclaration(
    int start,
    Position? startLoc,
    int initStart,
    Position? initStartLoc,
    String kind,
    int awaitAt,
  ) {
    final declarations = parseVar(kind, isFor: true);
    final init = finishNode(VariableDeclaration(kind, declarations), initStart, initStartLoc);
    if ((type == Token.in_ || _isOf) && declarations.length == 1) {
      if (type == Token.in_) {
        if (_isUsing(kind) && declarations[0].init == null) {
          raise(this.start, 'Using declaration is not allowed in for-in loops');
        }
        if (awaitAt > -1) unexpected(awaitAt);
      }
      return _parseForIn(start, startLoc, init, isAwait: awaitAt > -1);
    }
    if (awaitAt > -1) unexpected(awaitAt);
    return _parseFor(start, startLoc, init);
  }

  Node _parseFor(int start, Position? startLoc, Node? init) {
    expect(Token.semi);
    final test = type == Token.semi ? null : parseExpression();
    expect(Token.semi);
    final update = type == Token.parenR ? null : parseExpression();
    expect(Token.parenR);
    final body = _parseLoopBody();
    return finishNode(ForStatement(init, test, update, body), start, startLoc);
  }

  Node _parseLoopBody() {
    final body = parseStatement(StatementContext.other);
    exitScope();
    labels.removeLast();
    return body;
  }

  Node _parseForIn(int start, Position? startLoc, Node init, {required bool isAwait}) {
    final isForIn = type == Token.in_;
    next();
    if (init case VariableDeclaration(:final kind, declarations: [VariableDeclarator(:final id, init: Node()), ...])) {
      // ES2017 allows `for (var name = value in object)` in sloppy mode.
      final allowed = isForIn && ecmaVersion >= 8 && !strict && kind == 'var' && id is Identifier;
      if (!allowed) {
        raise(init.start, '${isForIn ? 'for-in' : 'for-of'} loop variable declaration may not have an initializer');
      }
    }
    final right = isForIn ? parseExpression() : parseMaybeAssign();
    expect(Token.parenR);
    final body = _parseLoopBody();
    return finishNode(
      isForIn ? ForInStatement(init, right, body) : ForOfStatement(isAwait, init, right, body),
      start,
      startLoc,
    );
  }
}
