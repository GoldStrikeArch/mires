// The parser state and the helpers every part of the grammar shares. The grammar itself is a set of
// extensions, one library per concern.

import 'ast.dart';
import 'chars.dart';
import 'contexts.dart';
import 'reserved_words.dart';
import 'scopes.dart';
import 'statements.dart';
import 'tokenizer.dart';
import 'tokens.dart';

class Options {
  const Options({
    required this.ecmaVersion,
    required this.inModule,
    required this.locations,
    required this.ranges,
    required this.comments,
  });

  /// The edition: 3, 5, 6 for ES2015 and so on.
  final int ecmaVersion;
  final bool inModule;
  final bool locations;
  final bool ranges;
  final bool comments;
}

class Comment {
  const Comment(this.text, this.start, this.end, this.loc, this.range, {required this.isBlock});

  final bool isBlock;
  final String text;
  final int start;
  final int end;
  final SourceLocation? loc;
  final SourceRange? range;
}

class SourceSyntaxError implements Exception {
  const SourceSyntaxError(this.message, this.pos, this.loc, this.raisedAt);

  final String message;
  final int pos;
  final Position loc;

  /// How far the tokenizer had read.
  final int raisedAt;
}

enum LabelKind { loop, switch_ }

class Label {
  Label(this.name, this.kind, [this.statementStart = -1]);

  /// Null for the label a loop or switch statement sets itself.
  final String? name;
  LabelKind? kind;
  int statementStart;
}

/// Positions of what is valid in a pattern or in an expression but not in both, or -1.
class DestructuringErrors {
  int shorthandAssign = -1;
  int trailingComma = -1;
  int parenthesizedAssign = -1;
  int parenthesizedBind = -1;
  int doubleProto = -1;

  bool get hasExpressionErrors => shorthandAssign >= 0 || doubleProto >= 0;
}

/// Whether `in` ends the expression, as in the head of a `for` loop.
enum ForInit { no, yes, await_ }

final _whitespace = RegExp(r'(?:[\n\r\u2028\u2029]\s*(:?-->.*)?|\s|\/\/.*|<!--.*|\/\*[^]*?\*\/)*');
final _moduleWhitespace = RegExp(r'(?:\s|\/\/.*|\/\*[^]*?\*\/)*');
final _stringLiteral = RegExp(r'''(?:'((?:\\[^]|[^'\\])*?)'|"((?:\\[^]|[^"\\])*?)")''');

class Parser {
  Parser(this.options, this.input)
    : ecmaVersion = options.ecmaVersion,
      inModule = options.inModule,
      keywords = Token.keywords(options.ecmaVersion, inModule: options.inModule),
      reservedWords = ReservedWords(options.ecmaVersion, inModule: options.inModule),
      _skipWhitespace = options.inModule ? _moduleWhitespace : _whitespace {
    startLoc = endLoc = curPosition();
    strict = inModule || strictDirective(0);
    if (ecmaVersion >= 14 && input.startsWith('#!')) skipLineComment(2);
    enterScope(scopeTop);
  }

  final Options options;
  final String input;
  final int ecmaVersion;
  final bool inModule;
  final Set<String> keywords;
  final ReservedWords reservedWords;
  final RegExp _skipWhitespace;

  int pos = 0;
  int curLine = 1;
  int lineStart = 0;

  /// Whether the last word had an escape in it.
  bool containsEsc = false;

  // The current token. `value` is the text of a word, operator, string or template element, and
  // `literal` the value of a number, string or regular expression.
  Token type = Token.eof;
  String value = '';
  LiteralValue literal = const NullValue();
  int start = 0;
  int end = 0;
  Position? startLoc;
  Position? endLoc;

  // The previous token.
  int lastTokStart = 0;
  int lastTokEnd = 0;
  Position? lastTokStartLoc;
  Position? lastTokEndLoc;

  /// Tells a regular expression from a division, and a block from an object.
  final context = [TokContext.braceStat];
  bool exprAllowed = true;
  bool inTemplateElement = false;

  bool strict = false;

  /// Where a parenthesis or a name could start an arrow function.
  int potentialArrowAt = -1;
  bool potentialArrowInForAwait = false;
  int statementStart = -1;

  // Where `yield`, `await` and the identifier `await` were seen, or 0, for the functions they turn
  // out to be parameters of.
  int yieldPos = 0;
  int awaitPos = 0;
  int awaitIdentPos = 0;

  List<Label> labels = [];

  /// Exported names without a declaration so far, with their positions.
  final undefinedExports = <String, int>{};
  final scopeStack = <Scope>[];
  final privateNameStack = <PrivateNames>[];
  final comments = <Comment>[];

  Program parse() {
    final start = this.start;
    final startLoc = this.startLoc;
    nextToken();
    return parseTopLevel(start, startLoc);
  }

  // Characters

  int codeAt(int index) => index < input.length ? input.codeUnitAt(index) : endOfInput;

  int fullCodeAt(int index) {
    final code = codeAt(index);
    if (code <= 0xd7ff || code >= 0xdc00) return code;
    final next = codeAt(index + 1);
    return next <= 0xdbff || next >= 0xe000 ? code : (code << 10) + next - 0x35fdc00;
  }

  /// The end of the white space and comments at [index], for looking ahead.
  int skipSpaceFrom(int index) => _skipWhitespace.matchAsPrefix(input, index)!.end;

  bool hasLineBreak(int from, int to) => lineBreak.hasMatch(input.substring(from, to));

  // Nodes

  Position? curPosition() => options.locations ? Position(curLine, pos - lineStart) : null;

  T finishNode<T extends Node>(T node, int start, Position? startLoc) =>
      finishNodeAt(node, start, startLoc, lastTokEnd, lastTokEndLoc);

  T finishNodeAt<T extends Node>(T node, int start, Position? startLoc, int end, Position? endLoc) {
    node.start = start;
    node.end = end;
    if (startLoc != null && endLoc != null) node.loc = SourceLocation(startLoc, endLoc);
    if (options.ranges) node.range = SourceRange(start, end);
    return node;
  }

  // Errors

  Never raise(int pos, String message) {
    final loc = lineInfo(input, pos);
    throw SourceSyntaxError('$message (${loc.line}:${loc.column})', pos, loc, this.pos);
  }

  Never unexpected([int? pos]) => raise(pos ?? start, 'Unexpected token');

  // Tokens

  bool eat(Token type) {
    if (this.type != type) return false;
    next();
    return true;
  }

  void expect(Token type) {
    if (!eat(type)) unexpected();
  }

  bool isContextual(String name) => type == Token.name_ && value == name && !containsEsc;

  bool eatContextual(String name) {
    if (!isContextual(name)) return false;
    next();
    return true;
  }

  void expectContextual(String name) {
    if (!eatContextual(name)) unexpected();
  }

  bool get hasLineBreakBeforeToken => hasLineBreak(lastTokEnd, start);

  bool get canInsertSemicolon => type == Token.eof || type == Token.braceR || hasLineBreakBeforeToken;

  void semicolon() {
    if (!eat(Token.semi) && !canInsertSemicolon) unexpected();
  }

  /// Whether a list ends after a trailing comma; also eats the closing token.
  bool afterTrailingComma(Token close) => eat(close);

  // Destructuring errors

  void checkPatternErrors(DestructuringErrors errors, {required bool isAssign}) {
    if (errors.trailingComma > -1) raise(errors.trailingComma, 'Comma is not permitted after the rest element');
    final parens = isAssign ? errors.parenthesizedAssign : errors.parenthesizedBind;
    if (parens > -1) raise(parens, isAssign ? 'Assigning to rvalue' : 'Parenthesized pattern');
  }

  void checkExpressionErrors(DestructuringErrors errors) {
    if (errors.shorthandAssign >= 0) {
      raise(errors.shorthandAssign, 'Shorthand property assignments are valid only in destructuring patterns');
    }
    if (errors.doubleProto >= 0) raise(errors.doubleProto, 'Redefinition of __proto__ property');
  }

  void checkYieldAwaitInDefaultParams() {
    if (yieldPos != 0 && (awaitPos == 0 || yieldPos < awaitPos)) {
      raise(yieldPos, 'Yield expression cannot be a default value');
    }
    if (awaitPos != 0) raise(awaitPos, 'Await expression cannot be a default value');
  }

  // Directives

  /// Whether a `"use strict"` directive is in the prologue at [from].
  bool strictDirective(int from) {
    if (ecmaVersion < 5) return false;
    var start = from;
    while (true) {
      start = skipSpaceFrom(start);
      final match = _stringLiteral.matchAsPrefix(input, start);
      if (match == null) return false;
      if (input.substring(start + 1, match.end - 1) == 'use strict') return _endsDirective(match.end);
      start = skipSpaceFrom(match.end);
      if (input.startsWith(';', start)) start++;
    }
  }

  /// Whether the text after a directive's string cannot continue the expression.
  bool _endsDirective(int stringEnd) {
    final end = skipSpaceFrom(stringEnd);
    if (end == input.length) return true;
    final next = input[end];
    return switch (next) {
      ';' || '}' => true,
      '(' || '`' || '.' || '[' || '/' || '*' || '%' || '<' || '>' || '=' || ',' || '?' || '^' || '&' => false,
      '+' || '-' => input.startsWith(next, end + 1) && hasLineBreak(stringEnd, end),
      '!' => !input.startsWith('=', end + 1) && hasLineBreak(stringEnd, end),
      'i' => !_isKeywordOperatorAt(end) && hasLineBreak(stringEnd, end),
      _ => hasLineBreak(stringEnd, end),
    };
  }

  /// Whether `in` or `instanceof` is at [pos].
  bool _isKeywordOperatorAt(int pos) {
    var end = pos + 1;
    while (end < input.length && end < pos + 11) {
      final code = fullCodeAt(end);
      if (!isIdentifierChar(code)) break;
      end += unitsOf(code);
    }
    if (input.startsWith(r'\', end)) return false;
    return end == pos + 2 && input.startsWith('in', pos) || end == pos + 10 && input.startsWith('instanceof', pos);
  }
}
