import 'errors.dart';
import 'schema.dart';

/// A parsed content expression.
sealed class Expression {}

final class Choice extends Expression {
  final List<Expression> options;

  Choice(this.options);
}

final class Sequence extends Expression {
  final List<Expression> parts;

  Sequence(this.parts);
}

final class Plus extends Expression {
  final Expression inner;

  Plus(this.inner);
}

final class Star extends Expression {
  final Expression inner;

  Star(this.inner);
}

final class Optional extends Expression {
  final Expression inner;

  Optional(this.inner);
}

final class Range extends Expression {
  final int min;

  /// Null for an open range.
  final int? max;
  final Expression inner;

  Range(this.min, this.max, this.inner);
}

final class Name extends Expression {
  final NodeType type;

  Name(this.type);
}

final class TokenStream {
  static final _token = RegExp(r'\w+|[^\w\s]');

  final String source;
  final Map<String, NodeType> nodeTypes;
  final List<String> _tokens;
  int _pos = 0;

  /// Whether the names so far are inline nodes.
  bool? inline;

  TokenStream(this.source, this.nodeTypes)
    : _tokens = [for (final match in _token.allMatches(source)) match[0]!];

  String? get next => _pos < _tokens.length ? _tokens[_pos] : null;

  void advance() => _pos++;

  bool eat(String token) {
    final found = next == token;
    if (found) _pos++;
    return found;
  }

  Never fail(String message) =>
      throw ProseMirrorException("$message (in content expression '$source')");
}

Expression parseExpression(TokenStream stream) {
  final options = <Expression>[];
  do {
    options.add(_parseSequence(stream));
  } while (stream.eat('|'));
  return options.length == 1 ? options.first : Choice(options);
}

Expression _parseSequence(TokenStream stream) {
  final parts = <Expression>[];
  do {
    parts.add(_parseSubscript(stream));
  } while (stream.next != null && stream.next != ')' && stream.next != '|');
  return parts.length == 1 ? parts.first : Sequence(parts);
}

Expression _parseSubscript(TokenStream stream) {
  var expression = _parseAtom(stream);
  while (true) {
    if (stream.eat('+')) {
      expression = Plus(expression);
    } else if (stream.eat('*')) {
      expression = Star(expression);
    } else if (stream.eat('?')) {
      expression = Optional(expression);
    } else if (stream.eat('{')) {
      expression = _parseRange(stream, expression);
    } else {
      return expression;
    }
  }
}

final _notDigit = RegExp(r'\D');
final _notWord = RegExp(r'\W');

int _parseNumber(TokenStream stream) {
  final token = stream.next;
  if (token == null || token.contains(_notDigit)) {
    stream.fail("Expected number, got '$token'");
  }
  stream.advance();
  return int.parse(token);
}

Expression _parseRange(TokenStream stream, Expression inner) {
  final min = _parseNumber(stream);
  int? max = min;
  if (stream.eat(',')) max = stream.next != '}' ? _parseNumber(stream) : null;
  if (!stream.eat('}')) stream.fail('Unclosed braced range');
  return Range(min, max, inner);
}

List<NodeType> _resolveName(TokenStream stream, String name) {
  final type = stream.nodeTypes[name];
  if (type != null) return [type];
  final types = stream.nodeTypes.values
      .where((type) => type.isInGroup(name))
      .toList();
  if (types.isEmpty) stream.fail("No node type or group '$name' found");
  return types;
}

Expression _parseAtom(TokenStream stream) {
  if (stream.eat('(')) {
    final expression = parseExpression(stream);
    if (!stream.eat(')')) stream.fail('Missing closing paren');
    return expression;
  }
  final name = stream.next;
  if (name == null || name.contains(_notWord)) {
    stream.fail("Unexpected token '$name'");
  }
  final options = <Expression>[];
  for (final type in _resolveName(stream, name)) {
    if ((stream.inline ??= type.isInline) != type.isInline) {
      stream.fail('Mixing inline and block content');
    }
    options.add(Name(type));
  }
  stream.advance();
  return options.length == 1 ? options.first : Choice(options);
}
