// Object literals and patterns.

import 'ast.dart';
import 'classes.dart';
import 'expressions.dart';
import 'functions.dart';
import 'parser.dart';
import 'patterns.dart';
import 'subscripts.dart';
import 'tokenizer.dart';
import 'tokens.dart';

/// The name of a property or class element.
class PropertyKey {
  const PropertyKey(this.key, {required this.computed});

  final Node key;
  final bool computed;

  bool isNamed(String name) =>
      !computed &&
      switch (key) {
        Identifier(name: final text) || Literal(value: StringValue(value: final text)) => text == name,
        _ => false,
      };
}

class _Definitions {
  bool init = false;
  bool get = false;
  bool set = false;
}

/// What an object literal has defined so far. The names are used before ES2015, where no property may
/// be defined twice.
class _PropertyHash {
  bool proto = false;
  final names = <String, _Definitions>{};
}

extension Objects on Parser {
  /// Parses an object, which turns out to be a pattern if an assignment follows.
  Node parseObj({required bool isPattern, DestructuringErrors? errors}) {
    final start = this.start;
    final startLoc = this.startLoc;
    final propertyHash = _PropertyHash();
    final properties = <Node>[];
    next();
    while (!eat(Token.braceR)) {
      if (properties.isNotEmpty) {
        expect(Token.comma);
        if (ecmaVersion >= 5 && afterTrailingComma(Token.braceR)) break;
      }
      final property = _parseProperty(isPattern: isPattern, errors: errors);
      if (!isPattern && property is Property) _checkPropClash(property, propertyHash, errors);
      properties.add(property);
    }
    return finishNode(isPattern ? ObjectPattern(properties) : ObjectExpression(properties), start, startLoc);
  }

  void _checkPropClash(Property property, _PropertyHash propertyHash, DestructuringErrors? errors) {
    final Property(:key, :kind, :computed, :method, :shorthand) = property;
    if (ecmaVersion >= 6 && (computed || method || shorthand)) return;
    final name = switch (key) {
      Identifier(:final name) => name,
      Literal(value: StringValue(:final value)) => value,
      Literal(value: NumberValue(:final value)) => value.toString(),
      _ => null,
    };
    if (name == null) return;
    if (ecmaVersion >= 6) {
      if (name != '__proto__' || kind != 'init') return;
      if (propertyHash.proto) {
        if (errors == null) raise(key.start, 'Redefinition of __proto__ property');
        if (errors.doubleProto < 0) errors.doubleProto = key.start;
      }
      propertyHash.proto = true;
      return;
    }
    final other = propertyHash.names.putIfAbsent(name, _Definitions.new);
    final redefinition = switch (kind) {
      'init' => strict && other.init || other.get || other.set,
      'get' => other.init || other.get,
      _ => other.init || other.set,
    };
    if (redefinition) raise(key.start, 'Redefinition of property');
    switch (kind) {
      case 'init':
        other.init = true;
      case 'get':
        other.get = true;
      default:
        other.set = true;
    }
  }

  Node _parseProperty({required bool isPattern, DestructuringErrors? errors}) {
    final start = this.start;
    final startLoc = this.startLoc;
    if (ecmaVersion >= 9 && eat(Token.ellipsis)) {
      return _parseRestOrSpreadProperty(start, startLoc, isPattern: isPattern, errors: errors);
    }
    // The start of a shorthand value. An object that cannot become a pattern has none.
    final hasValueStart = isPattern || errors != null;
    var isGenerator = ecmaVersion >= 6 && !isPattern && eat(Token.star);
    final containsEsc = this.containsEsc;
    var name = parsePropertyName();
    var isAsync = false;
    if (!isPattern && !containsEsc && ecmaVersion >= 8 && !isGenerator && _isAsyncProp(name)) {
      isAsync = true;
      isGenerator = ecmaVersion >= 9 && eat(Token.star);
      name = parsePropertyName();
    }
    final property = _parsePropertyValue(
      name,
      hasValueStart ? start : 0,
      hasValueStart ? startLoc : null,
      errors,
      isPattern: isPattern,
      isGenerator: isGenerator,
      isAsync: isAsync,
      containsEsc: containsEsc,
    );
    return finishNode(property, start, startLoc);
  }

  Node _parseRestOrSpreadProperty(
    int start,
    Position? startLoc, {
    required bool isPattern,
    DestructuringErrors? errors,
  }) {
    if (isPattern) {
      final argument = parseIdent(liberal: false);
      if (type == Token.comma) raise(this.start, 'Comma is not permitted after the rest element');
      return finishNode(RestElement(argument), start, startLoc);
    }
    final argument = parseMaybeAssign(ForInit.no, errors);
    if (type == Token.comma && errors != null && errors.trailingComma < 0) errors.trailingComma = this.start;
    return finishNode(SpreadElement(argument), start, startLoc);
  }

  /// Whether the name just read is the modifier of the name that follows on the same line.
  bool _isAsyncProp(PropertyKey name) {
    final startsName = switch (type) {
      Token.name_ || Token.num || Token.string || Token.bracketL => true,
      Token.star => ecmaVersion >= 9,
      _ => type.keyword != null,
    };
    return switch (name) {
      PropertyKey(computed: false, key: Identifier(name: 'async')) => startsName && !hasLineBreakBeforeToken,
      _ => false,
    };
  }

  Property _parsePropertyValue(
    PropertyKey name,
    int start,
    Position? startLoc,
    DestructuringErrors? errors, {
    required bool isPattern,
    required bool isGenerator,
    required bool isAsync,
    required bool containsEsc,
  }) {
    final PropertyKey(:key, :computed) = name;
    final isSpecial = isGenerator || isAsync;
    if (isSpecial && type == Token.colon) unexpected();
    if (eat(Token.colon)) {
      final value = isPattern ? parseMaybeDefault(this.start, this.startLoc) : parseMaybeAssign(ForInit.no, errors);
      return Property('init', false, false, computed, key, value);
    }
    if (ecmaVersion >= 6 && type == Token.parenL) {
      if (isPattern) unexpected();
      final value = parseMethod(isGenerator: isGenerator, isAsync: isAsync);
      return Property('init', true, false, computed, key, value);
    }
    if (computed || key is! Identifier) unexpected();
    final isAccessor =
        !isPattern &&
        !containsEsc &&
        ecmaVersion >= 5 &&
        (key.name == 'get' || key.name == 'set') &&
        type != Token.comma &&
        type != Token.braceR &&
        type != Token.eq;
    if (isSpecial || !isAccessor && ecmaVersion < 6) unexpected();
    if (isAccessor) return _parseGetterSetter(key.name);
    checkUnreserved(key);
    if (key.name == 'await' && awaitIdentPos == 0) awaitIdentPos = start;
    Node value = key;
    if (isPattern) {
      value = parseMaybeDefault(start, startLoc, key);
    } else if (type == Token.eq && errors != null) {
      if (errors.shorthandAssign < 0) errors.shorthandAssign = this.start;
      value = parseMaybeDefault(start, startLoc, key);
    }
    return Property('init', false, true, false, key, value);
  }

  Property _parseGetterSetter(String kind) {
    final PropertyKey(:key, :computed) = parsePropertyName();
    final value = parseMethod(isGenerator: false, isAsync: false);
    checkAccessorParams(kind, value);
    return Property(kind, false, false, computed, key, value);
  }

  PropertyKey parsePropertyName() {
    if (ecmaVersion >= 6 && eat(Token.bracketL)) {
      final key = parseMaybeAssign();
      expect(Token.bracketR);
      return PropertyKey(key, computed: true);
    }
    final key = type == Token.num || type == Token.string ? parseLiteral() : parseIdent();
    return PropertyKey(key, computed: false);
  }
}
