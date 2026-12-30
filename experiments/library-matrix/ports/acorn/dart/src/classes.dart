// Class declarations and expressions, and private names.

import 'ast.dart';
import 'expressions.dart';
import 'functions.dart';
import 'objects.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'statements.dart';
import 'subscripts.dart';
import 'tokenizer.dart';
import 'tokens.dart';

bool _areAccessorPair(PrivateElement first, PrivateElement second) => switch (first) {
  PrivateElement.getter => second == PrivateElement.setter,
  PrivateElement.setter => second == PrivateElement.getter,
  PrivateElement.staticGetter => second == PrivateElement.staticSetter,
  PrivateElement.staticSetter => second == PrivateElement.staticGetter,
  PrivateElement.other => false,
};

extension Classes on Parser {
  ClassDeclaration parseClassDeclaration(int start, Position? startLoc, {required bool nullableId}) {
    next();
    final oldStrict = strict;
    strict = true;
    Identifier? id;
    if (type == Token.name_) {
      id = parseIdent(liberal: false);
      checkLValSimple(id, Binding.lexical);
    } else if (!nullableId) {
      unexpected();
    }
    final (superClass, body) = _parseClassTail(oldStrict);
    return finishNode(ClassDeclaration(id, superClass, body), start, startLoc);
  }

  ClassExpression parseClassExpression(int start, Position? startLoc) {
    next();
    final oldStrict = strict;
    strict = true;
    Identifier? id;
    if (type == Token.name_) {
      id = parseIdent(liberal: false);
      checkLValSimple(id, Binding.outside);
    }
    final (superClass, body) = _parseClassTail(oldStrict);
    return finishNode(ClassExpression(id, superClass, body), start, startLoc);
  }

  /// Parses a class after its name.
  (Node?, ClassBody) _parseClassTail(bool oldStrict) {
    final superClass = eat(Token.extends_) ? parseExprSubscripts(null, ForInit.no) : null;
    privateNameStack.add(PrivateNames());
    final start = this.start;
    final startLoc = this.startLoc;
    final members = <Node>[];
    var hadConstructor = false;
    expect(Token.braceL);
    while (type != Token.braceR) {
      if (eat(Token.semi)) continue;
      final element = _parseClassElement(constructorAllowsSuper: superClass != null);
      members.add(element);
      if (element case MethodDefinition(kind: 'constructor')) {
        if (hadConstructor) raise(element.start, 'Duplicate constructor in the same class');
        hadConstructor = true;
      } else {
        _declarePrivateName(element);
      }
    }
    strict = oldStrict;
    next();
    final body = finishNode(ClassBody(members), start, startLoc);
    _exitClassBody();
    return (superClass, body);
  }

  Node _parseClassElement({required bool constructorAllowsSuper}) {
    final start = this.start;
    final startLoc = this.startLoc;
    // A modifier that no name follows is the name itself.
    String? keyName;
    var isGenerator = false;
    var isAsync = false;
    var kind = 'method';
    var isStatic = false;
    if (eatContextual('static')) {
      if (ecmaVersion >= 13 && eat(Token.braceL)) return parseClassStaticBlock(start, startLoc);
      if (_isClassElementNameStart || type == Token.star) {
        isStatic = true;
      } else {
        keyName = 'static';
      }
    }
    if (keyName == null && ecmaVersion >= 8 && eatContextual('async')) {
      if ((_isClassElementNameStart || type == Token.star) && !canInsertSemicolon) {
        isAsync = true;
      } else {
        keyName = 'async';
      }
    }
    if (keyName == null && (ecmaVersion >= 9 || !isAsync) && eat(Token.star)) isGenerator = true;
    if (keyName == null && !isAsync && !isGenerator) {
      final lastValue = value;
      if (eatContextual('get') || eatContextual('set')) {
        if (_isClassElementNameStart) {
          kind = lastValue;
        } else {
          keyName = lastValue;
        }
      }
    }
    final key = keyName == null
        ? _parseClassElementName()
        // The name is the token just read.
        : PropertyKey(finishNode(Identifier(keyName), lastTokStart, lastTokStartLoc), computed: false);
    if (ecmaVersion < 13 || type == Token.parenL || kind != 'method' || isGenerator || isAsync) {
      return _parseClassMethod(
        start,
        startLoc,
        key,
        kind,
        isStatic: isStatic,
        isGenerator: isGenerator,
        isAsync: isAsync,
        constructorAllowsSuper: constructorAllowsSuper,
      );
    }
    return _parseClassField(start, startLoc, key, isStatic: isStatic);
  }

  bool get _isClassElementNameStart =>
      type == Token.name_ ||
      type == Token.privateId ||
      type == Token.num ||
      type == Token.string ||
      type == Token.bracketL ||
      type.keyword != null;

  PropertyKey _parseClassElementName() {
    if (type != Token.privateId) return parsePropertyName();
    if (value == 'constructor') raise(start, "Classes can't have an element named '#constructor'");
    return PropertyKey(parsePrivateIdent(), computed: false);
  }

  Node _parseClassMethod(
    int start,
    Position? startLoc,
    PropertyKey name,
    String kind, {
    required bool isStatic,
    required bool isGenerator,
    required bool isAsync,
    required bool constructorAllowsSuper,
  }) {
    final key = name.key;
    final isConstructor = !isStatic && name.isNamed('constructor');
    if (isConstructor) {
      if (kind != 'method') raise(key.start, "Constructor can't have get/set modifier");
      if (isGenerator) raise(key.start, "Constructor can't be a generator");
      if (isAsync) raise(key.start, "Constructor can't be an async method");
    } else if (isStatic && name.isNamed('prototype')) {
      raise(key.start, 'Classes may not have a static property named prototype');
    }
    final value = parseMethod(
      isGenerator: isGenerator,
      isAsync: isAsync,
      allowDirectSuper: isConstructor && constructorAllowsSuper,
    );
    checkAccessorParams(kind, value);
    final method = MethodDefinition(isConstructor ? 'constructor' : kind, isStatic, name.computed, key, value);
    return finishNode(method, start, startLoc);
  }

  /// Checks the parameters of a getter or setter.
  void checkAccessorParams(String kind, FunctionExpression value) {
    final params = value.params;
    if (kind == 'get' && params.isNotEmpty) raise(value.start, 'getter should have no params');
    if (kind == 'set') {
      if (params.length != 1) raise(value.start, 'setter should have exactly one param');
      if (params[0] is RestElement) raise(params[0].start, 'Setter cannot use rest params');
    }
  }

  Node _parseClassField(int start, Position? startLoc, PropertyKey name, {required bool isStatic}) {
    if (name.isNamed('constructor')) raise(name.key.start, "Classes can't have a field named 'constructor'");
    if (isStatic && name.isNamed('prototype')) {
      raise(name.key.start, "Classes can't have a static field named 'prototype'");
    }
    Node? value;
    if (eat(Token.eq)) {
      enterScope(scopeClassFieldInit | scopeSuper);
      value = parseMaybeAssign();
      exitScope();
    }
    semicolon();
    return finishNode(PropertyDefinition(isStatic, name.computed, name.key, value), start, startLoc);
  }

  // Private names

  void _declarePrivateName(Node element) {
    final (key, kind) = switch (element) {
      MethodDefinition(:final key, kind: 'get', :final isStatic) => (
        key,
        isStatic ? PrivateElement.staticGetter : PrivateElement.getter,
      ),
      MethodDefinition(:final key, kind: 'set', :final isStatic) => (
        key,
        isStatic ? PrivateElement.staticSetter : PrivateElement.setter,
      ),
      MethodDefinition(:final key) || PropertyDefinition(:final key) => (key, PrivateElement.other),
      _ => (null, PrivateElement.other),
    };
    if (key is! PrivateIdentifier) return;
    final declared = privateNameStack.last.declared;
    final current = declared[key.name];
    if (current == null) {
      declared[key.name] = kind;
    } else if (_areAccessorPair(current, kind)) {
      declared[key.name] = PrivateElement.other;
    } else {
      raise(key.start, "Identifier '#${key.name}' has already been declared");
    }
  }

  Never _raiseUndeclared(PrivateIdentifier id) =>
      raise(id.start, "Private field '#${id.name}' must be declared in an enclosing class");

  /// Passes the names this class did not declare on to the class around it.
  void _exitClassBody() {
    final names = privateNameStack.removeLast();
    for (final id in names.used) {
      if (names.declared.containsKey(id.name)) continue;
      if (privateNameStack.isEmpty) _raiseUndeclared(id);
      privateNameStack.last.used.add(id);
    }
  }

  PrivateIdentifier parsePrivateIdent() {
    final start = this.start;
    final startLoc = this.startLoc;
    if (type != Token.privateId) unexpected();
    final name = value;
    next();
    final id = finishNode(PrivateIdentifier(name), start, startLoc);
    if (privateNameStack.isEmpty) _raiseUndeclared(id);
    privateNameStack.last.used.add(id);
    return id;
  }
}
