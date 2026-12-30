// Patterns: parsing them, converting expressions to them and checking what they assign to.

import 'ast.dart';
import 'expressions.dart';
import 'objects.dart';
import 'parser.dart';
import 'scopes.dart';
import 'tokenizer.dart';
import 'tokens.dart';

T _withSpanOf<T extends Node>(Node source, T node) => node
  ..start = source.start
  ..end = source.end
  ..loc = source.loc
  ..range = source.range;

extension Patterns on Parser {
  // Conversion

  /// Turns an expression into the pattern it spells. [isBinding] rules out member expressions.
  Node toAssignable(Node node, {required bool isBinding, DestructuringErrors? errors}) {
    if (ecmaVersion < 6) {
      if (errors != null) checkPatternErrors(errors, isAssign: true);
      return node;
    }
    switch (node) {
      case Identifier(:final name):
        if (inAsync && name == 'await') {
          raise(node.start, "Cannot use 'await' as identifier inside an async function");
        }
        return node;
      case ObjectPattern() || ArrayPattern() || AssignmentPattern() || RestElement():
        return node;
      case ObjectExpression(:final properties):
        if (errors != null) checkPatternErrors(errors, isAssign: true);
        return _withSpanOf(
          node,
          ObjectPattern([for (final it in properties) _toAssignableProperty(it, isBinding: isBinding)]),
        );
      case Property(:final kind, :final key, :final value):
        if (kind != 'init') raise(key.start, "Object pattern can't contain getter or setter");
        return node..value = toAssignable(value, isBinding: isBinding);
      case ArrayExpression(:final elements):
        if (errors != null) checkPatternErrors(errors, isAssign: true);
        return _withSpanOf(node, ArrayPattern(toAssignableList(elements, isBinding: isBinding)));
      case SpreadElement():
        final argument = toAssignable(node.argument, isBinding: isBinding);
        if (argument is AssignmentPattern) raise(argument.start, 'Rest elements cannot have a default value');
        return _withSpanOf(node, RestElement(argument));
      case AssignmentExpression(:final operator, :final left, :final right):
        if (operator != '=') raise(left.end, "Only '=' operator can be used for specifying default value.");
        return _withSpanOf(node, AssignmentPattern(toAssignable(left, isBinding: isBinding), right));
      case ChainExpression():
        raise(node.start, 'Optional chaining cannot appear in left-hand side');
      case MemberExpression() when !isBinding:
        return node;
      default:
        raise(node.start, 'Assigning to rvalue');
    }
  }

  Node _toAssignableProperty(Node node, {required bool isBinding}) {
    final property = toAssignable(node, isBinding: isBinding);
    if (property case RestElement(argument: ArrayPattern(:final start) || ObjectPattern(:final start))) {
      unexpected(start);
    }
    return property;
  }

  /// Converts the elements of an array or the parameters of an arrow function.
  List<Node?> toAssignableList(List<Node?> expressions, {required bool isBinding}) {
    final patterns = [for (final node in expressions) node == null ? null : toAssignable(node, isBinding: isBinding)];
    _checkLastBinding(patterns, isBinding: isBinding);
    return patterns;
  }

  List<Node> toAssignableParams(List<Node?> expressions) {
    final params = [
      for (final node in expressions)
        if (node != null) toAssignable(node, isBinding: true),
    ];
    _checkLastBinding(params, isBinding: true);
    return params;
  }

  /// ES2015 allows only a name after the dots of a rest binding.
  void _checkLastBinding(List<Node?> patterns, {required bool isBinding}) {
    if (ecmaVersion == 6 && isBinding) {
      if (patterns case [..., RestElement(:final argument)] when argument is! Identifier) unexpected(argument.start);
    }
  }

  // Parsing

  Node parseSpread(DestructuringErrors? errors) {
    final start = this.start;
    final startLoc = this.startLoc;
    next();
    return finishNode(SpreadElement(parseMaybeAssign(ForInit.no, errors)), start, startLoc);
  }

  Node parseRestBinding() {
    final start = this.start;
    final startLoc = this.startLoc;
    next();
    if (ecmaVersion == 6 && type != Token.name_) unexpected();
    return finishNode(RestElement(parseBindingAtom()), start, startLoc);
  }

  Node parseBindingAtom() {
    if (ecmaVersion >= 6 && type == Token.bracketL) {
      final start = this.start;
      final startLoc = this.startLoc;
      next();
      final elements = <Node?>[];
      parseBindingList(elements, Token.bracketR, allowEmpty: true, allowTrailingComma: true);
      return finishNode(ArrayPattern(elements), start, startLoc);
    }
    if (ecmaVersion >= 6 && type == Token.braceL) return parseObj(isPattern: true);
    return parseIdent(liberal: false);
  }

  /// Adds the bindings before [close] to [elements]. Only array patterns allow empty ones.
  void parseBindingList(
    List<Node?> elements,
    Token close, {
    required bool allowEmpty,
    required bool allowTrailingComma,
  }) {
    while (!eat(close)) {
      if (elements.isNotEmpty) expect(Token.comma);
      if (allowEmpty && type == Token.comma) {
        elements.add(null);
      } else if (allowTrailingComma && afterTrailingComma(close)) {
        break;
      } else if (type == Token.ellipsis) {
        elements.add(parseRestBinding());
        if (type == Token.comma) raise(start, 'Comma is not permitted after the rest element');
        expect(close);
        break;
      } else {
        elements.add(parseMaybeDefault(start, startLoc));
      }
    }
  }

  /// Parses a binding with its default value, if it has one. [left] is the binding if it is already
  /// read.
  Node parseMaybeDefault(int start, Position? startLoc, [Node? left]) {
    final target = left ?? parseBindingAtom();
    if (ecmaVersion < 6 || !eat(Token.eq)) return target;
    return finishNode(AssignmentPattern(target, parseMaybeAssign()), start, startLoc);
  }

  // Checks

  /// Checks one target of a binding, or of an assignment if [binding] is null. [names] holds the
  /// names of a parameter list so far, if duplicates are an error.
  void checkLValSimple(Node node, [Binding? binding, Set<String>? names]) {
    switch (node) {
      case Identifier(:final name):
        if (strict && reservedWords.forbidsStrictBinding(name)) {
          raise(node.start, '${binding != null ? 'Binding' : 'Assigning to'} $name in strict mode');
        }
        if (binding == null) return;
        if (binding == Binding.lexical && name == 'let') {
          raise(node.start, 'let is disallowed as a lexically bound name');
        }
        if (names != null && !names.add(name)) raise(node.start, 'Argument name clash');
        declareName(name, binding, node.start);
      case ChainExpression():
        raise(node.start, 'Optional chaining cannot appear in left-hand side');
      case MemberExpression():
        if (binding != null) raise(node.start, 'Binding member expression');
      default:
        raise(node.start, binding != null ? 'Binding rvalue' : 'Assigning to rvalue');
    }
  }

  void checkLValPattern(Node node, [Binding? binding, Set<String>? names]) {
    switch (node) {
      case ObjectPattern(:final properties):
        for (final property in properties) {
          checkLValInnerPattern(property, binding, names);
        }
      case ArrayPattern(:final elements):
        for (final element in elements.nonNulls) {
          checkLValInnerPattern(element, binding, names);
        }
      default:
        checkLValSimple(node, binding, names);
    }
  }

  void checkLValInnerPattern(Node node, Binding? binding, Set<String>? names) {
    switch (node) {
      case Property(:final value):
        checkLValInnerPattern(value, binding, names);
      case AssignmentPattern(left: final target) || RestElement(argument: final target):
        checkLValPattern(target, binding, names);
      default:
        checkLValPattern(node, binding, names);
    }
  }
}
