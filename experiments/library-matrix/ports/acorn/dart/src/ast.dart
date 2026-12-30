// The ESTree node types. Every node lists its fields in the order of the walk (see walk.dart).

import 'walk.dart';

class Position {
  const Position(this.line, this.column);

  final int line;
  final int column;
}

class SourceLocation {
  const SourceLocation(this.start, this.end);

  final Position start;
  final Position end;
}

class SourceRange {
  const SourceRange(this.start, this.end);

  final int start;
  final int end;
}

/// A syntax tree node. The parser sets the span when it finishes the node.
sealed class Node {
  Node(this.type);

  final NodeType type;
  int start = 0;
  int end = 0;
  SourceLocation? loc;
  SourceRange? range;

  void fields(Sink sink);
}

class Program extends Node {
  Program(this.sourceType, this.body) : super(NodeType.program);

  final String sourceType;
  final List<Node> body;

  @override
  void fields(Sink sink) {
    sink.text('sourceType', sourceType);
    sink.list('body', body);
  }
}

// Statements

class BlockStatement extends Node {
  BlockStatement(this.body) : super(NodeType.blockStatement);

  final List<Node> body;

  @override
  void fields(Sink sink) => sink.list('body', body);
}

class StaticBlock extends Node {
  StaticBlock(this.body) : super(NodeType.staticBlock);

  final List<Node> body;

  @override
  void fields(Sink sink) => sink.list('body', body);
}

class EmptyStatement extends Node {
  EmptyStatement() : super(NodeType.emptyStatement);

  @override
  void fields(Sink sink) {}
}

class DebuggerStatement extends Node {
  DebuggerStatement() : super(NodeType.debuggerStatement);

  @override
  void fields(Sink sink) {}
}

class ExpressionStatement extends Node {
  ExpressionStatement(this.expression) : super(NodeType.expressionStatement);

  final Node expression;

  /// The source text of a directive such as `"use strict"`, without its quotes.
  String? directive;

  @override
  void fields(Sink sink) {
    sink.child('expression', expression);
    sink.optionalText('directive', directive);
  }
}

class IfStatement extends Node {
  IfStatement(this.test, this.consequent, this.alternate) : super(NodeType.ifStatement);

  final Node test;
  final Node consequent;
  final Node? alternate;

  @override
  void fields(Sink sink) {
    sink.child('test', test);
    sink.child('consequent', consequent);
    sink.child('alternate', alternate);
  }
}

class LabeledStatement extends Node {
  LabeledStatement(this.label, this.body) : super(NodeType.labeledStatement);

  final Node label;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('label', label);
    sink.child('body', body);
  }
}

class BreakStatement extends Node {
  BreakStatement(this.label) : super(NodeType.breakStatement);

  final Node? label;

  @override
  void fields(Sink sink) => sink.child('label', label);
}

class ContinueStatement extends Node {
  ContinueStatement(this.label) : super(NodeType.continueStatement);

  final Node? label;

  @override
  void fields(Sink sink) => sink.child('label', label);
}

class WithStatement extends Node {
  WithStatement(this.target, this.body) : super(NodeType.withStatement);

  final Node target;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('object', target);
    sink.child('body', body);
  }
}

class SwitchStatement extends Node {
  SwitchStatement(this.discriminant, this.cases) : super(NodeType.switchStatement);

  final Node discriminant;
  final List<Node> cases;

  @override
  void fields(Sink sink) {
    sink.child('discriminant', discriminant);
    sink.list('cases', cases);
  }
}

class SwitchCase extends Node {
  SwitchCase(this.test, this.consequent) : super(NodeType.switchCase);

  final Node? test;
  final List<Node> consequent;

  @override
  void fields(Sink sink) {
    sink.child('test', test);
    sink.list('consequent', consequent);
  }
}

class ReturnStatement extends Node {
  ReturnStatement(this.argument) : super(NodeType.returnStatement);

  final Node? argument;

  @override
  void fields(Sink sink) => sink.child('argument', argument);
}

class ThrowStatement extends Node {
  ThrowStatement(this.argument) : super(NodeType.throwStatement);

  final Node argument;

  @override
  void fields(Sink sink) => sink.child('argument', argument);
}

class TryStatement extends Node {
  TryStatement(this.block, this.handler, this.finalizer) : super(NodeType.tryStatement);

  final Node block;
  final Node? handler;
  final Node? finalizer;

  @override
  void fields(Sink sink) {
    sink.child('block', block);
    sink.child('handler', handler);
    sink.child('finalizer', finalizer);
  }
}

class CatchClause extends Node {
  CatchClause(this.param, this.body) : super(NodeType.catchClause);

  final Node? param;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('param', param);
    sink.child('body', body);
  }
}

class WhileStatement extends Node {
  WhileStatement(this.test, this.body) : super(NodeType.whileStatement);

  final Node test;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('test', test);
    sink.child('body', body);
  }
}

class DoWhileStatement extends Node {
  DoWhileStatement(this.body, this.test) : super(NodeType.doWhileStatement);

  final Node body;
  final Node test;

  @override
  void fields(Sink sink) {
    sink.child('body', body);
    sink.child('test', test);
  }
}

class ForStatement extends Node {
  ForStatement(this.init, this.test, this.update, this.body) : super(NodeType.forStatement);

  final Node? init;
  final Node? test;
  final Node? update;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('init', init);
    sink.child('test', test);
    sink.child('update', update);
    sink.child('body', body);
  }
}

class ForInStatement extends Node {
  ForInStatement(this.left, this.right, this.body) : super(NodeType.forInStatement);

  final Node left;
  final Node right;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('left', left);
    sink.child('right', right);
    sink.child('body', body);
  }
}

class ForOfStatement extends Node {
  ForOfStatement(this.isAwait, this.left, this.right, this.body) : super(NodeType.forOfStatement);

  final bool isAwait;
  final Node left;
  final Node right;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.flag('await', isAwait);
    sink.child('left', left);
    sink.child('right', right);
    sink.child('body', body);
  }
}

/// `kind` is `var`, `let`, `const`, `using` or `await using`.
class VariableDeclaration extends Node {
  VariableDeclaration(this.kind, this.declarations) : super(NodeType.variableDeclaration);

  final String kind;
  final List<VariableDeclarator> declarations;

  @override
  void fields(Sink sink) {
    sink.text('kind', kind);
    sink.list('declarations', declarations);
  }
}

class VariableDeclarator extends Node {
  VariableDeclarator(this.id, this.init) : super(NodeType.variableDeclarator);

  final Node id;
  final Node? init;

  @override
  void fields(Sink sink) {
    sink.child('id', id);
    sink.child('init', init);
  }
}

// Functions and classes

/// What the three kinds of function have in common.
sealed class FunctionNode extends Node {
  FunctionNode(super.type, this.id, this.params, this.body, {required this.isGenerator, required this.isAsync});

  final Identifier? id;
  final bool isGenerator;
  final bool isAsync;
  final List<Node> params;
  final Node body;

  bool get hasExpressionBody => false;

  @override
  void fields(Sink sink) {
    sink.child('id', id);
    sink.flag('generator', isGenerator);
    sink.flag('async', isAsync);
    sink.flag('expression', hasExpressionBody);
    sink.list('params', params);
    sink.child('body', body);
  }
}

class FunctionDeclaration extends FunctionNode {
  FunctionDeclaration(
    Identifier? id,
    List<Node> params,
    Node body, {
    required super.isGenerator,
    required super.isAsync,
  }) : super(NodeType.functionDeclaration, id, params, body);
}

class FunctionExpression extends FunctionNode {
  FunctionExpression(Identifier? id, List<Node> params, Node body, {required super.isGenerator, required super.isAsync})
    : super(NodeType.functionExpression, id, params, body);
}

class ArrowFunctionExpression extends FunctionNode {
  ArrowFunctionExpression(List<Node> params, Node body, {required super.isAsync, required this.hasExpressionBody})
    : super(NodeType.arrowFunctionExpression, null, params, body, isGenerator: false);

  @override
  final bool hasExpressionBody;
}

class ClassDeclaration extends Node {
  ClassDeclaration(this.id, this.superClass, this.body) : super(NodeType.classDeclaration);

  final Identifier? id;
  final Node? superClass;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('id', id);
    sink.child('superClass', superClass);
    sink.child('body', body);
  }
}

class ClassExpression extends Node {
  ClassExpression(this.id, this.superClass, this.body) : super(NodeType.classExpression);

  final Identifier? id;
  final Node? superClass;
  final Node body;

  @override
  void fields(Sink sink) {
    sink.child('id', id);
    sink.child('superClass', superClass);
    sink.child('body', body);
  }
}

class ClassBody extends Node {
  ClassBody(this.body) : super(NodeType.classBody);

  final List<Node> body;

  @override
  void fields(Sink sink) => sink.list('body', body);
}

/// `kind` is `constructor`, `method`, `get` or `set`.
class MethodDefinition extends Node {
  MethodDefinition(this.kind, this.isStatic, this.computed, this.key, this.value) : super(NodeType.methodDefinition);

  final String kind;
  final bool isStatic;
  final bool computed;
  final Node key;
  final FunctionExpression value;

  @override
  void fields(Sink sink) {
    sink.text('kind', kind);
    sink.flag('static', isStatic);
    sink.flag('computed', computed);
    sink.child('key', key);
    sink.child('value', value);
  }
}

class PropertyDefinition extends Node {
  PropertyDefinition(this.isStatic, this.computed, this.key, this.value) : super(NodeType.propertyDefinition);

  final bool isStatic;
  final bool computed;
  final Node key;
  final Node? value;

  @override
  void fields(Sink sink) {
    sink.flag('static', isStatic);
    sink.flag('computed', computed);
    sink.child('key', key);
    sink.child('value', value);
  }
}

// Modules

class ImportDeclaration extends Node {
  ImportDeclaration(this.specifiers, this.source, this.attributes) : super(NodeType.importDeclaration);

  final List<Node> specifiers;
  final Node source;
  final List<Node> attributes;

  @override
  void fields(Sink sink) {
    sink.list('specifiers', specifiers);
    sink.child('source', source);
    sink.list('attributes', attributes);
  }
}

class ImportSpecifier extends Node {
  ImportSpecifier(this.imported, this.local) : super(NodeType.importSpecifier);

  final Node imported;
  final Node local;

  @override
  void fields(Sink sink) {
    sink.child('imported', imported);
    sink.child('local', local);
  }
}

class ImportDefaultSpecifier extends Node {
  ImportDefaultSpecifier(this.local) : super(NodeType.importDefaultSpecifier);

  final Node local;

  @override
  void fields(Sink sink) => sink.child('local', local);
}

class ImportNamespaceSpecifier extends Node {
  ImportNamespaceSpecifier(this.local) : super(NodeType.importNamespaceSpecifier);

  final Node local;

  @override
  void fields(Sink sink) => sink.child('local', local);
}

class ImportAttribute extends Node {
  ImportAttribute(this.key, this.value) : super(NodeType.importAttribute);

  final Node key;
  final Node value;

  @override
  void fields(Sink sink) {
    sink.child('key', key);
    sink.child('value', value);
  }
}

class ExportNamedDeclaration extends Node {
  ExportNamedDeclaration(this.declaration, this.specifiers, this.source, this.attributes)
    : super(NodeType.exportNamedDeclaration);

  final Node? declaration;
  final List<Node> specifiers;
  final Node? source;
  final List<Node> attributes;

  @override
  void fields(Sink sink) {
    sink.child('declaration', declaration);
    sink.list('specifiers', specifiers);
    sink.child('source', source);
    sink.list('attributes', attributes);
  }
}

class ExportSpecifier extends Node {
  ExportSpecifier(this.local, this.exported) : super(NodeType.exportSpecifier);

  final Node local;
  final Node exported;

  @override
  void fields(Sink sink) {
    sink.child('local', local);
    sink.child('exported', exported);
  }
}

class ExportDefaultDeclaration extends Node {
  ExportDefaultDeclaration(this.declaration) : super(NodeType.exportDefaultDeclaration);

  final Node declaration;

  @override
  void fields(Sink sink) => sink.child('declaration', declaration);
}

class ExportAllDeclaration extends Node {
  ExportAllDeclaration(this.exported, this.source, this.attributes) : super(NodeType.exportAllDeclaration);

  final Node? exported;
  final Node source;
  final List<Node> attributes;

  @override
  void fields(Sink sink) {
    sink.child('exported', exported);
    sink.child('source', source);
    sink.list('attributes', attributes);
  }
}

// Expressions

class Identifier extends Node {
  Identifier(this.name) : super(NodeType.identifier);

  final String name;

  @override
  void fields(Sink sink) => sink.text('name', name);
}

class PrivateIdentifier extends Node {
  PrivateIdentifier(this.name) : super(NodeType.privateIdentifier);

  final String name;

  @override
  void fields(Sink sink) => sink.text('name', name);
}

class Literal extends Node {
  Literal(this.value, this.raw) : super(NodeType.literal);

  final LiteralValue value;
  final String raw;

  @override
  void fields(Sink sink) {
    sink.value(value);
    sink.text('raw', raw);
  }
}

sealed class LiteralValue {
  const LiteralValue();
}

class NullValue extends LiteralValue {
  const NullValue();
}

class BoolValue extends LiteralValue {
  const BoolValue(this.value);

  final bool value;
}

class NumberValue extends LiteralValue {
  const NumberValue(this.value);

  final double value;
}

class StringValue extends LiteralValue {
  const StringValue(this.value);

  final String value;
}

class BigIntValue extends LiteralValue {
  const BigIntValue(this.value);

  final BigInt value;
}

/// `isValid` tells whether the host's `RegExp` accepts the literal too.
class RegExpValue extends LiteralValue {
  const RegExpValue(this.pattern, this.flags, {required this.isValid});

  final String pattern;
  final String flags;
  final bool isValid;
}

class ThisExpression extends Node {
  ThisExpression() : super(NodeType.thisExpression);

  @override
  void fields(Sink sink) {}
}

class Super extends Node {
  Super() : super(NodeType.super_);

  @override
  void fields(Sink sink) {}
}

class ArrayExpression extends Node {
  ArrayExpression(this.elements) : super(NodeType.arrayExpression);

  final List<Node?> elements;

  @override
  void fields(Sink sink) => sink.list('elements', elements);
}

class ObjectExpression extends Node {
  ObjectExpression(this.properties) : super(NodeType.objectExpression);

  final List<Node> properties;

  @override
  void fields(Sink sink) => sink.list('properties', properties);
}

/// `kind` is `init`, `get` or `set`.
class Property extends Node {
  Property(this.kind, this.method, this.shorthand, this.computed, this.key, this.value) : super(NodeType.property);

  final String kind;
  final bool method;
  final bool shorthand;
  final bool computed;
  final Node key;
  Node value;

  @override
  void fields(Sink sink) {
    sink.text('kind', kind);
    sink.flag('method', method);
    sink.flag('shorthand', shorthand);
    sink.flag('computed', computed);
    sink.child('key', key);
    sink.child('value', value);
  }
}

class TemplateLiteral extends Node {
  TemplateLiteral(this.quasis, this.expressions) : super(NodeType.templateLiteral);

  final List<TemplateElement> quasis;
  final List<Node> expressions;

  @override
  void fields(Sink sink) {
    sink.list('quasis', quasis);
    sink.list('expressions', expressions);
  }
}

/// `cooked` is null if an escape in the element is malformed.
class TemplateElement extends Node {
  TemplateElement(this.raw, this.cooked, this.tail) : super(NodeType.templateElement);

  final String raw;
  final String? cooked;
  final bool tail;

  @override
  void fields(Sink sink) {
    sink.text('raw', raw);
    sink.optionalText('cooked', cooked);
    sink.flag('tail', tail);
  }
}

class TaggedTemplateExpression extends Node {
  TaggedTemplateExpression(this.tag, this.quasi) : super(NodeType.taggedTemplateExpression);

  final Node tag;
  final Node quasi;

  @override
  void fields(Sink sink) {
    sink.child('tag', tag);
    sink.child('quasi', quasi);
  }
}

class MemberExpression extends Node {
  MemberExpression(this.target, this.property, this.computed, this.optional) : super(NodeType.memberExpression);

  final Node target;
  final Node property;
  final bool computed;
  final bool optional;

  @override
  void fields(Sink sink) {
    sink.child('object', target);
    sink.child('property', property);
    sink.flag('computed', computed);
    sink.flag('optional', optional);
  }
}

class CallExpression extends Node {
  CallExpression(this.callee, this.arguments, this.optional) : super(NodeType.callExpression);

  final Node callee;
  final List<Node?> arguments;
  final bool optional;

  @override
  void fields(Sink sink) {
    sink.child('callee', callee);
    sink.list('arguments', arguments);
    sink.flag('optional', optional);
  }
}

class NewExpression extends Node {
  NewExpression(this.callee, this.arguments) : super(NodeType.newExpression);

  final Node callee;
  final List<Node?> arguments;

  @override
  void fields(Sink sink) {
    sink.child('callee', callee);
    sink.list('arguments', arguments);
  }
}

class ChainExpression extends Node {
  ChainExpression(this.expression) : super(NodeType.chainExpression);

  final Node expression;

  @override
  void fields(Sink sink) => sink.child('expression', expression);
}

class UnaryExpression extends Node {
  UnaryExpression(this.operator, this.argument) : super(NodeType.unaryExpression);

  final String operator;
  final Node argument;

  @override
  void fields(Sink sink) {
    sink.text('operator', operator);
    sink.flag('prefix', true);
    sink.child('argument', argument);
  }
}

class UpdateExpression extends Node {
  UpdateExpression(this.operator, this.prefix, this.argument) : super(NodeType.updateExpression);

  final String operator;
  final bool prefix;
  final Node argument;

  @override
  void fields(Sink sink) {
    sink.text('operator', operator);
    sink.flag('prefix', prefix);
    sink.child('argument', argument);
  }
}

class BinaryExpression extends Node {
  BinaryExpression(this.operator, this.left, this.right) : super(NodeType.binaryExpression);

  final String operator;
  final Node left;
  final Node right;

  @override
  void fields(Sink sink) {
    sink.text('operator', operator);
    sink.child('left', left);
    sink.child('right', right);
  }
}

class LogicalExpression extends Node {
  LogicalExpression(this.operator, this.left, this.right) : super(NodeType.logicalExpression);

  final String operator;
  final Node left;
  final Node right;

  @override
  void fields(Sink sink) {
    sink.text('operator', operator);
    sink.child('left', left);
    sink.child('right', right);
  }
}

class AssignmentExpression extends Node {
  AssignmentExpression(this.operator, this.left, this.right) : super(NodeType.assignmentExpression);

  final String operator;
  final Node left;
  final Node right;

  @override
  void fields(Sink sink) {
    sink.text('operator', operator);
    sink.child('left', left);
    sink.child('right', right);
  }
}

class ConditionalExpression extends Node {
  ConditionalExpression(this.test, this.consequent, this.alternate) : super(NodeType.conditionalExpression);

  final Node test;
  final Node consequent;
  final Node alternate;

  @override
  void fields(Sink sink) {
    sink.child('test', test);
    sink.child('consequent', consequent);
    sink.child('alternate', alternate);
  }
}

class SequenceExpression extends Node {
  SequenceExpression(this.expressions) : super(NodeType.sequenceExpression);

  final List<Node> expressions;

  @override
  void fields(Sink sink) => sink.list('expressions', expressions);
}

class SpreadElement extends Node {
  SpreadElement(this.argument) : super(NodeType.spreadElement);

  final Node argument;

  @override
  void fields(Sink sink) => sink.child('argument', argument);
}

class YieldExpression extends Node {
  YieldExpression(this.delegate, this.argument) : super(NodeType.yieldExpression);

  final bool delegate;
  final Node? argument;

  @override
  void fields(Sink sink) {
    sink.flag('delegate', delegate);
    sink.child('argument', argument);
  }
}

class AwaitExpression extends Node {
  AwaitExpression(this.argument) : super(NodeType.awaitExpression);

  final Node argument;

  @override
  void fields(Sink sink) => sink.child('argument', argument);
}

class ImportExpression extends Node {
  ImportExpression(this.source, this.options) : super(NodeType.importExpression);

  final Node source;
  final Node? options;

  @override
  void fields(Sink sink) {
    sink.child('source', source);
    sink.child('options', options);
  }
}

class MetaProperty extends Node {
  MetaProperty(this.meta, this.property) : super(NodeType.metaProperty);

  final Node meta;
  final Node property;

  @override
  void fields(Sink sink) {
    sink.child('meta', meta);
    sink.child('property', property);
  }
}

// Patterns

class ArrayPattern extends Node {
  ArrayPattern(this.elements) : super(NodeType.arrayPattern);

  final List<Node?> elements;

  @override
  void fields(Sink sink) => sink.list('elements', elements);
}

class ObjectPattern extends Node {
  ObjectPattern(this.properties) : super(NodeType.objectPattern);

  final List<Node> properties;

  @override
  void fields(Sink sink) => sink.list('properties', properties);
}

class RestElement extends Node {
  RestElement(this.argument) : super(NodeType.restElement);

  final Node argument;

  @override
  void fields(Sink sink) => sink.child('argument', argument);
}

class AssignmentPattern extends Node {
  AssignmentPattern(this.left, this.right) : super(NodeType.assignmentPattern);

  final Node left;
  final Node right;

  @override
  void fields(Sink sink) {
    sink.child('left', left);
    sink.child('right', right);
  }
}
