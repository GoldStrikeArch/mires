// The walk of the contract: every node reports its fields to a sink.

import 'ast.dart';

/// The node types in the order of their ordinals.
enum NodeType {
  arrayExpression('ArrayExpression'),
  arrayPattern('ArrayPattern'),
  arrowFunctionExpression('ArrowFunctionExpression'),
  assignmentExpression('AssignmentExpression'),
  assignmentPattern('AssignmentPattern'),
  awaitExpression('AwaitExpression'),
  binaryExpression('BinaryExpression'),
  blockStatement('BlockStatement'),
  breakStatement('BreakStatement'),
  callExpression('CallExpression'),
  catchClause('CatchClause'),
  chainExpression('ChainExpression'),
  classBody('ClassBody'),
  classDeclaration('ClassDeclaration'),
  classExpression('ClassExpression'),
  conditionalExpression('ConditionalExpression'),
  continueStatement('ContinueStatement'),
  debuggerStatement('DebuggerStatement'),
  doWhileStatement('DoWhileStatement'),
  emptyStatement('EmptyStatement'),
  exportAllDeclaration('ExportAllDeclaration'),
  exportDefaultDeclaration('ExportDefaultDeclaration'),
  exportNamedDeclaration('ExportNamedDeclaration'),
  exportSpecifier('ExportSpecifier'),
  expressionStatement('ExpressionStatement'),
  forInStatement('ForInStatement'),
  forOfStatement('ForOfStatement'),
  forStatement('ForStatement'),
  functionDeclaration('FunctionDeclaration'),
  functionExpression('FunctionExpression'),
  identifier('Identifier'),
  ifStatement('IfStatement'),
  importAttribute('ImportAttribute'),
  importDeclaration('ImportDeclaration'),
  importDefaultSpecifier('ImportDefaultSpecifier'),
  importExpression('ImportExpression'),
  importNamespaceSpecifier('ImportNamespaceSpecifier'),
  importSpecifier('ImportSpecifier'),
  labeledStatement('LabeledStatement'),
  literal('Literal'),
  logicalExpression('LogicalExpression'),
  memberExpression('MemberExpression'),
  metaProperty('MetaProperty'),
  methodDefinition('MethodDefinition'),
  newExpression('NewExpression'),
  objectExpression('ObjectExpression'),
  objectPattern('ObjectPattern'),
  privateIdentifier('PrivateIdentifier'),
  program('Program'),
  property('Property'),
  propertyDefinition('PropertyDefinition'),
  restElement('RestElement'),
  returnStatement('ReturnStatement'),
  sequenceExpression('SequenceExpression'),
  spreadElement('SpreadElement'),
  staticBlock('StaticBlock'),
  super_('Super'),
  switchCase('SwitchCase'),
  switchStatement('SwitchStatement'),
  taggedTemplateExpression('TaggedTemplateExpression'),
  templateElement('TemplateElement'),
  templateLiteral('TemplateLiteral'),
  thisExpression('ThisExpression'),
  throwStatement('ThrowStatement'),
  tryStatement('TryStatement'),
  unaryExpression('UnaryExpression'),
  updateExpression('UpdateExpression'),
  variableDeclaration('VariableDeclaration'),
  variableDeclarator('VariableDeclarator'),
  whileStatement('WhileStatement'),
  withStatement('WithStatement'),
  yieldExpression('YieldExpression');

  const NodeType(this.estree);

  /// The name of the type in ESTree.
  final String estree;
}

abstract interface class Sink {
  void text(String name, String text);
  void optionalText(String name, String? text);
  void flag(String name, bool value);
  void child(String name, Node? node);
  void list(String name, List<Node?> nodes);
  void value(LiteralValue value);
}
