// The walk of the contract: every node reports its fields to a sink.

package acorn

import scala.collection.IndexedSeq as Seq

/** The node types in the order of their ordinals, spelled as in ESTree. */
enum NodeType:
  case ArrayExpression, ArrayPattern, ArrowFunctionExpression, AssignmentExpression, AssignmentPattern, AwaitExpression
  case BinaryExpression, BlockStatement, BreakStatement, CallExpression, CatchClause, ChainExpression, ClassBody
  case ClassDeclaration, ClassExpression, ConditionalExpression, ContinueStatement, DebuggerStatement, DoWhileStatement
  case EmptyStatement, ExportAllDeclaration, ExportDefaultDeclaration, ExportNamedDeclaration, ExportSpecifier
  case ExpressionStatement, ForInStatement, ForOfStatement, ForStatement, FunctionDeclaration, FunctionExpression
  case Identifier, IfStatement, ImportAttribute, ImportDeclaration, ImportDefaultSpecifier, ImportExpression
  case ImportNamespaceSpecifier, ImportSpecifier, LabeledStatement, Literal, LogicalExpression, MemberExpression
  case MetaProperty, MethodDefinition, NewExpression, ObjectExpression, ObjectPattern, PrivateIdentifier, Program
  case Property, PropertyDefinition, RestElement, ReturnStatement, SequenceExpression, SpreadElement, StaticBlock
  case Super, SwitchCase, SwitchStatement, TaggedTemplateExpression, TemplateElement, TemplateLiteral, ThisExpression
  case ThrowStatement, TryStatement, UnaryExpression, UpdateExpression, VariableDeclaration, VariableDeclarator
  case WhileStatement, WithStatement, YieldExpression

trait Sink:
  def text(name: String, text: String): Unit
  def optionalText(name: String, text: Option[String]): Unit
  def flag(name: String, value: Boolean): Unit
  def child(name: String, node: Node): Unit
  def optionalChild(name: String, node: Option[Node]): Unit
  def list(name: String, nodes: Seq[Node]): Unit

  /** A list with holes. */
  def optionalList(name: String, nodes: Seq[Option[Node]]): Unit
  def value(value: LiteralValue): Unit
