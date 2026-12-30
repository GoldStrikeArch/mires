// The ESTree node types. Every node lists its fields in the order of the walk (see Walk.scala).

package acorn

import scala.collection.IndexedSeq as Seq

final case class Position(line: Int, column: Int)

final case class SourceLocation(start: Position, end: Position)

final case class Range(start: Int, end: Int)

/** A syntax tree node. The parser sets the span when it finishes the node. */
sealed abstract class Node(val nodeType: NodeType):
  var start = 0
  var end = 0
  var loc: Option[SourceLocation] = None
  var range: Option[Range] = None

  def fields(sink: Sink): Unit

final case class Program(sourceType: String, body: Seq[Node]) extends Node(NodeType.Program):
  def fields(sink: Sink): Unit =
    sink.text("sourceType", sourceType)
    sink.list("body", body)

// Statements

final case class BlockStatement(body: Seq[Node]) extends Node(NodeType.BlockStatement):
  def fields(sink: Sink): Unit = sink.list("body", body)

final case class StaticBlock(body: Seq[Node]) extends Node(NodeType.StaticBlock):
  def fields(sink: Sink): Unit = sink.list("body", body)

final case class EmptyStatement() extends Node(NodeType.EmptyStatement):
  def fields(sink: Sink): Unit = ()

final case class DebuggerStatement() extends Node(NodeType.DebuggerStatement):
  def fields(sink: Sink): Unit = ()

final case class ExpressionStatement(expression: Node) extends Node(NodeType.ExpressionStatement):
  /** The source text of a directive such as `"use strict"`, without its quotes. */
  var directive: Option[String] = None

  def fields(sink: Sink): Unit =
    sink.child("expression", expression)
    sink.optionalText("directive", directive)

final case class IfStatement(test: Node, consequent: Node, alternate: Option[Node]) extends Node(NodeType.IfStatement):
  def fields(sink: Sink): Unit =
    sink.child("test", test)
    sink.child("consequent", consequent)
    sink.optionalChild("alternate", alternate)

final case class LabeledStatement(label: Node, body: Node) extends Node(NodeType.LabeledStatement):
  def fields(sink: Sink): Unit =
    sink.child("label", label)
    sink.child("body", body)

final case class BreakStatement(label: Option[Node]) extends Node(NodeType.BreakStatement):
  def fields(sink: Sink): Unit = sink.optionalChild("label", label)

final case class ContinueStatement(label: Option[Node]) extends Node(NodeType.ContinueStatement):
  def fields(sink: Sink): Unit = sink.optionalChild("label", label)

final case class WithStatement(target: Node, body: Node) extends Node(NodeType.WithStatement):
  def fields(sink: Sink): Unit =
    sink.child("object", target)
    sink.child("body", body)

final case class SwitchStatement(discriminant: Node, cases: Seq[Node]) extends Node(NodeType.SwitchStatement):
  def fields(sink: Sink): Unit =
    sink.child("discriminant", discriminant)
    sink.list("cases", cases)

final case class SwitchCase(test: Option[Node], consequent: Seq[Node]) extends Node(NodeType.SwitchCase):
  def fields(sink: Sink): Unit =
    sink.optionalChild("test", test)
    sink.list("consequent", consequent)

final case class ReturnStatement(argument: Option[Node]) extends Node(NodeType.ReturnStatement):
  def fields(sink: Sink): Unit = sink.optionalChild("argument", argument)

final case class ThrowStatement(argument: Node) extends Node(NodeType.ThrowStatement):
  def fields(sink: Sink): Unit = sink.child("argument", argument)

final case class TryStatement(block: Node, handler: Option[Node], finalizer: Option[Node]) extends Node(NodeType.TryStatement):
  def fields(sink: Sink): Unit =
    sink.child("block", block)
    sink.optionalChild("handler", handler)
    sink.optionalChild("finalizer", finalizer)

final case class CatchClause(param: Option[Node], body: Node) extends Node(NodeType.CatchClause):
  def fields(sink: Sink): Unit =
    sink.optionalChild("param", param)
    sink.child("body", body)

final case class WhileStatement(test: Node, body: Node) extends Node(NodeType.WhileStatement):
  def fields(sink: Sink): Unit =
    sink.child("test", test)
    sink.child("body", body)

final case class DoWhileStatement(body: Node, test: Node) extends Node(NodeType.DoWhileStatement):
  def fields(sink: Sink): Unit =
    sink.child("body", body)
    sink.child("test", test)

final case class ForStatement(init: Option[Node], test: Option[Node], update: Option[Node], body: Node)
    extends Node(NodeType.ForStatement):
  def fields(sink: Sink): Unit =
    sink.optionalChild("init", init)
    sink.optionalChild("test", test)
    sink.optionalChild("update", update)
    sink.child("body", body)

final case class ForInStatement(left: Node, right: Node, body: Node) extends Node(NodeType.ForInStatement):
  def fields(sink: Sink): Unit =
    sink.child("left", left)
    sink.child("right", right)
    sink.child("body", body)

final case class ForOfStatement(isAwait: Boolean, left: Node, right: Node, body: Node) extends Node(NodeType.ForOfStatement):
  def fields(sink: Sink): Unit =
    sink.flag("await", isAwait)
    sink.child("left", left)
    sink.child("right", right)
    sink.child("body", body)

/** `kind` is `var`, `let`, `const`, `using` or `await using`. */
final case class VariableDeclaration(kind: String, declarations: Seq[VariableDeclarator])
    extends Node(NodeType.VariableDeclaration):
  def fields(sink: Sink): Unit =
    sink.text("kind", kind)
    sink.list("declarations", declarations)

final case class VariableDeclarator(id: Node, init: Option[Node]) extends Node(NodeType.VariableDeclarator):
  def fields(sink: Sink): Unit =
    sink.child("id", id)
    sink.optionalChild("init", init)

// Functions and classes

/** What the three kinds of function have in common. */
sealed trait FunctionNode extends Node:
  def id: Option[Identifier]
  def generator: Boolean
  def isAsync: Boolean
  def params: Seq[Node]
  def body: Node
  def hasExpressionBody: Boolean = false

  def fields(sink: Sink): Unit =
    sink.optionalChild("id", id)
    sink.flag("generator", generator)
    sink.flag("async", isAsync)
    sink.flag("expression", hasExpressionBody)
    sink.list("params", params)
    sink.child("body", body)

final case class FunctionDeclaration(id: Option[Identifier], generator: Boolean, isAsync: Boolean, params: Seq[Node], body: Node)
    extends Node(NodeType.FunctionDeclaration)
    with FunctionNode

final case class FunctionExpression(id: Option[Identifier], generator: Boolean, isAsync: Boolean, params: Seq[Node], body: Node)
    extends Node(NodeType.FunctionExpression)
    with FunctionNode

final case class ArrowFunctionExpression(isAsync: Boolean, params: Seq[Node], body: Node, override val hasExpressionBody: Boolean)
    extends Node(NodeType.ArrowFunctionExpression)
    with FunctionNode:
  def id: Option[Identifier] = None
  def generator: Boolean = false

final case class ClassDeclaration(id: Option[Identifier], superClass: Option[Node], body: Node)
    extends Node(NodeType.ClassDeclaration):
  def fields(sink: Sink): Unit =
    sink.optionalChild("id", id)
    sink.optionalChild("superClass", superClass)
    sink.child("body", body)

final case class ClassExpression(id: Option[Identifier], superClass: Option[Node], body: Node)
    extends Node(NodeType.ClassExpression):
  def fields(sink: Sink): Unit =
    sink.optionalChild("id", id)
    sink.optionalChild("superClass", superClass)
    sink.child("body", body)

final case class ClassBody(body: Seq[Node]) extends Node(NodeType.ClassBody):
  def fields(sink: Sink): Unit = sink.list("body", body)

/** `kind` is `constructor`, `method`, `get` or `set`. */
final case class MethodDefinition(kind: String, isStatic: Boolean, computed: Boolean, key: Node, value: FunctionExpression)
    extends Node(NodeType.MethodDefinition):
  def fields(sink: Sink): Unit =
    sink.text("kind", kind)
    sink.flag("static", isStatic)
    sink.flag("computed", computed)
    sink.child("key", key)
    sink.child("value", value)

final case class PropertyDefinition(isStatic: Boolean, computed: Boolean, key: Node, value: Option[Node])
    extends Node(NodeType.PropertyDefinition):
  def fields(sink: Sink): Unit =
    sink.flag("static", isStatic)
    sink.flag("computed", computed)
    sink.child("key", key)
    sink.optionalChild("value", value)

// Modules

final case class ImportDeclaration(specifiers: Seq[Node], source: Node, attributes: Seq[Node])
    extends Node(NodeType.ImportDeclaration):
  def fields(sink: Sink): Unit =
    sink.list("specifiers", specifiers)
    sink.child("source", source)
    sink.list("attributes", attributes)

final case class ImportSpecifier(imported: Node, local: Node) extends Node(NodeType.ImportSpecifier):
  def fields(sink: Sink): Unit =
    sink.child("imported", imported)
    sink.child("local", local)

final case class ImportDefaultSpecifier(local: Node) extends Node(NodeType.ImportDefaultSpecifier):
  def fields(sink: Sink): Unit = sink.child("local", local)

final case class ImportNamespaceSpecifier(local: Node) extends Node(NodeType.ImportNamespaceSpecifier):
  def fields(sink: Sink): Unit = sink.child("local", local)

final case class ImportAttribute(key: Node, value: Node) extends Node(NodeType.ImportAttribute):
  def fields(sink: Sink): Unit =
    sink.child("key", key)
    sink.child("value", value)

final case class ExportNamedDeclaration(declaration: Option[Node], specifiers: Seq[Node], source: Option[Node], attributes: Seq[Node])
    extends Node(NodeType.ExportNamedDeclaration):
  def fields(sink: Sink): Unit =
    sink.optionalChild("declaration", declaration)
    sink.list("specifiers", specifiers)
    sink.optionalChild("source", source)
    sink.list("attributes", attributes)

final case class ExportSpecifier(local: Node, exported: Node) extends Node(NodeType.ExportSpecifier):
  def fields(sink: Sink): Unit =
    sink.child("local", local)
    sink.child("exported", exported)

final case class ExportDefaultDeclaration(declaration: Node) extends Node(NodeType.ExportDefaultDeclaration):
  def fields(sink: Sink): Unit = sink.child("declaration", declaration)

final case class ExportAllDeclaration(exported: Option[Node], source: Node, attributes: Seq[Node])
    extends Node(NodeType.ExportAllDeclaration):
  def fields(sink: Sink): Unit =
    sink.optionalChild("exported", exported)
    sink.child("source", source)
    sink.list("attributes", attributes)

// Expressions

final case class Identifier(name: String) extends Node(NodeType.Identifier):
  def fields(sink: Sink): Unit = sink.text("name", name)

final case class PrivateIdentifier(name: String) extends Node(NodeType.PrivateIdentifier):
  def fields(sink: Sink): Unit = sink.text("name", name)

final case class Literal(value: LiteralValue, raw: String) extends Node(NodeType.Literal):
  def fields(sink: Sink): Unit =
    sink.value(value)
    sink.text("raw", raw)

enum LiteralValue:
  case Null
  case Bool(value: Boolean)
  case Number(value: Double)
  case Text(value: String)

  /** The decimal digits of the value. */
  case BigInteger(digits: String)

  /** `isValid` tells whether the host's `RegExp` accepts the literal too. */
  case Pattern(pattern: String, flags: String, isValid: Boolean)

final case class ThisExpression() extends Node(NodeType.ThisExpression):
  def fields(sink: Sink): Unit = ()

final case class Super() extends Node(NodeType.Super):
  def fields(sink: Sink): Unit = ()

final case class ArrayExpression(elements: Seq[Option[Node]]) extends Node(NodeType.ArrayExpression):
  def fields(sink: Sink): Unit = sink.optionalList("elements", elements)

final case class ObjectExpression(properties: Seq[Node]) extends Node(NodeType.ObjectExpression):
  def fields(sink: Sink): Unit = sink.list("properties", properties)

/** `kind` is `init`, `get` or `set`. */
final case class Property(kind: String, method: Boolean, shorthand: Boolean, computed: Boolean, key: Node, value: Node)
    extends Node(NodeType.Property):
  def fields(sink: Sink): Unit =
    sink.text("kind", kind)
    sink.flag("method", method)
    sink.flag("shorthand", shorthand)
    sink.flag("computed", computed)
    sink.child("key", key)
    sink.child("value", value)

final case class TemplateLiteral(quasis: Seq[TemplateElement], expressions: Seq[Node]) extends Node(NodeType.TemplateLiteral):
  def fields(sink: Sink): Unit =
    sink.list("quasis", quasis)
    sink.list("expressions", expressions)

/** `cooked` is null if an escape in the element is malformed. */
final case class TemplateElement(raw: String, cooked: Option[String], tail: Boolean) extends Node(NodeType.TemplateElement):
  def fields(sink: Sink): Unit =
    sink.text("raw", raw)
    sink.optionalText("cooked", cooked)
    sink.flag("tail", tail)

final case class TaggedTemplateExpression(tag: Node, quasi: Node) extends Node(NodeType.TaggedTemplateExpression):
  def fields(sink: Sink): Unit =
    sink.child("tag", tag)
    sink.child("quasi", quasi)

final case class MemberExpression(target: Node, property: Node, computed: Boolean, optional: Boolean)
    extends Node(NodeType.MemberExpression):
  def fields(sink: Sink): Unit =
    sink.child("object", target)
    sink.child("property", property)
    sink.flag("computed", computed)
    sink.flag("optional", optional)

final case class CallExpression(callee: Node, arguments: Seq[Node], optional: Boolean)
    extends Node(NodeType.CallExpression):
  def fields(sink: Sink): Unit =
    sink.child("callee", callee)
    sink.list("arguments", arguments)
    sink.flag("optional", optional)

final case class NewExpression(callee: Node, arguments: Seq[Node]) extends Node(NodeType.NewExpression):
  def fields(sink: Sink): Unit =
    sink.child("callee", callee)
    sink.list("arguments", arguments)

final case class ChainExpression(expression: Node) extends Node(NodeType.ChainExpression):
  def fields(sink: Sink): Unit = sink.child("expression", expression)

final case class UnaryExpression(operator: String, argument: Node) extends Node(NodeType.UnaryExpression):
  def fields(sink: Sink): Unit =
    sink.text("operator", operator)
    sink.flag("prefix", true)
    sink.child("argument", argument)

final case class UpdateExpression(operator: String, prefix: Boolean, argument: Node) extends Node(NodeType.UpdateExpression):
  def fields(sink: Sink): Unit =
    sink.text("operator", operator)
    sink.flag("prefix", prefix)
    sink.child("argument", argument)

final case class BinaryExpression(operator: String, left: Node, right: Node) extends Node(NodeType.BinaryExpression):
  def fields(sink: Sink): Unit =
    sink.text("operator", operator)
    sink.child("left", left)
    sink.child("right", right)

final case class LogicalExpression(operator: String, left: Node, right: Node) extends Node(NodeType.LogicalExpression):
  def fields(sink: Sink): Unit =
    sink.text("operator", operator)
    sink.child("left", left)
    sink.child("right", right)

final case class AssignmentExpression(operator: String, left: Node, right: Node) extends Node(NodeType.AssignmentExpression):
  def fields(sink: Sink): Unit =
    sink.text("operator", operator)
    sink.child("left", left)
    sink.child("right", right)

final case class ConditionalExpression(test: Node, consequent: Node, alternate: Node)
    extends Node(NodeType.ConditionalExpression):
  def fields(sink: Sink): Unit =
    sink.child("test", test)
    sink.child("consequent", consequent)
    sink.child("alternate", alternate)

final case class SequenceExpression(expressions: Seq[Node]) extends Node(NodeType.SequenceExpression):
  def fields(sink: Sink): Unit = sink.list("expressions", expressions)

final case class SpreadElement(argument: Node) extends Node(NodeType.SpreadElement):
  def fields(sink: Sink): Unit = sink.child("argument", argument)

final case class YieldExpression(delegate: Boolean, argument: Option[Node]) extends Node(NodeType.YieldExpression):
  def fields(sink: Sink): Unit =
    sink.flag("delegate", delegate)
    sink.optionalChild("argument", argument)

final case class AwaitExpression(argument: Node) extends Node(NodeType.AwaitExpression):
  def fields(sink: Sink): Unit = sink.child("argument", argument)

final case class ImportExpression(source: Node, options: Option[Node]) extends Node(NodeType.ImportExpression):
  def fields(sink: Sink): Unit =
    sink.child("source", source)
    sink.optionalChild("options", options)

final case class MetaProperty(meta: Node, property: Node) extends Node(NodeType.MetaProperty):
  def fields(sink: Sink): Unit =
    sink.child("meta", meta)
    sink.child("property", property)

// Patterns

final case class ArrayPattern(elements: Seq[Option[Node]]) extends Node(NodeType.ArrayPattern):
  def fields(sink: Sink): Unit = sink.optionalList("elements", elements)

final case class ObjectPattern(properties: Seq[Node]) extends Node(NodeType.ObjectPattern):
  def fields(sink: Sink): Unit = sink.list("properties", properties)

final case class RestElement(argument: Node) extends Node(NodeType.RestElement):
  def fields(sink: Sink): Unit = sink.child("argument", argument)

final case class AssignmentPattern(left: Node, right: Node) extends Node(NodeType.AssignmentPattern):
  def fields(sink: Sink): Unit =
    sink.child("left", left)
    sink.child("right", right)
