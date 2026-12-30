// The ESTree node types. Every node lists its fields in the order of the walk (see Walk.kt).

package acorn

class Position(val line: Int, val column: Int)

class SourceLocation(val start: Position, val end: Position)

class Range(val start: Int, val end: Int)

/** A syntax tree node. The parser sets the span when it finishes the node. */
sealed class Node(val type: NodeType) {
    var start = 0
    var end = 0
    var loc: SourceLocation? = null
    var range: Range? = null

    abstract fun fields(sink: Sink)
}

class Program(val sourceType: String, val body: List<Node>) : Node(NodeType.Program) {
    override fun fields(sink: Sink) {
        sink.text("sourceType", sourceType)
        sink.list("body", body)
    }
}

// Statements

class BlockStatement(val body: List<Node>) : Node(NodeType.BlockStatement) {
    override fun fields(sink: Sink) = sink.list("body", body)
}

class StaticBlock(val body: List<Node>) : Node(NodeType.StaticBlock) {
    override fun fields(sink: Sink) = sink.list("body", body)
}

class EmptyStatement : Node(NodeType.EmptyStatement) {
    override fun fields(sink: Sink) {}
}

class DebuggerStatement : Node(NodeType.DebuggerStatement) {
    override fun fields(sink: Sink) {}
}

class ExpressionStatement(val expression: Node) : Node(NodeType.ExpressionStatement) {
    /** The source text of a directive such as `"use strict"`, without its quotes. */
    var directive: String? = null

    override fun fields(sink: Sink) {
        sink.child("expression", expression)
        sink.optionalText("directive", directive)
    }
}

class IfStatement(val test: Node, val consequent: Node, val alternate: Node?) : Node(NodeType.IfStatement) {
    override fun fields(sink: Sink) {
        sink.child("test", test)
        sink.child("consequent", consequent)
        sink.child("alternate", alternate)
    }
}

class LabeledStatement(val label: Node, val body: Node) : Node(NodeType.LabeledStatement) {
    override fun fields(sink: Sink) {
        sink.child("label", label)
        sink.child("body", body)
    }
}

class BreakStatement(val label: Node?) : Node(NodeType.BreakStatement) {
    override fun fields(sink: Sink) = sink.child("label", label)
}

class ContinueStatement(val label: Node?) : Node(NodeType.ContinueStatement) {
    override fun fields(sink: Sink) = sink.child("label", label)
}

class WithStatement(val target: Node, val body: Node) : Node(NodeType.WithStatement) {
    override fun fields(sink: Sink) {
        sink.child("object", target)
        sink.child("body", body)
    }
}

class SwitchStatement(val discriminant: Node, val cases: List<Node>) : Node(NodeType.SwitchStatement) {
    override fun fields(sink: Sink) {
        sink.child("discriminant", discriminant)
        sink.list("cases", cases)
    }
}

class SwitchCase(val test: Node?, val consequent: List<Node>) : Node(NodeType.SwitchCase) {
    override fun fields(sink: Sink) {
        sink.child("test", test)
        sink.list("consequent", consequent)
    }
}

class ReturnStatement(val argument: Node?) : Node(NodeType.ReturnStatement) {
    override fun fields(sink: Sink) = sink.child("argument", argument)
}

class ThrowStatement(val argument: Node) : Node(NodeType.ThrowStatement) {
    override fun fields(sink: Sink) = sink.child("argument", argument)
}

class TryStatement(val block: Node, val handler: Node?, val finalizer: Node?) : Node(NodeType.TryStatement) {
    override fun fields(sink: Sink) {
        sink.child("block", block)
        sink.child("handler", handler)
        sink.child("finalizer", finalizer)
    }
}

class CatchClause(val param: Node?, val body: Node) : Node(NodeType.CatchClause) {
    override fun fields(sink: Sink) {
        sink.child("param", param)
        sink.child("body", body)
    }
}

class WhileStatement(val test: Node, val body: Node) : Node(NodeType.WhileStatement) {
    override fun fields(sink: Sink) {
        sink.child("test", test)
        sink.child("body", body)
    }
}

class DoWhileStatement(val body: Node, val test: Node) : Node(NodeType.DoWhileStatement) {
    override fun fields(sink: Sink) {
        sink.child("body", body)
        sink.child("test", test)
    }
}

class ForStatement(val init: Node?, val test: Node?, val update: Node?, val body: Node) : Node(NodeType.ForStatement) {
    override fun fields(sink: Sink) {
        sink.child("init", init)
        sink.child("test", test)
        sink.child("update", update)
        sink.child("body", body)
    }
}

class ForInStatement(val left: Node, val right: Node, val body: Node) : Node(NodeType.ForInStatement) {
    override fun fields(sink: Sink) {
        sink.child("left", left)
        sink.child("right", right)
        sink.child("body", body)
    }
}

class ForOfStatement(val isAwait: Boolean, val left: Node, val right: Node, val body: Node) : Node(NodeType.ForOfStatement) {
    override fun fields(sink: Sink) {
        sink.flag("await", isAwait)
        sink.child("left", left)
        sink.child("right", right)
        sink.child("body", body)
    }
}

/** `kind` is `var`, `let`, `const`, `using` or `await using`. */
class VariableDeclaration(val kind: String, val declarations: List<VariableDeclarator>) : Node(NodeType.VariableDeclaration) {
    override fun fields(sink: Sink) {
        sink.text("kind", kind)
        sink.list("declarations", declarations)
    }
}

class VariableDeclarator(val id: Node, val init: Node?) : Node(NodeType.VariableDeclarator) {
    override fun fields(sink: Sink) {
        sink.child("id", id)
        sink.child("init", init)
    }
}

// Functions and classes

/** What the three kinds of function have in common. */
sealed class FunctionNode(type: NodeType) : Node(type) {
    abstract val id: Identifier?
    abstract val generator: Boolean
    abstract val isAsync: Boolean
    abstract val params: List<Node>
    abstract val body: Node
    open val hasExpressionBody: Boolean get() = false

    override fun fields(sink: Sink) {
        sink.child("id", id)
        sink.flag("generator", generator)
        sink.flag("async", isAsync)
        sink.flag("expression", hasExpressionBody)
        sink.list("params", params)
        sink.child("body", body)
    }
}

class FunctionDeclaration(
    override val id: Identifier?,
    override val generator: Boolean,
    override val isAsync: Boolean,
    override val params: List<Node>,
    override val body: Node,
) : FunctionNode(NodeType.FunctionDeclaration)

class FunctionExpression(
    override val id: Identifier?,
    override val generator: Boolean,
    override val isAsync: Boolean,
    override val params: List<Node>,
    override val body: Node,
) : FunctionNode(NodeType.FunctionExpression)

class ArrowFunctionExpression(
    override val isAsync: Boolean,
    override val params: List<Node>,
    override val body: Node,
    override val hasExpressionBody: Boolean,
) : FunctionNode(NodeType.ArrowFunctionExpression) {
    override val id: Identifier? get() = null
    override val generator: Boolean get() = false
}

class ClassDeclaration(val id: Identifier?, val superClass: Node?, val body: Node) : Node(NodeType.ClassDeclaration) {
    override fun fields(sink: Sink) {
        sink.child("id", id)
        sink.child("superClass", superClass)
        sink.child("body", body)
    }
}

class ClassExpression(val id: Identifier?, val superClass: Node?, val body: Node) : Node(NodeType.ClassExpression) {
    override fun fields(sink: Sink) {
        sink.child("id", id)
        sink.child("superClass", superClass)
        sink.child("body", body)
    }
}

class ClassBody(val body: List<Node>) : Node(NodeType.ClassBody) {
    override fun fields(sink: Sink) = sink.list("body", body)
}

/** `kind` is `constructor`, `method`, `get` or `set`. */
class MethodDefinition(
    val kind: String,
    val isStatic: Boolean,
    val computed: Boolean,
    val key: Node,
    val value: FunctionExpression,
) : Node(NodeType.MethodDefinition) {
    override fun fields(sink: Sink) {
        sink.text("kind", kind)
        sink.flag("static", isStatic)
        sink.flag("computed", computed)
        sink.child("key", key)
        sink.child("value", value)
    }
}

class PropertyDefinition(val isStatic: Boolean, val computed: Boolean, val key: Node, val value: Node?) :
    Node(NodeType.PropertyDefinition) {
    override fun fields(sink: Sink) {
        sink.flag("static", isStatic)
        sink.flag("computed", computed)
        sink.child("key", key)
        sink.child("value", value)
    }
}

// Modules

class ImportDeclaration(val specifiers: List<Node>, val source: Node, val attributes: List<Node>) : Node(NodeType.ImportDeclaration) {
    override fun fields(sink: Sink) {
        sink.list("specifiers", specifiers)
        sink.child("source", source)
        sink.list("attributes", attributes)
    }
}

class ImportSpecifier(val imported: Node, val local: Node) : Node(NodeType.ImportSpecifier) {
    override fun fields(sink: Sink) {
        sink.child("imported", imported)
        sink.child("local", local)
    }
}

class ImportDefaultSpecifier(val local: Node) : Node(NodeType.ImportDefaultSpecifier) {
    override fun fields(sink: Sink) = sink.child("local", local)
}

class ImportNamespaceSpecifier(val local: Node) : Node(NodeType.ImportNamespaceSpecifier) {
    override fun fields(sink: Sink) = sink.child("local", local)
}

class ImportAttribute(val key: Node, val value: Node) : Node(NodeType.ImportAttribute) {
    override fun fields(sink: Sink) {
        sink.child("key", key)
        sink.child("value", value)
    }
}

class ExportNamedDeclaration(
    val declaration: Node?,
    val specifiers: List<Node>,
    val source: Node?,
    val attributes: List<Node>,
) : Node(NodeType.ExportNamedDeclaration) {
    override fun fields(sink: Sink) {
        sink.child("declaration", declaration)
        sink.list("specifiers", specifiers)
        sink.child("source", source)
        sink.list("attributes", attributes)
    }
}

class ExportSpecifier(val local: Node, val exported: Node) : Node(NodeType.ExportSpecifier) {
    override fun fields(sink: Sink) {
        sink.child("local", local)
        sink.child("exported", exported)
    }
}

class ExportDefaultDeclaration(val declaration: Node) : Node(NodeType.ExportDefaultDeclaration) {
    override fun fields(sink: Sink) = sink.child("declaration", declaration)
}

class ExportAllDeclaration(val exported: Node?, val source: Node, val attributes: List<Node>) : Node(NodeType.ExportAllDeclaration) {
    override fun fields(sink: Sink) {
        sink.child("exported", exported)
        sink.child("source", source)
        sink.list("attributes", attributes)
    }
}

// Expressions

class Identifier(val name: String) : Node(NodeType.Identifier) {
    override fun fields(sink: Sink) = sink.text("name", name)
}

class PrivateIdentifier(val name: String) : Node(NodeType.PrivateIdentifier) {
    override fun fields(sink: Sink) = sink.text("name", name)
}

class Literal(val value: LiteralValue, val raw: String) : Node(NodeType.Literal) {
    override fun fields(sink: Sink) {
        sink.value(value)
        sink.text("raw", raw)
    }
}

sealed class LiteralValue

data object NullValue : LiteralValue()

class BooleanValue(val value: Boolean) : LiteralValue()

class NumberValue(val value: Double) : LiteralValue()

class StringValue(val value: String) : LiteralValue()

class BigIntValue(val digits: String) : LiteralValue()

/** `isValid` tells whether the host's `RegExp` accepts the literal too. */
class RegExpValue(val pattern: String, val flags: String, val isValid: Boolean) : LiteralValue()

class ThisExpression : Node(NodeType.ThisExpression) {
    override fun fields(sink: Sink) {}
}

class Super : Node(NodeType.Super) {
    override fun fields(sink: Sink) {}
}

class ArrayExpression(val elements: List<Node?>) : Node(NodeType.ArrayExpression) {
    override fun fields(sink: Sink) = sink.list("elements", elements)
}

class ObjectExpression(val properties: List<Node>) : Node(NodeType.ObjectExpression) {
    override fun fields(sink: Sink) = sink.list("properties", properties)
}

/** `kind` is `init`, `get` or `set`. */
class Property(
    val kind: String,
    val method: Boolean,
    val shorthand: Boolean,
    val computed: Boolean,
    val key: Node,
    var value: Node,
) : Node(NodeType.Property) {
    override fun fields(sink: Sink) {
        sink.text("kind", kind)
        sink.flag("method", method)
        sink.flag("shorthand", shorthand)
        sink.flag("computed", computed)
        sink.child("key", key)
        sink.child("value", value)
    }
}

class TemplateLiteral(val quasis: List<TemplateElement>, val expressions: List<Node>) : Node(NodeType.TemplateLiteral) {
    override fun fields(sink: Sink) {
        sink.list("quasis", quasis)
        sink.list("expressions", expressions)
    }
}

/** `cooked` is null if an escape in the element is malformed. */
class TemplateElement(val raw: String, val cooked: String?, val tail: Boolean) : Node(NodeType.TemplateElement) {
    override fun fields(sink: Sink) {
        sink.text("raw", raw)
        sink.optionalText("cooked", cooked)
        sink.flag("tail", tail)
    }
}

class TaggedTemplateExpression(val tag: Node, val quasi: Node) : Node(NodeType.TaggedTemplateExpression) {
    override fun fields(sink: Sink) {
        sink.child("tag", tag)
        sink.child("quasi", quasi)
    }
}

class MemberExpression(val target: Node, val property: Node, val computed: Boolean, val optional: Boolean) :
    Node(NodeType.MemberExpression) {
    override fun fields(sink: Sink) {
        sink.child("object", target)
        sink.child("property", property)
        sink.flag("computed", computed)
        sink.flag("optional", optional)
    }
}

class CallExpression(val callee: Node, val arguments: List<Node?>, val optional: Boolean) : Node(NodeType.CallExpression) {
    override fun fields(sink: Sink) {
        sink.child("callee", callee)
        sink.list("arguments", arguments)
        sink.flag("optional", optional)
    }
}

class NewExpression(val callee: Node, val arguments: List<Node?>) : Node(NodeType.NewExpression) {
    override fun fields(sink: Sink) {
        sink.child("callee", callee)
        sink.list("arguments", arguments)
    }
}

class ChainExpression(val expression: Node) : Node(NodeType.ChainExpression) {
    override fun fields(sink: Sink) = sink.child("expression", expression)
}

class UnaryExpression(val operator: String, val argument: Node) : Node(NodeType.UnaryExpression) {
    override fun fields(sink: Sink) {
        sink.text("operator", operator)
        sink.flag("prefix", true)
        sink.child("argument", argument)
    }
}

class UpdateExpression(val operator: String, val prefix: Boolean, val argument: Node) : Node(NodeType.UpdateExpression) {
    override fun fields(sink: Sink) {
        sink.text("operator", operator)
        sink.flag("prefix", prefix)
        sink.child("argument", argument)
    }
}

class BinaryExpression(val operator: String, val left: Node, val right: Node) : Node(NodeType.BinaryExpression) {
    override fun fields(sink: Sink) {
        sink.text("operator", operator)
        sink.child("left", left)
        sink.child("right", right)
    }
}

class LogicalExpression(val operator: String, val left: Node, val right: Node) : Node(NodeType.LogicalExpression) {
    override fun fields(sink: Sink) {
        sink.text("operator", operator)
        sink.child("left", left)
        sink.child("right", right)
    }
}

class AssignmentExpression(val operator: String, val left: Node, val right: Node) : Node(NodeType.AssignmentExpression) {
    override fun fields(sink: Sink) {
        sink.text("operator", operator)
        sink.child("left", left)
        sink.child("right", right)
    }
}

class ConditionalExpression(val test: Node, val consequent: Node, val alternate: Node) : Node(NodeType.ConditionalExpression) {
    override fun fields(sink: Sink) {
        sink.child("test", test)
        sink.child("consequent", consequent)
        sink.child("alternate", alternate)
    }
}

class SequenceExpression(val expressions: List<Node>) : Node(NodeType.SequenceExpression) {
    override fun fields(sink: Sink) = sink.list("expressions", expressions)
}

class SpreadElement(val argument: Node) : Node(NodeType.SpreadElement) {
    override fun fields(sink: Sink) = sink.child("argument", argument)
}

class YieldExpression(val delegate: Boolean, val argument: Node?) : Node(NodeType.YieldExpression) {
    override fun fields(sink: Sink) {
        sink.flag("delegate", delegate)
        sink.child("argument", argument)
    }
}

class AwaitExpression(val argument: Node) : Node(NodeType.AwaitExpression) {
    override fun fields(sink: Sink) = sink.child("argument", argument)
}

class ImportExpression(val source: Node, val options: Node?) : Node(NodeType.ImportExpression) {
    override fun fields(sink: Sink) {
        sink.child("source", source)
        sink.child("options", options)
    }
}

class MetaProperty(val meta: Node, val property: Node) : Node(NodeType.MetaProperty) {
    override fun fields(sink: Sink) {
        sink.child("meta", meta)
        sink.child("property", property)
    }
}

// Patterns

class ArrayPattern(val elements: List<Node?>) : Node(NodeType.ArrayPattern) {
    override fun fields(sink: Sink) = sink.list("elements", elements)
}

class ObjectPattern(val properties: List<Node>) : Node(NodeType.ObjectPattern) {
    override fun fields(sink: Sink) = sink.list("properties", properties)
}

class RestElement(val argument: Node) : Node(NodeType.RestElement) {
    override fun fields(sink: Sink) = sink.child("argument", argument)
}

class AssignmentPattern(val left: Node, val right: Node) : Node(NodeType.AssignmentPattern) {
    override fun fields(sink: Sink) {
        sink.child("left", left)
        sink.child("right", right)
    }
}
