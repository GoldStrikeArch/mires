//! The walk of the contract: every node type's fields in contract order, reported to a sink.

use crate::ast::{ClassMember, MethodKind, Node, NodeKind, Value};
use crate::text::Text;

/// ESTree type names, in the order of the ordinals.
pub static NODE_TYPES: [&str; 72] = [
    "ArrayExpression",
    "ArrayPattern",
    "ArrowFunctionExpression",
    "AssignmentExpression",
    "AssignmentPattern",
    "AwaitExpression",
    "BinaryExpression",
    "BlockStatement",
    "BreakStatement",
    "CallExpression",
    "CatchClause",
    "ChainExpression",
    "ClassBody",
    "ClassDeclaration",
    "ClassExpression",
    "ConditionalExpression",
    "ContinueStatement",
    "DebuggerStatement",
    "DoWhileStatement",
    "EmptyStatement",
    "ExportAllDeclaration",
    "ExportDefaultDeclaration",
    "ExportNamedDeclaration",
    "ExportSpecifier",
    "ExpressionStatement",
    "ForInStatement",
    "ForOfStatement",
    "ForStatement",
    "FunctionDeclaration",
    "FunctionExpression",
    "Identifier",
    "IfStatement",
    "ImportAttribute",
    "ImportDeclaration",
    "ImportDefaultSpecifier",
    "ImportExpression",
    "ImportNamespaceSpecifier",
    "ImportSpecifier",
    "LabeledStatement",
    "Literal",
    "LogicalExpression",
    "MemberExpression",
    "MetaProperty",
    "MethodDefinition",
    "NewExpression",
    "ObjectExpression",
    "ObjectPattern",
    "PrivateIdentifier",
    "Program",
    "Property",
    "PropertyDefinition",
    "RestElement",
    "ReturnStatement",
    "SequenceExpression",
    "SpreadElement",
    "StaticBlock",
    "Super",
    "SwitchCase",
    "SwitchStatement",
    "TaggedTemplateExpression",
    "TemplateElement",
    "TemplateLiteral",
    "ThisExpression",
    "ThrowStatement",
    "TryStatement",
    "UnaryExpression",
    "UpdateExpression",
    "VariableDeclaration",
    "VariableDeclarator",
    "WhileStatement",
    "WithStatement",
    "YieldExpression",
];

pub trait Sink {
    fn text(&mut self, name: &str, text: &str);
    fn optional_text(&mut self, name: &str, text: Option<&str>);
    /// The cooked text of a template chunk, unless an escape in it is malformed.
    fn cooked(&mut self, text: Option<&Text>);
    fn flag(&mut self, name: &str, value: bool);
    fn child(&mut self, name: &str, node: Option<&Node>);
    fn list<'n, 'a: 'n>(
        &mut self,
        name: &str,
        nodes: impl ExactSizeIterator<Item = Option<&'n Node<'a>>>,
    );
    fn value(&mut self, value: &Value);

    fn node_field(&mut self, name: &str, node: &Node) {
        self.child(name, Some(node));
    }

    fn nodes<'a>(&mut self, name: &str, nodes: &[Node<'a>]) {
        self.list(name, nodes.iter().map(Some));
    }
}

pub fn type_ordinal(kind: &NodeKind) -> usize {
    match kind {
        NodeKind::ArrayExpression(_) => 0,
        NodeKind::ArrayPattern(_) => 1,
        NodeKind::ArrowFunctionExpression(_) => 2,
        NodeKind::AssignmentExpression { .. } => 3,
        NodeKind::AssignmentPattern { .. } => 4,
        NodeKind::AwaitExpression(_) => 5,
        NodeKind::BinaryExpression { .. } => 6,
        NodeKind::BlockStatement(_) => 7,
        NodeKind::BreakStatement(_) => 8,
        NodeKind::CallExpression { .. } => 9,
        NodeKind::CatchClause { .. } => 10,
        NodeKind::ChainExpression(_) => 11,
        NodeKind::ClassBody(_) => 12,
        NodeKind::ClassDeclaration(_) => 13,
        NodeKind::ClassExpression(_) => 14,
        NodeKind::ConditionalExpression { .. } => 15,
        NodeKind::ContinueStatement(_) => 16,
        NodeKind::DebuggerStatement => 17,
        NodeKind::DoWhileStatement { .. } => 18,
        NodeKind::EmptyStatement => 19,
        NodeKind::ExportAllDeclaration { .. } => 20,
        NodeKind::ExportDefaultDeclaration(_) => 21,
        NodeKind::ExportNamedDeclaration { .. } => 22,
        NodeKind::ExportSpecifier { .. } => 23,
        NodeKind::ExpressionStatement { .. } => 24,
        NodeKind::ForInStatement { .. } => 25,
        NodeKind::ForOfStatement { .. } => 26,
        NodeKind::ForStatement { .. } => 27,
        NodeKind::FunctionDeclaration(_) => 28,
        NodeKind::FunctionExpression(_) => 29,
        NodeKind::Identifier(_) => 30,
        NodeKind::IfStatement { .. } => 31,
        NodeKind::ImportAttribute { .. } => 32,
        NodeKind::ImportDeclaration { .. } => 33,
        NodeKind::ImportDefaultSpecifier(_) => 34,
        NodeKind::ImportExpression { .. } => 35,
        NodeKind::ImportNamespaceSpecifier(_) => 36,
        NodeKind::ImportSpecifier { .. } => 37,
        NodeKind::LabeledStatement { .. } => 38,
        NodeKind::Literal { .. } => 39,
        NodeKind::LogicalExpression { .. } => 40,
        NodeKind::MemberExpression { .. } => 41,
        NodeKind::MetaProperty { .. } => 42,
        NodeKind::MethodDefinition(..) => 43,
        NodeKind::NewExpression { .. } => 44,
        NodeKind::ObjectExpression(_) => 45,
        NodeKind::ObjectPattern(_) => 46,
        NodeKind::PrivateIdentifier(_) => 47,
        NodeKind::Program { .. } => 48,
        NodeKind::Property(_) => 49,
        NodeKind::PropertyDefinition(_) => 50,
        NodeKind::RestElement(_) => 51,
        NodeKind::ReturnStatement(_) => 52,
        NodeKind::SequenceExpression(_) => 53,
        NodeKind::SpreadElement(_) => 54,
        NodeKind::StaticBlock(_) => 55,
        NodeKind::Super => 56,
        NodeKind::SwitchCase { .. } => 57,
        NodeKind::SwitchStatement { .. } => 58,
        NodeKind::TaggedTemplateExpression { .. } => 59,
        NodeKind::TemplateElement { .. } => 60,
        NodeKind::TemplateLiteral { .. } => 61,
        NodeKind::ThisExpression => 62,
        NodeKind::ThrowStatement(_) => 63,
        NodeKind::TryStatement { .. } => 64,
        NodeKind::UnaryExpression { .. } => 65,
        NodeKind::UpdateExpression { .. } => 66,
        NodeKind::VariableDeclaration { .. } => 67,
        NodeKind::VariableDeclarator { .. } => 68,
        NodeKind::WhileStatement { .. } => 69,
        NodeKind::WithStatement { .. } => 70,
        NodeKind::YieldExpression { .. } => 71,
    }
}

pub fn fields<S: Sink>(kind: &NodeKind, sink: &mut S) {
    match kind {
        NodeKind::Program { source_type, body } => {
            sink.text("sourceType", source_type);
            sink.nodes("body", body);
        }
        NodeKind::BlockStatement(body)
        | NodeKind::ClassBody(body)
        | NodeKind::StaticBlock(body) => sink.nodes("body", body),
        NodeKind::EmptyStatement
        | NodeKind::DebuggerStatement
        | NodeKind::ThisExpression
        | NodeKind::Super => {}
        NodeKind::ExpressionStatement {
            expression,
            directive,
        } => {
            sink.node_field("expression", expression);
            sink.optional_text("directive", *directive);
        }
        NodeKind::ChainExpression(expression) => sink.node_field("expression", expression),
        NodeKind::IfStatement {
            test,
            consequent,
            alternate,
        } => {
            sink.node_field("test", test);
            sink.node_field("consequent", consequent);
            sink.child("alternate", alternate.as_deref());
        }
        NodeKind::ConditionalExpression {
            test,
            consequent,
            alternate,
        } => {
            sink.node_field("test", test);
            sink.node_field("consequent", consequent);
            sink.node_field("alternate", alternate);
        }
        NodeKind::LabeledStatement { label, body } => {
            sink.node_field("label", label);
            sink.node_field("body", body);
        }
        NodeKind::BreakStatement(label) | NodeKind::ContinueStatement(label) => {
            sink.child("label", label.as_deref())
        }
        NodeKind::WithStatement { object, body } => {
            sink.node_field("object", object);
            sink.node_field("body", body);
        }
        NodeKind::SwitchStatement {
            discriminant,
            cases,
        } => {
            sink.node_field("discriminant", discriminant);
            sink.nodes("cases", cases);
        }
        NodeKind::SwitchCase { test, consequent } => {
            sink.child("test", test.as_deref());
            sink.nodes("consequent", consequent);
        }
        NodeKind::ReturnStatement(argument) => sink.child("argument", argument.as_deref()),
        NodeKind::ThrowStatement(argument)
        | NodeKind::SpreadElement(argument)
        | NodeKind::RestElement(argument)
        | NodeKind::AwaitExpression(argument) => sink.node_field("argument", argument),
        NodeKind::TryStatement {
            block,
            handler,
            finalizer,
        } => {
            sink.node_field("block", block);
            sink.child("handler", handler.as_deref());
            sink.child("finalizer", finalizer.as_deref());
        }
        NodeKind::CatchClause { param, body } => {
            sink.child("param", param.as_deref());
            sink.node_field("body", body);
        }
        NodeKind::WhileStatement { test, body } => {
            sink.node_field("test", test);
            sink.node_field("body", body);
        }
        NodeKind::DoWhileStatement { body, test } => {
            sink.node_field("body", body);
            sink.node_field("test", test);
        }
        NodeKind::ForStatement {
            init,
            test,
            update,
            body,
        } => {
            sink.child("init", init.as_deref());
            sink.child("test", test.as_deref());
            sink.child("update", update.as_deref());
            sink.node_field("body", body);
        }
        NodeKind::ForInStatement { left, right, body } => {
            sink.node_field("left", left);
            sink.node_field("right", right);
            sink.node_field("body", body);
        }
        NodeKind::ForOfStatement {
            is_await,
            left,
            right,
            body,
        } => {
            sink.flag("await", *is_await);
            sink.node_field("left", left);
            sink.node_field("right", right);
            sink.node_field("body", body);
        }
        NodeKind::FunctionDeclaration(function)
        | NodeKind::FunctionExpression(function)
        | NodeKind::ArrowFunctionExpression(function) => {
            sink.child("id", function.id.as_deref());
            sink.flag("generator", function.generator);
            sink.flag("async", function.is_async);
            sink.flag("expression", function.expression);
            sink.nodes("params", &function.params);
            sink.node_field("body", &function.body);
        }
        NodeKind::VariableDeclaration { kind, declarations } => {
            sink.text("kind", kind.name());
            sink.nodes("declarations", declarations);
        }
        NodeKind::VariableDeclarator { id, init } => {
            sink.node_field("id", id);
            sink.child("init", init.as_deref());
        }
        NodeKind::ClassDeclaration(class) | NodeKind::ClassExpression(class) => {
            sink.child("id", class.id.as_deref());
            sink.child("superClass", class.super_class.as_deref());
            sink.node_field("body", &class.body);
        }
        NodeKind::MethodDefinition(kind, member) => class_member(Some(*kind), member, sink),
        NodeKind::PropertyDefinition(member) => class_member(None, member, sink),
        NodeKind::ImportDeclaration {
            specifiers,
            source,
            attributes,
        } => {
            sink.nodes("specifiers", specifiers);
            sink.node_field("source", source);
            sink.nodes("attributes", attributes);
        }
        NodeKind::ImportSpecifier { imported, local } => {
            sink.node_field("imported", imported);
            sink.node_field("local", local);
        }
        NodeKind::ImportDefaultSpecifier(local) | NodeKind::ImportNamespaceSpecifier(local) => {
            sink.node_field("local", local)
        }
        NodeKind::ImportAttribute { key, value } => {
            sink.node_field("key", key);
            sink.node_field("value", value);
        }
        NodeKind::ExportNamedDeclaration {
            declaration,
            specifiers,
            source,
            attributes,
        } => {
            sink.child("declaration", declaration.as_deref());
            sink.nodes("specifiers", specifiers);
            sink.child("source", source.as_deref());
            sink.nodes("attributes", attributes);
        }
        NodeKind::ExportSpecifier { local, exported } => {
            sink.node_field("local", local);
            sink.node_field("exported", exported);
        }
        NodeKind::ExportDefaultDeclaration(declaration) => {
            sink.node_field("declaration", declaration)
        }
        NodeKind::ExportAllDeclaration {
            exported,
            source,
            attributes,
        } => {
            sink.child("exported", exported.as_deref());
            sink.node_field("source", source);
            sink.nodes("attributes", attributes);
        }
        NodeKind::Identifier(name) | NodeKind::PrivateIdentifier(name) => sink.text("name", name),
        NodeKind::Literal { value, raw } => {
            sink.value(value);
            sink.text("raw", raw);
        }
        NodeKind::ArrayExpression(elements) | NodeKind::ArrayPattern(elements) => {
            sink.list("elements", elements.iter().map(Option::as_ref));
        }
        NodeKind::ObjectExpression(properties) | NodeKind::ObjectPattern(properties) => {
            sink.nodes("properties", properties)
        }
        NodeKind::Property(property) => {
            sink.text("kind", property.kind.name());
            sink.flag("method", property.method);
            sink.flag("shorthand", property.shorthand);
            sink.flag("computed", property.computed);
            sink.node_field("key", &property.key);
            sink.node_field("value", &property.value);
        }
        NodeKind::TemplateLiteral {
            quasis,
            expressions,
        } => {
            sink.nodes("quasis", quasis);
            sink.nodes("expressions", expressions);
        }
        NodeKind::TemplateElement { raw, cooked, tail } => {
            sink.text("raw", raw);
            sink.cooked(cooked.as_ref());
            sink.flag("tail", *tail);
        }
        NodeKind::TaggedTemplateExpression { tag, quasi } => {
            sink.node_field("tag", tag);
            sink.node_field("quasi", quasi);
        }
        NodeKind::MemberExpression {
            object,
            property,
            computed,
            optional,
        } => {
            sink.node_field("object", object);
            sink.node_field("property", property);
            sink.flag("computed", *computed);
            sink.flag("optional", *optional);
        }
        NodeKind::CallExpression {
            callee,
            arguments,
            optional,
        } => {
            sink.node_field("callee", callee);
            sink.nodes("arguments", arguments);
            sink.flag("optional", *optional);
        }
        NodeKind::NewExpression { callee, arguments } => {
            sink.node_field("callee", callee);
            sink.nodes("arguments", arguments);
        }
        NodeKind::UnaryExpression { operator, argument } => {
            sink.text("operator", operator);
            sink.flag("prefix", true);
            sink.node_field("argument", argument);
        }
        NodeKind::UpdateExpression {
            operator,
            prefix,
            argument,
        } => {
            sink.text("operator", operator);
            sink.flag("prefix", *prefix);
            sink.node_field("argument", argument);
        }
        NodeKind::BinaryExpression {
            operator,
            left,
            right,
        }
        | NodeKind::LogicalExpression {
            operator,
            left,
            right,
        }
        | NodeKind::AssignmentExpression {
            operator,
            left,
            right,
        } => {
            sink.text("operator", operator);
            sink.node_field("left", left);
            sink.node_field("right", right);
        }
        NodeKind::AssignmentPattern { left, right } => {
            sink.node_field("left", left);
            sink.node_field("right", right);
        }
        NodeKind::SequenceExpression(expressions) => sink.nodes("expressions", expressions),
        NodeKind::YieldExpression { delegate, argument } => {
            sink.flag("delegate", *delegate);
            sink.child("argument", argument.as_deref());
        }
        NodeKind::ImportExpression { source, options } => {
            sink.node_field("source", source);
            sink.child("options", options.as_deref());
        }
        NodeKind::MetaProperty { meta, property } => {
            sink.node_field("meta", meta);
            sink.node_field("property", property);
        }
    }
}

/// Only methods have a kind.
fn class_member<S: Sink>(kind: Option<MethodKind>, member: &ClassMember, sink: &mut S) {
    if let Some(kind) = kind {
        sink.text("kind", kind.name());
    }
    sink.flag("static", member.is_static);
    sink.flag("computed", member.computed);
    sink.node_field("key", &member.key);
    sink.child("value", member.value.as_ref());
}
