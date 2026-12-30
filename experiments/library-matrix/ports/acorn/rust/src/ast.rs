//! The ESTree node types. One `Node` carries the span and its `NodeKind` the fields, so that a
//! parsed expression becomes a pattern by replacing its kind in place, as acorn does.

use std::borrow::Cow;

use mires::JsValue;

use crate::source::{Position, SourceLocation};
use crate::text::Text;

pub type Child<'a> = Box<Node<'a>>;
pub type OptionalChild<'a> = Option<Box<Node<'a>>>;

/// `start` and `end` are byte offsets; the walk reports them as UTF-16 offsets.
pub struct Node<'a> {
    pub start: usize,
    pub end: usize,
    pub loc: Option<Box<SourceLocation>>,
    pub range: Option<Box<(usize, usize)>>,
    pub kind: NodeKind<'a>,
}

/// Where a node starts: acorn's `startPos` and `startLoc` pair.
#[derive(Clone, Copy)]
pub struct Mark {
    pub start: usize,
    pub loc: Position,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VariableKind {
    Var,
    Let,
    Const,
    Using,
    AwaitUsing,
}

impl VariableKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Var => "var",
            Self::Let => "let",
            Self::Const => "const",
            Self::Using => "using",
            Self::AwaitUsing => "await using",
        }
    }

    pub fn is_using(self) -> bool {
        matches!(self, Self::Using | Self::AwaitUsing)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MethodKind {
    Constructor,
    Method,
    Get,
    Set,
}

impl MethodKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Constructor => "constructor",
            Self::Method => "method",
            Self::Get => "get",
            Self::Set => "set",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind {
    Init,
    Get,
    Set,
}

impl PropertyKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::Get => "get",
            Self::Set => "set",
        }
    }
}

#[derive(Clone)]
pub enum Value<'a> {
    Null,
    Boolean(bool),
    Number(f64),
    String(Text<'a>),
    /// The decimal digits of the value.
    BigInt(String),
    RegExp(RegExp<'a>),
}

#[derive(Clone)]
pub struct RegExp<'a> {
    pub pattern: &'a str,
    pub flags: Cow<'a, str>,
    /// `None` when the host's `RegExp` constructor refuses the literal.
    pub value: Option<JsValue>,
}

pub struct Function<'a> {
    pub id: OptionalChild<'a>,
    pub generator: bool,
    pub is_async: bool,
    /// Whether the body of an arrow function is an expression.
    pub expression: bool,
    pub params: Vec<Node<'a>>,
    pub body: Child<'a>,
}

pub struct Class<'a> {
    pub id: OptionalChild<'a>,
    pub super_class: OptionalChild<'a>,
    pub body: Child<'a>,
}

pub struct Property<'a> {
    pub kind: PropertyKind,
    pub method: bool,
    pub shorthand: bool,
    pub computed: bool,
    pub key: Node<'a>,
    pub value: Node<'a>,
}

pub struct ClassMember<'a> {
    pub is_static: bool,
    pub computed: bool,
    pub key: Node<'a>,
    pub value: Option<Node<'a>>,
}

pub enum NodeKind<'a> {
    ArrayExpression(Vec<Option<Node<'a>>>),
    ArrayPattern(Vec<Option<Node<'a>>>),
    ArrowFunctionExpression(Box<Function<'a>>),
    AssignmentExpression {
        operator: &'a str,
        left: Child<'a>,
        right: Child<'a>,
    },
    AssignmentPattern {
        left: Child<'a>,
        right: Child<'a>,
    },
    AwaitExpression(Child<'a>),
    BinaryExpression {
        operator: &'a str,
        left: Child<'a>,
        right: Child<'a>,
    },
    BlockStatement(Vec<Node<'a>>),
    BreakStatement(OptionalChild<'a>),
    CallExpression {
        callee: Child<'a>,
        arguments: Vec<Node<'a>>,
        optional: bool,
    },
    CatchClause {
        param: OptionalChild<'a>,
        body: Child<'a>,
    },
    ChainExpression(Child<'a>),
    ClassBody(Vec<Node<'a>>),
    ClassDeclaration(Class<'a>),
    ClassExpression(Class<'a>),
    ConditionalExpression {
        test: Child<'a>,
        consequent: Child<'a>,
        alternate: Child<'a>,
    },
    ContinueStatement(OptionalChild<'a>),
    DebuggerStatement,
    DoWhileStatement {
        body: Child<'a>,
        test: Child<'a>,
    },
    EmptyStatement,
    ExportAllDeclaration {
        exported: OptionalChild<'a>,
        source: Child<'a>,
        attributes: Vec<Node<'a>>,
    },
    ExportDefaultDeclaration(Child<'a>),
    ExportNamedDeclaration {
        declaration: OptionalChild<'a>,
        specifiers: Vec<Node<'a>>,
        source: OptionalChild<'a>,
        attributes: Vec<Node<'a>>,
    },
    ExportSpecifier {
        local: Child<'a>,
        exported: Child<'a>,
    },
    ExpressionStatement {
        expression: Child<'a>,
        directive: Option<&'a str>,
    },
    ForInStatement {
        left: Child<'a>,
        right: Child<'a>,
        body: Child<'a>,
    },
    ForOfStatement {
        is_await: bool,
        left: Child<'a>,
        right: Child<'a>,
        body: Child<'a>,
    },
    ForStatement {
        init: OptionalChild<'a>,
        test: OptionalChild<'a>,
        update: OptionalChild<'a>,
        body: Child<'a>,
    },
    FunctionDeclaration(Box<Function<'a>>),
    FunctionExpression(Box<Function<'a>>),
    Identifier(Cow<'a, str>),
    IfStatement {
        test: Child<'a>,
        consequent: Child<'a>,
        alternate: OptionalChild<'a>,
    },
    ImportAttribute {
        key: Child<'a>,
        value: Child<'a>,
    },
    ImportDeclaration {
        specifiers: Vec<Node<'a>>,
        source: Child<'a>,
        attributes: Vec<Node<'a>>,
    },
    ImportDefaultSpecifier(Child<'a>),
    ImportExpression {
        source: Child<'a>,
        options: OptionalChild<'a>,
    },
    ImportNamespaceSpecifier(Child<'a>),
    ImportSpecifier {
        imported: Child<'a>,
        local: Child<'a>,
    },
    LabeledStatement {
        label: Child<'a>,
        body: Child<'a>,
    },
    Literal {
        value: Value<'a>,
        raw: &'a str,
    },
    LogicalExpression {
        operator: &'a str,
        left: Child<'a>,
        right: Child<'a>,
    },
    MemberExpression {
        object: Child<'a>,
        property: Child<'a>,
        computed: bool,
        optional: bool,
    },
    MetaProperty {
        meta: Child<'a>,
        property: Child<'a>,
    },
    MethodDefinition(MethodKind, Box<ClassMember<'a>>),
    NewExpression {
        callee: Child<'a>,
        arguments: Vec<Node<'a>>,
    },
    ObjectExpression(Vec<Node<'a>>),
    ObjectPattern(Vec<Node<'a>>),
    PrivateIdentifier(Cow<'a, str>),
    Program {
        source_type: &'static str,
        body: Vec<Node<'a>>,
    },
    Property(Box<Property<'a>>),
    PropertyDefinition(Box<ClassMember<'a>>),
    RestElement(Child<'a>),
    ReturnStatement(OptionalChild<'a>),
    SequenceExpression(Vec<Node<'a>>),
    SpreadElement(Child<'a>),
    StaticBlock(Vec<Node<'a>>),
    Super,
    SwitchCase {
        test: OptionalChild<'a>,
        consequent: Vec<Node<'a>>,
    },
    SwitchStatement {
        discriminant: Child<'a>,
        cases: Vec<Node<'a>>,
    },
    TaggedTemplateExpression {
        tag: Child<'a>,
        quasi: Child<'a>,
    },
    TemplateElement {
        raw: Cow<'a, str>,
        cooked: Option<Text<'a>>,
        tail: bool,
    },
    TemplateLiteral {
        quasis: Vec<Node<'a>>,
        expressions: Vec<Node<'a>>,
    },
    ThisExpression,
    ThrowStatement(Child<'a>),
    TryStatement {
        block: Child<'a>,
        handler: OptionalChild<'a>,
        finalizer: OptionalChild<'a>,
    },
    UnaryExpression {
        operator: &'a str,
        argument: Child<'a>,
    },
    UpdateExpression {
        operator: &'a str,
        prefix: bool,
        argument: Child<'a>,
    },
    VariableDeclaration {
        kind: VariableKind,
        declarations: Vec<Node<'a>>,
    },
    VariableDeclarator {
        id: Child<'a>,
        init: OptionalChild<'a>,
    },
    WhileStatement {
        test: Child<'a>,
        body: Child<'a>,
    },
    WithStatement {
        object: Child<'a>,
        body: Child<'a>,
    },
    YieldExpression {
        delegate: bool,
        argument: OptionalChild<'a>,
    },
}

impl<'a> Node<'a> {
    pub fn identifier(&self) -> Option<&Cow<'a, str>> {
        match &self.kind {
            NodeKind::Identifier(name) => Some(name),
            _ => None,
        }
    }

    pub fn is_identifier(&self, expected: &str) -> bool {
        self.identifier().is_some_and(|name| name == expected)
    }

    pub fn is_arrow(&self) -> bool {
        matches!(self.kind, NodeKind::ArrowFunctionExpression(_))
    }

    /// Whether a non-computed property or member key spells `name`.
    pub fn is_key(&self, name: &str) -> bool {
        match &self.kind {
            NodeKind::Identifier(text) => text == name,
            NodeKind::Literal {
                value: Value::String(text),
                ..
            } => text.is_utf8(name),
            _ => false,
        }
    }
}

/// A module declaration refers to the same identifier or string twice (`export { a }`), and a
/// shorthand property has its key as its value.
impl Clone for Node<'_> {
    fn clone(&self) -> Self {
        let kind = match &self.kind {
            NodeKind::Identifier(name) => NodeKind::Identifier(name.clone()),
            NodeKind::Literal { value, raw } => NodeKind::Literal {
                value: value.clone(),
                raw,
            },
            _ => unreachable!("only names are shared between two parents"),
        };
        Self {
            start: self.start,
            end: self.end,
            loc: self.loc.clone(),
            range: self.range.clone(),
            kind,
        }
    }
}
