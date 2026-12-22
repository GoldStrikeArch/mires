//! Core JavaScript AST types, operator precedence, and loop views.

use std::fmt;

use super::build::is_plain_ident;
use super::print::{expr_to_string, stmt_to_string};
use super::prop::{PropKey, PropName, PROTO_KEY};

/// Precedence levels, from loosest to tightest binding.
///
/// The numbers only matter relative to each other. An expression is parenthesized when its
/// level is lower than the level its parent requires in that position.
pub(super) const PREC_SEQ: u8 = 1;
pub(super) const PREC_ASSIGN: u8 = 2;
pub(super) const PREC_COND: u8 = 3;
pub(super) const PREC_OR: u8 = 5;
pub(super) const PREC_AND: u8 = 6;
pub(super) const PREC_BIT_OR: u8 = 7;
pub(super) const PREC_BIT_XOR: u8 = 8;
pub(super) const PREC_BIT_AND: u8 = 9;
pub(super) const PREC_EQ: u8 = 10;
pub(super) const PREC_REL: u8 = 11;
pub(super) const PREC_SHIFT: u8 = 12;
pub(super) const PREC_ADD: u8 = 13;
pub(super) const PREC_MUL: u8 = 14;
pub(super) const PREC_UNARY: u8 = 16;
pub(super) const PREC_CALL: u8 = 18;
pub(super) const PREC_PRIMARY: u8 = 20;

/// A prefix operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnOp {
    /// `-x`
    Neg,
    /// `+x`
    Pos,
    /// `!x`
    Not,
    /// `~x`
    BitNot,
    /// `typeof x`
    TypeOf,
    /// `void x`
    Void,
}

impl UnOp {
    /// The operator token, including a trailing space for word operators.
    pub fn symbol(self) -> &'static str {
        match self {
            UnOp::Neg => "-",
            UnOp::Pos => "+",
            UnOp::Not => "!",
            UnOp::BitNot => "~",
            UnOp::TypeOf => "typeof ",
            UnOp::Void => "void ",
        }
    }
}

impl fmt::Display for UnOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol().trim_end())
    }
}

/// An infix operator. Every operator here is left associative.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    Instanceof,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
}

impl BinOp {
    /// The operator token.
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Rem => "%",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::StrictEq => "===",
            BinOp::StrictNe => "!==",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Instanceof => "instanceof",
            BinOp::And => "&&",
            BinOp::Or => "||",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
            BinOp::UShr => ">>>",
        }
    }

    /// The precedence level of the operator.
    pub fn prec(self) -> u8 {
        match self {
            BinOp::Mul | BinOp::Div | BinOp::Rem => PREC_MUL,
            BinOp::Add | BinOp::Sub => PREC_ADD,
            BinOp::Shl | BinOp::Shr | BinOp::UShr => PREC_SHIFT,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Instanceof => PREC_REL,
            BinOp::Eq | BinOp::Ne | BinOp::StrictEq | BinOp::StrictNe => PREC_EQ,
            BinOp::BitAnd => PREC_BIT_AND,
            BinOp::BitXor => PREC_BIT_XOR,
            BinOp::BitOr => PREC_BIT_OR,
            BinOp::And => PREC_AND,
            BinOp::Or => PREC_OR,
        }
    }
}

impl fmt::Display for BinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// An operator usable in a compound assignment (`target op= value`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompoundOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    And,
    Or,
}

impl CompoundOp {
    /// The operator token written before `=`.
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::Shl => "<<",
            Self::Shr => ">>",
            Self::UShr => ">>>",
            Self::And => "&&",
            Self::Or => "||",
        }
    }

    /// The corresponding binary operator.
    pub const fn to_bin_op(self) -> BinOp {
        match self {
            Self::Add => BinOp::Add,
            Self::Sub => BinOp::Sub,
            Self::Mul => BinOp::Mul,
            Self::Div => BinOp::Div,
            Self::Rem => BinOp::Rem,
            Self::BitAnd => BinOp::BitAnd,
            Self::BitOr => BinOp::BitOr,
            Self::BitXor => BinOp::BitXor,
            Self::Shl => BinOp::Shl,
            Self::Shr => BinOp::Shr,
            Self::UShr => BinOp::UShr,
            Self::And => BinOp::And,
            Self::Or => BinOp::Or,
        }
    }
}

impl From<CompoundOp> for BinOp {
    fn from(op: CompoundOp) -> BinOp {
        op.to_bin_op()
    }
}

impl TryFrom<BinOp> for CompoundOp {
    type Error = ();

    fn try_from(op: BinOp) -> Result<Self, ()> {
        Ok(match op {
            BinOp::Add => Self::Add,
            BinOp::Sub => Self::Sub,
            BinOp::Mul => Self::Mul,
            BinOp::Div => Self::Div,
            BinOp::Rem => Self::Rem,
            BinOp::BitAnd => Self::BitAnd,
            BinOp::BitOr => Self::BitOr,
            BinOp::BitXor => Self::BitXor,
            BinOp::Shl => Self::Shl,
            BinOp::Shr => Self::Shr,
            BinOp::UShr => Self::UShr,
            BinOp::And => Self::And,
            BinOp::Or => Self::Or,
            _ => return Err(()),
        })
    }
}

impl fmt::Display for CompoundOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// The body of an arrow function.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrowBody {
    /// A single expression, printed on one line.
    Expr(Box<Expr>),
    /// A statement block, printed over several lines.
    Block(Vec<Stmt>),
}

/// A valid JavaScript assignment target (left-hand side of `=` or `op=`).
///
/// Restricting assignment targets to identifiers, checked non-`"__proto__"` member accesses, and
/// computed index accesses makes invalid JavaScript such as `(a + b) = 1` and accidental
/// `obj.__proto__ = v` prototype mutations unrepresentable at compile time:
///
/// ```compile_fail
/// use mires_jsast::jsast::{self, BinOp};
///
/// let invalid_lhs = jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"));
/// let _ = jsast::assign(invalid_lhs, jsast::num(1));
/// ```
///
/// ```compile_fail
/// use mires_jsast::jsast::{self, AssignTarget};
///
/// let dynamic_key = String::from("__proto__");
/// let _ = AssignTarget::Member {
///     object: Box::new(jsast::id("obj")),
///     prop: dynamic_key,
/// };
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum AssignTarget {
    /// A variable identifier (`name`).
    Ident(String),
    /// A property access (`obj.prop` or `obj["prop"]`) whose key is guaranteed never to be
    /// `"__proto__"`.
    Member { object: Box<Expr>, prop: PropName },
    /// A computed element/property access (`obj[index]`).
    Index(Box<Expr>, Box<Expr>),
}

impl AssignTarget {
    /// An identifier assignment target (`name`).
    pub fn ident(name: impl Into<String>) -> Self {
        Self::Ident(name.into())
    }

    /// A property assignment target (`obj.name` or `obj["name"]`) from a compile-time-known
    /// non-`"__proto__"` property name.
    ///
    /// # Panics
    ///
    /// Panics if `name == "__proto__"`. For runtime property names, construct a checked
    /// [`PropName`] and pass it to [`Self::member_prop`] (or [`super::assign_member`]).
    #[track_caller]
    pub fn member(obj: Expr, name: &'static str) -> Self {
        Self::Member {
            object: Box::new(obj),
            prop: PropName::from_static(name),
        }
    }

    /// A property assignment target (`obj.prop` or `obj["prop"]`) from a checked [`PropName`].
    pub fn member_prop(obj: Expr, prop: PropName) -> Self {
        Self::Member {
            object: Box::new(obj),
            prop,
        }
    }

    /// A computed index assignment target (`obj[index]`), canonicalized to `obj.prop` when
    /// `index` is a plain identifier string literal other than `"__proto__"` (matching
    /// [`super::index`] while preserving [`AssignTarget::Member`]'s non-`"__proto__"` invariant).
    pub fn index(obj: Expr, index: Expr) -> Self {
        if let Expr::Str(name) = &index {
            if is_plain_ident(name) {
                if let Some(prop) = PropName::from_str_checked(name) {
                    return Self::Member {
                        object: Box::new(obj),
                        prop,
                    };
                }
            }
        }
        Self::Index(Box::new(obj), Box::new(index))
    }

    /// Converts an expression into an assignment target if it is a valid non-`"__proto__"` member,
    /// identifier, or computed index lvalue, returning the original expression in `Err` otherwise.
    pub fn try_from_expr(expr: Expr) -> Result<Self, Expr> {
        match expr {
            Expr::Ident(name) => Ok(Self::Ident(name)),
            Expr::Member(object, name) => match PropName::try_new(name) {
                Some(prop) => Ok(Self::Member { object, prop }),
                None => Err(Expr::Member(object, PROTO_KEY.to_owned())),
            },
            Expr::Index(obj, idx) => Ok(Self::Index(obj, idx)),
            other => Err(other),
        }
    }

    /// Converts this target into the equivalent expression.
    pub fn into_expr(self) -> Expr {
        match self {
            Self::Ident(name) => Expr::Ident(name),
            Self::Member { object, prop } => Expr::Member(object, prop.into_string()),
            Self::Index(obj, idx) => Expr::Index(obj, idx),
        }
    }

    /// Clones this target as the equivalent expression.
    pub fn to_expr(&self) -> Expr {
        match self {
            Self::Ident(name) => Expr::Ident(name.clone()),
            Self::Member { object, prop } => Expr::Member(object.clone(), prop.as_str().to_owned()),
            Self::Index(obj, idx) => Expr::Index(obj.clone(), idx.clone()),
        }
    }

    /// Returns the identifier name if this target is [`AssignTarget::Ident`].
    pub fn as_ident(&self) -> Option<&str> {
        match self {
            Self::Ident(name) => Some(name.as_str()),
            _ => None,
        }
    }

    /// Mutably borrows the identifier name if this target is [`AssignTarget::Ident`].
    pub fn as_ident_mut(&mut self) -> Option<&mut String> {
        match self {
            Self::Ident(name) => Some(name),
            _ => None,
        }
    }
}

impl TryFrom<Expr> for AssignTarget {
    type Error = Expr;

    fn try_from(expr: Expr) -> Result<Self, Expr> {
        Self::try_from_expr(expr)
    }
}

impl From<AssignTarget> for Expr {
    fn from(target: AssignTarget) -> Expr {
        target.into_expr()
    }
}

/// An argument in a call or `new` expression, or an element in an array literal.
///
/// Keeping `...expr` out of [`Expr`] makes spread syntax in illegal expression positions
/// (such as `(...x) + 1` or `return ...x`) unrepresentable at compile time:
///
/// ```compile_fail
/// use mires_jsast::jsast::{self, BinOp};
///
/// let _ = jsast::binary(BinOp::Add, jsast::spread(jsast::id("x")), jsast::num(1));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum ArgOrElem {
    /// An ordinary value expression (`expr`).
    Value(Expr),
    /// A spread argument or element (`...expr`).
    Spread(Expr),
}

impl ArgOrElem {
    /// Borrows the underlying expression regardless of whether it is spread.
    pub fn expr(&self) -> &Expr {
        match self {
            Self::Value(expr) | Self::Spread(expr) => expr,
        }
    }

    /// Mutably borrows the underlying expression regardless of whether it is spread.
    pub fn expr_mut(&mut self) -> &mut Expr {
        match self {
            Self::Value(expr) | Self::Spread(expr) => expr,
        }
    }

    /// Borrows the inner expression if this is a plain [`ArgOrElem::Value`] (not a spread).
    pub fn as_value(&self) -> Option<&Expr> {
        match self {
            Self::Value(expr) => Some(expr),
            Self::Spread(_) => None,
        }
    }

    /// Mutably borrows the inner expression if this is a plain [`ArgOrElem::Value`].
    pub fn as_value_mut(&mut self) -> Option<&mut Expr> {
        match self {
            Self::Value(expr) => Some(expr),
            Self::Spread(_) => None,
        }
    }

    /// Consumes `self` and returns the inner expression if this is [`ArgOrElem::Value`].
    pub fn into_value(self) -> Option<Expr> {
        match self {
            Self::Value(expr) => Some(expr),
            Self::Spread(_) => None,
        }
    }

    /// Consumes `self` and returns the underlying expression regardless of spread.
    pub fn into_expr(self) -> Expr {
        match self {
            Self::Value(expr) | Self::Spread(expr) => expr,
        }
    }

    /// Returns `true` if this is [`ArgOrElem::Spread`].
    pub const fn is_spread(&self) -> bool {
        matches!(self, Self::Spread(_))
    }
}

impl From<Expr> for ArgOrElem {
    fn from(expr: Expr) -> Self {
        Self::Value(expr)
    }
}

/// A JavaScript expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A number literal, formatted with the shortest representation that round trips.
    Num(f64),
    /// A `BigInt` literal: the decimal digits, printed with the trailing `n`. Holds text rather
    /// than an integer because 128 bit literals have to survive unrounded.
    BigInt(String),
    /// A string literal. The printer adds the quotes and the escapes.
    Str(String),
    /// `true` or `false`.
    Bool(bool),
    /// `undefined`.
    Undefined,
    /// `null`.
    Null,
    /// An identifier, emitted verbatim. Use [`super::sanitize_ident`] on names from Rust.
    Ident(String),
    /// `obj.name`, or `obj["name"]` when the name is not a plain identifier.
    Member(Box<Expr>, String),
    /// `obj[index]`.
    Index(Box<Expr>, Box<Expr>),
    /// `callee(args...)`.
    Call(Box<Expr>, Vec<ArgOrElem>),
    /// `new callee(args...)`.
    New(Box<Expr>, Vec<ArgOrElem>),
    /// A prefix operator application.
    Unary(UnOp, Box<Expr>),
    /// An infix operator application.
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `target = value`.
    Assign(AssignTarget, Box<Expr>),
    /// `target op= value`.
    CompoundAssign(CompoundOp, AssignTarget, Box<Expr>),
    /// `test ? consequent : alternate`.
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    /// An object literal. [`PropKey::Proto`] prints as computed `["__proto__"]` so object
    /// literals always define own data properties; plain keys are quoted only when they are not
    /// plain identifiers.
    Object(Vec<(PropKey, Expr)>),
    /// An array literal.
    Array(Vec<ArgOrElem>),
    /// An arrow function.
    Arrow(Vec<String>, ArrowBody),
    /// A comma expression.
    Seq(Vec<Expr>),
    /// Verbatim JavaScript. Parenthesized whenever it is nested in another expression.
    Raw(String),
}

impl Expr {
    /// The precedence level of the expression.
    pub fn prec(&self) -> u8 {
        match self {
            Expr::Num(n) => {
                // A negative literal parses as a unary expression, so it binds like one.
                if n.is_sign_negative() && !n.is_nan() {
                    PREC_UNARY
                } else {
                    PREC_PRIMARY
                }
            }
            // A negative literal parses as a unary expression, so it binds like one.
            Expr::BigInt(s) => {
                if s.starts_with('-') || s.starts_with('+') {
                    PREC_UNARY
                } else {
                    PREC_PRIMARY
                }
            }
            Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Ident(_)
            | Expr::Object(_)
            | Expr::Array(_) => PREC_PRIMARY,
            Expr::Member(..) | Expr::Index(..) | Expr::Call(..) | Expr::New(..) => PREC_CALL,
            Expr::Unary(..) => PREC_UNARY,
            Expr::Binary(op, ..) => op.prec(),
            Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Arrow(..) => PREC_ASSIGN,
            Expr::Cond(..) => PREC_COND,
            Expr::Seq(_) => PREC_SEQ,
            Expr::Raw(_) => PREC_SEQ,
        }
    }

    /// Whether a `new` callee contains a call, which would swallow the argument list.
    pub(super) fn head_is_call(&self) -> bool {
        match self {
            Expr::Call(..) => true,
            Expr::Member(obj, _) => obj.head_is_call(),
            Expr::Index(obj, _) => obj.head_is_call(),
            _ => false,
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&expr_to_string(self))
    }
}

/// One clause of a [`Stmt::Switch`]: either one or more `case` labels sharing a body, or the
/// `default:` clause.
///
/// Separating `Cases` (with an explicit leading `first` label) from `Default` makes empty `case`
/// lists and the empty-`Vec` default sentinel unrepresentable at compile time:
///
/// ```compile_fail
/// use mires_jsast::jsast::SwitchCase;
///
/// let _ = SwitchCase::Cases { rest: Vec::new(), body: Vec::new() };
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum SwitchCase {
    /// One or more `case` labels sharing a body (`case first: case rest[0]: ... body`).
    Cases {
        first: Expr,
        rest: Vec<Expr>,
        /// The statements of the group, printed without an enclosing block.
        body: Vec<Stmt>,
    },
    /// The `default:` clause.
    Default {
        /// The statements of the group, printed without an enclosing block.
        body: Vec<Stmt>,
    },
}

impl SwitchCase {
    /// Constructs a single-label `case test: body` clause.
    pub fn single(test: Expr, body: Vec<Stmt>) -> Self {
        Self::Cases {
            first: test,
            rest: Vec::new(),
            body,
        }
    }

    /// Constructs a multi-label `case` clause from an explicit first label and any additional
    /// fallthrough labels sharing `body`.
    pub fn cases(first: Expr, rest: Vec<Expr>, body: Vec<Stmt>) -> Self {
        Self::Cases { first, rest, body }
    }

    /// Constructs a `default:` clause.
    pub fn default(body: Vec<Stmt>) -> Self {
        Self::Default { body }
    }

    /// Returns `true` if this is the `default:` clause.
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Default { .. })
    }

    /// Borrows the statements in this clause's body.
    pub fn body(&self) -> &[Stmt] {
        match self {
            Self::Cases { body, .. } | Self::Default { body } => body,
        }
    }

    /// Mutably borrows the statements in this clause's body.
    pub fn body_mut(&mut self) -> &mut Vec<Stmt> {
        match self {
            Self::Cases { body, .. } | Self::Default { body } => body,
        }
    }

    /// Consumes this clause and returns its body statements.
    pub fn into_body(self) -> Vec<Stmt> {
        match self {
            Self::Cases { body, .. } | Self::Default { body } => body,
        }
    }

    /// Iterates over all `case` label expressions (empty for [`SwitchCase::Default`]).
    pub fn tests(&self) -> impl Iterator<Item = &Expr> {
        let (first, rest) = match self {
            Self::Cases { first, rest, .. } => (Some(first), rest.as_slice()),
            Self::Default { .. } => (None, &[][..]),
        };
        first.into_iter().chain(rest.iter())
    }

    /// Mutably iterates over all `case` label expressions (empty for [`SwitchCase::Default`]).
    pub fn tests_mut(&mut self) -> impl Iterator<Item = &mut Expr> {
        let (first, rest) = match self {
            Self::Cases { first, rest, .. } => (Some(first), rest.as_mut_slice()),
            Self::Default { .. } => (None, &mut [][..]),
        };
        first.into_iter().chain(rest.iter_mut())
    }

    /// Number of `case` labels (`0` for [`SwitchCase::Default`], at least `1` for
    /// [`SwitchCase::Cases`]).
    pub fn test_count(&self) -> usize {
        match self {
            Self::Cases { rest, .. } => 1 + rest.len(),
            Self::Default { .. } => 0,
        }
    }
}

pub use mires_object::ident::Loc;

/// One source map entry: a position in the printed JavaScript and the [`Loc`] it came from.
///
/// `gen_line` and `gen_col` are 0 based, and the column counts UTF-16 code units — the unit the
/// source map format is defined in, and the one a browser's own view of the file uses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mapping {
    pub gen_line: u32,
    pub gen_col: u32,
    pub loc: Loc,
    /// The original Rust name of the identifier printed here, for the map's `names` table.
    pub name: Option<String>,
}

/// A JavaScript statement.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// An expression evaluated for its effect.
    ExprStmt(Expr),
    /// `let name;` or `let name = init;`.
    Let(String, Option<Expr>),
    /// `let a = 1, b, c = 3;`.
    Lets(Vec<(String, Option<Expr>)>),
    /// `const name = init;`.
    Const(String, Expr),
    /// `return;` or `return value;`.
    Return(Option<Expr>),
    /// `if (test) { .. }` with an optional `else` branch. An `else` branch holding a single
    /// [`Stmt::If`] is printed as an `else if` chain.
    If(Expr, Vec<Stmt>, Option<Vec<Stmt>>),
    /// `switch (disc) { .. }`.
    Switch(Expr, Vec<SwitchCase>),
    /// `label: stmt`.
    Labeled(String, Box<Stmt>),
    /// `for (;;) { .. }`, the trampoline loop. Labeled loops wrap this in [`Stmt::Labeled`].
    LoopForever(Vec<Stmt>),
    /// `while (test) { .. }`.
    While(Expr, Vec<Stmt>),
    /// `continue;` or `continue label;`.
    Continue(Option<String>),
    /// `break;` or `break label;`.
    Break(Option<String>),
    /// `throw value;`.
    Throw(Expr),
    /// `try { body } catch (binding) { handler }`. Both bodies are lexical scopes.
    /// The catch binding receives the original thrown value, including primitives.
    TryCatch {
        body: Vec<Stmt>,
        binding: String,
        handler: Vec<Stmt>,
    },
    /// A top level function declaration.
    FunctionDecl {
        name: String,
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    /// `import * as ns from "source";` or `import { a, b as c } from "source";`.
    Import {
        specifiers: ImportSpecifiers,
        source: String,
    },
    /// A bare block.
    Block(Vec<Stmt>),
    /// A `//` line comment. Newlines in the text are replaced with spaces.
    Comment(String),
    /// A source location marker. Prints **nothing**: it says where the statements that follow it
    /// came from, until the next marker.
    ///
    /// This is the whole of the source map's presence in the AST — deliberately a marker in the
    /// statement stream rather than a `loc` field on every variant or an `At(Loc, Box<Stmt>)`
    /// wrapper. A wrapper would have to be seen through by every `match` in `queue.rs`,
    /// `emit.rs` and this file's own printer; a marker is invisible to all of them, is `PartialEq`
    /// without special cases (so the 40-odd tests below needed no edit), and travels with its run
    /// of statements when the structurizer moves a block. The price is that a statement the
    /// expression queue moves *past* a marker keeps the marker's neighbour's location rather than
    /// its own, which costs a stepping stop, never correctness.
    ///
    /// `names.rs::Locs` is the only thing that emits one, and only under
    /// `-Cllvm-args=js-source-map=on`; with the option off the AST is exactly what it was.
    Loc(Loc),
}

/// Borrowed view of a loop statement (`LoopForever`, `While`, or a `Labeled` loop).
#[derive(Debug)]
pub struct LoopRef<'a> {
    pub label: Option<&'a str>,
    pub cond: Option<&'a Expr>,
    pub body: &'a [Stmt],
}

/// Mutably borrowed view of a loop statement (`LoopForever`, `While`, or a `Labeled` loop).
#[derive(Debug)]
pub struct LoopMut<'a> {
    pub label: Option<&'a str>,
    pub cond: Option<&'a mut Expr>,
    pub body: &'a mut Vec<Stmt>,
}

impl Stmt {
    /// Views `LoopForever`, `While`, and `Labeled(_, LoopForever | While)` uniformly.
    pub fn as_loop(&self) -> Option<LoopRef<'_>> {
        match self {
            Stmt::LoopForever(body) => Some(LoopRef {
                label: None,
                cond: None,
                body,
            }),
            Stmt::While(cond, body) => Some(LoopRef {
                label: None,
                cond: Some(cond),
                body,
            }),
            Stmt::Labeled(label, inner) => match inner.as_ref() {
                Stmt::LoopForever(body) => Some(LoopRef {
                    label: Some(label.as_str()),
                    cond: None,
                    body,
                }),
                Stmt::While(cond, body) => Some(LoopRef {
                    label: Some(label.as_str()),
                    cond: Some(cond),
                    body,
                }),
                _ => None,
            },
            _ => None,
        }
    }

    /// Mutably views `LoopForever`, `While`, and `Labeled(_, LoopForever | While)` uniformly.
    pub fn as_loop_mut(&mut self) -> Option<LoopMut<'_>> {
        match self {
            Stmt::LoopForever(body) => Some(LoopMut {
                label: None,
                cond: None,
                body,
            }),
            Stmt::While(cond, body) => Some(LoopMut {
                label: None,
                cond: Some(cond),
                body,
            }),
            Stmt::Labeled(label, inner) => match inner.as_mut() {
                Stmt::LoopForever(body) => Some(LoopMut {
                    label: Some(label.as_str()),
                    cond: None,
                    body,
                }),
                Stmt::While(cond, body) => Some(LoopMut {
                    label: Some(label.as_str()),
                    cond: Some(cond),
                    body,
                }),
                _ => None,
            },
            _ => None,
        }
    }
}

impl fmt::Display for Stmt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&stmt_to_string(self))
    }
}

/// What an [`Stmt::Import`] binds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ImportSpecifiers {
    /// `* as name`: the module's namespace object under one name.
    Namespace(String),
    /// `{ exported as local, .. }`: one binding per exported name. The `as` clause is left out
    /// where the two names are equal, so `("insert", "insert")` prints as `insert`.
    Named(Vec<(String, String)>),
}
