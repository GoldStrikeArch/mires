//! Token types and the properties the parser reads off them.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

use crate::ast::Value;
use crate::text::Text;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Token {
    Num,
    RegExp,
    String,
    Name,
    PrivateId,
    Eof,
    BracketL,
    BracketR,
    BraceL,
    BraceR,
    ParenL,
    ParenR,
    Comma,
    Semi,
    Colon,
    Dot,
    Question,
    QuestionDot,
    Arrow,
    Template,
    InvalidTemplate,
    Ellipsis,
    BackQuote,
    DollarBraceL,
    Eq,
    Assign,
    IncDec,
    Prefix,
    LogicalOr,
    LogicalAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseAnd,
    Equality,
    Relational,
    BitShift,
    PlusMin,
    Modulo,
    Star,
    Slash,
    StarStar,
    Coalesce,
    Break,
    Case,
    Catch,
    Continue,
    Debugger,
    Default,
    Do,
    Else,
    Finally,
    For,
    Function,
    If,
    Return,
    Switch,
    Throw,
    Try,
    Var,
    Const,
    While,
    With,
    New,
    This,
    Super,
    Class,
    Extends,
    Export,
    Import,
    Null,
    True,
    False,
    In,
    InstanceOf,
    TypeOf,
    Void,
    Delete,
}

/// The tokens of all keywords by their words.
static BY_KEYWORD: LazyLock<HashMap<&'static str, Token>> = LazyLock::new(|| {
    use Token::*;
    [
        Break, Case, Catch, Continue, Debugger, Default, Do, Else, Finally, For, Function, If,
        Return, Switch, Throw, Try, Var, Const, While, With, New, This, Super, Class, Extends,
        Export, Import, Null, True, False, In, InstanceOf, TypeOf, Void, Delete,
    ]
    .into_iter()
    .filter_map(|token| Some((token.keyword()?, token)))
    .collect()
});

impl Token {
    pub fn keyword(self) -> Option<&'static str> {
        Some(match self {
            Self::Break => "break",
            Self::Case => "case",
            Self::Catch => "catch",
            Self::Continue => "continue",
            Self::Debugger => "debugger",
            Self::Default => "default",
            Self::Do => "do",
            Self::Else => "else",
            Self::Finally => "finally",
            Self::For => "for",
            Self::Function => "function",
            Self::If => "if",
            Self::Return => "return",
            Self::Switch => "switch",
            Self::Throw => "throw",
            Self::Try => "try",
            Self::Var => "var",
            Self::Const => "const",
            Self::While => "while",
            Self::With => "with",
            Self::New => "new",
            Self::This => "this",
            Self::Super => "super",
            Self::Class => "class",
            Self::Extends => "extends",
            Self::Export => "export",
            Self::Import => "import",
            Self::Null => "null",
            Self::True => "true",
            Self::False => "false",
            Self::In => "in",
            Self::InstanceOf => "instanceof",
            Self::TypeOf => "typeof",
            Self::Void => "void",
            Self::Delete => "delete",
            _ => return None,
        })
    }

    /// The token of a keyword.
    pub fn from_keyword(word: &str) -> Option<Self> {
        BY_KEYWORD.get(word).copied()
    }

    /// Whether an expression may follow, so that a slash starts a regular expression.
    pub fn before_expr(self) -> bool {
        use Token::*;
        matches!(
            self,
            BracketL
                | BraceL
                | ParenL
                | Comma
                | Semi
                | Colon
                | Question
                | Arrow
                | Ellipsis
                | DollarBraceL
                | Eq
                | Assign
                | Prefix
                | LogicalOr
                | LogicalAnd
                | BitwiseOr
                | BitwiseXor
                | BitwiseAnd
                | Equality
                | Relational
                | BitShift
                | PlusMin
                | Modulo
                | Star
                | Slash
                | StarStar
                | Coalesce
                | Case
                | Default
                | Do
                | Else
                | Return
                | Throw
                | New
                | Extends
                | In
                | InstanceOf
                | TypeOf
                | Void
                | Delete
        )
    }

    /// Whether the token can start an expression, or continue one like the inside of a string.
    pub fn starts_expr(self) -> bool {
        use Token::*;
        matches!(
            self,
            Num | RegExp
                | String
                | Name
                | PrivateId
                | BracketL
                | BraceL
                | ParenL
                | BackQuote
                | DollarBraceL
                | IncDec
                | Prefix
                | PlusMin
                | Function
                | New
                | This
                | Super
                | Class
                | Import
                | Null
                | True
                | False
                | TypeOf
                | Void
                | Delete
        )
    }

    pub fn is_loop(self) -> bool {
        matches!(self, Self::Do | Self::For | Self::While)
    }

    pub fn is_assign(self) -> bool {
        matches!(self, Self::Eq | Self::Assign)
    }

    pub fn is_prefix(self) -> bool {
        matches!(
            self,
            Self::IncDec | Self::Prefix | Self::PlusMin | Self::TypeOf | Self::Void | Self::Delete
        )
    }

    pub fn binary_precedence(self) -> Option<i32> {
        Some(match self {
            Self::LogicalOr | Self::Coalesce => 1,
            Self::LogicalAnd => 2,
            Self::BitwiseOr => 3,
            Self::BitwiseXor => 4,
            Self::BitwiseAnd => 5,
            Self::Equality => 6,
            Self::Relational | Self::In | Self::InstanceOf => 7,
            Self::BitShift => 8,
            Self::PlusMin => 9,
            Self::Modulo | Self::Star | Self::Slash => 10,
            _ => return None,
        })
    }
}

/// What the tokenizer read besides the token type.
pub enum TokenValue<'a> {
    None,
    /// The text of a name, private name or keyword, with its escapes resolved.
    Word(Cow<'a, str>),
    Operator(&'a str),
    Literal(Value<'a>),
    Template(Text<'a>),
    /// The source text of a template chunk with a malformed escape.
    InvalidTemplate(&'a str),
}

impl TokenValue<'_> {
    pub fn is_word(&self, expected: &str) -> bool {
        matches!(self, Self::Word(word) if word == expected)
    }
}
