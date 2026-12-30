// Token types.

type t =
  | Num
  | Regexp
  | String
  | Name
  | PrivateId
  | Eof
  | BracketL
  | BracketR
  | BraceL
  | BraceR
  | ParenL
  | ParenR
  | Comma
  | Semi
  | Colon
  | Dot
  | Question
  | QuestionDot
  | Arrow
  | Template
  | InvalidTemplate
  | Ellipsis
  | BackQuote
  | DollarBraceL
  | Eq
  | Assign
  | IncDec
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
  | Break
  | Case
  | Catch
  | Continue
  | Debugger
  | Default
  | Do
  | Else
  | Finally
  | For
  | Function
  | If
  | Return
  | Switch
  | Throw
  | Try
  | Var
  | Const
  | While
  | With
  | New
  | This
  | Super
  | Class
  | Extends
  | Export
  | Import
  | Null
  | True
  | False
  | In
  | Instanceof
  | Typeof
  | Void
  | Delete

let keyword = x =>
  switch x {
  | Break => Some("break")
  | Case => Some("case")
  | Catch => Some("catch")
  | Continue => Some("continue")
  | Debugger => Some("debugger")
  | Default => Some("default")
  | Do => Some("do")
  | Else => Some("else")
  | Finally => Some("finally")
  | For => Some("for")
  | Function => Some("function")
  | If => Some("if")
  | Return => Some("return")
  | Switch => Some("switch")
  | Throw => Some("throw")
  | Try => Some("try")
  | Var => Some("var")
  | Const => Some("const")
  | While => Some("while")
  | With => Some("with")
  | New => Some("new")
  | This => Some("this")
  | Super => Some("super")
  | Class => Some("class")
  | Extends => Some("extends")
  | Export => Some("export")
  | Import => Some("import")
  | Null => Some("null")
  | True => Some("true")
  | False => Some("false")
  | In => Some("in")
  | Instanceof => Some("instanceof")
  | Typeof => Some("typeof")
  | Void => Some("void")
  | Delete => Some("delete")
  | _ => None
  }

let isKeyword = token => Option.isSome(keyword(token))

let byKeyword = Map.fromArray(
  [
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
    Instanceof,
    Typeof,
    Void,
    Delete,
  ]->Array.filterMap(token => keyword(token)->Option.map(word => (word, token))),
)

let ofKeyword = word => byKeyword->Map.get(word)

// Whether an expression may follow, so that a slash starts a regular expression.
let beforeExpr = x =>
  switch x {
  | BracketL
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
  | Instanceof
  | Typeof
  | Void
  | Delete => true
  | _ => false
  }

// Whether the token can start an expression, or continue one like the inside of a string.
let startsExpr = x =>
  switch x {
  | Num
  | Regexp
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
  | Typeof
  | Void
  | Delete => true
  | _ => false
  }

let isLoop = x =>
  switch x {
  | Do | For | While => true
  | _ => false
  }
let isAssign = x =>
  switch x {
  | Eq | Assign => true
  | _ => false
  }
let isPrefix = x =>
  switch x {
  | IncDec | Prefix | PlusMin | Typeof | Void | Delete => true
  | _ => false
  }
let logicalAndPrecedence = 2

// The precedence of a binary operator.
let binop = x =>
  switch x {
  | LogicalOr | Coalesce => Some(1)
  | LogicalAnd => Some(logicalAndPrecedence)
  | BitwiseOr => Some(3)
  | BitwiseXor => Some(4)
  | BitwiseAnd => Some(5)
  | Equality => Some(6)
  | Relational | In | Instanceof => Some(7)
  | BitShift => Some(8)
  | PlusMin => Some(9)
  | Modulo | Star | Slash => Some(10)
  | _ => None
  }
