//! Pratt parser. Projections consume only expressions above their binding power.
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use mires::{throw_value, try_host};

use crate::ast::{CmpOp, Expr, FnId};
use crate::host::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tok {
    Eof,
    Field,
    Quoted,
    Number,
    Literal,
    Filter,
    Flatten,
    And,
    Or,
    Ne,
    Eq,
    Lte,
    Gte,
    Lt,
    Gt,
    Not,
    Expref,
    Pipe,
    Lbracket,
    Rbracket,
    Lbrace,
    Rbrace,
    Lparen,
    Rparen,
    Star,
    Current,
    Comma,
    Dot,
    Colon,
}

#[derive(Clone, Copy)]
struct Token {
    kind: Tok,
    value: V,
    num_val: f64,
}

#[inline]
fn is_alpha(c: u32) -> bool {
    (65..=90).contains(&c) || (97..=122).contains(&c) || c == 95
}

#[inline]
fn digit(c: u32) -> bool {
    (48..=57).contains(&c)
}

fn json(v: V) -> Answer {
    match try_host(|| parse_json(v)) {
        Ok(value) => Ok(value),
        Err(error) if is_syntax_error(error) => Err("syntax"),
        Err(error) => throw_value(error),
    }
}

fn lex(source: V) -> Result<Vec<Token>, &'static str> {
    let length = len(source);
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < length {
        let start = i;
        let c = unit(source, i);
        i += 1;
        let next = if i < length { unit(source, i) } else { 0 };
        let mut value = und();
        let mut num_val = 0.0;
        let kind = if is_alpha(c) {
            while i < length && (is_alpha(unit(source, i)) || digit(unit(source, i))) {
                i += 1;
            }
            value = slice(source, start, i);
            Tok::Field
        } else if c == 45 || digit(c) {
            while i < length && (unit(source, i) == 45 || digit(unit(source, i))) {
                i += 1;
            }
            num_val = parse_int(slice(source, start, i));
            Tok::Number
        } else if matches!(c, 34 | 39 | 96) {
            while i < length {
                let ch = unit(source, i);
                if ch == c {
                    break;
                }
                if ch == 92
                    && i + 1 < length
                    && (unit(source, i + 1) == c || unit(source, i + 1) == 92)
                {
                    i += 1;
                }
                i += 1;
            }
            let inner = slice(source, start + 1, i);
            i += 1;
            if c == 34 {
                value = json(slice(source, start, i))?;
                Tok::Quoted
            } else if c == 39 {
                value = replace(inner, s("\\'"), s("'"));
                Tok::Literal
            } else {
                let raw = replace(trim_start(inner), s("\\`"), s("`"));
                let first = if len(raw) == 0 { 0 } else { unit(raw, 0) };
                let literal = matches!(first, 91 | 123 | 34)
                    || raw.strictly_equals(s("true"))
                    || raw.strictly_equals(s("false"))
                    || raw.strictly_equals(s("null"));
                let quoted = || json(s("\"") + raw + s("\""));
                value = if literal {
                    json(raw)?
                } else if digit(first) || first == 45 {
                    json(raw).or_else(|_| quoted())?
                } else {
                    quoted()?
                };
                Tok::Literal
            }
        } else {
            match (c, next) {
                (32 | 9 | 10, _) => continue,
                (91, 63) => {
                    i += 1;
                    Tok::Filter
                }
                (91, 93) => {
                    i += 1;
                    Tok::Flatten
                }
                (38, 38) => {
                    i += 1;
                    Tok::And
                }
                (124, 124) => {
                    i += 1;
                    Tok::Or
                }
                (33, 61) => {
                    i += 1;
                    Tok::Ne
                }
                (61, 61) => {
                    i += 1;
                    Tok::Eq
                }
                (60, 61) => {
                    i += 1;
                    Tok::Lte
                }
                (62, 61) => {
                    i += 1;
                    Tok::Gte
                }
                (60, _) => Tok::Lt,
                (62, _) => Tok::Gt,
                (33, _) => Tok::Not,
                (38, _) => Tok::Expref,
                (124, _) => Tok::Pipe,
                (91, _) => Tok::Lbracket,
                (93, _) => Tok::Rbracket,
                (123, _) => Tok::Lbrace,
                (125, _) => Tok::Rbrace,
                (40, _) => Tok::Lparen,
                (41, _) => Tok::Rparen,
                (42, _) => Tok::Star,
                (64, _) => Tok::Current,
                (44, _) => Tok::Comma,
                (46, _) => Tok::Dot,
                (58, _) => Tok::Colon,
                _ => return Err("syntax"),
            }
        };
        tokens.push(Token {
            kind,
            value,
            num_val,
        });
    }
    tokens.push(Token {
        kind: Tok::Eof,
        value: und(),
        num_val: 0.0,
    });
    Ok(tokens)
}

fn power(k: Tok) -> Option<i32> {
    Some(match k {
        Tok::Colon | Tok::Literal => return None,
        Tok::Pipe => 1,
        Tok::Or => 2,
        Tok::And => 3,
        Tok::Eq | Tok::Ne | Tok::Gt | Tok::Lt | Tok::Gte | Tok::Lte => 5,
        Tok::Flatten => 9,
        Tok::Star => 20,
        Tok::Filter => 21,
        Tok::Dot => 40,
        Tok::Not => 45,
        Tok::Lbrace => 50,
        Tok::Lbracket => 55,
        Tok::Lparen => 60,
        _ => 0,
    })
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

type ParseRes = Result<Expr, &'static str>;

impl Parser {
    fn look(&self, offset: usize) -> Tok {
        self.tokens
            .get(self.pos + offset)
            .map(|token| token.kind)
            .unwrap_or(Tok::Eof)
    }

    fn next(&mut self) -> Result<Token, &'static str> {
        let token = *self.tokens.get(self.pos).ok_or("syntax")?;
        self.pos += 1;
        Ok(token)
    }

    fn take(&mut self, kind: Tok) -> Result<(), &'static str> {
        if self.next()?.kind == kind {
            Ok(())
        } else {
            Err("syntax")
        }
    }

    fn expr(&mut self, rbp: i32) -> ParseRes {
        let token = self.next()?;
        let mut left = self.nud(token)?;
        while power(self.look(0)).is_some_and(|p| rbp < p) {
            let op = self.next()?;
            left = self.led(op.kind, left)?;
        }
        Ok(left)
    }

    fn projection(&mut self, rbp: i32) -> ParseRes {
        let k = self.look(0);
        if power(k).is_some_and(|p| p < 10) {
            Ok(Expr::Identity)
        } else {
            match k {
                Tok::Lbracket | Tok::Filter => self.expr(rbp),
                Tok::Dot => {
                    self.next()?;
                    self.dot(rbp)
                }
                _ => Err("syntax"),
            }
        }
    }

    fn dot(&mut self, rbp: i32) -> ParseRes {
        match self.look(0) {
            Tok::Field | Tok::Quoted | Tok::Star => self.expr(rbp),
            Tok::Lbracket => {
                self.next()?;
                self.multilist()
            }
            Tok::Lbrace => {
                self.next()?;
                self.hash()
            }
            _ => Ok(Expr::Undefined),
        }
    }

    fn multilist(&mut self) -> ParseRes {
        let mut children_ = Vec::new();
        while self.look(0) != Tok::Rbracket {
            children_.push(self.expr(0)?);
            if self.look(0) == Tok::Comma {
                self.next()?;
                if self.look(0) == Tok::Rbracket {
                    return Err("syntax");
                }
            }
        }
        self.take(Tok::Rbracket)?;
        Ok(Expr::MultiSelectList(children_))
    }

    fn hash(&mut self) -> ParseRes {
        let mut pairs = Vec::new();
        loop {
            let t = self.next()?;
            if !matches!(t.kind, Tok::Field | Tok::Quoted) {
                return Err("syntax");
            }
            self.take(Tok::Colon)?;
            pairs.push((t.value, self.expr(0)?));
            if self.look(0) == Tok::Comma {
                self.next()?;
            } else if self.look(0) == Tok::Rbrace {
                self.next()?;
                break;
            }
        }
        Ok(Expr::MultiSelectHash(pairs))
    }

    fn bracket(&mut self, left: Expr) -> ParseRes {
        if self.look(0) == Tok::Colon || self.look(1) == Tok::Colon {
            let mut parts = [None; 3];
            let mut i = 0;
            while self.look(0) != Tok::Rbracket && i < 3 {
                let t = self.next()?;
                match t.kind {
                    Tok::Colon => i += 1,
                    Tok::Number => parts[i] = Some(t.num_val),
                    _ => return Err("syntax"),
                }
            }
            self.take(Tok::Rbracket)?;
            let ix = Expr::IndexExpression(Box::new(left), Box::new(Expr::Slice(parts)));
            Ok(Expr::Projection(Box::new(ix), Box::new(self.projection(20)?)))
        } else {
            let t = self.next()?;
            self.take(Tok::Rbracket)?;
            Ok(Expr::IndexExpression(
                Box::new(left),
                Box::new(Expr::Index(t.num_val)),
            ))
        }
    }

    fn args(&mut self, commas: bool) -> Result<Vec<Expr>, &'static str> {
        let mut args = Vec::new();
        while self.look(0) != Tok::Rparen {
            let v = if self.look(0) == Tok::Current {
                self.next()?;
                Expr::Current
            } else {
                self.expr(0)?
            };
            args.push(v);
            if commas && self.look(0) == Tok::Comma {
                self.next()?;
            }
        }
        self.take(Tok::Rparen)?;
        Ok(args)
    }

    fn nud(&mut self, t: Token) -> ParseRes {
        Ok(match t.kind {
            Tok::Literal => Expr::Literal(t.value),
            Tok::Quoted if self.look(0) == Tok::Lparen => return Err("syntax"),
            Tok::Field | Tok::Quoted => Expr::Field(t.value),
            Tok::Not => Expr::NotExpression(Box::new(self.expr(45)?)),
            Tok::Current => Expr::Current,
            Tok::Expref => Expr::ExpressionReference(Rc::new(self.expr(0)?)),
            Tok::Star => Expr::ValueProjection(
                Box::new(Expr::Identity),
                Box::new(self.projection(20)?),
            ),
            Tok::Filter | Tok::Flatten => return self.led(t.kind, Expr::Identity),
            Tok::Lbrace => return self.hash(),
            Tok::Lbracket => {
                if matches!(self.look(0), Tok::Colon | Tok::Number) {
                    return self.bracket(Expr::Identity);
                }
                if self.look(0) == Tok::Star && self.look(1) == Tok::Rbracket {
                    self.pos += 2;
                    Expr::Projection(Box::new(Expr::Identity), Box::new(self.projection(20)?))
                } else {
                    return self.multilist();
                }
            }
            Tok::Lparen => {
                let mut list = self.args(false)?;
                if list.is_empty() {
                    Expr::Undefined
                } else {
                    list.swap_remove(0)
                }
            }
            _ => return Err("syntax"),
        })
    }

    fn led(&mut self, k: Tok, left: Expr) -> ParseRes {
        Ok(match k {
            Tok::Dot if self.look(0) == Tok::Star => {
                self.next()?;
                Expr::ValueProjection(Box::new(left), Box::new(self.projection(40)?))
            }
            Tok::Dot => Expr::Subexpression(Box::new(left), Box::new(self.dot(40)?)),
            Tok::Or => Expr::OrExpression(Box::new(left), Box::new(self.expr(2)?)),
            Tok::And => Expr::AndExpression(Box::new(left), Box::new(self.expr(3)?)),
            Tok::Pipe => Expr::Pipe(Box::new(left), Box::new(self.expr(1)?)),
            Tok::Lparen => {
                if matches!(left, Expr::Undefined) {
                    return Err("syntax");
                }
                let (name, id) = match left {
                    Expr::Field(name) => {
                        let id = if name.is_string() {
                            FnId::from_name(text(name))
                        } else {
                            None
                        };
                        (name, id)
                    }
                    Expr::Comparator(op, _, _) => (s(op.as_str()), None),
                    Expr::Function { name, .. } => {
                        let id = if name.is_string() {
                            FnId::from_name(text(name))
                        } else {
                            None
                        };
                        (name, id)
                    }
                    _ => (und(), None),
                };
                Expr::Function {
                    name,
                    id,
                    children: self.args(true)?,
                }
            }
            Tok::Filter => {
                let condition = self.expr(0)?;
                self.take(Tok::Rbracket)?;
                let right = if self.look(0) == Tok::Flatten {
                    Expr::Identity
                } else {
                    self.projection(21)?
                };
                Expr::FilterProjection(Box::new(left), Box::new(right), Box::new(condition))
            }
            Tok::Flatten => Expr::Projection(
                Box::new(Expr::Flatten(Box::new(left))),
                Box::new(self.projection(9)?),
            ),
            Tok::Eq | Tok::Ne | Tok::Lt | Tok::Gt | Tok::Lte | Tok::Gte => {
                let op = match k {
                    Tok::Eq => CmpOp::Eq,
                    Tok::Ne => CmpOp::Ne,
                    Tok::Lt => CmpOp::Lt,
                    Tok::Gt => CmpOp::Gt,
                    Tok::Lte => CmpOp::Lte,
                    _ => CmpOp::Gte,
                };
                let right = self.expr(5)?;
                Expr::Comparator(op, Box::new(left), Box::new(right))
            }
            Tok::Lbracket => {
                if matches!(self.look(0), Tok::Colon | Tok::Number) {
                    return self.bracket(left);
                }
                self.take(Tok::Star)?;
                self.take(Tok::Rbracket)?;
                Expr::Projection(Box::new(left), Box::new(self.projection(20)?))
            }
            _ => return Err("syntax"),
        })
    }
}

pub fn compile(source: V) -> ParseRes {
    let mut parser = Parser {
        tokens: lex(source)?,
        pos: 0,
    };
    let n = parser.expr(0)?;
    if parser.look(0) == Tok::Eof {
        Ok(n)
    } else {
        Err("syntax")
    }
}
