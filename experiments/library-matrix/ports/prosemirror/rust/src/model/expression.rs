use super::{Error, NodeType, NodeTypeId, NodeTypes, Result};

/// A parsed content expression.
pub enum Expression {
    Choice(Vec<Expression>),
    Sequence(Vec<Expression>),
    Plus(Box<Expression>),
    Star(Box<Expression>),
    Optional(Box<Expression>),
    /// `max` is `None` for an open range.
    Range {
        min: usize,
        max: Option<usize>,
        inner: Box<Expression>,
    },
    Name(NodeTypeId),
}

/// Parses an expression, or returns `None` for an empty one.
pub fn parse(source: &str, types: &NodeTypes) -> Result<Option<Expression>> {
    let mut parser = Parser {
        source,
        types,
        tokens: tokenize(source),
        pos: 0,
        inline: None,
    };
    if parser.next().is_none() {
        return Ok(None);
    }
    let expression = parser.expression()?;
    match parser.next() {
        Some(_) => Err(parser.error("Unexpected trailing text")),
        None => Ok(Some(expression)),
    }
}

pub fn error(source: &str, message: &str) -> Error {
    Error::range(format!("{message} (in content expression '{source}')"))
}

fn is_word(char: char) -> bool {
    char.is_ascii_alphanumeric() || char == '_'
}

// ECMAScript \s includes U+FEFF and excludes U+0085.
fn is_space(c: char) -> bool {
    matches!(
        c,
        '\t'..='\r'
            | ' '
            | '\u{00a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
            | '\u{feff}'
    )
}

/// Splits the source into words and single other characters, without the white space.
fn tokenize(source: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut rest = source.trim_start_matches(is_space);
    while let Some(first) = rest.chars().next() {
        let end = if is_word(first) {
            rest.find(|char| !is_word(char)).unwrap_or(rest.len())
        } else {
            first.len_utf8()
        };
        let (token, tail) = rest.split_at(end);
        tokens.push(token);
        rest = tail.trim_start_matches(is_space);
    }
    tokens
}

struct Parser<'a> {
    source: &'a str,
    types: &'a NodeTypes,
    tokens: Vec<&'a str>,
    pos: usize,
    /// Whether the names so far are inline nodes.
    inline: Option<bool>,
}

impl<'a> Parser<'a> {
    fn next(&self) -> Option<&'a str> {
        self.tokens.get(self.pos).copied()
    }

    fn eat(&mut self, token: &str) -> bool {
        let found = self.next() == Some(token);
        if found {
            self.pos += 1;
        }
        found
    }

    fn error(&self, message: &str) -> Error {
        error(self.source, message)
    }

    fn expression(&mut self) -> Result<Expression> {
        let mut options = vec![self.sequence()?];
        while self.eat("|") {
            options.push(self.sequence()?);
        }
        Ok(single(options).unwrap_or_else(Expression::Choice))
    }

    fn sequence(&mut self) -> Result<Expression> {
        let mut parts = vec![self.subscript()?];
        while !matches!(self.next(), None | Some(")" | "|")) {
            parts.push(self.subscript()?);
        }
        Ok(single(parts).unwrap_or_else(Expression::Sequence))
    }

    fn subscript(&mut self) -> Result<Expression> {
        let mut expression = self.atom()?;
        loop {
            expression = if self.eat("+") {
                Expression::Plus(Box::new(expression))
            } else if self.eat("*") {
                Expression::Star(Box::new(expression))
            } else if self.eat("?") {
                Expression::Optional(Box::new(expression))
            } else if self.eat("{") {
                self.range(expression)?
            } else {
                return Ok(expression);
            };
        }
    }

    fn number(&mut self) -> Result<usize> {
        let token = self.next().unwrap_or_default();
        let number = token
            .parse()
            .map_err(|_| self.error(&format!("Expected number, got '{token}'")))?;
        self.pos += 1;
        Ok(number)
    }

    fn range(&mut self, inner: Expression) -> Result<Expression> {
        let min = self.number()?;
        let max = if !self.eat(",") {
            Some(min)
        } else if self.next() == Some("}") {
            None
        } else {
            Some(self.number()?)
        };
        if !self.eat("}") {
            return Err(self.error("Unclosed braced range"));
        }
        let inner = Box::new(inner);
        Ok(Expression::Range { min, max, inner })
    }

    fn resolve_name(&self, name: &str) -> Result<Vec<&'a NodeType>> {
        if let Some(ty) = self.types.named(name) {
            return Ok(vec![ty]);
        }
        let types: Vec<_> = self
            .types
            .iter()
            .filter(|ty| ty.is_in_group(name))
            .collect();
        if types.is_empty() {
            return Err(self.error(&format!("No node type or group '{name}' found")));
        }
        Ok(types)
    }

    fn atom(&mut self) -> Result<Expression> {
        if self.eat("(") {
            let expression = self.expression()?;
            if !self.eat(")") {
                return Err(self.error("Missing closing paren"));
            }
            return Ok(expression);
        }
        let name = self.next().unwrap_or_default();
        if !name.starts_with(is_word) {
            return Err(self.error(&format!("Unexpected token '{name}'")));
        }
        let mut options = Vec::new();
        for ty in self.resolve_name(name)? {
            if *self.inline.get_or_insert(ty.is_inline()) != ty.is_inline() {
                return Err(self.error("Mixing inline and block content"));
            }
            options.push(Expression::Name(ty.id));
        }
        self.pos += 1;
        Ok(single(options).unwrap_or_else(Expression::Choice))
    }
}

/// The only element of a list, or else the list.
fn single(mut list: Vec<Expression>) -> std::result::Result<Expression, Vec<Expression>> {
    match list.pop() {
        Some(only) if list.is_empty() => Ok(only),
        last => {
            list.extend(last);
            Err(list)
        }
    }
}
