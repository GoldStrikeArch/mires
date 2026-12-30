//! The parser state and the helpers every part of the grammar shares.

use crate::ast::{Mark, Node, NodeKind};
use crate::chars::is_identifier_part;
use crate::context::TokContext;
use crate::error::{Failure, Parse, SyntaxError};
use crate::scope::{PrivateNames, Scope, UndefinedExports, SCOPE_TOP};
use crate::source::{Position, Source, SourceLocation};
use crate::token::{Token, TokenValue};
use crate::words::{keywords, ReservedWords, WordSet};

#[derive(Clone, Copy)]
pub struct Options {
    /// The edition: 3, 5, 6 for ES2015 and so on.
    pub ecma_version: u32,
    pub in_module: bool,
    pub locations: bool,
    pub ranges: bool,
    pub comments: bool,
}

pub struct Comment<'a> {
    pub block: bool,
    pub text: &'a str,
    pub start: usize,
    pub end: usize,
    pub loc: Option<SourceLocation>,
    pub range: Option<(usize, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LabelKind {
    Loop,
    Switch,
}

pub struct Label<'a> {
    /// `None` for the label a loop or switch statement sets itself.
    pub name: Option<std::borrow::Cow<'a, str>>,
    pub kind: Option<LabelKind>,
    pub statement_start: Option<usize>,
}

pub struct Parser<'a> {
    pub options: Options,
    pub source: &'a Source<'a>,
    pub keywords: &'static WordSet,
    pub reserved_words: ReservedWords,
    pub pos: usize,
    pub cur_line: u32,
    pub line_start: usize,
    /// Whether the last word had an escape in it.
    pub contains_esc: bool,
    // The current token.
    pub token: Token,
    pub value: TokenValue<'a>,
    pub start: usize,
    pub end: usize,
    pub start_loc: Position,
    pub end_loc: Position,
    // The previous token.
    pub last_start: usize,
    pub last_end: usize,
    pub last_start_loc: Position,
    pub last_end_loc: Position,
    /// Tells a regular expression from a division, and a block from an object.
    pub context: Vec<TokContext>,
    pub expr_allowed: bool,
    pub in_template_element: bool,
    pub strict: bool,
    /// Where a parenthesis or a name could start an arrow function.
    pub potential_arrow_at: Option<usize>,
    pub potential_arrow_in_for_await: bool,
    pub statement_start: usize,
    // Where `yield`, `await` and the identifier `await` were seen, for the functions they turn out
    // to be parameters of.
    pub yield_pos: Option<usize>,
    pub await_pos: Option<usize>,
    pub await_ident_pos: Option<usize>,
    pub labels: Vec<Label<'a>>,
    pub scopes: Vec<Scope<'a>>,
    pub undefined_exports: UndefinedExports<'a>,
    pub private_names: Vec<PrivateNames<'a>>,
    pub comments: Vec<Comment<'a>>,
}

/// `forInit`: whether `in` ends the expression, as in the head of a `for` loop.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ForInit {
    No,
    Yes,
    Await,
}

/// Positions of what is valid in a pattern or in an expression but not in both.
#[derive(Default)]
pub struct DestructuringErrors {
    pub shorthand_assign: Option<usize>,
    pub trailing_comma: Option<usize>,
    pub parenthesized_assign: Option<usize>,
    pub parenthesized_bind: Option<usize>,
    pub double_proto: Option<usize>,
}

impl DestructuringErrors {
    pub fn has_expression_errors(&self) -> bool {
        self.shorthand_assign.is_some() || self.double_proto.is_some()
    }
}

/// Forgets an error at or after `start`.
pub fn clear_from(error: &mut Option<usize>, start: usize) {
    if error.is_some_and(|pos| pos >= start) {
        *error = None;
    }
}

impl<'a> Parser<'a> {
    pub fn new(source: &'a Source<'a>, options: Options) -> Self {
        let mut parser = Self {
            options,
            source,
            keywords: keywords(options.ecma_version, options.in_module),
            reserved_words: ReservedWords::new(options.ecma_version, options.in_module),
            pos: 0,
            cur_line: 1,
            line_start: 0,
            contains_esc: false,
            token: Token::Eof,
            value: TokenValue::None,
            start: 0,
            end: 0,
            start_loc: Position::default(),
            end_loc: Position::default(),
            last_start: 0,
            last_end: 0,
            last_start_loc: Position::default(),
            last_end_loc: Position::default(),
            context: vec![TokContext::BraceStat],
            expr_allowed: true,
            in_template_element: false,
            strict: options.in_module,
            potential_arrow_at: None,
            potential_arrow_in_for_await: false,
            statement_start: 0,
            yield_pos: None,
            await_pos: None,
            await_ident_pos: None,
            labels: Vec::new(),
            scopes: vec![Scope::new(SCOPE_TOP)],
            undefined_exports: UndefinedExports::default(),
            private_names: Vec::new(),
            comments: Vec::new(),
        };
        parser.start_loc = parser.cur_position();
        parser.strict = parser.strict || parser.strict_directive(0);
        if options.ecma_version >= 14 && source.starts_with(0, "#!") {
            parser.skip_line_comment(2);
        }
        parser
    }

    pub fn parse(&mut self) -> Parse<Node<'a>> {
        // The program starts before the first token is read.
        let mark = self.mark();
        self.next_token()?;
        self.parse_top_level(mark)
    }

    // ## Nodes

    pub fn cur_position(&self) -> Position {
        if !self.options.locations {
            return Position::default();
        }
        let column = self.source.utf16_offset(self.pos) - self.source.utf16_offset(self.line_start);
        Position {
            line: self.cur_line,
            column,
        }
    }

    pub fn mark(&self) -> Mark {
        Mark {
            start: self.start,
            loc: self.start_loc,
        }
    }

    pub fn finish(&self, mark: Mark, kind: NodeKind<'a>) -> Node<'a> {
        self.finish_at(mark, kind, self.last_end, self.last_end_loc)
    }

    pub fn finish_at(
        &self,
        mark: Mark,
        kind: NodeKind<'a>,
        end: usize,
        end_loc: Position,
    ) -> Node<'a> {
        Node {
            start: mark.start,
            end,
            loc: self.options.locations.then(|| {
                Box::new(SourceLocation {
                    start: mark.loc,
                    end: end_loc,
                })
            }),
            range: self.options.ranges.then(|| Box::new((mark.start, end))),
            kind,
        }
    }

    // ## Errors

    pub fn raise<T>(&self, pos: usize, message: &str) -> Parse<T> {
        let Position { line, column } = self.source.line_info(pos);
        Err(Box::new(Failure::Syntax(SyntaxError {
            message: format!("{message} ({line}:{column})"),
            pos: self.source.utf16_offset(pos),
            line,
            column,
            raised_at: self.source.utf16_offset(self.pos),
        })))
    }

    pub fn unexpected<T>(&self) -> Parse<T> {
        self.unexpected_at(self.start)
    }

    pub fn unexpected_at<T>(&self, pos: usize) -> Parse<T> {
        self.raise(pos, "Unexpected token")
    }

    // ## Tokens

    pub fn eat(&mut self, token: Token) -> Parse<bool> {
        if self.token != token {
            return Ok(false);
        }
        self.next()?;
        Ok(true)
    }

    pub fn expect(&mut self, token: Token) -> Parse<()> {
        if self.eat(token)? {
            Ok(())
        } else {
            self.unexpected()
        }
    }

    pub fn is_contextual(&self, name: &str) -> bool {
        self.token == Token::Name && !self.contains_esc && self.value.is_word(name)
    }

    pub fn eat_contextual(&mut self, name: &str) -> Parse<bool> {
        if !self.is_contextual(name) {
            return Ok(false);
        }
        self.next()?;
        Ok(true)
    }

    pub fn expect_contextual(&mut self, name: &str) -> Parse<()> {
        if self.eat_contextual(name)? {
            Ok(())
        } else {
            self.unexpected()
        }
    }

    pub fn line_break_before_token(&self) -> bool {
        self.source.has_line_break(self.last_end, self.start)
    }

    pub fn can_insert_semicolon(&self) -> bool {
        self.token == Token::Eof || self.token == Token::BraceR || self.line_break_before_token()
    }

    pub fn semicolon(&mut self) -> Parse<()> {
        if self.eat(Token::Semi)? || self.can_insert_semicolon() {
            Ok(())
        } else {
            self.unexpected()
        }
    }

    /// Whether a list ends after a trailing comma; also eats the closing token.
    pub fn after_trailing_comma(&mut self, close: Token) -> Parse<bool> {
        self.eat(close)
    }

    // ## Destructuring errors

    pub fn check_pattern_errors(&self, errors: &DestructuringErrors, is_assign: bool) -> Parse<()> {
        if let Some(pos) = errors.trailing_comma {
            return self.raise(pos, "Comma is not permitted after the rest element");
        }
        let (parens, message) = if is_assign {
            (errors.parenthesized_assign, "Assigning to rvalue")
        } else {
            (errors.parenthesized_bind, "Parenthesized pattern")
        };
        parens.map_or(Ok(()), |pos| self.raise(pos, message))
    }

    pub fn check_expression_errors(&self, errors: &DestructuringErrors) -> Parse<()> {
        if let Some(pos) = errors.shorthand_assign {
            return self.raise(
                pos,
                "Shorthand property assignments are valid only in destructuring patterns",
            );
        }
        if let Some(pos) = errors.double_proto {
            return self.raise(pos, "Redefinition of __proto__ property");
        }
        Ok(())
    }

    pub fn check_yield_await_in_default_params(&self) -> Parse<()> {
        if let Some(pos) = self
            .yield_pos
            .filter(|&pos| self.await_pos.is_none_or(|other| pos < other))
        {
            return self.raise(pos, "Yield expression cannot be a default value");
        }
        if let Some(pos) = self.await_pos {
            return self.raise(pos, "Await expression cannot be a default value");
        }
        Ok(())
    }

    // ## Directives

    /// Whether a `"use strict"` directive is in the prologue at `start`.
    pub fn strict_directive(&self, start: usize) -> bool {
        if self.options.ecma_version < 5 {
            return false;
        }
        let mut start = start;
        loop {
            start = self.space_end(start);
            let Some(end) = self.string_literal_end(start) else {
                return false;
            };
            if self.source.slice(start + 1, end - 1) == "use strict" {
                return self.ends_directive(end);
            }
            start = self.space_end(end);
            if self.source.byte(start) == Some(b';') {
                start += 1;
            }
        }
    }

    /// Whether the text after a directive's string cannot continue the expression.
    fn ends_directive(&self, string_end: usize) -> bool {
        let end = self.space_end(string_end);
        let Some(next) = self.source.byte(end) else {
            return true;
        };
        let after = self.source.byte(end + 1);
        match next {
            b';' | b'}' => true,
            _ if !self.source.has_line_break(string_end, end) => false,
            b'(' | b'`' | b'.' | b'[' | b'/' | b'*' | b'%' | b'<' | b'>' | b'=' | b',' | b'?'
            | b'^' | b'&' => false,
            b'+' | b'-' => after == Some(next),
            b'!' => after != Some(b'='),
            b'i' => !self.is_keyword_operator_at(end),
            _ => true,
        }
    }

    /// The end of the string literal at `start`. Like acorn's pattern, it does not mind line
    /// breaks.
    fn string_literal_end(&self, start: usize) -> Option<usize> {
        let quote = self
            .source
            .byte(start)
            .filter(|byte| matches!(byte, b'"' | b'\''))?;
        let mut offset = start + 1;
        loop {
            match self.source.byte(offset)? {
                b'\\' => offset += 2,
                byte if byte == quote => return Some(offset + 1),
                _ => offset += 1,
            }
        }
    }

    /// Whether `in` or `instanceof` is at `pos`.
    fn is_keyword_operator_at(&self, pos: usize) -> bool {
        let mut end = pos + 1;
        while let Some(char) = self
            .source
            .char(end)
            .filter(|&char| end < pos + 11 && is_identifier_part(char.into(), true))
        {
            end += char.len_utf8();
        }
        self.source.byte(end) != Some(b'\\')
            && matches!(self.source.slice(pos, end), "in" | "instanceof")
    }

    /// The end of the white space and comments at `from`, for looking ahead.
    pub fn space_end(&self, from: usize) -> usize {
        self.source.space_end(from, self.options.in_module)
    }
}
