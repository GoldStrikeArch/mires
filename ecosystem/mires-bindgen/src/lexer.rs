//! TypeScript `.d.ts` lexer with JSDoc comment attachment and accurate line/column spans.

use std::fmt;

/// 1-based source location in a `.d.ts` file.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Span {
    pub line: usize,
    pub column: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// Lexical error produced while tokenizing `.d.ts` input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lex error at {}: {}", self.span, self.message)
    }
}

/// One lexical token with optional immediately-preceding JSDoc comment text.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    pub doc: Option<String>,
}

/// Token classification for TypeScript declaration files.
///
/// Notice that `>` and `=` are always emitted as individual single-character tokens so nested
/// generic closings (`Array<Promise<string>>`) and tightly-formatted type aliases
/// (`type Foo<T>=Bar<T>`) never get mis-tokenized as shift or comparison operators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TokenKind {
    Ident(String),
    StringLit(String),
    TemplateLit(String),
    NumberLit(String),
    DotDotDot,
    Arrow,
    QuestionDot,
    Dot,
    Comma,
    Colon,
    Semi,
    Question,
    Bang,
    Eq,
    Pipe,
    Amp,
    Lt,
    Gt,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Plus,
    Minus,
    Star,
    Slash,
    Hash,
    At,
    Tilde,
    Caret,
    Percent,
    Eof,
}

impl TokenKind {
    /// Human-readable description for diagnostics.
    #[must_use]
    pub fn describe(&self) -> &'static str {
        match self {
            Self::Ident(_) => "identifier",
            Self::StringLit(_) => "string literal",
            Self::TemplateLit(_) => "template literal",
            Self::NumberLit(_) => "number literal",
            Self::DotDotDot => "`...`",
            Self::Arrow => "`=>`",
            Self::QuestionDot => "`?.`",
            Self::Dot => "`.`",
            Self::Comma => "`,`",
            Self::Colon => "`:`",
            Self::Semi => "`;`",
            Self::Question => "`?`",
            Self::Bang => "`!`",
            Self::Eq => "`=`",
            Self::Pipe => "`|`",
            Self::Amp => "`&`",
            Self::Lt => "`<`",
            Self::Gt => "`>`",
            Self::LBrace => "`{`",
            Self::RBrace => "`}`",
            Self::LParen => "`(`",
            Self::RParen => "`)`",
            Self::LBracket => "`[`",
            Self::RBracket => "`]`",
            Self::Plus => "`+`",
            Self::Minus => "`-`",
            Self::Star => "`*`",
            Self::Slash => "`/`",
            Self::Hash => "`#`",
            Self::At => "`@`",
            Self::Tilde => "`~`",
            Self::Caret => "`^`",
            Self::Percent => "`%`",
            Self::Eof => "end of file",
        }
    }
}

/// Tokenizes a TypeScript `.d.ts` source string into a `Vec<Token>` terminated by `TokenKind::Eof`.
#[cfg(test)]
pub fn lex(source: &str) -> Result<Vec<Token>, LexError> {
    lex_with_directives(source).map(|(tokens, _)| tokens)
}

/// Tokenizes a TypeScript `.d.ts` source string and also extracts any triple-slash
/// `/// <reference path="..." />` directives in source order.
pub fn lex_with_directives(source: &str) -> Result<(Vec<Token>, Vec<String>), LexError> {
    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize()?;
    Ok((tokens, lexer.references))
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    column: usize,
    pending_doc: Option<String>,
    references: Vec<String>,
}

impl<'a> Lexer<'a> {
    fn new(source: &'a str) -> Self {
        let trimmed = source.strip_prefix('\u{FEFF}').unwrap_or(source);
        Self {
            src: trimmed,
            bytes: trimmed.as_bytes(),
            pos: 0,
            line: 1,
            column: 1,
            pending_doc: None,
            references: Vec::new(),
        }
    }

    fn span(&self) -> Span {
        Span {
            line: self.line,
            column: self.column,
        }
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn peek_byte(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
        Some(ch)
    }

    fn tokenize(&mut self) -> Result<Vec<Token>, LexError> {
        let mut tokens = Vec::new();

        // Skip optional Unix shebang line at byte 0.
        if self.pos == 0 && self.src.starts_with("#!") {
            while let Some(ch) = self.bump() {
                if ch == '\n' {
                    break;
                }
            }
        }

        loop {
            self.skip_whitespace_and_comments()?;
            let span = self.span();
            let Some(ch) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span,
                    doc: self.pending_doc.take(),
                });
                return Ok(tokens);
            };

            let kind = if ch == '\'' || ch == '"' {
                TokenKind::StringLit(self.lex_string(ch, span)?)
            } else if ch == '`' {
                TokenKind::TemplateLit(self.lex_template(span)?)
            } else if ch.is_ascii_digit()
                || (ch == '.' && self.peek_byte(1).is_some_and(|b| b.is_ascii_digit()))
            {
                TokenKind::NumberLit(self.lex_number())
            } else if is_ident_start(ch) {
                TokenKind::Ident(self.lex_ident())
            } else {
                self.lex_punct(span)?
            };

            tokens.push(Token {
                kind,
                span,
                doc: self.pending_doc.take(),
            });
        }
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), LexError> {
        loop {
            while let Some(ch) = self.peek() {
                if ch.is_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }

            if self.peek_byte(0) == Some(b'/') && self.peek_byte(1) == Some(b'/') {
                self.bump();
                self.bump();
                let is_triple_slash = self.peek_byte(0) == Some(b'/');
                if is_triple_slash {
                    self.bump();
                }
                let line_start = self.pos;
                while let Some(ch) = self.peek() {
                    if ch == '\n' {
                        break;
                    }
                    self.bump();
                }
                if is_triple_slash {
                    let body = &self.src[line_start..self.pos];
                    if let Some(ref_path) = parse_triple_slash_reference_path(body) {
                        self.references.push(ref_path);
                    }
                }
                if self.peek() == Some('\n') {
                    self.bump();
                }
                continue;
            }

            if self.peek_byte(0) == Some(b'/') && self.peek_byte(1) == Some(b'*') {
                let start_span = self.span();
                self.bump(); // /
                self.bump(); // *
                let is_jsdoc = self.peek_byte(0) == Some(b'*') && self.peek_byte(1) != Some(b'/');
                if is_jsdoc {
                    self.bump(); // second *
                }
                let content_start = self.pos;
                let mut closed = false;
                while self.pos < self.bytes.len() {
                    if self.peek_byte(0) == Some(b'*') && self.peek_byte(1) == Some(b'/') {
                        let raw = &self.src[content_start..self.pos];
                        self.bump();
                        self.bump();
                        if is_jsdoc {
                            let cleaned = clean_jsdoc(raw);
                            if !cleaned.is_empty() {
                                self.pending_doc = Some(cleaned);
                            }
                        }
                        closed = true;
                        break;
                    }
                    self.bump();
                }
                if !closed {
                    return Err(LexError {
                        message: "unterminated block comment".to_owned(),
                        span: start_span,
                    });
                }
                continue;
            }

            break;
        }
        Ok(())
    }

    fn lex_string(&mut self, quote: char, start_span: Span) -> Result<String, LexError> {
        self.bump(); // opening quote
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == quote {
                return Ok(out);
            }
            if ch == '\n' || ch == '\r' {
                return Err(LexError {
                    message: "unterminated string literal".to_owned(),
                    span: start_span,
                });
            }
            if ch == '\\' {
                self.lex_escape(&mut out, start_span)?;
            } else {
                out.push(ch);
            }
        }
        Err(LexError {
            message: "unterminated string literal".to_owned(),
            span: start_span,
        })
    }

    fn lex_escape(&mut self, out: &mut String, start_span: Span) -> Result<(), LexError> {
        let Some(esc) = self.bump() else {
            return Err(LexError {
                message: "unterminated escape sequence in string literal".to_owned(),
                span: start_span,
            });
        };
        match esc {
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            '0' => out.push('\0'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            '`' => out.push('`'),
            'x' => {
                let code = self.read_hex_digits(2);
                if let Some(c) = code.and_then(char::from_u32) {
                    out.push(c);
                }
            }
            'u' => {
                if self.peek() == Some('{') {
                    self.bump();
                    let mut hex = String::new();
                    while let Some(c) = self.peek() {
                        if c == '}' {
                            self.bump();
                            break;
                        }
                        hex.push(c);
                        self.bump();
                    }
                    if let Ok(val) = u32::from_str_radix(&hex, 16) {
                        if let Some(c) = char::from_u32(val) {
                            out.push(c);
                        }
                    }
                } else if let Some(c) = self.read_hex_digits(4).and_then(char::from_u32) {
                    out.push(c);
                }
            }
            '\n' => {}
            '\r' => {
                if self.peek() == Some('\n') {
                    self.bump();
                }
            }
            other => out.push(other),
        }
        Ok(())
    }

    fn read_hex_digits(&mut self, count: usize) -> Option<u32> {
        let mut hex = String::with_capacity(count);
        for _ in 0..count {
            let c = self.peek()?;
            if !c.is_ascii_hexdigit() {
                return None;
            }
            hex.push(c);
            self.bump();
        }
        u32::from_str_radix(&hex, 16).ok()
    }

    fn lex_template(&mut self, start_span: Span) -> Result<String, LexError> {
        self.bump(); // opening `
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == '`' {
                return Ok(out);
            }
            if ch == '\\' {
                out.push('\\');
                if let Some(next) = self.bump() {
                    out.push(next);
                }
                continue;
            }
            if ch == '$' && self.peek() == Some('{') {
                out.push('$');
                out.push('{');
                self.bump(); // '{'
                let mut depth = 1usize;
                while depth > 0 {
                    let Some(inner) = self.bump() else {
                        return Err(LexError {
                            message: "unterminated template literal interpolation".to_owned(),
                            span: start_span,
                        });
                    };
                    out.push(inner);
                    match inner {
                        '{' => depth += 1,
                        '}' => depth -= 1,
                        '\'' | '"' => {
                            let inner_str = self.lex_string_raw(inner, start_span)?;
                            out.push_str(&inner_str);
                            out.push(inner);
                        }
                        '`' => {
                            let nested = self.lex_template(start_span)?;
                            out.push_str(&nested);
                            out.push('`');
                        }
                        _ => {}
                    }
                }
                continue;
            }
            out.push(ch);
        }
        Err(LexError {
            message: "unterminated template literal".to_owned(),
            span: start_span,
        })
    }

    fn lex_string_raw(&mut self, quote: char, start_span: Span) -> Result<String, LexError> {
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == quote {
                return Ok(out);
            }
            out.push(ch);
            if ch == '\\' {
                if let Some(esc) = self.bump() {
                    out.push(esc);
                }
            }
        }
        Err(LexError {
            message: "unterminated string literal inside template".to_owned(),
            span: start_span,
        })
    }

    fn lex_number(&mut self) -> String {
        let start = self.pos;
        if self.peek_byte(0) == Some(b'0')
            && matches!(
                self.peek_byte(1),
                Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
            )
        {
            self.bump();
            self.bump();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_hexdigit() || ch == '_' {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some('n') {
                self.bump();
            }
            return self.src[start..self.pos].to_owned();
        }

        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() || ch == '_' {
                self.bump();
            } else {
                break;
            }
        }
        if self.peek() == Some('.') && self.peek_byte(1) != Some(b'.') {
            self.bump();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() || ch == '_' {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() || ch == '_' {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if self.peek() == Some('n') {
            self.bump();
        }
        self.src[start..self.pos].to_owned()
    }

    fn lex_ident(&mut self) -> String {
        let start = self.pos;
        self.bump();
        while let Some(ch) = self.peek() {
            if is_ident_continue(ch) {
                self.bump();
            } else {
                break;
            }
        }
        self.src[start..self.pos].to_owned()
    }

    fn lex_punct(&mut self, span: Span) -> Result<TokenKind, LexError> {
        let ch = self.bump().expect("caller checked peek().is_some()");
        let kind = match ch {
            '.' => {
                if self.peek_byte(0) == Some(b'.') && self.peek_byte(1) == Some(b'.') {
                    self.bump();
                    self.bump();
                    TokenKind::DotDotDot
                } else {
                    TokenKind::Dot
                }
            }
            '=' => {
                if self.peek() == Some('>') {
                    self.bump();
                    TokenKind::Arrow
                } else {
                    TokenKind::Eq
                }
            }
            '?' => {
                if self.peek() == Some('.')
                    && !self.peek_byte(1).is_some_and(|b| b.is_ascii_digit())
                {
                    self.bump();
                    TokenKind::QuestionDot
                } else {
                    TokenKind::Question
                }
            }
            ',' => TokenKind::Comma,
            ':' => TokenKind::Colon,
            ';' => TokenKind::Semi,
            '!' => TokenKind::Bang,
            '|' => TokenKind::Pipe,
            '&' => TokenKind::Amp,
            '<' => TokenKind::Lt,
            '>' => TokenKind::Gt,
            '{' => TokenKind::LBrace,
            '}' => TokenKind::RBrace,
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            '[' => TokenKind::LBracket,
            ']' => TokenKind::RBracket,
            '+' => TokenKind::Plus,
            '-' => TokenKind::Minus,
            '*' => TokenKind::Star,
            '/' => TokenKind::Slash,
            '#' => TokenKind::Hash,
            '@' => TokenKind::At,
            '~' => TokenKind::Tilde,
            '^' => TokenKind::Caret,
            '%' => TokenKind::Percent,
            other => {
                return Err(LexError {
                    message: format!("unexpected character `{other}`"),
                    span,
                });
            }
        };
        Ok(kind)
    }
}

fn is_ident_start(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphabetic()
}

fn is_ident_continue(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphanumeric()
}

/// Extracts `path` from a TypeScript triple-slash directive body such as
/// `<reference path="./extra.d.ts" />` or `<reference path='./extra.d.ts'/>`.
fn parse_triple_slash_reference_path(comment_body: &str) -> Option<String> {
    let trimmed = comment_body.trim();
    let rest = trimmed.strip_prefix('<')?.trim_start();
    let rest = rest.strip_prefix("reference")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let inner = rest.trim();
    let inner = inner.strip_suffix("/>")?.trim();

    let mut cursor = inner;
    while !cursor.is_empty() {
        cursor = cursor.trim_start();
        let eq_pos = cursor.find('=')?;
        let attr_name = cursor[..eq_pos].trim();
        cursor = cursor[eq_pos + 1..].trim_start();
        let quote = cursor.chars().next()?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        cursor = &cursor[quote.len_utf8()..];
        let end_quote = cursor.find(quote)?;
        let value = &cursor[..end_quote];
        cursor = &cursor[end_quote + quote.len_utf8()..];
        if attr_name == "path" && !value.trim().is_empty() {
            return Some(value.to_owned());
        }
    }
    None
}

/// Strips leading `*` markers and outer blank lines from a raw JSDoc comment body.
fn clean_jsdoc(raw: &str) -> String {
    let mut lines: Vec<&str> = raw
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if let Some(after_star) = trimmed.strip_prefix('*') {
                after_star
                    .strip_prefix(' ')
                    .unwrap_or(after_star)
                    .trim_end()
            } else {
                line.trim_end()
            }
        })
        .collect();

    while lines.first().is_some_and(|l| l.trim().is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }

    // Drop single-line leading indentation if JSDoc was written on one line like `/** foo */`.
    if lines.len() == 1 {
        return lines[0].trim().to_owned();
    }

    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_comments_and_jsdoc_attachment() {
        let src = "\u{FEFF}#!/usr/bin/env node\n\
            // line comment\n\
            /* regular block comment */\n\
            /***\n\
             * Empty-style doc banner\n\
             */\n\
            /**\n\
             * Parses markdown.\n\
             * @param src Input text\n\
             */\n\
            export function parse(src: string): string;\n";

        let tokens = lex(src).expect("lex succeeds");
        assert_eq!(tokens[0].kind, TokenKind::Ident("export".to_owned()));
        assert_eq!(
            tokens[0].doc.as_deref(),
            Some("Parses markdown.\n@param src Input text")
        );
        assert_eq!(tokens[1].kind, TokenKind::Ident("function".to_owned()));
        assert_eq!(tokens[1].doc, None);
    }

    #[test]
    fn lex_strings_templates_numbers_and_generic_closing_punct() {
        let src = r#"
            type A = 'hello\nworld' | "quote\"here\u0041";
            type B = `on${keyof { a: 1 }}Event`;
            type C = Array<Promise<string>>;
            type D<T>=T;
            const n = 0xFF + 1_000.5e-2 + 42n;
            function f(...args: string[]): (x?: number) => void;
        "#;

        let tokens = lex(src).expect("lex succeeds");
        let kinds: Vec<&TokenKind> = tokens.iter().map(|t| &t.kind).collect();

        assert!(kinds.contains(&&TokenKind::StringLit("hello\nworld".to_owned())));
        assert!(kinds.contains(&&TokenKind::StringLit("quote\"hereA".to_owned())));
        assert!(kinds.contains(&&TokenKind::TemplateLit(
            "on${keyof { a: 1 }}Event".to_owned()
        )));
        assert!(kinds.contains(&&TokenKind::DotDotDot));
        assert!(kinds.contains(&&TokenKind::Arrow));
        assert!(kinds.contains(&&TokenKind::NumberLit("0xFF".to_owned())));
        assert!(kinds.contains(&&TokenKind::NumberLit("1_000.5e-2".to_owned())));
        assert!(kinds.contains(&&TokenKind::NumberLit("42n".to_owned())));

        // Verify `>>` is emitted as two separate `Gt` tokens and `>=` in `D<T>=T` as `Gt`, `Eq`.
        let gt_gt = tokens
            .windows(2)
            .any(|w| w[0].kind == TokenKind::Gt && w[1].kind == TokenKind::Gt);
        let gt_eq = tokens
            .windows(2)
            .any(|w| w[0].kind == TokenKind::Gt && w[1].kind == TokenKind::Eq);
        assert!(gt_gt, "expected adjacent Gt tokens for nested generics");
        assert!(gt_eq, "expected Gt followed by Eq for `type D<T>=T`");
    }

    #[test]
    fn lex_error_reports_accurate_line_and_column() {
        let err = lex("export const x = 1;\nexport const s = \"unterminated").unwrap_err();
        assert_eq!(
            err.span,
            Span {
                line: 2,
                column: 18
            }
        );
        assert!(err.message.contains("unterminated string"));

        let err2 = lex("export const x = 1;\n/* never closed").unwrap_err();
        assert_eq!(err2.span, Span { line: 2, column: 1 });
        assert!(err2.message.contains("unterminated block comment"));
    }
}
