//! JavaScript lexical scanner and expression validator for `js!{}` blocks.
//!
//! A `js!{}` block does not run a full ECMAScript parser. Instead, explicit `#{expr}` holes mark
//! every Rust value crossing into JavaScript, and this module drives a single unified pass over
//! [`mires_marker_abi::jslex::Lexer`] for both entry points:
//!
//! 1. [`extract_raw_holes`] scans a verbatim raw-string block (`js!(r#"..."#)`) in JavaScript
//!    lexical context, extracting every `#{expr}` hole outside strings, comments, regexes, and
//!    template literal text (while honoring `#{expr}` inside template `${ ... }` substitutions),
//!    replacing each hole with its slot name (`_$js0`, `_$js1`, ...), and validating the
//!    expression in the same pass.
//! 2. [`validate`] checks a token-stream block's reconstructed JavaScript expression: non-empty
//!    body, balanced brackets, terminated literals/comments/regexes, no top-level `;` or
//!    statement keywords, and no user-written reserved slot names (`_$jsN`).

use std::fmt;
use std::ops::Range;

use mires_marker_abi::block;
use mires_marker_abi::jslex::{self, Lexer, Token, TokenKind};

/// Bracket delimiter kind in a `js!{}` expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bracket {
    /// Parentheses `(` / `)`.
    Paren,
    /// Square brackets `[` / `]`.
    Square,
    /// Curly braces `{` / `}` (including `${ ... }` template substitutions).
    Brace,
}

impl Bracket {
    /// Opening delimiter character.
    #[must_use]
    pub const fn open_char(self) -> char {
        match self {
            Self::Paren => '(',
            Self::Square => '[',
            Self::Brace => '{',
        }
    }

    /// Closing delimiter character.
    #[must_use]
    pub const fn close_char(self) -> char {
        match self {
            Self::Paren => ')',
            Self::Square => ']',
            Self::Brace => '}',
        }
    }
}

/// String literal quote delimiter in a `js!{}` expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuoteKind {
    /// Single quote `'`.
    Single,
    /// Double quote `"`.
    Double,
}

impl QuoteKind {
    /// Quote delimiter character.
    #[must_use]
    pub const fn as_char(self) -> char {
        match self {
            Self::Single => '\'',
            Self::Double => '"',
        }
    }
}

/// Result of extracting and validating explicit `#{expr}` holes from a raw-string `js!{}` block.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawExtract {
    /// The JavaScript source with every `#{expr}` replaced by its emitted slot name (`_$js0`, ...).
    pub text: String,
    /// The raw Rust expression source text inside each `#{...}` hole, in order.
    pub holes: Vec<String>,
    /// Byte ranges of each emitted `_$jsN` slot in [`text`](Self::text), matching [`holes`](Self::holes).
    pub slot_ranges: Vec<Range<usize>>,
}

/// Error returned by [`extract_raw_holes`] or [`validate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LexError {
    /// The block contains no JavaScript tokens (empty, whitespace-only, or comments-only).
    Empty,
    /// A `#{...}` interpolation hole reached EOF without a matching `}`.
    UnclosedHole,
    /// An opening `(`, `[`, or `{` reached EOF without its matching closer.
    UnclosedBracket(Bracket),
    /// A closing `)`, `]`, or `}` appeared with no open bracket.
    UnopenedBracket(Bracket),
    /// A closing bracket did not match the innermost open bracket.
    MismatchedBracket { open: Bracket, close: Bracket },
    /// A template literal reached EOF without a closing `` ` ``.
    UnterminatedTemplate,
    /// A `/*` block comment reached EOF without `*/`.
    UnterminatedBlockComment,
    /// A single- or double-quoted string literal reached EOF without its closing quote.
    UnterminatedString(QuoteKind),
    /// A regular expression literal hit a newline or EOF before its closing `/`.
    UnterminatedRegex,
    /// The source mentioned a reserved capture slot name such as `_$js0`.
    ReservedSlotName(String),
    /// A statement-opening keyword appeared at top level.
    StatementKeyword(String),
    /// A `;` appeared at top level.
    TopLevelSemicolon,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("`js!{}` takes one JavaScript expression"),
            Self::UnclosedHole => f.write_str("a `#{...}` interpolation hole is never closed"),
            Self::UnclosedBracket(open) => write!(f, "`{}` is never closed", open.open_char()),
            Self::UnopenedBracket(close) => {
                write!(
                    f,
                    "`{}` closes a bracket that was never opened",
                    close.close_char()
                )
            }
            Self::MismatchedBracket { open, close } => {
                write!(
                    f,
                    "`{}` is closed by `{}`",
                    open.open_char(),
                    close.close_char()
                )
            }
            Self::UnterminatedTemplate => f.write_str("a template literal is never closed"),
            Self::UnterminatedBlockComment => f.write_str("a block comment is never closed"),
            Self::UnterminatedString(quote) => {
                write!(f, "a {} string is never closed", quote.as_char())
            }
            Self::UnterminatedRegex => f.write_str("a regular expression is never closed"),
            Self::ReservedSlotName(word) => write!(
                f,
                "`{word}` is what a capture slot is emitted as, so a block cannot spell it"
            ),
            Self::StatementKeyword(word) => write!(
                f,
                "`{word}` opens a statement and a `js!{{}}` block is one expression"
            ),
            Self::TopLevelSemicolon => {
                f.write_str("a `js!{}` block is one expression, and `;` ends a statement")
            }
        }
    }
}

impl std::error::Error for LexError {}

/// Keywords that open a statement. A `js!{}` block is one expression, so any of these at the
/// outermost depth (outside property names and `import(...)` / `import.meta`) is refused.
const STATEMENT_WORDS: [&str; 17] = [
    "break", "const", "continue", "debugger", "do", "export", "for", "if", "import", "let",
    "return", "switch", "throw", "try", "var", "while", "with",
];

/// Output sink driving [`Scanner`]'s single-pass lexical walk so each mode produces its exact
/// output type without enum tag matching or `unreachable!()`.
trait ScanSink {
    type Output;

    /// Appends ordinary JavaScript source text to the sink (no-op when only validating).
    fn emit(&mut self, text: &str);

    /// Returns whether the reserved-slot token at `tok` was emitted by the macro itself.
    fn is_emitted_slot(&self, tok: Token) -> bool;

    /// Attempts to consume a `#{...}` interpolation hole starting at `content_start` (byte offset
    /// immediately after `#{`), returning `Ok(Some(after_close))` when consumed or `Ok(None)` when
    /// `#` should be scanned as ordinary JavaScript punctuation.
    fn try_extract_hole(
        &mut self,
        source: &str,
        content_start: usize,
    ) -> Result<Option<usize>, LexError>;

    /// Produces the final mode-specific output after scanning completes without error.
    fn finish(self) -> Self::Output;
}

/// Sink that validates pre-substituted JS whose emitted slot names occupy `slot_ranges`.
struct ValidateSink<'a> {
    slot_ranges: &'a [Range<usize>],
}

impl ScanSink for ValidateSink<'_> {
    type Output = ();

    fn emit(&mut self, _text: &str) {}

    fn is_emitted_slot(&self, tok: Token) -> bool {
        self.slot_ranges.contains(&(tok.start..tok.end))
    }

    fn try_extract_hole(
        &mut self,
        _source: &str,
        _content_start: usize,
    ) -> Result<Option<usize>, LexError> {
        Ok(None)
    }

    fn finish(self) {}
}

/// Sink that extracts `#{expr}` holes from a verbatim raw-string block while validating.
struct ExtractRawSink {
    out: String,
    holes: Vec<String>,
    slot_ranges: Vec<Range<usize>>,
}

impl ExtractRawSink {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            out: String::with_capacity(capacity),
            holes: Vec::new(),
            slot_ranges: Vec::new(),
        }
    }
}

impl ScanSink for ExtractRawSink {
    type Output = RawExtract;

    fn emit(&mut self, text: &str) {
        self.out.push_str(text);
    }

    fn is_emitted_slot(&self, _tok: Token) -> bool {
        false
    }

    fn try_extract_hole(
        &mut self,
        source: &str,
        content_start: usize,
    ) -> Result<Option<usize>, LexError> {
        let (hole_src, after_close) = scan_rust_hole(source, content_start)?;
        if self
            .out
            .chars()
            .last()
            .is_some_and(jslex::is_ident_continue)
        {
            self.out.push(' ');
        }
        let slot_start = self.out.len();
        self.out.push_str(&block::slot_name(self.holes.len()));
        let slot_end = self.out.len();
        self.slot_ranges.push(slot_start..slot_end);
        self.holes.push(hole_src.to_owned());
        if source[after_close..]
            .chars()
            .next()
            .is_some_and(jslex::is_ident_continue)
        {
            self.out.push(' ');
        }
        Ok(Some(after_close))
    }

    fn finish(self) -> RawExtract {
        RawExtract {
            text: self.out,
            holes: self.holes,
            slot_ranges: self.slot_ranges,
        }
    }
}

/// Unified single-pass scanner and expression validator backed by [`jslex::Lexer`].
struct Scanner<'a, S: ScanSink> {
    source: &'a str,
    lexer: Lexer<'a>,
    sink: S,
    brackets: Vec<Bracket>,
    after_member_prefix: bool,
    has_token: bool,
}

impl<'a, S: ScanSink> Scanner<'a, S> {
    fn new(source: &'a str, sink: S) -> Self {
        Self {
            source,
            lexer: Lexer::new(source),
            sink,
            brackets: Vec::new(),
            after_member_prefix: false,
            has_token: false,
        }
    }

    fn mark_non_member_token(&mut self) {
        self.has_token = true;
        self.after_member_prefix = false;
    }

    fn close_bracket(&mut self, close: Bracket) -> Result<(), LexError> {
        let Some(open) = self.brackets.pop() else {
            return Err(LexError::UnopenedBracket(close));
        };
        if close != open {
            return Err(LexError::MismatchedBracket { open, close });
        }
        Ok(())
    }

    fn run(mut self) -> Result<S::Output, LexError> {
        while let Some(tok) = self.lexer.next() {
            let text = tok.text(self.source);
            match tok.kind {
                TokenKind::Whitespace | TokenKind::Newline | TokenKind::LineComment => {
                    self.sink.emit(text);
                }
                TokenKind::BlockComment => {
                    if !self.lexer.last_token_terminated() {
                        return Err(LexError::UnterminatedBlockComment);
                    }
                    self.sink.emit(text);
                }
                TokenKind::String => {
                    if !self.lexer.last_token_terminated() {
                        let quote = if text.starts_with('\'') {
                            QuoteKind::Single
                        } else {
                            QuoteKind::Double
                        };
                        return Err(LexError::UnterminatedString(quote));
                    }
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::Regex => {
                    if !self.lexer.last_token_terminated() {
                        return Err(LexError::UnterminatedRegex);
                    }
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::TemplateNoSub => {
                    if !self.lexer.last_token_terminated() {
                        return Err(LexError::UnterminatedTemplate);
                    }
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::TemplateHead => {
                    self.brackets.push(Bracket::Brace);
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::TemplateMiddle => {
                    self.close_bracket(Bracket::Brace)?;
                    self.brackets.push(Bracket::Brace);
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::TemplateTail => {
                    self.close_bracket(Bracket::Brace)?;
                    if !self.lexer.last_token_terminated() {
                        return Err(LexError::UnterminatedTemplate);
                    }
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::Number => {
                    self.sink.emit(text);
                    self.mark_non_member_token();
                }
                TokenKind::Ident => self.handle_ident(tok, text)?,
                TokenKind::Punct => self.handle_punct(tok, text)?,
            }
        }

        if let Some(&open) = self.brackets.last() {
            return Err(LexError::UnclosedBracket(open));
        }
        if !self.has_token {
            return Err(LexError::Empty);
        }
        Ok(self.sink.finish())
    }

    fn handle_ident(&mut self, tok: Token, text: &str) -> Result<(), LexError> {
        self.has_token = true;
        if block::is_slot_name(text) {
            if !self.sink.is_emitted_slot(tok) {
                return Err(LexError::ReservedSlotName(text.to_owned()));
            }
            self.after_member_prefix = false;
            return Ok(());
        }

        if self.brackets.is_empty() && !self.after_member_prefix && STATEMENT_WORDS.contains(&text)
        {
            let is_dynamic_import =
                text == "import" && next_non_trivia_is_open_paren_or_dot(&self.source[tok.end..]);
            if !is_dynamic_import {
                return Err(LexError::StatementKeyword(text.to_owned()));
            }
        }

        self.sink.emit(text);
        self.after_member_prefix = false;
        Ok(())
    }

    fn handle_punct(&mut self, tok: Token, text: &str) -> Result<(), LexError> {
        if text == "#" && self.source.as_bytes().get(tok.end) == Some(&b'{') {
            if let Some(after_close) = self.sink.try_extract_hole(self.source, tok.end + 1)? {
                self.lexer.skip_to_as_ident(after_close);
                self.mark_non_member_token();
                return Ok(());
            }
        }

        self.has_token = true;
        match text {
            "(" => self.brackets.push(Bracket::Paren),
            "[" => self.brackets.push(Bracket::Square),
            "{" => self.brackets.push(Bracket::Brace),
            ")" => self.close_bracket(Bracket::Paren)?,
            "]" => self.close_bracket(Bracket::Square)?,
            "}" => self.close_bracket(Bracket::Brace)?,
            ";" if self.brackets.is_empty() => return Err(LexError::TopLevelSemicolon),
            _ => {}
        }
        self.sink.emit(text);
        self.after_member_prefix = matches!(text, "." | "?." | "#");
        Ok(())
    }
}

/// Returns whether the next non-trivia JavaScript token in `rest` is `(` or `.` (identifying
/// `import(...)` dynamic imports and `import.meta`).
fn next_non_trivia_is_open_paren_or_dot(rest: &str) -> bool {
    Lexer::new(rest)
        .find(|tok| !tok.is_trivia())
        .is_some_and(|tok| tok.kind == TokenKind::Punct && matches!(tok.text(rest), "(" | "."))
}

// ---------------------------------------------------------------------------------------------
// Embedded Rust `#{...}` hole scanner (UTF-8 byte cursor, zero `Vec<char>` allocation)
// ---------------------------------------------------------------------------------------------

fn next_char_end(source: &str, at: usize) -> usize {
    source[at..]
        .chars()
        .next()
        .map_or(source.len(), |ch| at + ch.len_utf8())
}

/// Scans a Rust `#{...}` interpolation hole starting at `content_start` (the byte offset
/// immediately after `#{`). Respects nested braces, Rust strings, Rust raw strings, char literals
/// (without misreading lifetimes), and line/nested block comments.
///
/// Returns `(inner_rust_source, byte_offset_after_closing_brace)`.
fn scan_rust_hole(source: &str, content_start: usize) -> Result<(&str, usize), LexError> {
    let bytes = source.as_bytes();
    let mut at = content_start;
    let mut depth = 1usize;

    while at < bytes.len() {
        let b = bytes[at];
        if b == b'/' && bytes.get(at + 1) == Some(&b'/') {
            at += 2;
            while at < bytes.len() && bytes[at] != b'\n' {
                at += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(at + 1) == Some(&b'*') {
            at = skip_rust_block_comment(bytes, at)?;
            continue;
        }
        if let Some(after_raw) = try_skip_rust_raw_string(source, content_start, at)? {
            at = after_raw;
            continue;
        }
        if b == b'"' {
            at = skip_rust_string(source, at)?;
            continue;
        }
        if b == b'\'' {
            at = skip_rust_char_or_lifetime(source, at);
            continue;
        }
        match b {
            b'{' => {
                depth += 1;
                at += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok((&source[content_start..at], at + 1));
                }
                at += 1;
            }
            _ if b < 0x80 => at += 1,
            _ => at = next_char_end(source, at),
        }
    }

    Err(LexError::UnclosedHole)
}

/// Skips a Rust nested `/* ... */` block comment inside a `#{...}` hole.
fn skip_rust_block_comment(bytes: &[u8], start: usize) -> Result<usize, LexError> {
    let mut at = start + 2;
    let mut depth = 1usize;
    while at < bytes.len() {
        if bytes[at] == b'/' && bytes.get(at + 1) == Some(&b'*') {
            depth += 1;
            at += 2;
        } else if bytes[at] == b'*' && bytes.get(at + 1) == Some(&b'/') {
            depth -= 1;
            at += 2;
            if depth == 0 {
                return Ok(at);
            }
        } else {
            at += 1;
        }
    }
    Err(LexError::UnclosedHole)
}

/// Skips a Rust double-quoted string literal (`"..."`) inside a `#{...}` hole.
fn skip_rust_string(source: &str, start: usize) -> Result<usize, LexError> {
    let bytes = source.as_bytes();
    let mut at = start + 1;
    while at < bytes.len() {
        let b = bytes[at];
        if b == b'\\' {
            at += 1;
            if at < bytes.len() {
                at = next_char_end(source, at);
            }
        } else if b == b'"' {
            return Ok(at + 1);
        } else if b < 0x80 {
            at += 1;
        } else {
            at = next_char_end(source, at);
        }
    }
    Err(LexError::UnclosedHole)
}

/// If `at` starts a Rust raw string (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`) not preceded
/// by an identifier character, skips past it and returns `Ok(Some(end_byte_offset))`.
fn try_skip_rust_raw_string(
    source: &str,
    content_start: usize,
    at: usize,
) -> Result<Option<usize>, LexError> {
    let bytes = source.as_bytes();
    if at > content_start
        && source[content_start..at]
            .chars()
            .next_back()
            .is_some_and(|ch| ch.is_alphanumeric() || ch == '_')
    {
        return Ok(None);
    }
    let after_prefix = match bytes[at] {
        b'r' => at + 1,
        b'b' | b'c' if bytes.get(at + 1) == Some(&b'r') => at + 2,
        _ => return Ok(None),
    };
    let mut cursor = after_prefix;
    let mut hashes = 0usize;
    while bytes.get(cursor) == Some(&b'#') {
        hashes += 1;
        cursor += 1;
    }
    if bytes.get(cursor) != Some(&b'"') {
        return Ok(None);
    }
    cursor += 1;
    while cursor < bytes.len() {
        if bytes[cursor] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && bytes.get(cursor + 1 + matched) == Some(&b'#') {
                matched += 1;
            }
            if matched == hashes {
                return Ok(Some(cursor + 1 + hashes));
            }
        }
        cursor += 1;
    }
    Err(LexError::UnclosedHole)
}

/// Advances past a Rust char literal (`'a'`, `'{'`, `'é'`, `'\''`, `'\u{7d}'`), or a single `'`
/// if it introduces a lifetime (`'a`, `'static`).
fn skip_rust_char_or_lifetime(source: &str, start: usize) -> usize {
    let bytes = source.as_bytes();
    if bytes.get(start + 1) == Some(&b'\\') {
        let mut at = start + 1;
        while at < bytes.len() {
            let b = bytes[at];
            if b == b'\\' {
                at += 1;
                if at < bytes.len() {
                    at = next_char_end(source, at);
                }
            } else if b == b'\'' {
                return at + 1;
            } else if b < 0x80 {
                at += 1;
            } else {
                at = next_char_end(source, at);
            }
        }
        return at;
    }
    if let Some(ch) = source[start + 1..].chars().next() {
        let after_ch = start + 1 + ch.len_utf8();
        if ch != '\'' && bytes.get(after_ch) == Some(&b'\'') {
            return after_ch + 1;
        }
    }
    start + 1
}

/// Extracts explicit `#{expr}` holes from a verbatim raw-string block (`js!(r#"..."#)`) and
/// validates the JavaScript expression in a single pass.
///
/// Holes inside quoted JS strings, JS comments, JS regex literals, and literal template text are
/// left untouched; holes in JS code positions — including inside template `${ ... }` substitutions
/// — are extracted and replaced by `_$js0`, `_$js1`, ...
///
/// # Errors
///
/// Returns a [`LexError`] if a `#{...}` hole is unclosed or the JavaScript expression is empty,
/// unbalanced, unterminated, opens a statement, contains a top-level `;`, or spells a reserved
/// slot name (`_$js0`, ...).
pub fn extract_raw_holes(source: &str) -> Result<RawExtract, LexError> {
    Scanner::new(source, ExtractRawSink::with_capacity(source.len())).run()
}

/// Validates a JavaScript expression string whose emitted slot names occupy `slot_ranges` (UTF-8
/// byte ranges).
///
/// # Errors
///
/// Rejects empty expressions, unbalanced brackets, unterminated strings/templates/comments/regexes,
/// top-level `;` or statement keywords, and user-written reserved slot names (`_$js0`, ...).
pub fn validate(source: &str, slot_ranges: &[Range<usize>]) -> Result<(), LexError> {
    Scanner::new(source, ValidateSink { slot_ranges }).run()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract(source: &str) -> RawExtract {
        extract_raw_holes(source).expect("raw extraction and validation succeed")
    }

    fn raw_error(source: &str) -> LexError {
        extract_raw_holes(source).expect_err("expected raw extraction/validation failure")
    }

    #[test]
    fn raw_holes_extract_expressions_in_order_without_dedup() {
        let ex = extract("#{a} + #{a} + #{b + 1}");
        assert_eq!(ex.text, "_$js0 + _$js1 + _$js2");
        assert_eq!(ex.holes, ["a", "a", "b + 1"]);
    }

    #[test]
    fn raw_holes_inside_template_substitutions_and_nested_templates() {
        let ex = extract("`${#{a}} of ${#{b}}`");
        assert_eq!(ex.text, "`${_$js0} of ${_$js1}`");
        assert_eq!(ex.holes, ["a", "b"]);

        let nested = extract("`outer ${ `${#{x}}` } and ${ { k: #{y} } }`");
        assert_eq!(nested.text, "`outer ${ `${_$js0}` } and ${ { k: _$js1 } }`");
        assert_eq!(nested.holes, ["x", "y"]);
    }

    #[test]
    fn raw_holes_ignored_in_strings_comments_regexes_and_template_text() {
        let ex = extract(r##""#{not_a_hole}" + '#{also_not}' + `plain #{text}` + #{real}"##);
        assert_eq!(
            ex.text,
            r##""#{not_a_hole}" + '#{also_not}' + `plain #{text}` + _$js0"##
        );
        assert_eq!(ex.holes, ["real"]);

        let commented = extract("/* #{ignored} */ #{a} // #{also_ignored}\n + #{b}");
        assert_eq!(
            commented.text,
            "/* #{ignored} */ _$js0 // #{also_ignored}\n + _$js1"
        );
        assert_eq!(commented.holes, ["a", "b"]);

        let regexed = extract("(/#{ignored}/g).test(#{input})");
        assert_eq!(regexed.text, "(/#{ignored}/g).test(_$js0)");
        assert_eq!(regexed.holes, ["input"]);
    }

    #[test]
    fn raw_holes_handle_rust_braces_strings_chars_raw_strings_lifetimes_and_comments() {
        let ex = extract(r#"f(#{format!("{x}")}, #{"{"}, #{'{'}, #{'}'}, #{'\''}, #{'\u{7d}'})"#);
        assert_eq!(ex.text, "f(_$js0, _$js1, _$js2, _$js3, _$js4, _$js5)");
        assert_eq!(
            ex.holes,
            [
                r#"format!("{x}")"#,
                r#""{""#,
                "'{'",
                "'}'",
                r"'\''",
                r"'\u{7d}'"
            ]
        );

        let complex = extract(
            r###"g(#{if ok { a } else { b }}, #{r#"}"#}, #{br"}" }, #{/* /* } */ */ x}, #{|s: &'a str| s})"###,
        );
        assert_eq!(complex.text, "g(_$js0, _$js1, _$js2, _$js3, _$js4)");
        assert_eq!(
            complex.holes,
            [
                "if ok { a } else { b }",
                r##"r#"}"#"##,
                r#"br"}" "#,
                "/* /* } */ */ x",
                "|s: &'a str| s",
            ]
        );

        // Multi-byte UTF-8 before and inside holes preserves exact byte boundaries.
        let utf8 = extract(r#""café" + #{format!("é}")} + #{'é'}"#);
        assert_eq!(utf8.text, r#""café" + _$js0 + _$js1"#);
        assert_eq!(utf8.holes, [r#"format!("é}")"#, "'é'"]);
    }

    #[test]
    fn division_after_hole_is_not_misread_as_regex() {
        let ex = extract("#{a} / #{b} / 2");
        assert_eq!(ex.text, "_$js0 / _$js1 / 2");
        assert_eq!(ex.holes, ["a", "b"]);
    }

    #[test]
    fn js_private_fields_pass_through_untouched() {
        let ex = extract("obj.#priv + this.#return / 2");
        assert_eq!(ex.text, "obj.#priv + this.#return / 2");
        assert!(ex.holes.is_empty());
    }

    #[test]
    fn unclosed_hole_is_refused() {
        assert_eq!(raw_error("#{a + b"), LexError::UnclosedHole);
        assert_eq!(raw_error(r#"#{"unclosed"#), LexError::UnclosedHole);
        assert_eq!(raw_error("#{a { b }"), LexError::UnclosedHole);
    }

    #[test]
    fn empty_and_comment_only_blocks_are_refused() {
        for source in ["", "   \n\t ", "// just a comment", "/* only a comment */"] {
            assert_eq!(validate(source, &[]), Err(LexError::Empty), "`{source}`");
            assert_eq!(raw_error(source), LexError::Empty, "`{source}`");
        }
    }

    #[test]
    fn user_spelled_slot_names_are_refused_but_emitted_slots_pass() {
        assert_eq!(
            validate("_$js0 + 1", &[]),
            Err(LexError::ReservedSlotName("_$js0".to_owned()))
        );
        assert_eq!(
            raw_error("_$js0 + #{a}"),
            LexError::ReservedSlotName("_$js0".to_owned())
        );
        assert_eq!(
            raw_error("(_$js1) => 1"),
            LexError::ReservedSlotName("_$js1".to_owned())
        );
        // Emitted slots inside `slot_ranges` pass cleanly (ASCII and after multi-byte UTF-8).
        assert_eq!(validate("_$js0 + _$js1", &[0..5, 8..13]), Ok(()));
        let utf8 = "\"café\" + _$js0";
        let start = utf8.find("_$js0").unwrap();
        assert_eq!(
            validate(utf8, std::slice::from_ref(&(start..start + 5))),
            Ok(())
        );
    }

    #[test]
    fn top_level_statements_and_semicolons_are_refused() {
        for source in [
            "if (a) b",
            "for (;;) {}",
            "while (a) {}",
            "do {} while (a)",
            "switch (a) {}",
            "try { a() } catch (e) {}",
            "let a = 1",
            "const a = 1",
            "var a = 1",
            "return a",
            "throw a",
            "break",
            "continue",
            "debugger",
            "with (a) {}",
            "import x from 'y'",
            "export default 1",
        ] {
            let err = validate(source, &[]).expect_err(source);
            assert!(
                matches!(err, LexError::StatementKeyword(_)),
                "`{source}` reported `{err}`"
            );
            assert!(err.to_string().contains("one expression"));
        }

        assert_eq!(validate("a; b", &[]), Err(LexError::TopLevelSemicolon));
        assert_eq!(validate("a;", &[]), Err(LexError::TopLevelSemicolon));

        // Inside nested bodies, object keys, property accesses, and dynamic imports they are valid.
        for valid in [
            "(() => { const a = 1; if (a) return a; })",
            "{ class: 1, default: 2, return: 3, if: 4, for: 5 }",
            "obj.return + obj?.if + obj.#try",
            "import('./chunk.js')",
            "import.meta.url",
        ] {
            assert_eq!(validate(valid, &[]), Ok(()), "`{valid}`");
        }
    }

    #[test]
    fn unterminated_and_unbalanced_constructs_are_refused() {
        for (source, expected) in [
            ("\"a", LexError::UnterminatedString(QuoteKind::Double)),
            ("'a", LexError::UnterminatedString(QuoteKind::Single)),
            ("\"a\\", LexError::UnterminatedString(QuoteKind::Double)),
            ("\"a\\\"", LexError::UnterminatedString(QuoteKind::Double)),
            ("'a\\", LexError::UnterminatedString(QuoteKind::Single)),
            ("`a", LexError::UnterminatedTemplate),
            ("`a\\", LexError::UnterminatedTemplate),
            ("`a\\`", LexError::UnterminatedTemplate),
            ("`${a}", LexError::UnterminatedTemplate),
            ("`${a", LexError::UnclosedBracket(Bracket::Brace)),
            (
                "`${f(a}`",
                LexError::MismatchedBracket {
                    open: Bracket::Paren,
                    close: Bracket::Brace,
                },
            ),
            ("/* a", LexError::UnterminatedBlockComment),
            ("/*/", LexError::UnterminatedBlockComment),
            ("f(a", LexError::UnclosedBracket(Bracket::Paren)),
            (
                "f(a]",
                LexError::MismatchedBracket {
                    open: Bracket::Paren,
                    close: Bracket::Square,
                },
            ),
            ("a)", LexError::UnopenedBracket(Bracket::Paren)),
            ("/a", LexError::UnterminatedRegex),
            ("/a\nb/", LexError::UnterminatedRegex),
            ("/a\\/", LexError::UnterminatedRegex),
            ("/[a/", LexError::UnterminatedRegex),
        ] {
            assert_eq!(validate(source, &[]), Err(expected.clone()), "`{source}`");
            assert_eq!(raw_error(source), expected, "raw `{source}`");
        }
    }
}
