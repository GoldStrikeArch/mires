//! JavaScript lexical scanner and expression validator for `js!{}` blocks.
//!
//! A `js!{}` block does not run a full ECMAScript parser. Instead, explicit `#{expr}` holes mark
//! every Rust value crossing into JavaScript, and this module handles two small, well-defined jobs:
//!
//! 1. [`extract_raw_holes`] scans a verbatim raw-string block (`js!(r#"..."#)`) in JavaScript
//!    lexical context, extracting every `#{expr}` hole outside strings, comments, regexes, and
//!    template literal text (while honoring `#{expr}` inside template `${ ... }` substitutions)
//!    and replacing each hole with its slot name (`_$js0`, `_$js1`, ...).
//! 2. [`validate`] checks the reconstructed JavaScript expression (for both token-stream and
//!    raw-string blocks): non-empty body, balanced brackets, terminated literals/comments/regexes,
//!    no top-level `;` or statement keywords, and no user-written reserved slot names (`_$jsN`).

use std::fmt;

use mires_marker_abi::{block, export};

/// Result of extracting explicit `#{expr}` holes from a raw-string `js!{}` block.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawExtract {
    /// The JavaScript source with every `#{expr}` replaced by its emitted slot name (`_$js0`, ...).
    pub text: String,
    /// The raw Rust expression source text inside each `#{...}` hole, in order.
    pub holes: Vec<String>,
    /// Character `(start, end)` ranges in [`RawExtract::text`] occupied by each substituted slot.
    pub slot_ranges: Vec<(usize, usize)>,
}

/// Error returned by [`extract_raw_holes`] or [`validate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LexError {
    /// The block contains no JavaScript tokens (empty, whitespace-only, or comments-only).
    Empty,
    /// A `#{...}` interpolation hole reached EOF without a matching `}`.
    UnclosedHole,
    /// An opening `(`, `[`, or `{` reached EOF without its matching closer.
    UnclosedBracket(char),
    /// A closing `)`, `]`, or `}` appeared with no open bracket.
    UnopenedBracket(char),
    /// A closing bracket did not match the innermost open bracket.
    MismatchedBracket { open: char, close: char },
    /// A template literal reached EOF without a closing `` ` ``.
    UnterminatedTemplate,
    /// A `/*` block comment reached EOF without `*/`.
    UnterminatedBlockComment,
    /// A single- or double-quoted string literal reached EOF without its closing quote.
    UnterminatedString(char),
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
            Self::UnclosedBracket(open) => write!(f, "`{open}` is never closed"),
            Self::UnopenedBracket(close) => {
                write!(f, "`{close}` closes a bracket that was never opened")
            }
            Self::MismatchedBracket { open, close } => {
                write!(f, "`{open}` is closed by `{close}`")
            }
            Self::UnterminatedTemplate => f.write_str("a template literal is never closed"),
            Self::UnterminatedBlockComment => f.write_str("a block comment is never closed"),
            Self::UnterminatedString(quote) => write!(f, "a {quote} string is never closed"),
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

/// Reserved words that END a value, which is what decides whether a following `/` divides.
const VALUE_WORDS: [&str; 6] = ["this", "super", "true", "false", "null", "yield"];

/// Keywords that open a statement. A `js!{}` block is one expression, so any of these at the
/// outermost depth (outside property names and `import(...)` / `import.meta`) is refused.
const STATEMENT_WORDS: [&str; 17] = [
    "break", "const", "continue", "debugger", "do", "export", "for", "if", "import", "let",
    "return", "switch", "throw", "try", "var", "while", "with",
];

/// Multi-character operators, longest first so munching is greedy. `/` and `/=` are excluded
/// because `/` is classified as regex vs division before operator munching.
const OPERATORS: [&str; 25] = [
    ">>>=", "...", "===", "!==", "**=", "<<=", ">>=", ">>>", "&&=", "||=", "??=", "=>", "==", "!=",
    "<=", ">=", "&&", "||", "??", "?.", "++", "--", "+=", "-=", "*=",
];

/// Remaining multi-character operators (split for line-width readability).
const OPERATORS_REST: [&str; 7] = ["%=", "&=", "|=", "^=", "**", "<<", ">>"];

/// Whether `character` can start a JavaScript identifier.
fn is_ident_start(character: char) -> bool {
    character == '_' || character == '$' || character.is_alphabetic()
}

/// Whether `character` can continue a JavaScript identifier.
fn is_ident_continue(character: char) -> bool {
    character == '_' || character == '$' || character.is_alphanumeric()
}

/// The last significant token read, used to classify `/` (regex vs division) and property names.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Prev {
    Start,
    Word(String),
    Property,
    Literal,
    Regex,
    Slot,
    Open(char),
    Close(char),
    Op(&'static str),
    Punct(char),
}

impl Prev {
    /// Whether the previous token ends a VALUE, making a following `/` a division operator.
    fn ends_a_value(&self) -> bool {
        match self {
            Self::Word(word) => {
                !export::is_js_reserved_word(word) || VALUE_WORDS.contains(&word.as_str())
            }
            Self::Property | Self::Literal | Self::Regex | Self::Slot | Self::Close(_) => true,
            Self::Op("++" | "--") => true,
            Self::Start | Self::Open(_) | Self::Op(_) | Self::Punct(_) => false,
        }
    }

    fn is_property_prefix(&self) -> bool {
        matches!(self, Self::Punct('.' | '#') | Self::Op("?."))
    }
}

/// Which mode the scanner is in inside a template literal stack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TemplateMode {
    Text,
    Substitution,
}

/// Open bracket kinds tracked during validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Bracket {
    Paren,
    Square,
    Brace,
    TemplateSubstitution,
}

impl Bracket {
    const fn open_char(self) -> char {
        match self {
            Self::Paren => '(',
            Self::Square => '[',
            Self::Brace | Self::TemplateSubstitution => '{',
        }
    }

    const fn close_char(self) -> char {
        match self {
            Self::Paren => ')',
            Self::Square => ']',
            Self::Brace | Self::TemplateSubstitution => '}',
        }
    }
}

/// Matches the longest multi-character operator at `at`, or the single character there.
fn munch_operator(chars: &[char], at: usize) -> (Prev, usize) {
    for &operator in OPERATORS.iter().chain(OPERATORS_REST.iter()) {
        if starts_with(chars, at, operator) {
            return (Prev::Op(operator), operator.len());
        }
    }
    (Prev::Punct(chars[at]), 1)
}

fn starts_with(chars: &[char], at: usize, needle: &str) -> bool {
    (at..)
        .zip(needle.chars())
        .all(|(index, expected)| chars.get(index) == Some(&expected))
}

/// Returns the next character at or after `at` that is neither whitespace nor a comment.
fn next_significant(chars: &[char], mut at: usize) -> Option<char> {
    loop {
        let character = *chars.get(at)?;
        if character.is_whitespace() {
            at += 1;
            continue;
        }
        if character == '/' && chars.get(at + 1) == Some(&'/') {
            at += 2;
            while chars.get(at).is_some_and(|c| *c != '\n') {
                at += 1;
            }
            continue;
        }
        if character == '/' && chars.get(at + 1) == Some(&'*') {
            at += 2;
            while at < chars.len() {
                if chars[at] == '*' && chars.get(at + 1) == Some(&'/') {
                    at += 2;
                    break;
                }
                at += 1;
            }
            continue;
        }
        return Some(character);
    }
}

/// Scans past a single- or double-quoted JS string starting at `start`, returning the index
/// immediately after its closing quote.
fn skip_js_string(chars: &[char], start: usize, quote: char) -> Result<usize, LexError> {
    let mut at = start + 1;
    while let Some(&ch) = chars.get(at) {
        if ch == '\\' {
            at = (at + 2).min(chars.len());
        } else if ch == quote {
            return Ok(at + 1);
        } else {
            at += 1;
        }
    }
    Err(LexError::UnterminatedString(quote))
}

/// Scans past a JS block comment starting at `/*`, returning the index after `*/`.
fn skip_js_block_comment(chars: &[char], start: usize) -> Result<usize, LexError> {
    let mut at = start + 2;
    while at < chars.len() {
        if chars[at] == '*' && chars.get(at + 1) == Some(&'/') {
            return Ok(at + 2);
        }
        at += 1;
    }
    Err(LexError::UnterminatedBlockComment)
}

/// Scans past a JS regex literal starting at `/`, returning the index after its flags.
fn skip_js_regex(chars: &[char], start: usize) -> Result<usize, LexError> {
    let mut at = start + 1;
    let mut in_class = false;
    while let Some(&ch) = chars.get(at) {
        match ch {
            '\n' => return Err(LexError::UnterminatedRegex),
            '\\' => {
                if chars.get(at + 1) == Some(&'\n') {
                    return Err(LexError::UnterminatedRegex);
                }
                at = (at + 2).min(chars.len());
            }
            '[' => {
                in_class = true;
                at += 1;
            }
            ']' => {
                in_class = false;
                at += 1;
            }
            '/' if !in_class => {
                at += 1;
                while chars.get(at).copied().is_some_and(is_ident_continue) {
                    at += 1;
                }
                return Ok(at);
            }
            _ => at += 1,
        }
    }
    Err(LexError::UnterminatedRegex)
}

/// Scans past a JS number literal starting at `start`, returning the index immediately after it.
fn skip_js_number(chars: &[char], start: usize) -> usize {
    let mut at = start;
    let mut seen_point = false;
    while let Some(&ch) = chars.get(at) {
        if ch == '.' && !seen_point {
            seen_point = true;
            at += 1;
            continue;
        }
        if matches!(ch, 'e' | 'E' | 'p' | 'P') && matches!(chars.get(at + 1), Some('+' | '-')) {
            at += 2;
            continue;
        }
        if ch.is_alphanumeric() || ch == '_' {
            at += 1;
            continue;
        }
        break;
    }
    at
}

/// Scans a Rust `#{...}` interpolation hole starting at `content_start` (the index immediately
/// after `#{`). Respects nested braces, Rust strings, Rust raw strings, char literals (without
/// misreading lifetimes), and line/nested block comments.
///
/// Returns `(inner_rust_source, index_after_closing_brace)`.
fn scan_rust_hole(chars: &[char], content_start: usize) -> Result<(String, usize), LexError> {
    let mut at = content_start;
    let mut depth = 1usize;

    while at < chars.len() {
        let ch = chars[at];
        if ch == '/' && chars.get(at + 1) == Some(&'/') {
            at += 2;
            while chars.get(at).is_some_and(|c| *c != '\n') {
                at += 1;
            }
            continue;
        }
        if ch == '/' && chars.get(at + 1) == Some(&'*') {
            at = skip_rust_block_comment(chars, at)?;
            continue;
        }
        if let Some(after_raw) = try_skip_rust_raw_string(chars, content_start, at)? {
            at = after_raw;
            continue;
        }
        if ch == '"' {
            at = skip_rust_string(chars, at)?;
            continue;
        }
        if ch == '\'' {
            at = skip_rust_char_or_lifetime(chars, at);
            continue;
        }
        match ch {
            '{' => {
                depth += 1;
                at += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let inner: String = chars[content_start..at].iter().collect();
                    return Ok((inner, at + 1));
                }
                at += 1;
            }
            _ => at += 1,
        }
    }

    Err(LexError::UnclosedHole)
}

/// Skips a Rust nested `/* ... */` block comment inside a `#{...}` hole.
fn skip_rust_block_comment(chars: &[char], start: usize) -> Result<usize, LexError> {
    let mut at = start + 2;
    let mut depth = 1usize;
    while at < chars.len() {
        if chars[at] == '/' && chars.get(at + 1) == Some(&'*') {
            depth += 1;
            at += 2;
        } else if chars[at] == '*' && chars.get(at + 1) == Some(&'/') {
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
fn skip_rust_string(chars: &[char], start: usize) -> Result<usize, LexError> {
    let mut at = start + 1;
    while let Some(&ch) = chars.get(at) {
        if ch == '\\' {
            at = (at + 2).min(chars.len());
        } else if ch == '"' {
            return Ok(at + 1);
        } else {
            at += 1;
        }
    }
    Err(LexError::UnclosedHole)
}

/// If `at` starts a Rust raw string (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`) not preceded
/// by an identifier character, skips past it and returns `Ok(Some(end_index))`.
fn try_skip_rust_raw_string(
    chars: &[char],
    content_start: usize,
    at: usize,
) -> Result<Option<usize>, LexError> {
    if at > content_start && (chars[at - 1].is_alphanumeric() || chars[at - 1] == '_') {
        return Ok(None);
    }
    let after_prefix = match chars[at] {
        'r' => at + 1,
        'b' | 'c' if chars.get(at + 1) == Some(&'r') => at + 2,
        _ => return Ok(None),
    };
    let mut cursor = after_prefix;
    let mut hashes = 0usize;
    while chars.get(cursor) == Some(&'#') {
        hashes += 1;
        cursor += 1;
    }
    if chars.get(cursor) != Some(&'"') {
        return Ok(None);
    }
    cursor += 1;
    while cursor < chars.len() {
        if chars[cursor] == '"' {
            let mut matched = 0usize;
            while matched < hashes && chars.get(cursor + 1 + matched) == Some(&'#') {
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

/// Advances past a Rust char literal (`'a'`, `'{'`, `'\''`, `'\u{7d}'`), or a single `'` if it
/// introduces a lifetime (`'a`, `'static`).
fn skip_rust_char_or_lifetime(chars: &[char], start: usize) -> usize {
    if chars.get(start + 1) == Some(&'\\') {
        let mut at = start + 1;
        while let Some(&ch) = chars.get(at) {
            if ch == '\\' {
                at = (at + 2).min(chars.len());
            } else if ch == '\'' {
                return at + 1;
            } else {
                at += 1;
            }
        }
        return at;
    }
    if chars.get(start + 1).is_some_and(|&c| c != '\'') && chars.get(start + 2) == Some(&'\'') {
        return start + 3;
    }
    start + 1
}

/// Scanner that extracts `#{expr}` holes from a verbatim raw-string block while respecting JS
/// lexical context (strings, comments, regexes, template literals and nested `${...}`).
struct RawExtractor<'a> {
    chars: &'a [char],
    at: usize,
    out: String,
    out_char_len: usize,
    holes: Vec<String>,
    slot_ranges: Vec<(usize, usize)>,
    templates: Vec<TemplateMode>,
    braces: Vec<Bracket>,
    prev: Prev,
}

impl<'a> RawExtractor<'a> {
    fn new(chars: &'a [char]) -> Self {
        Self {
            chars,
            at: 0,
            out: String::with_capacity(chars.len()),
            out_char_len: 0,
            holes: Vec::new(),
            slot_ranges: Vec::new(),
            templates: Vec::new(),
            braces: Vec::new(),
            prev: Prev::Start,
        }
    }

    fn peek(&self, ahead: usize) -> Option<char> {
        self.chars.get(self.at + ahead).copied()
    }

    fn push_char(&mut self, ch: char) {
        self.out.push(ch);
        self.out_char_len += 1;
    }

    fn push_str(&mut self, text: &str) {
        self.out.push_str(text);
        self.out_char_len += text.chars().count();
    }

    fn copy_range(&mut self, start: usize, end: usize) {
        for &ch in &self.chars[start..end] {
            self.push_char(ch);
        }
    }

    fn step_template_text(&mut self) {
        match self.chars[self.at] {
            '\\' => {
                let end = (self.at + 2).min(self.chars.len());
                self.copy_range(self.at, end);
                self.at = end;
            }
            '`' => {
                self.push_char('`');
                self.at += 1;
                self.templates.pop();
                self.prev = Prev::Literal;
            }
            '$' if self.peek(1) == Some('{') => {
                self.push_str("${");
                self.at += 2;
                self.templates.push(TemplateMode::Substitution);
                self.braces.push(Bracket::TemplateSubstitution);
                self.prev = Prev::Op("${");
            }
            ch => {
                self.push_char(ch);
                self.at += 1;
            }
        }
    }

    fn step_code(&mut self) -> Result<(), LexError> {
        let ch = self.chars[self.at];
        if ch.is_whitespace() {
            self.push_char(ch);
            self.at += 1;
            return Ok(());
        }
        if ch == '/' && self.peek(1) == Some('/') {
            let start = self.at;
            while self.peek(0).is_some_and(|c| c != '\n') {
                self.at += 1;
            }
            self.copy_range(start, self.at);
            return Ok(());
        }
        if ch == '/' && self.peek(1) == Some('*') {
            let end = skip_js_block_comment(self.chars, self.at)?;
            self.copy_range(self.at, end);
            self.at = end;
            return Ok(());
        }
        if ch == '/' && !self.prev.ends_a_value() {
            let end = skip_js_regex(self.chars, self.at)?;
            self.copy_range(self.at, end);
            self.at = end;
            self.prev = Prev::Regex;
            return Ok(());
        }
        if ch == '"' || ch == '\'' {
            let end = skip_js_string(self.chars, self.at, ch)?;
            self.copy_range(self.at, end);
            self.at = end;
            self.prev = Prev::Literal;
            return Ok(());
        }
        if ch == '`' {
            self.push_char('`');
            self.at += 1;
            self.templates.push(TemplateMode::Text);
            return Ok(());
        }
        if ch == '#' && self.peek(1) == Some('{') {
            return self.extract_hole();
        }
        if ch.is_ascii_digit() || (ch == '.' && self.peek(1).is_some_and(|c| c.is_ascii_digit())) {
            let end = skip_js_number(self.chars, self.at);
            self.copy_range(self.at, end);
            self.at = end;
            self.prev = Prev::Literal;
            return Ok(());
        }
        if is_ident_start(ch) {
            let start = self.at;
            while self.peek(0).is_some_and(is_ident_continue) {
                self.at += 1;
            }
            self.copy_range(start, self.at);
            self.prev = if self.prev.is_property_prefix() {
                Prev::Property
            } else {
                Prev::Word(self.chars[start..self.at].iter().collect())
            };
            return Ok(());
        }
        self.step_punctuation();
        Ok(())
    }

    fn extract_hole(&mut self) -> Result<(), LexError> {
        let (hole_src, after_close) = scan_rust_hole(self.chars, self.at + 2)?;
        if self.out.chars().last().is_some_and(is_ident_continue) {
            self.push_char(' ');
        }
        let slot_start = self.out_char_len;
        let slot = block::slot_name(self.holes.len());
        self.push_str(&slot);
        let slot_end = self.out_char_len;
        self.slot_ranges.push((slot_start, slot_end));
        self.holes.push(hole_src);
        self.at = after_close;
        if self.peek(0).is_some_and(is_ident_continue) {
            self.push_char(' ');
        }
        self.prev = Prev::Slot;
        Ok(())
    }

    fn step_punctuation(&mut self) {
        match self.chars[self.at] {
            '{' => {
                self.braces.push(Bracket::Brace);
                self.push_char('{');
                self.at += 1;
                self.prev = Prev::Open('{');
            }
            '}' => {
                self.push_char('}');
                self.at += 1;
                match self.braces.pop() {
                    Some(Bracket::TemplateSubstitution) => {
                        self.templates.pop();
                        self.prev = Prev::Literal;
                    }
                    _ => self.prev = Prev::Close('}'),
                }
            }
            ch @ ('(' | '[') => {
                self.push_char(ch);
                self.at += 1;
                self.prev = Prev::Open(ch);
            }
            ch @ (')' | ']') => {
                self.push_char(ch);
                self.at += 1;
                self.prev = Prev::Close(ch);
            }
            _ => {
                let (prev, len) = munch_operator(self.chars, self.at);
                self.copy_range(self.at, self.at + len);
                self.at += len;
                self.prev = prev;
            }
        }
    }
}

/// Extracts explicit `#{expr}` holes from a verbatim raw-string block (`js!(r#"..."#)`).
///
/// Holes inside quoted JS strings, JS comments, JS regex literals, and literal template text are
/// left untouched; holes in JS code positions — including inside template `${ ... }` substitutions
/// — are extracted and replaced by `_$js0`, `_$js1`, ...
///
/// # Errors
///
/// Returns a [`LexError`] if a `#{...}` hole, string, comment, or regex is unterminated.
pub fn extract_raw_holes(source: &str) -> Result<RawExtract, LexError> {
    let chars: Vec<char> = source.chars().collect();
    let mut extractor = RawExtractor::new(&chars);
    while extractor.at < chars.len() {
        match extractor.templates.last() {
            Some(TemplateMode::Text) => extractor.step_template_text(),
            Some(TemplateMode::Substitution) | None => extractor.step_code()?,
        }
    }
    Ok(RawExtract {
        text: extractor.out,
        holes: extractor.holes,
        slot_ranges: extractor.slot_ranges,
    })
}

/// Validates a reconstructed JavaScript expression (after `#{expr}` substitution).
struct Validator<'a> {
    chars: &'a [char],
    slot_ranges: &'a [(usize, usize)],
    at: usize,
    templates: Vec<TemplateMode>,
    brackets: Vec<Bracket>,
    prev: Prev,
    has_token: bool,
}

impl<'a> Validator<'a> {
    fn new(chars: &'a [char], slot_ranges: &'a [(usize, usize)]) -> Self {
        Self {
            chars,
            slot_ranges,
            at: 0,
            templates: Vec::new(),
            brackets: Vec::new(),
            prev: Prev::Start,
            has_token: false,
        }
    }

    fn peek(&self, ahead: usize) -> Option<char> {
        self.chars.get(self.at + ahead).copied()
    }

    fn depth(&self) -> usize {
        self.brackets.len()
    }

    fn step_template_text(&mut self) {
        match self.chars[self.at] {
            '\\' => self.at = (self.at + 2).min(self.chars.len()),
            '`' => {
                self.at += 1;
                self.templates.pop();
                self.prev = Prev::Literal;
            }
            '$' if self.peek(1) == Some('{') => {
                self.at += 2;
                self.templates.push(TemplateMode::Substitution);
                self.brackets.push(Bracket::TemplateSubstitution);
                self.prev = Prev::Op("${");
            }
            _ => self.at += 1,
        }
    }

    fn step_code(&mut self) -> Result<(), LexError> {
        let ch = self.chars[self.at];
        if ch.is_whitespace() {
            self.at += 1;
            return Ok(());
        }
        if ch == '/' && self.peek(1) == Some('/') {
            while self.peek(0).is_some_and(|c| c != '\n') {
                self.at += 1;
            }
            return Ok(());
        }
        if ch == '/' && self.peek(1) == Some('*') {
            self.at = skip_js_block_comment(self.chars, self.at)?;
            return Ok(());
        }
        self.has_token = true;
        if ch == '/' && !self.prev.ends_a_value() {
            self.at = skip_js_regex(self.chars, self.at)?;
            self.prev = Prev::Regex;
            return Ok(());
        }
        if ch == '"' || ch == '\'' {
            self.at = skip_js_string(self.chars, self.at, ch)?;
            self.prev = Prev::Literal;
            return Ok(());
        }
        if ch == '`' {
            self.at += 1;
            self.templates.push(TemplateMode::Text);
            return Ok(());
        }
        if ch.is_ascii_digit() || (ch == '.' && self.peek(1).is_some_and(|c| c.is_ascii_digit())) {
            self.at = skip_js_number(self.chars, self.at);
            self.prev = Prev::Literal;
            return Ok(());
        }
        if is_ident_start(ch) {
            return self.step_identifier();
        }
        self.step_punctuation()
    }

    fn step_identifier(&mut self) -> Result<(), LexError> {
        let start = self.at;
        while self.peek(0).is_some_and(is_ident_continue) {
            self.at += 1;
        }
        let end = self.at;
        let word: String = self.chars[start..end].iter().collect();

        if block::is_slot_name(&word) {
            if self.slot_ranges.contains(&(start, end)) {
                self.prev = Prev::Slot;
                return Ok(());
            }
            return Err(LexError::ReservedSlotName(word));
        }

        let after_dot = self.prev.is_property_prefix();
        if self.depth() == 0 && !after_dot && STATEMENT_WORDS.contains(&word.as_str()) {
            let is_dynamic_import =
                word == "import" && matches!(next_significant(self.chars, end), Some('(' | '.'));
            if !is_dynamic_import {
                return Err(LexError::StatementKeyword(word));
            }
        }

        self.prev = if after_dot {
            Prev::Property
        } else {
            Prev::Word(word)
        };
        Ok(())
    }

    fn step_punctuation(&mut self) -> Result<(), LexError> {
        match self.chars[self.at] {
            '(' => {
                self.brackets.push(Bracket::Paren);
                self.at += 1;
                self.prev = Prev::Open('(');
                Ok(())
            }
            '[' => {
                self.brackets.push(Bracket::Square);
                self.at += 1;
                self.prev = Prev::Open('[');
                Ok(())
            }
            '{' => {
                self.brackets.push(Bracket::Brace);
                self.at += 1;
                self.prev = Prev::Open('{');
                Ok(())
            }
            ch @ (')' | ']' | '}') => self.close_bracket(ch),
            ';' => {
                if self.depth() == 0 {
                    return Err(LexError::TopLevelSemicolon);
                }
                self.at += 1;
                self.prev = Prev::Punct(';');
                Ok(())
            }
            _ => {
                let (prev, len) = munch_operator(self.chars, self.at);
                self.at += len;
                self.prev = prev;
                Ok(())
            }
        }
    }

    fn close_bracket(&mut self, ch: char) -> Result<(), LexError> {
        let Some(open) = self.brackets.pop() else {
            return Err(LexError::UnopenedBracket(ch));
        };
        if ch != open.close_char() {
            return Err(LexError::MismatchedBracket {
                open: open.open_char(),
                close: ch,
            });
        }
        self.at += 1;
        if open == Bracket::TemplateSubstitution {
            self.templates.pop();
            self.prev = Prev::Literal;
        } else {
            self.prev = Prev::Close(ch);
        }
        Ok(())
    }
}

/// Validates a JavaScript expression string whose emitted slot names occupy `slot_ranges`.
///
/// # Errors
///
/// Rejects empty expressions, unbalanced brackets, unterminated strings/templates/comments/regexes,
/// top-level `;` or statement keywords, and user-written reserved slot names (`_$js0`, ...).
pub fn validate(source: &str, slot_ranges: &[(usize, usize)]) -> Result<(), LexError> {
    let chars: Vec<char> = source.chars().collect();
    let mut validator = Validator::new(&chars, slot_ranges);

    while validator.at < chars.len() {
        match validator.templates.last() {
            Some(TemplateMode::Text) => validator.step_template_text(),
            Some(TemplateMode::Substitution) | None => validator.step_code()?,
        }
    }

    if let Some(open) = validator.brackets.last() {
        return Err(LexError::UnclosedBracket(open.open_char()));
    }
    if validator.templates.last() == Some(&TemplateMode::Text) {
        return Err(LexError::UnterminatedTemplate);
    }
    if !validator.has_token {
        return Err(LexError::Empty);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract(source: &str) -> RawExtract {
        let extracted = extract_raw_holes(source).expect("raw extraction succeeds");
        validate(&extracted.text, &extracted.slot_ranges).expect("validation succeeds");
        extracted
    }

    fn raw_error(source: &str) -> LexError {
        match extract_raw_holes(source) {
            Err(err) => err,
            Ok(extracted) => validate(&extracted.text, &extracted.slot_ranges)
                .expect_err("expected validation failure"),
        }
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
        // Emitted slots inside `slot_ranges` pass cleanly.
        assert_eq!(validate("_$js0 + _$js1", &[(0, 5), (8, 13)]), Ok(()));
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
            ("\"a", LexError::UnterminatedString('"')),
            ("'a", LexError::UnterminatedString('\'')),
            ("\"a\\", LexError::UnterminatedString('"')),
            ("'a\\", LexError::UnterminatedString('\'')),
            ("`a", LexError::UnterminatedTemplate),
            ("`a\\", LexError::UnterminatedTemplate),
            ("/* a", LexError::UnterminatedBlockComment),
            ("f(a", LexError::UnclosedBracket('(')),
            (
                "f(a]",
                LexError::MismatchedBracket {
                    open: '(',
                    close: ']',
                },
            ),
            ("a)", LexError::UnopenedBracket(')')),
            ("/a", LexError::UnterminatedRegex),
            ("/a\nb/", LexError::UnterminatedRegex),
        ] {
            assert_eq!(validate(source, &[]), Err(expected), "`{source}`");
        }
    }
}
