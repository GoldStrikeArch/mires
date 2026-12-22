//! Unified ES2018+ JavaScript lexical scanner.
//!
//! Provides a single, allocation-light, zero-`unsafe` tokenizer ([`Lexer`]) shared by proc-macro
//! `js!{}` capture/validation, token analyzers (runtime helper discovery, item renaming, `js!{}`
//! exclusion scanning, shim mangling), and whitespace/comment strippers (`minify_shim_js`).
//!
//! The scanner yields every byte of the input as a contiguous stream of [`Token`]s, including
//! trivia ([`TokenKind::Whitespace`], [`TokenKind::Newline`], [`TokenKind::LineComment`],
//! [`TokenKind::BlockComment`]), so callers that care about ASI or source preservation can inspect
//! trivia directly while callers that only need code tokens can skip it via [`Token::is_trivia`]
//! or [`for_each_non_trivia_token`].
//!
//! # Handled ES2018+ constructs
//!
//! * Single- and double-quoted strings with UTF-8-safe backslash escapes.
//! * Template literals (`` `...` ``, `` `...${ ``, `}...${`, `` }...` ``) with arbitrarily nested
//!   brace and template expression stacks.
//! * Line comments (`//`, terminating at `\n`, `\r`, U+2028, or U+2029) and block comments
//!   (`/*...*/`).
//! * Regular expression literals (`/.../flags`) with `[...]` character classes, escapes, and full
//!   `/`-vs-division disambiguation — including `if`/`while`/`for`/`with` control-header
//!   parentheses and `.prop`/`?.prop`/`#prop` keyword property accesses.
//! * Numeric literals: decimal, float (including leading/trailing `.`), scientific notation,
//!   `0x`/`0b`/`0o` radices, `_` numeric separators, and BigInt `n` suffixes.
//! * Identifiers: ASCII, Unicode letters/combining marks/ZWNJ/ZWJ, and `\uXXXX`/`\u{...}`
//!   identifier escapes.
//! * Multi-character ES2018+/ES2020 punctuators (`>>>=`, `===`, `!==`, `...`, `?.`, `=>`, `++`,
//!   `--`, etc.).

use std::iter::FusedIterator;

/// The lexical category of a [`Token`] yielded by [`Lexer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenKind {
    /// Horizontal whitespace (spaces, tabs, VT, FF, non-newline Unicode whitespace, BOM).
    Whitespace,
    /// Line terminator (`\n`, `\r`, `\r\n`, U+2028, or U+2029).
    Newline,
    /// Single-line `//...` comment (excluding the trailing line terminator).
    LineComment,
    /// Block `/*...*/` comment.
    BlockComment,
    /// Identifier or keyword (ASCII, Unicode, or `\u`-escaped).
    Ident,
    /// Numeric literal (decimal, float, exponent, `0x`/`0b`/`0o`, `_` separators, BigInt `n`).
    Number,
    /// Single- or double-quoted string literal (`'...'` or `"..."`).
    String,
    /// Complete template literal with no `${...}` interpolations (`` `...` ``).
    TemplateNoSub,
    /// Opening chunk of a template literal up to and including `${` (`` `...${ ``).
    TemplateHead,
    /// Middle chunk of a template literal from `}` through `${` (`}...${`).
    TemplateMiddle,
    /// Closing chunk of a template literal from `}` through `` ` `` (`` }...` ``).
    TemplateTail,
    /// Regular expression literal including trailing flags (`/.../gimsuy`).
    Regex,
    /// Punctuator or operator (e.g. `{`, `}`, `.`, `?.`, `...`, `++`, `--`, `===`, `=>`, `/`).
    Punct,
}

impl TokenKind {
    /// Returns `true` for whitespace, newlines, and comments.
    pub const fn is_trivia(self) -> bool {
        matches!(
            self,
            Self::Whitespace | Self::Newline | Self::LineComment | Self::BlockComment
        )
    }
}

/// One lexical token sliced from the input JavaScript source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Token {
    /// Lexical category of this token.
    pub kind: TokenKind,
    /// Inclusive starting byte offset in the source string.
    pub start: usize,
    /// Exclusive ending byte offset in the source string.
    pub end: usize,
}

impl Token {
    /// Returns the source slice covered by this token.
    pub fn text(self, source: &str) -> &str {
        &source[self.start..self.end]
    }

    /// Returns `true` for whitespace, newlines, and comments.
    pub const fn is_trivia(self) -> bool {
        self.kind.is_trivia()
    }
}

/// Returns whether `ch` may start a JavaScript identifier (`[A-Za-z_$]` or non-ASCII alphabetic).
pub fn is_ident_start(ch: char) -> bool {
    if ch.is_ascii() {
        is_ascii_ident_start(ch as u8)
    } else {
        ch.is_alphabetic()
    }
}

/// Returns whether `ch` may continue a JavaScript identifier (`[A-Za-z0-9_$]`, non-ASCII
/// alphanumeric, ZWNJ/ZWJ, or combining diacritical marks).
pub fn is_ident_continue(ch: char) -> bool {
    if ch.is_ascii() {
        is_ascii_ident_continue(ch as u8)
    } else {
        ch.is_alphanumeric()
            || matches!(
                ch,
                '\u{200C}'
                    | '\u{200D}'
                    | '\u{0300}'..='\u{036F}'
                    | '\u{1AB0}'..='\u{1AFF}'
                    | '\u{1DC0}'..='\u{1DFF}'
                    | '\u{20D0}'..='\u{20FF}'
                    | '\u{FE20}'..='\u{FE2F}'
            )
    }
}

/// Returns whether `word` is an ASCII-only JavaScript identifier (`[A-Za-z_$][A-Za-z0-9_$]*`).
pub fn is_ascii_ident(word: &str) -> bool {
    let mut bytes = word.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    is_ascii_ident_start(first) && bytes.all(is_ascii_ident_continue)
}

/// Returns whether `word` is a JavaScript keyword after which `/` opens a regular expression
/// literal rather than a division operator (when `word` is not a property name after `.`/`?.`/`#`).
pub fn is_regex_preceding_keyword(word: &str) -> bool {
    matches!(
        word,
        "return"
            | "case"
            | "throw"
            | "delete"
            | "void"
            | "typeof"
            | "yield"
            | "await"
            | "in"
            | "instanceof"
            | "of"
            | "new"
            | "else"
            | "do"
            | "export"
            | "default"
    )
}

/// Returns whether a `/` immediately following a non-trivia token of `kind` and `text` begins a
/// regular expression literal rather than a division operator.
///
/// * `after_dot` must be `true` when an [`TokenKind::Ident`] immediately followed `.`, `?.`, or
///   `#` (so `obj.return / x` and `this.#return / x` are division, not a regex after `return`).
/// * `closes_control_header` must be `true` when a `)` closes the parenthesized header of an
///   `if`, `while`, `for`, or `with` statement (so `if (c) /re/` is a regex while `(a + b) / c`
///   is division).
pub fn allows_regex_after(
    kind: TokenKind,
    text: &str,
    after_dot: bool,
    closes_control_header: bool,
) -> bool {
    match kind {
        TokenKind::Ident => !after_dot && is_regex_preceding_keyword(text),
        TokenKind::Number
        | TokenKind::String
        | TokenKind::TemplateNoSub
        | TokenKind::TemplateTail
        | TokenKind::Regex => false,
        TokenKind::TemplateHead | TokenKind::TemplateMiddle => true,
        TokenKind::Punct => match text {
            ")" => closes_control_header,
            "]" | "." | "?." | "++" | "--" => false,
            _ => true,
        },
        TokenKind::Whitespace
        | TokenKind::Newline
        | TokenKind::LineComment
        | TokenKind::BlockComment => false,
    }
}

/// Returns whether `text` contains any ECMAScript line terminator (`\n`, `\r`, U+2028, U+2029).
pub fn contains_line_terminator(text: &str) -> bool {
    if text.bytes().any(|b| b == b'\n' || b == b'\r') {
        return true;
    }
    !text.is_ascii() && text.chars().any(|c| matches!(c, '\u{2028}' | '\u{2029}'))
}

/// Calls `f` with every non-trivia [`Token`] and its source slice in `source`.
pub fn for_each_non_trivia_token<'a>(source: &'a str, mut f: impl FnMut(Token, &'a str)) {
    for token in Lexer::new(source) {
        if !token.is_trivia() {
            f(token, token.text(source));
        }
    }
}

const fn is_ascii_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || matches!(byte, b'_' | b'$')
}

const fn is_ascii_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$')
}

const fn is_ascii_hspace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | 0x0b | 0x0c)
}

fn is_unicode_line_terminator(bytes: &[u8], i: usize) -> bool {
    bytes.get(i) == Some(&0xe2)
        && bytes.get(i + 1) == Some(&0x80)
        && matches!(bytes.get(i + 2), Some(0xa8 | 0xa9))
}

fn is_unicode_hspace(ch: char) -> bool {
    !matches!(ch, '\u{2028}' | '\u{2029}') && (ch.is_whitespace() || ch == '\u{feff}')
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum BraceKind {
    Ordinary,
    TemplateExpr,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ParenKind {
    Ordinary,
    ControlHeader,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrevToken {
    Other,
    Dot,
    ControlKeyword,
}

/// Streaming ES2018+ JavaScript lexical scanner over a UTF-8 source slice.
pub struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    i: usize,
    allow_regex: bool,
    prev_token: PrevToken,
    last_terminated: bool,
    paren_stack: Vec<ParenKind>,
    brace_stack: Vec<BraceKind>,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer starting at byte offset 0 of `source`.
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            i: 0,
            allow_regex: true,
            prev_token: PrevToken::Other,
            last_terminated: true,
            paren_stack: Vec::new(),
            brace_stack: Vec::new(),
        }
    }

    /// Returns whether a `/` at the lexer's current position would begin a regular expression
    /// literal rather than a division operator.
    pub fn allows_regex(&self) -> bool {
        self.allow_regex
    }

    /// Returns whether the most recently yielded token reached its closing delimiter.
    ///
    /// Always `true` for tokens other than [`TokenKind::String`], [`TokenKind::BlockComment`],
    /// [`TokenKind::TemplateNoSub`], [`TokenKind::TemplateTail`], and [`TokenKind::Regex`].
    pub const fn last_token_terminated(&self) -> bool {
        self.last_terminated
    }

    /// Advances the lexer's byte cursor to `byte_offset`, updating its regex-disambiguation state
    /// as though an ordinary non-keyword identifier had just been scanned.
    ///
    /// Callers embedding host interpolation syntax (such as `js!{}`'s `#{expr}` holes) inside
    /// JavaScript code positions can scan the embedded span externally and resume JavaScript
    /// lexing at `byte_offset` with division-after-value semantics intact (for example
    /// `#{a} / #{b}` lexes `/` as division rather than a regular expression).
    ///
    /// # Panics
    ///
    /// Panics if `byte_offset` precedes the current cursor, exceeds the source length, or does not
    /// lie on a UTF-8 character boundary.
    pub fn skip_to_as_ident(&mut self, byte_offset: usize) {
        assert!(
            byte_offset >= self.i && self.source.is_char_boundary(byte_offset),
            "byte_offset {byte_offset} must be a valid UTF-8 boundary at or after current offset {}",
            self.i
        );
        self.i = byte_offset;
        self.allow_regex = false;
        self.prev_token = PrevToken::Other;
        self.last_terminated = true;
    }

    fn advance_char(&mut self) {
        if let Some(ch) = self.source[self.i..].chars().next() {
            self.i += ch.len_utf8();
        }
    }

    fn update_regex_state(&mut self, kind: TokenKind, text: &str) {
        if kind.is_trivia() {
            return;
        }
        let closes_control_header = if kind == TokenKind::Punct && text == ")" {
            self.paren_stack.pop() == Some(ParenKind::ControlHeader)
        } else {
            if kind == TokenKind::Punct && text == "(" {
                let paren_kind = if self.prev_token == PrevToken::ControlKeyword {
                    ParenKind::ControlHeader
                } else {
                    ParenKind::Ordinary
                };
                self.paren_stack.push(paren_kind);
            }
            false
        };
        let after_dot = self.prev_token == PrevToken::Dot;
        self.allow_regex = allows_regex_after(kind, text, after_dot, closes_control_header);
        self.prev_token = if kind == TokenKind::Ident
            && !after_dot
            && matches!(text, "if" | "while" | "for" | "with")
        {
            PrevToken::ControlKeyword
        } else if kind == TokenKind::Punct && matches!(text, "." | "?." | "#") {
            PrevToken::Dot
        } else {
            PrevToken::Other
        };
    }

    fn scan_whitespace(&mut self) -> TokenKind {
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if is_ascii_hspace(b) {
                self.i += 1;
            } else if b >= 0x80 {
                let ch = self.source[self.i..].chars().next().expect("valid UTF-8");
                if is_unicode_hspace(ch) {
                    self.i += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        TokenKind::Whitespace
    }

    fn scan_line_comment(&mut self) -> TokenKind {
        self.i += 2;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\n' || b == b'\r' || is_unicode_line_terminator(self.bytes, self.i) {
                break;
            }
            self.i += 1;
        }
        TokenKind::LineComment
    }

    fn scan_block_comment(&mut self) -> TokenKind {
        self.i += 2;
        while self.i + 1 < self.bytes.len()
            && !(self.bytes[self.i] == b'*' && self.bytes[self.i + 1] == b'/')
        {
            self.i += 1;
        }
        if self.i + 1 < self.bytes.len() {
            self.i += 2;
        } else {
            self.i = self.bytes.len();
            self.last_terminated = false;
        }
        TokenKind::BlockComment
    }

    fn scan_string(&mut self, quote: u8) -> TokenKind {
        self.i += 1;
        let mut closed = false;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\\' {
                self.i += 1;
                if self.i < self.bytes.len() {
                    self.advance_char();
                }
            } else if b == quote {
                self.i += 1;
                closed = true;
                break;
            } else if b < 0x80 {
                self.i += 1;
            } else {
                self.advance_char();
            }
        }
        self.last_terminated = closed;
        TokenKind::String
    }

    fn scan_template(&mut self, from_close_brace: bool) -> TokenKind {
        self.i += 1;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\\' {
                self.i += 1;
                if self.i < self.bytes.len() {
                    self.advance_char();
                }
            } else if b == b'`' {
                self.i += 1;
                return if from_close_brace {
                    TokenKind::TemplateTail
                } else {
                    TokenKind::TemplateNoSub
                };
            } else if b == b'$' && self.bytes.get(self.i + 1) == Some(&b'{') {
                self.i += 2;
                self.brace_stack.push(BraceKind::TemplateExpr);
                return if from_close_brace {
                    TokenKind::TemplateMiddle
                } else {
                    TokenKind::TemplateHead
                };
            } else if b < 0x80 {
                self.i += 1;
            } else {
                self.advance_char();
            }
        }
        self.last_terminated = false;
        if from_close_brace {
            TokenKind::TemplateTail
        } else {
            TokenKind::TemplateNoSub
        }
    }

    fn scan_regex(&mut self) -> TokenKind {
        self.i += 1;
        let mut in_class = false;
        let mut closed = false;
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'\n' || b == b'\r' || is_unicode_line_terminator(self.bytes, self.i) {
                break;
            }
            if b == b'\\' {
                self.i += 1;
                if self.i < self.bytes.len() {
                    let next = self.bytes[self.i];
                    if next != b'\n'
                        && next != b'\r'
                        && !is_unicode_line_terminator(self.bytes, self.i)
                    {
                        self.advance_char();
                    }
                }
            } else if in_class {
                if b == b']' {
                    in_class = false;
                }
                self.advance_char();
            } else if b == b'[' {
                in_class = true;
                self.i += 1;
            } else if b == b'/' {
                self.i += 1;
                closed = true;
                break;
            } else if b < 0x80 {
                self.i += 1;
            } else {
                self.advance_char();
            }
        }
        self.last_terminated = closed;
        if closed {
            while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_alphabetic() {
                self.i += 1;
            }
        }
        TokenKind::Regex
    }

    fn scan_number(&mut self) -> TokenKind {
        let bytes = self.bytes;
        if bytes[self.i] == b'0'
            && matches!(
                bytes.get(self.i + 1),
                Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
            )
        {
            let radix = bytes[self.i + 1];
            self.i += 2;
            match radix {
                b'x' | b'X' => {
                    while self.i < bytes.len()
                        && (bytes[self.i].is_ascii_hexdigit() || bytes[self.i] == b'_')
                    {
                        self.i += 1;
                    }
                }
                b'b' | b'B' => {
                    while self.i < bytes.len() && matches!(bytes[self.i], b'0' | b'1' | b'_') {
                        self.i += 1;
                    }
                }
                _ => {
                    while self.i < bytes.len() && matches!(bytes[self.i], b'0'..=b'7' | b'_') {
                        self.i += 1;
                    }
                }
            }
            if bytes.get(self.i) == Some(&b'n') {
                self.i += 1;
            }
            return TokenKind::Number;
        }

        let started_with_dot = bytes[self.i] == b'.';
        let mut has_dot = started_with_dot;
        let mut has_exp = false;
        if started_with_dot {
            self.i += 1;
        }
        while self.i < bytes.len() && (bytes[self.i].is_ascii_digit() || bytes[self.i] == b'_') {
            self.i += 1;
        }
        if !has_dot && bytes.get(self.i) == Some(&b'.') {
            has_dot = true;
            self.i += 1;
            while self.i < bytes.len() && (bytes[self.i].is_ascii_digit() || bytes[self.i] == b'_')
            {
                self.i += 1;
            }
        }
        if matches!(bytes.get(self.i), Some(b'e' | b'E')) {
            let mut exp_i = self.i + 1;
            if matches!(bytes.get(exp_i), Some(b'+' | b'-')) {
                exp_i += 1;
            }
            if bytes.get(exp_i).is_some_and(u8::is_ascii_digit) {
                has_exp = true;
                self.i = exp_i + 1;
                while self.i < bytes.len()
                    && (bytes[self.i].is_ascii_digit() || bytes[self.i] == b'_')
                {
                    self.i += 1;
                }
            }
        }
        if !has_dot && !has_exp && bytes.get(self.i) == Some(&b'n') {
            self.i += 1;
        }
        TokenKind::Number
    }

    fn try_consume_unicode_ident_escape(&mut self) -> bool {
        let bytes = self.bytes;
        if bytes.get(self.i) != Some(&b'\\') || bytes.get(self.i + 1) != Some(&b'u') {
            return false;
        }
        if bytes.get(self.i + 2) == Some(&b'{') {
            let mut end = self.i + 3;
            while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                end += 1;
            }
            if end > self.i + 3 && bytes.get(end) == Some(&b'}') {
                self.i = end + 1;
                return true;
            }
            return false;
        }
        if self.i + 6 <= bytes.len()
            && bytes[self.i + 2..self.i + 6]
                .iter()
                .all(u8::is_ascii_hexdigit)
        {
            self.i += 6;
            return true;
        }
        false
    }

    fn scan_ident_continue(&mut self) -> TokenKind {
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b < 0x80 {
                if is_ascii_ident_continue(b) {
                    self.i += 1;
                } else if b == b'\\' && self.try_consume_unicode_ident_escape() {
                    continue;
                } else {
                    break;
                }
            } else {
                let ch = self.source[self.i..].chars().next().expect("valid UTF-8");
                if is_ident_continue(ch) {
                    self.i += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
        TokenKind::Ident
    }

    fn scan_punct(&mut self) -> TokenKind {
        let bytes = self.bytes;
        let i = self.i;
        let b = bytes[i];
        if b == b'{' {
            self.brace_stack.push(BraceKind::Ordinary);
            self.i += 1;
            return TokenKind::Punct;
        }
        if b == b'}' {
            if self.brace_stack.last() == Some(&BraceKind::Ordinary) {
                self.brace_stack.pop();
            }
            self.i += 1;
            return TokenKind::Punct;
        }
        let b1 = bytes.get(i + 1).copied();
        let b2 = bytes.get(i + 2).copied();
        let b3 = bytes.get(i + 3).copied();
        let len = match (b, b1, b2, b3) {
            (b'>', Some(b'>'), Some(b'>'), Some(b'=')) => 4,
            (b'=', Some(b'='), Some(b'='), _)
            | (b'!', Some(b'='), Some(b'='), _)
            | (b'>', Some(b'>'), Some(b'>'), _)
            | (b'<', Some(b'<'), Some(b'='), _)
            | (b'>', Some(b'>'), Some(b'='), _)
            | (b'*', Some(b'*'), Some(b'='), _)
            | (b'&', Some(b'&'), Some(b'='), _)
            | (b'|', Some(b'|'), Some(b'='), _)
            | (b'?', Some(b'?'), Some(b'='), _)
            | (b'.', Some(b'.'), Some(b'.'), _) => 3,
            (b'?', Some(b'.'), next, _) if !next.is_some_and(|c| c.is_ascii_digit()) => 2,
            (b'=', Some(b'=' | b'>'), _, _)
            | (b'!', Some(b'='), _, _)
            | (b'<', Some(b'=' | b'<'), _, _)
            | (b'>', Some(b'=' | b'>'), _, _)
            | (b'+', Some(b'+' | b'='), _, _)
            | (b'-', Some(b'-' | b'='), _, _)
            | (b'*', Some(b'*' | b'='), _, _)
            | (b'/', Some(b'='), _, _)
            | (b'%', Some(b'='), _, _)
            | (b'&', Some(b'&' | b'='), _, _)
            | (b'|', Some(b'|' | b'='), _, _)
            | (b'^', Some(b'='), _, _)
            | (b'?', Some(b'?'), _, _) => 2,
            _ if b < 0x80 => 1,
            _ => {
                self.advance_char();
                return TokenKind::Punct;
            }
        };
        self.i += len;
        TokenKind::Punct
    }

    fn next_token(&mut self) -> Option<Token> {
        if self.i >= self.bytes.len() {
            return None;
        }
        self.last_terminated = true;
        let start = self.i;
        let b = self.bytes[self.i];
        let kind = match b {
            b'\n' => {
                self.i += 1;
                TokenKind::Newline
            }
            b'\r' => {
                self.i += if self.bytes.get(self.i + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                TokenKind::Newline
            }
            _ if is_ascii_hspace(b) => self.scan_whitespace(),
            b'/' => match self.bytes.get(self.i + 1) {
                Some(&b'/') => self.scan_line_comment(),
                Some(&b'*') => self.scan_block_comment(),
                _ if self.allow_regex => self.scan_regex(),
                Some(&b'=') => {
                    self.i += 2;
                    TokenKind::Punct
                }
                _ => {
                    self.i += 1;
                    TokenKind::Punct
                }
            },
            b'\'' | b'"' => self.scan_string(b),
            b'`' => self.scan_template(false),
            b'}' if self.brace_stack.last() == Some(&BraceKind::TemplateExpr) => {
                self.brace_stack.pop();
                self.scan_template(true)
            }
            b'0'..=b'9' => self.scan_number(),
            b'.' if self.bytes.get(self.i + 1).is_some_and(u8::is_ascii_digit) => {
                self.scan_number()
            }
            _ if is_ascii_ident_start(b) => {
                self.i += 1;
                self.scan_ident_continue()
            }
            b'\\' if self.try_consume_unicode_ident_escape() => self.scan_ident_continue(),
            _ if b >= 0x80 => {
                if is_unicode_line_terminator(self.bytes, self.i) {
                    self.i += 3;
                    TokenKind::Newline
                } else {
                    let ch = self.source[self.i..].chars().next().expect("valid UTF-8");
                    if is_unicode_hspace(ch) {
                        self.scan_whitespace()
                    } else if is_ident_start(ch) {
                        self.i += ch.len_utf8();
                        self.scan_ident_continue()
                    } else {
                        self.i += ch.len_utf8();
                        TokenKind::Punct
                    }
                }
            }
            _ => self.scan_punct(),
        };
        let end = self.i;
        self.update_regex_state(kind, &self.source[start..end]);
        Some(Token { kind, start, end })
    }
}

impl Iterator for Lexer<'_> {
    type Item = Token;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_token()
    }
}

impl FusedIterator for Lexer<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    fn non_trivia(source: &str) -> Vec<(TokenKind, &str)> {
        let mut out = Vec::new();
        for_each_non_trivia_token(source, |tok, text| out.push((tok.kind, text)));
        out
    }

    fn all_tokens(source: &str) -> Vec<(TokenKind, &str)> {
        Lexer::new(source)
            .map(|tok| (tok.kind, tok.text(source)))
            .collect()
    }

    #[test]
    fn tokens_partition_source_contiguously() {
        let src = "const x = 1 + /* hi\n */ `a ${b + /re/g}`;\r\n// bye\u{2028}y";
        let tokens: Vec<Token> = Lexer::new(src).collect();
        let mut cursor = 0;
        let mut reconstructed = String::new();
        for tok in tokens {
            assert_eq!(tok.start, cursor);
            assert!(tok.end > tok.start);
            reconstructed.push_str(tok.text(src));
            cursor = tok.end;
        }
        assert_eq!(cursor, src.len());
        assert_eq!(reconstructed, src);
    }

    #[test]
    fn regex_vs_division_disambiguation() {
        // After control-header `)` -> regex.
        assert_eq!(
            non_trivia("if (cond) /abc/gi.test(s)"),
            vec![
                (TokenKind::Ident, "if"),
                (TokenKind::Punct, "("),
                (TokenKind::Ident, "cond"),
                (TokenKind::Punct, ")"),
                (TokenKind::Regex, "/abc/gi"),
                (TokenKind::Punct, "."),
                (TokenKind::Ident, "test"),
                (TokenKind::Punct, "("),
                (TokenKind::Ident, "s"),
                (TokenKind::Punct, ")"),
            ]
        );
        // After while/for/with headers -> regex; nested parens preserve outer header flag.
        assert_eq!(
            non_trivia("while ((a + b) / c) /re/u"),
            vec![
                (TokenKind::Ident, "while"),
                (TokenKind::Punct, "("),
                (TokenKind::Punct, "("),
                (TokenKind::Ident, "a"),
                (TokenKind::Punct, "+"),
                (TokenKind::Ident, "b"),
                (TokenKind::Punct, ")"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "c"),
                (TokenKind::Punct, ")"),
                (TokenKind::Regex, "/re/u"),
            ]
        );
        // After ordinary expression `)` -> division.
        assert_eq!(
            non_trivia("(a + b) / c"),
            vec![
                (TokenKind::Punct, "("),
                (TokenKind::Ident, "a"),
                (TokenKind::Punct, "+"),
                (TokenKind::Ident, "b"),
                (TokenKind::Punct, ")"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "c"),
            ]
        );
        // After `.return`, `?.return`, `#return`, `.if(a)` property accesses -> division, NOT regex!
        assert_eq!(
            non_trivia("obj.return / x; obj?.return / y; this.#return / w; obj.if(a) / z"),
            vec![
                (TokenKind::Ident, "obj"),
                (TokenKind::Punct, "."),
                (TokenKind::Ident, "return"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "x"),
                (TokenKind::Punct, ";"),
                (TokenKind::Ident, "obj"),
                (TokenKind::Punct, "?."),
                (TokenKind::Ident, "return"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "y"),
                (TokenKind::Punct, ";"),
                (TokenKind::Ident, "this"),
                (TokenKind::Punct, "."),
                (TokenKind::Punct, "#"),
                (TokenKind::Ident, "return"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "w"),
                (TokenKind::Punct, ";"),
                (TokenKind::Ident, "obj"),
                (TokenKind::Punct, "."),
                (TokenKind::Ident, "if"),
                (TokenKind::Punct, "("),
                (TokenKind::Ident, "a"),
                (TokenKind::Punct, ")"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "z"),
            ]
        );
        // After keyword `return` -> regex.
        assert_eq!(
            non_trivia("return /[a/\\]]\\//gim;"),
            vec![
                (TokenKind::Ident, "return"),
                (TokenKind::Regex, r"/[a/\]]\//gim"),
                (TokenKind::Punct, ";"),
            ]
        );
        // After postfix `++` or string literal -> division.
        assert_eq!(
            non_trivia(r#"x++ / y; "a\"b" / c"#),
            vec![
                (TokenKind::Ident, "x"),
                (TokenKind::Punct, "++"),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "y"),
                (TokenKind::Punct, ";"),
                (TokenKind::String, r#""a\"b""#),
                (TokenKind::Punct, "/"),
                (TokenKind::Ident, "c"),
            ]
        );
        // Division-assign `/=`.
        assert_eq!(
            non_trivia("x /= 2"),
            vec![
                (TokenKind::Ident, "x"),
                (TokenKind::Punct, "/="),
                (TokenKind::Number, "2"),
            ]
        );
        // Direct checks of `allows_regex_after`.
        assert!(allows_regex_after(TokenKind::Ident, "return", false, false));
        assert!(!allows_regex_after(TokenKind::Ident, "return", true, false));
        assert!(allows_regex_after(TokenKind::Punct, ")", false, true));
        assert!(!allows_regex_after(TokenKind::Punct, ")", false, false));
        assert!(!allows_regex_after(TokenKind::Punct, "++", false, false));
        assert!(allows_regex_after(TokenKind::Punct, "...", false, false));
    }

    #[test]
    fn nested_template_literals_and_object_braces() {
        let src = r#"`plain` + `a ${ { k: 1 } } mid \${esc} ${`inner ${/re/}`} tail`"#;
        assert_eq!(
            non_trivia(src),
            vec![
                (TokenKind::TemplateNoSub, "`plain`"),
                (TokenKind::Punct, "+"),
                (TokenKind::TemplateHead, "`a ${"),
                (TokenKind::Punct, "{"),
                (TokenKind::Ident, "k"),
                (TokenKind::Punct, ":"),
                (TokenKind::Number, "1"),
                (TokenKind::Punct, "}"),
                (TokenKind::TemplateMiddle, r"} mid \${esc} ${"),
                (TokenKind::TemplateHead, "`inner ${"),
                (TokenKind::Regex, "/re/"),
                (TokenKind::TemplateTail, "}`"),
                (TokenKind::TemplateTail, "} tail`"),
            ]
        );
    }

    #[test]
    fn escaped_quotes_and_comments_with_unicode_line_terminators() {
        let src = "\"a\\\"b\" + 'c\\'d' // line\u{2028}after_ls\n/* multi\nline */ end";
        assert_eq!(
            all_tokens(src),
            vec![
                (TokenKind::String, r#""a\"b""#),
                (TokenKind::Whitespace, " "),
                (TokenKind::Punct, "+"),
                (TokenKind::Whitespace, " "),
                (TokenKind::String, r"'c\'d'"),
                (TokenKind::Whitespace, " "),
                (TokenKind::LineComment, "// line"),
                (TokenKind::Newline, "\u{2028}"),
                (TokenKind::Ident, "after_ls"),
                (TokenKind::Newline, "\n"),
                (TokenKind::BlockComment, "/* multi\nline */"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Ident, "end"),
            ]
        );
        assert!(contains_line_terminator("/* a\nb */"));
        assert!(contains_line_terminator("/* a\u{2029}b */"));
        assert!(!contains_line_terminator("/* single line */"));
    }

    #[test]
    fn asi_newlines_and_unary_minus_spacing_tokens() {
        assert_eq!(
            all_tokens("const a = 1\nconst b = x - -y"),
            vec![
                (TokenKind::Ident, "const"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Ident, "a"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Punct, "="),
                (TokenKind::Whitespace, " "),
                (TokenKind::Number, "1"),
                (TokenKind::Newline, "\n"),
                (TokenKind::Ident, "const"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Ident, "b"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Punct, "="),
                (TokenKind::Whitespace, " "),
                (TokenKind::Ident, "x"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Punct, "-"),
                (TokenKind::Whitespace, " "),
                (TokenKind::Punct, "-"),
                (TokenKind::Ident, "y"),
            ]
        );
    }

    #[test]
    fn numeric_and_bigint_literals() {
        let src =
            "0 42 1_000 3.14 .5 1.e-3 1..toString() 0xdead_beefn 0b1010n 0o755n 99n 0x1e+2 x?.5:1";
        assert_eq!(
            non_trivia(src),
            vec![
                (TokenKind::Number, "0"),
                (TokenKind::Number, "42"),
                (TokenKind::Number, "1_000"),
                (TokenKind::Number, "3.14"),
                (TokenKind::Number, ".5"),
                (TokenKind::Number, "1.e-3"),
                (TokenKind::Number, "1."),
                (TokenKind::Punct, "."),
                (TokenKind::Ident, "toString"),
                (TokenKind::Punct, "("),
                (TokenKind::Punct, ")"),
                (TokenKind::Number, "0xdead_beefn"),
                (TokenKind::Number, "0b1010n"),
                (TokenKind::Number, "0o755n"),
                (TokenKind::Number, "99n"),
                (TokenKind::Number, "0x1e"),
                (TokenKind::Punct, "+"),
                (TokenKind::Number, "2"),
                (TokenKind::Ident, "x"),
                (TokenKind::Punct, "?"),
                (TokenKind::Number, ".5"),
                (TokenKind::Punct, ":"),
                (TokenKind::Number, "1"),
            ]
        );
    }

    #[test]
    fn unicode_and_escaped_identifiers() {
        let src = "λ__rt.café + $a_1 + \\u0061\\u{62} + [...__rt.spread]";
        assert_eq!(
            non_trivia(src),
            vec![
                (TokenKind::Ident, "λ__rt"),
                (TokenKind::Punct, "."),
                (TokenKind::Ident, "café"),
                (TokenKind::Punct, "+"),
                (TokenKind::Ident, "$a_1"),
                (TokenKind::Punct, "+"),
                (TokenKind::Ident, "\\u0061\\u{62}"),
                (TokenKind::Punct, "+"),
                (TokenKind::Punct, "["),
                (TokenKind::Punct, "..."),
                (TokenKind::Ident, "__rt"),
                (TokenKind::Punct, "."),
                (TokenKind::Ident, "spread"),
                (TokenKind::Punct, "]"),
            ]
        );
        assert!(is_ident_start('$'));
        assert!(is_ident_start('_'));
        assert!(is_ident_start('λ'));
        assert!(!is_ident_start('0'));
        assert!(!is_ident_start(' '));
        assert!(is_ident_continue('0'));
        assert!(is_ident_continue('\u{200D}'));
        assert!(is_ident_continue('é'));
        assert!(!is_ident_continue('.'));
        assert!(is_ascii_ident("$foo_1"));
        assert!(!is_ascii_ident("1foo"));
        assert!(!is_ascii_ident("λfoo"));
        assert!(!is_ascii_ident(""));
    }

    #[test]
    fn all_control_headers_and_keywords_disambiguate_regex_vs_division() {
        for header in [
            "if (a)",
            "while (a)",
            "for (let i = 0; i < n; i++)",
            "with (o)",
        ] {
            let src = format!("{header} /re/g");
            let tokens = non_trivia(&src);
            assert_eq!(
                tokens.last(),
                Some(&(TokenKind::Regex, "/re/g")),
                "expected regex after `{header}`: {tokens:?}"
            );
        }

        for expr in [
            "export default /re/",
            "const r = a ? /re1/ : /re2/",
            "if (c) { f(); } /re/",
            "10 / /re/.source.length",
            "void /re/",
            "typeof /re/",
            "throw /re/",
        ] {
            let tokens = non_trivia(expr);
            assert!(
                tokens.iter().any(|(k, _)| *k == TokenKind::Regex),
                "expected regex in `{expr}`: {tokens:?}"
            );
        }

        for div in [
            "x-- / y",
            "10 / 2",
            "`tpl` / 2",
            "arr[0] / 2",
            "fn(x) / 2",
            "obj.else / 2",
            "obj.for(x) / 2",
            "this.#return / 2",
        ] {
            let tokens = non_trivia(div);
            assert!(
                tokens.iter().all(|(k, _)| *k != TokenKind::Regex),
                "unexpected regex in `{div}`: {tokens:?}"
            );
            assert!(
                tokens.contains(&(TokenKind::Punct, "/")),
                "expected division `/` in `{div}`: {tokens:?}"
            );
        }
    }

    #[test]
    fn deeply_nested_templates_and_escapes() {
        let src = r#"`a\`b` + `` + `${`${`${ { a: { b: 1 } } }`}`}`"#;
        assert_eq!(
            non_trivia(src),
            vec![
                (TokenKind::TemplateNoSub, r#"`a\`b`"#),
                (TokenKind::Punct, "+"),
                (TokenKind::TemplateNoSub, "``"),
                (TokenKind::Punct, "+"),
                (TokenKind::TemplateHead, "`${"),
                (TokenKind::TemplateHead, "`${"),
                (TokenKind::TemplateHead, "`${"),
                (TokenKind::Punct, "{"),
                (TokenKind::Ident, "a"),
                (TokenKind::Punct, ":"),
                (TokenKind::Punct, "{"),
                (TokenKind::Ident, "b"),
                (TokenKind::Punct, ":"),
                (TokenKind::Number, "1"),
                (TokenKind::Punct, "}"),
                (TokenKind::Punct, "}"),
                (TokenKind::TemplateTail, "}`"),
                (TokenKind::TemplateTail, "}`"),
                (TokenKind::TemplateTail, "}`"),
            ]
        );
    }

    #[test]
    fn punctuators_unicode_whitespace_and_unterminated_inputs_are_safe() {
        let puncts = ">>>= === !== >>> <<= >>= **= &&= ||= ??= ... ?. => ++ -- /=";
        let tokens = non_trivia(puncts);
        let expected: Vec<(TokenKind, &str)> = puncts
            .split_whitespace()
            .map(|p| (TokenKind::Punct, p))
            .collect();
        assert_eq!(tokens, expected);

        // BOM, NBSP, CRLF, U+2029, and unterminated constructs never panic or loop.
        let tricky = "\u{feff}\u{00a0}a\r\n// c\u{2029}b /* unterminated";
        let all = all_tokens(tricky);
        assert_eq!(all[0], (TokenKind::Whitespace, "\u{feff}\u{00a0}"));
        assert_eq!(all[1], (TokenKind::Ident, "a"));
        assert_eq!(all[2], (TokenKind::Newline, "\r\n"));
        assert_eq!(all[3], (TokenKind::LineComment, "// c"));
        assert_eq!(all[4], (TokenKind::Newline, "\u{2029}"));
        assert_eq!(all[5], (TokenKind::Ident, "b"));
        assert_eq!(all[7], (TokenKind::BlockComment, "/* unterminated"));

        for unterminated in [
            "\"abc\\",
            "\"abc\\\"",
            "'abc\\",
            "`abc\\",
            "`abc\\`",
            "/unterminated\nfoo",
            "/abc\\",
            "/abc\\/",
            "/[a/",
            "/*/",
        ] {
            let mut end = 0;
            let mut lex = Lexer::new(unterminated);
            let mut saw_unterminated = false;
            while let Some(tok) = lex.next() {
                assert_eq!(tok.start, end);
                assert!(tok.end > tok.start);
                if !lex.last_token_terminated() {
                    saw_unterminated = true;
                }
                end = tok.end;
            }
            assert_eq!(end, unterminated.len(), "failed on {unterminated:?}");
            assert!(
                saw_unterminated,
                "expected last_token_terminated() == false on {unterminated:?}"
            );
        }

        // Terminated tokens with escapes report `last_token_terminated() == true`.
        for terminated in [
            r#""abc\\""#,
            r"'abc\\'",
            r"`abc\\`",
            r"/[a/]/g",
            "/**/",
            "`${a}`",
        ] {
            let mut lex = Lexer::new(terminated);
            while lex.next().is_some() {
                assert!(
                    lex.last_token_terminated(),
                    "unexpected unterminated token on {terminated:?}"
                );
            }
        }

        // Verify `Lexer::allows_regex()` transitions live.
        let mut lex = Lexer::new("a + /re/");
        assert!(lex.allows_regex());
        assert_eq!(lex.next().map(|t| t.kind), Some(TokenKind::Ident));
        assert!(!lex.allows_regex());
        assert_eq!(lex.next().map(|t| t.kind), Some(TokenKind::Whitespace));
        assert!(!lex.allows_regex());
        assert_eq!(lex.next().map(|t| t.kind), Some(TokenKind::Punct));
        assert!(lex.allows_regex());
        assert_eq!(lex.next().map(|t| t.kind), Some(TokenKind::Whitespace));
        assert!(lex.allows_regex());
        assert_eq!(lex.next().map(|t| t.kind), Some(TokenKind::Regex));
        assert!(!lex.allows_regex());
        assert_eq!(lex.next(), None);
        assert_eq!(lex.next(), None); // FusedIterator
    }

    #[test]
    fn skip_to_as_ident_preserves_division_and_template_stack() {
        let src = "`${#{a} / #{b}}`";
        let mut lex = Lexer::new(src);
        let t0 = lex.next().unwrap();
        assert_eq!((t0.kind, t0.text(src)), (TokenKind::TemplateHead, "`${"));
        let t1 = lex.next().unwrap();
        assert_eq!((t1.kind, t1.text(src)), (TokenKind::Punct, "#"));
        // Skip `{a}` externally as an embedded value expression.
        lex.skip_to_as_ident(7);
        assert!(!lex.allows_regex());
        assert_eq!(lex.next().unwrap().kind, TokenKind::Whitespace);
        let div = lex.next().unwrap();
        assert_eq!((div.kind, div.text(src)), (TokenKind::Punct, "/"));
        assert_eq!(lex.next().unwrap().kind, TokenKind::Whitespace);
        let t2 = lex.next().unwrap();
        assert_eq!((t2.kind, t2.text(src)), (TokenKind::Punct, "#"));
        lex.skip_to_as_ident(14);
        let tail = lex.next().unwrap();
        assert_eq!((tail.kind, tail.text(src)), (TokenKind::TemplateTail, "}`"));
        assert!(lex.last_token_terminated());
        assert_eq!(lex.next(), None);
    }
}
