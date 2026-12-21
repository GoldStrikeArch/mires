//! Zero-allocation JavaScript identifier scanners matching [`mires_object::jslex::Lexer`].

use mires_object::jslex;

/// Calls `f` with the byte offset and text of every identifier in *code* position.
///
/// Built on [`jslex::Lexer`], skipping string literals, static template text, comments, regex
/// literals, numeric/BigInt literals, property accesses (`.prop` / `?.prop`), and object keys.
pub fn for_each_ident<'a>(text: &'a str, mut f: impl FnMut(usize, &'a str)) {
    for_each_ident_kind(text, |at, ident, kind| {
        if kind == IdentKind::Code {
            f(at, ident);
        }
    });
}

/// Where an identifier the scanner found sits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum IdentKind {
    /// A name that denotes a binding: an item, a local, a parameter.
    Code,
    /// A member name, which is its object's namespace and not the program's: the `x` of `p.x`, and
    /// the key of an object literal entry.
    Property,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrevPunct {
    Other,
    Dot,
    BraceOrComma,
}

const ASCII_IDENT_START: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = (b >= b'a' as usize && b <= b'z' as usize)
            || (b >= b'A' as usize && b <= b'Z' as usize)
            || b == b'_' as usize
            || b == b'$' as usize;
        b += 1;
    }
    table
};

pub(super) const ASCII_IDENT_CONT: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = (b >= b'a' as usize && b <= b'z' as usize)
            || (b >= b'A' as usize && b <= b'Z' as usize)
            || (b >= b'0' as usize && b <= b'9' as usize)
            || b == b'_' as usize
            || b == b'$' as usize;
        b += 1;
    }
    table
};

#[inline]
pub(super) const fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn is_unicode_line_terminator(bytes: &[u8], i: usize) -> bool {
    bytes.get(i) == Some(&0xe2)
        && bytes.get(i + 1) == Some(&0x80)
        && matches!(bytes.get(i + 2), Some(0xa8 | 0xa9))
}

#[inline]
fn is_unicode_hspace(ch: char) -> bool {
    !matches!(ch, '\u{2028}' | '\u{2029}') && (ch.is_whitespace() || ch == '\u{feff}')
}

#[inline]
fn try_consume_unicode_ident_escape(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) != Some(&b'\\') || bytes.get(i + 1) != Some(&b'u') {
        return None;
    }
    if bytes.get(i + 2) == Some(&b'{') {
        let mut end = i + 3;
        while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
            end += 1;
        }
        if end > i + 3 && bytes.get(end) == Some(&b'}') {
            return Some(end + 1);
        }
        return None;
    }
    if i + 6 <= bytes.len() && bytes[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit) {
        return Some(i + 6);
    }
    None
}

#[inline]
fn scan_ident_end(text: &str, bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    while i < len && ASCII_IDENT_CONT[bytes[i] as usize] {
        i += 1;
    }
    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if ASCII_IDENT_CONT[b as usize] {
                i += 1;
            } else if b == b'\\' {
                if let Some(next_i) = try_consume_unicode_ident_escape(bytes, i) {
                    i = next_i;
                } else {
                    break;
                }
            } else {
                break;
            }
        } else {
            let ch = text[i..].chars().next().expect("valid UTF-8");
            if jslex::is_ident_continue(ch) {
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    i
}

#[inline]
fn scan_string_lit(text: &str, bytes: &[u8], mut i: usize, quote: u8) -> usize {
    let len = bytes.len();
    i += 1;
    while i < len {
        let b = bytes[i];
        if b == quote {
            return i + 1;
        }
        if b == b'\\' {
            i += 1;
            if i < len {
                if bytes[i] < 0x80 {
                    i += 1;
                } else {
                    let ch = text[i..].chars().next().expect("valid UTF-8");
                    i += ch.len_utf8();
                }
            }
        } else {
            i += 1;
        }
    }
    len
}

#[inline]
fn scan_number_lit(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    if bytes[i] == b'0'
        && matches!(
            bytes.get(i + 1),
            Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
        )
    {
        let radix = bytes[i + 1];
        i += 2;
        match radix {
            b'x' | b'X' => {
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            b'b' | b'B' => {
                while i < len && matches!(bytes[i], b'0' | b'1' | b'_') {
                    i += 1;
                }
            }
            _ => {
                while i < len && matches!(bytes[i], b'0'..=b'7' | b'_') {
                    i += 1;
                }
            }
        }
        if bytes.get(i) == Some(&b'n') {
            i += 1;
        }
        return i;
    }

    let started_with_dot = bytes[i] == b'.';
    let mut has_dot = started_with_dot;
    let mut has_exp = false;
    if started_with_dot {
        i += 1;
    }
    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if !has_dot && bytes.get(i) == Some(&b'.') {
        has_dot = true;
        i += 1;
        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        let mut exp_i = i + 1;
        if matches!(bytes.get(exp_i), Some(b'+' | b'-')) {
            exp_i += 1;
        }
        if bytes.get(exp_i).is_some_and(u8::is_ascii_digit) {
            has_exp = true;
            i = exp_i + 1;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }
    if !has_dot && !has_exp && bytes.get(i) == Some(&b'n') {
        i += 1;
    }
    i
}

fn scan_regex_lit(text: &str, bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    i += 1;
    let mut in_class = false;
    let mut closed = false;
    while i < len {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' || is_unicode_line_terminator(bytes, i) {
            break;
        }
        if b == b'\\' {
            i += 1;
            if i < len {
                let next = bytes[i];
                if next != b'\n' && next != b'\r' && !is_unicode_line_terminator(bytes, i) {
                    if next < 0x80 {
                        i += 1;
                    } else {
                        i += text[i..].chars().next().expect("valid UTF-8").len_utf8();
                    }
                }
            }
        } else if in_class {
            if b == b']' {
                in_class = false;
            }
            if b < 0x80 {
                i += 1;
            } else {
                i += text[i..].chars().next().expect("valid UTF-8").len_utf8();
            }
        } else if b == b'[' {
            in_class = true;
            i += 1;
        } else if b == b'/' {
            i += 1;
            closed = true;
            break;
        } else if b < 0x80 {
            i += 1;
        } else {
            i += text[i..].chars().next().expect("valid UTF-8").len_utf8();
        }
    }
    if closed {
        while i < len && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
    }
    i
}

/// Skips leading ASCII whitespace and ASCII-only `//...` header comment lines so commented items
/// without inline slashes can still take the slash-free fast scanner.
#[inline]
fn skip_leading_ascii_line_comments(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let mut i = 0usize;
    loop {
        while i < len && is_ascii_space(bytes[i]) {
            i += 1;
        }
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let mut j = i + 2;
            while j < len && bytes[j] < 0x80 && bytes[j] != b'\n' && bytes[j] != b'\r' {
                j += 1;
            }
            if j < len && bytes[j] >= 0x80 {
                return i;
            }
            i = j;
        } else {
            return i;
        }
    }
}

/// Inline 64-deep boolean stack for tracking control-header parentheses without heap allocation.
#[derive(Default)]
struct ParenBitStack {
    bits: u64,
    depth: usize,
    spill: Vec<bool>,
}

impl ParenBitStack {
    #[inline]
    fn push(&mut self, is_control: bool) {
        if self.depth < 64 {
            if is_control {
                self.bits |= 1u64 << self.depth;
            } else {
                self.bits &= !(1u64 << self.depth);
            }
            self.depth += 1;
        } else {
            self.spill.push(is_control);
            self.depth += 1;
        }
    }

    #[inline]
    fn pop(&mut self) -> bool {
        if self.depth == 0 {
            return false;
        }
        self.depth -= 1;
        if self.depth < 64 {
            ((self.bits >> self.depth) & 1) != 0
        } else {
            self.spill.pop().unwrap_or(false)
        }
    }
}

/// Ultra-fast zero-allocation identifier scanner for inputs containing neither `/` nor `` ` ``.
/// Produces the exact same `(offset, ident, IdentKind)` stream as `jslex::Lexer`.
fn for_each_ident_kind_no_slash<'a>(
    text: &'a str,
    mut i: usize,
    f: &mut impl FnMut(usize, &'a str, IdentKind),
) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut prev_punct = PrevPunct::Other;

    while i < len {
        let b = bytes[i];
        if ASCII_IDENT_START[b as usize] {
            let start = i;
            i = scan_ident_end(text, bytes, i + 1);
            let ident = &text[start..i];
            match prev_punct {
                PrevPunct::Dot => f(start, ident, IdentKind::Property),
                PrevPunct::BraceOrComma => {
                    let kind = if next_non_ws_is_single_colon(text, bytes, i) {
                        IdentKind::Property
                    } else {
                        IdentKind::Code
                    };
                    f(start, ident, kind);
                }
                PrevPunct::Other => f(start, ident, IdentKind::Code),
            }
            prev_punct = PrevPunct::Other;
            continue;
        }
        if is_ascii_space(b) {
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => {
                i = scan_string_lit(text, bytes, i, b);
                prev_punct = PrevPunct::Other;
            }
            b'0'..=b'9' => {
                i = scan_number_lit(bytes, i);
                prev_punct = PrevPunct::Other;
            }
            b'.' => {
                if bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                    i = scan_number_lit(bytes, i);
                    prev_punct = PrevPunct::Other;
                } else if bytes.get(i + 1) == Some(&b'.') && bytes.get(i + 2) == Some(&b'.') {
                    i += 3;
                    prev_punct = PrevPunct::Other;
                } else {
                    i += 1;
                    prev_punct = PrevPunct::Dot;
                }
            }
            b'?' => {
                if bytes.get(i + 1) == Some(&b'?') {
                    i += if bytes.get(i + 2) == Some(&b'=') {
                        3
                    } else {
                        2
                    };
                    prev_punct = PrevPunct::Other;
                } else if bytes.get(i + 1) == Some(&b'.')
                    && !bytes.get(i + 2).is_some_and(u8::is_ascii_digit)
                {
                    i += 2;
                    prev_punct = PrevPunct::Dot;
                } else {
                    i += 1;
                    prev_punct = PrevPunct::Other;
                }
            }
            b'{' | b',' => {
                i += 1;
                prev_punct = PrevPunct::BraceOrComma;
            }
            b'\\' => {
                if let Some(after_esc) = try_consume_unicode_ident_escape(bytes, i) {
                    let start = i;
                    i = scan_ident_end(text, bytes, after_esc);
                    let ident = &text[start..i];
                    let kind = match prev_punct {
                        PrevPunct::Dot => IdentKind::Property,
                        PrevPunct::BraceOrComma if next_non_ws_is_single_colon(text, bytes, i) => {
                            IdentKind::Property
                        }
                        _ => IdentKind::Code,
                    };
                    f(start, ident, kind);
                } else {
                    i += 1;
                }
                prev_punct = PrevPunct::Other;
            }
            _ if b < 0x80 => {
                i += 1;
                prev_punct = PrevPunct::Other;
            }
            _ => {
                if is_unicode_line_terminator(bytes, i) {
                    i += 3;
                } else {
                    let ch = text[i..].chars().next().expect("valid UTF-8");
                    if is_unicode_hspace(ch) {
                        i += ch.len_utf8();
                    } else if jslex::is_ident_start(ch) {
                        let start = i;
                        i = scan_ident_end(text, bytes, i + ch.len_utf8());
                        let ident = &text[start..i];
                        let kind = match prev_punct {
                            PrevPunct::Dot => IdentKind::Property,
                            PrevPunct::BraceOrComma
                                if next_non_ws_is_single_colon(text, bytes, i) =>
                            {
                                IdentKind::Property
                            }
                            _ => IdentKind::Code,
                        };
                        f(start, ident, kind);
                        prev_punct = PrevPunct::Other;
                    } else {
                        i += ch.len_utf8();
                        prev_punct = PrevPunct::Other;
                    }
                }
            }
        }
    }
}

#[inline]
fn next_non_ws_is_single_colon(text: &str, bytes: &[u8], mut j: usize) -> bool {
    let len = bytes.len();
    while j < len {
        let b = bytes[j];
        if is_ascii_space(b) {
            j += 1;
        } else if b >= 0x80 {
            if is_unicode_line_terminator(bytes, j) {
                j += 3;
            } else {
                let ch = text[j..].chars().next().expect("valid UTF-8");
                if is_unicode_hspace(ch) {
                    j += ch.len_utf8();
                } else {
                    return false;
                }
            }
        } else {
            return b == b':' && bytes.get(j + 1) != Some(&b':');
        }
    }
    false
}

#[inline]
fn skip_slash_trivia(text: &str, bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        if is_ascii_space(b) {
            i += 1;
        } else if b == b'/' {
            match bytes.get(i + 1) {
                Some(&b'/') => {
                    i += 2;
                    while i < len
                        && bytes[i] != b'\n'
                        && bytes[i] != b'\r'
                        && !is_unicode_line_terminator(bytes, i)
                    {
                        i += 1;
                    }
                }
                Some(&b'*') => {
                    i += 2;
                    while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        i += 1;
                    }
                    i = if i + 1 < len { i + 2 } else { len };
                }
                _ => break,
            }
        } else if b >= 0x80 {
            if is_unicode_line_terminator(bytes, i) {
                i += 3;
            } else {
                let ch = text[i..].chars().next().expect("valid UTF-8");
                if is_unicode_hspace(ch) {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    i
}

struct SlashScanState {
    prev_punct: PrevPunct,
    allow_regex: bool,
    prev_was_dot: bool,
    prev_was_control_kw: bool,
    parens: ParenBitStack,
}

impl SlashScanState {
    fn new() -> Self {
        Self {
            prev_punct: PrevPunct::Other,
            allow_regex: true,
            prev_was_dot: false,
            prev_was_control_kw: false,
            parens: ParenBitStack::default(),
        }
    }

    #[inline]
    fn on_ident(&mut self, ident: &str) {
        self.prev_punct = PrevPunct::Other;
        let ilen = ident.len();
        self.allow_regex = !self.prev_was_dot
            && (2..=10).contains(&ilen)
            && jslex::is_regex_preceding_keyword(ident);
        self.prev_was_control_kw = !self.prev_was_dot
            && (2..=5).contains(&ilen)
            && matches!(ident, "if" | "while" | "for" | "with");
        self.prev_was_dot = false;
    }

    #[inline]
    fn on_value_lit(&mut self) {
        self.prev_punct = PrevPunct::Other;
        self.allow_regex = false;
        self.prev_was_dot = false;
        self.prev_was_control_kw = false;
    }

    #[inline]
    fn advance_ascii_non_ident(&mut self, text: &str, bytes: &[u8], i: usize, b: u8) -> usize {
        self.prev_punct = PrevPunct::Other;
        self.prev_was_dot = false;
        let was_control_kw = self.prev_was_control_kw;
        self.prev_was_control_kw = false;
        match b {
            b'"' | b'\'' => {
                self.allow_regex = false;
                scan_string_lit(text, bytes, i, b)
            }
            b'0'..=b'9' => {
                self.allow_regex = false;
                scan_number_lit(bytes, i)
            }
            b'/' => {
                if self.allow_regex {
                    self.allow_regex = false;
                    scan_regex_lit(text, bytes, i)
                } else {
                    self.allow_regex = true;
                    i + if bytes.get(i + 1) == Some(&b'=') {
                        2
                    } else {
                        1
                    }
                }
            }
            b'.' => {
                if bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                    self.allow_regex = false;
                    scan_number_lit(bytes, i)
                } else if bytes.get(i + 1) == Some(&b'.') && bytes.get(i + 2) == Some(&b'.') {
                    self.allow_regex = true;
                    i + 3
                } else {
                    self.prev_punct = PrevPunct::Dot;
                    self.allow_regex = false;
                    self.prev_was_dot = true;
                    i + 1
                }
            }
            b'?' => {
                if bytes.get(i + 1) == Some(&b'?') {
                    self.allow_regex = true;
                    i + if bytes.get(i + 2) == Some(&b'=') {
                        3
                    } else {
                        2
                    }
                } else if bytes.get(i + 1) == Some(&b'.')
                    && !bytes.get(i + 2).is_some_and(u8::is_ascii_digit)
                {
                    self.prev_punct = PrevPunct::Dot;
                    self.allow_regex = false;
                    self.prev_was_dot = true;
                    i + 2
                } else {
                    self.allow_regex = true;
                    i + 1
                }
            }
            b'{' | b',' => {
                self.prev_punct = PrevPunct::BraceOrComma;
                self.allow_regex = true;
                i + 1
            }
            b'(' => {
                self.parens.push(was_control_kw);
                self.allow_regex = true;
                i + 1
            }
            b')' => {
                self.allow_regex = self.parens.pop();
                i + 1
            }
            b']' => {
                self.allow_regex = false;
                i + 1
            }
            b'#' => {
                self.allow_regex = true;
                self.prev_was_dot = true;
                i + 1
            }
            b'+' | b'-' => {
                if bytes.get(i + 1) == Some(&b) {
                    self.allow_regex = false;
                    i + 2
                } else {
                    self.allow_regex = true;
                    i + if bytes.get(i + 1) == Some(&b'=') {
                        2
                    } else {
                        1
                    }
                }
            }
            _ => {
                self.allow_regex = true;
                i + 1
            }
        }
    }
}

/// Zero-allocation identifier scanner for inputs containing `/` (comments, division, or regexes)
/// without template literals (`` ` ``).
fn for_each_ident_kind_with_slash<'a>(
    text: &'a str,
    mut i: usize,
    f: &mut impl FnMut(usize, &'a str, IdentKind),
) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut state = SlashScanState::new();
    let mut pending_key: Option<(usize, usize)> = None;

    while i < len {
        i = skip_slash_trivia(text, bytes, i);
        if i >= len {
            break;
        }
        let b = bytes[i];
        if let Some((p_start, p_end)) = pending_key.take() {
            let is_key = b == b':' && bytes.get(i + 1) != Some(&b':');
            let kind = if is_key {
                IdentKind::Property
            } else {
                IdentKind::Code
            };
            f(p_start, &text[p_start..p_end], kind);
        }

        if ASCII_IDENT_START[b as usize] {
            let start = i;
            i = scan_ident_end(text, bytes, i + 1);
            let ident = &text[start..i];
            match state.prev_punct {
                PrevPunct::Dot => f(start, ident, IdentKind::Property),
                PrevPunct::BraceOrComma => pending_key = Some((start, i)),
                PrevPunct::Other => f(start, ident, IdentKind::Code),
            }
            state.on_ident(ident);
            continue;
        }
        if b == b'\\' {
            if let Some(after_esc) = try_consume_unicode_ident_escape(bytes, i) {
                let start = i;
                i = scan_ident_end(text, bytes, after_esc);
                let ident = &text[start..i];
                match state.prev_punct {
                    PrevPunct::Dot => f(start, ident, IdentKind::Property),
                    PrevPunct::BraceOrComma => pending_key = Some((start, i)),
                    PrevPunct::Other => f(start, ident, IdentKind::Code),
                }
                state.on_ident(ident);
            } else {
                i += 1;
                state.prev_punct = PrevPunct::Other;
                state.allow_regex = true;
                state.prev_was_dot = false;
                state.prev_was_control_kw = false;
            }
            continue;
        }
        if b < 0x80 {
            i = state.advance_ascii_non_ident(text, bytes, i, b);
            continue;
        }
        let ch = text[i..].chars().next().expect("valid UTF-8");
        if jslex::is_ident_start(ch) {
            let start = i;
            i = scan_ident_end(text, bytes, i + ch.len_utf8());
            let ident = &text[start..i];
            match state.prev_punct {
                PrevPunct::Dot => f(start, ident, IdentKind::Property),
                PrevPunct::BraceOrComma => pending_key = Some((start, i)),
                PrevPunct::Other => f(start, ident, IdentKind::Code),
            }
            state.on_value_lit();
        } else {
            i += ch.len_utf8();
            state.prev_punct = PrevPunct::Other;
            state.allow_regex = true;
            state.prev_was_dot = false;
            state.prev_was_control_kw = false;
        }
    }

    if let Some((p_start, p_end)) = pending_key {
        f(p_start, &text[p_start..p_end], IdentKind::Code);
    }
}

/// Full [`jslex::Lexer`] fallback used when template literals (`` ` ``) are present.
pub(super) fn for_each_ident_kind_lexer<'a>(
    text: &'a str,
    f: &mut impl FnMut(usize, &'a str, IdentKind),
) {
    let bytes = text.as_bytes();
    let mut prev_punct = PrevPunct::Other;
    let mut pending_key_ident: Option<jslex::Token> = None;
    for tok in jslex::Lexer::new(text) {
        if tok.is_trivia() {
            continue;
        }
        if let Some(pending) = pending_key_ident.take() {
            let is_key = tok.kind == jslex::TokenKind::Punct
                && tok.text(text) == ":"
                && bytes.get(tok.end) != Some(&b':');
            let kind = if is_key {
                IdentKind::Property
            } else {
                IdentKind::Code
            };
            f(pending.start, pending.text(text), kind);
        }
        match tok.kind {
            jslex::TokenKind::Ident => {
                match prev_punct {
                    PrevPunct::Dot => f(tok.start, tok.text(text), IdentKind::Property),
                    PrevPunct::BraceOrComma => pending_key_ident = Some(tok),
                    PrevPunct::Other => f(tok.start, tok.text(text), IdentKind::Code),
                }
                prev_punct = PrevPunct::Other;
            }
            jslex::TokenKind::Punct => {
                prev_punct = match tok.text(text).as_bytes() {
                    b"." | b"?." => PrevPunct::Dot,
                    b"{" | b"," => PrevPunct::BraceOrComma,
                    _ => PrevPunct::Other,
                };
            }
            _ => {
                prev_punct = PrevPunct::Other;
            }
        }
    }
    if let Some(pending) = pending_key_ident {
        f(pending.start, pending.text(text), IdentKind::Code);
    }
}

/// Calls `f` with the byte offset, the text and the [kind](IdentKind) of every identifier.
///
/// An object literal's key is reported as a property, which is what it is. It is recognised by the
/// shape the printer emits — a name directly after `{` or `,` and directly before `:` — and a
/// *label* (`outer: for (;;)`) can wear that shape too when it opens a block. Confusing the two
/// only ever costs a name its rename, never its meaning, so the ambiguity is resolved towards
/// calling it a property.
pub(super) fn for_each_ident_kind<'a>(text: &'a str, mut f: impl FnMut(usize, &'a str, IdentKind)) {
    let bytes = text.as_bytes();
    let start = skip_leading_ascii_line_comments(bytes);
    let mut has_slash = false;
    for &b in &bytes[start..] {
        if b == b'`' {
            for_each_ident_kind_lexer(text, &mut f);
            return;
        }
        if b == b'/' {
            has_slash = true;
        }
    }
    if has_slash {
        for_each_ident_kind_with_slash(text, start, &mut f);
    } else {
        for_each_ident_kind_no_slash(text, start, &mut f);
    }
}
