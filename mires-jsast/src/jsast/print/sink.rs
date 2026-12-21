//! Output sinks, token-separation glue watches, statement-parens DFA, and shortest-exact `f64`
//! formatting for the JavaScript printer.

use std::fmt::{self, Write as _};

use mires_object::ident::write_js_string;

/// Output sink for [`super::Printer`], specialized for either building a [`String`] or counting
/// exact UTF-8 byte lengths with zero heap allocations via [`CountingSink`].
pub(super) trait PrintSink: fmt::Write {
    type GlueMark;
    type ParensMark;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn push_str(&mut self, s: &str);
    fn push_char(&mut self, c: char);
    fn push_js_string(&mut self, s: &str);
    fn ends_with_newline(&self) -> bool;
    fn pop_if_semi(&mut self);

    fn begin_glue(&mut self) -> Self::GlueMark;
    fn end_glue(&mut self, mark: Self::GlueMark);

    fn begin_stmt_parens(&mut self) -> Self::ParensMark;
    fn end_stmt_parens(&mut self, mark: Self::ParensMark);

    /// Returns the written slice starting at `start` when backed by a contiguous buffer.
    fn debug_slice_from(&self, _start: usize) -> Option<&str> {
        None
    }
}

impl PrintSink for String {
    type GlueMark = usize;
    type ParensMark = usize;

    #[inline]
    fn len(&self) -> usize {
        String::len(self)
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        String::push_str(self, s);
    }

    #[inline]
    fn push_char(&mut self, c: char) {
        String::push(self, c);
    }

    #[inline]
    fn push_js_string(&mut self, s: &str) {
        write_js_string(self, s);
    }

    #[inline]
    fn ends_with_newline(&self) -> bool {
        self.ends_with('\n')
    }

    #[inline]
    fn pop_if_semi(&mut self) {
        if self.ends_with(';') {
            self.pop();
        }
    }

    #[inline]
    fn begin_glue(&mut self) -> usize {
        String::len(self)
    }

    #[inline]
    fn end_glue(&mut self, start: usize) {
        if start == 0 || start >= self.len() {
            return;
        }
        let before = self[..start]
            .chars()
            .next_back()
            .expect("start is past a character");
        let after = self[start..]
            .chars()
            .next()
            .expect("start is a character boundary");
        if need_space(before, after) {
            self.insert(start, ' ');
        }
    }

    #[inline]
    fn begin_stmt_parens(&mut self) -> usize {
        String::len(self)
    }

    #[inline]
    fn end_stmt_parens(&mut self, start: usize) {
        if needs_stmt_parens(&self[start..]) {
            self.insert(start, '(');
            self.push(')');
        }
    }

    #[inline]
    fn debug_slice_from(&self, start: usize) -> Option<&str> {
        Some(&self[start..])
    }
}

/// Active boundary watch for [`PrintSink::begin_glue`] / [`PrintSink::end_glue`] on
/// [`CountingSink`].
#[derive(Clone, Copy, Debug)]
struct GlueWatch {
    start: usize,
    after: Option<char>,
}

/// Saved state across a [`CountingSink::begin_glue`] / [`CountingSink::end_glue`] pair.
#[derive(Clone, Copy, Debug)]
pub(super) struct CountingGlueMark {
    before: Option<char>,
    prev: Option<GlueWatch>,
}

/// Streaming DFA equivalent to [`needs_stmt_parens`] over the leading characters of an expression
/// statement without buffering the expression text.
#[derive(Clone, Copy, Debug)]
enum StmtParensState {
    Start,
    /// Matched `n` ASCII bytes of `"function"` (`1 <= n <= 8`).
    Function(u8),
    /// Matched `n` ASCII bytes of `"class"` (`1 <= n <= 5`).
    Class(u8),
    Decided(bool),
}

impl StmtParensState {
    #[inline]
    fn feed_char(&mut self, c: char) {
        match *self {
            Self::Decided(_) => {}
            Self::Start => {
                *self = match c {
                    '{' => Self::Decided(true),
                    'f' => Self::Function(1),
                    'c' => Self::Class(1),
                    _ => Self::Decided(false),
                };
            }
            Self::Function(n) => {
                const WORD: &[u8] = b"function";
                if (n as usize) < WORD.len() {
                    if c.is_ascii() && c as u8 == WORD[n as usize] {
                        *self = Self::Function(n + 1);
                    } else {
                        *self = Self::Decided(false);
                    }
                } else {
                    *self = Self::Decided(!(c.is_alphanumeric() || c == '_' || c == '$'));
                }
            }
            Self::Class(n) => {
                const WORD: &[u8] = b"class";
                if (n as usize) < WORD.len() {
                    if c.is_ascii() && c as u8 == WORD[n as usize] {
                        *self = Self::Class(n + 1);
                    } else {
                        *self = Self::Decided(false);
                    }
                } else {
                    *self = Self::Decided(!(c.is_alphanumeric() || c == '_' || c == '$'));
                }
            }
        }
    }

    #[inline]
    fn feed_str(&mut self, s: &str) {
        if matches!(self, Self::Decided(_)) {
            return;
        }
        for c in s.chars() {
            self.feed_char(c);
            if matches!(self, Self::Decided(_)) {
                return;
            }
        }
    }

    #[inline]
    fn needs_parens(self) -> bool {
        match self {
            Self::Decided(b) => b,
            Self::Function(8) | Self::Class(5) => true,
            Self::Start | Self::Function(_) | Self::Class(_) => false,
        }
    }
}

/// Saved state across a [`CountingSink::begin_stmt_parens`] / [`CountingSink::end_stmt_parens`]
/// pair.
#[derive(Clone, Copy, Debug)]
pub(super) struct CountingParensMark {
    start: usize,
    prev: Option<StmtParensState>,
}

/// Zero-allocation [`PrintSink`] that tracks only exact UTF-8 byte count, the trailing character
/// needed for token-separation and trailing-semicolon checks, and O(1) streaming boundary watches.
#[derive(Default)]
pub(super) struct CountingSink {
    len: usize,
    last_char: Option<char>,
    glue_watch: Option<GlueWatch>,
    parens_watch: Option<StmtParensState>,
}

impl fmt::Write for CountingSink {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        PrintSink::push_str(self, s);
        Ok(())
    }

    #[inline]
    fn write_char(&mut self, c: char) -> fmt::Result {
        PrintSink::push_char(self, c);
        Ok(())
    }
}

impl PrintSink for CountingSink {
    type GlueMark = CountingGlueMark;
    type ParensMark = CountingParensMark;

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.len += s.len();
        if let Some(gw) = &mut self.glue_watch {
            if gw.after.is_none() {
                gw.after = s.chars().next();
            }
        }
        if let Some(pw) = &mut self.parens_watch {
            pw.feed_str(s);
        }
        let last_byte = s.as_bytes()[s.len() - 1];
        self.last_char = if last_byte.is_ascii() {
            Some(last_byte as char)
        } else {
            s.chars().next_back()
        };
    }

    #[inline]
    fn push_char(&mut self, c: char) {
        self.len += c.len_utf8();
        if let Some(gw) = &mut self.glue_watch {
            if gw.after.is_none() {
                gw.after = Some(c);
            }
        }
        if let Some(pw) = &mut self.parens_watch {
            pw.feed_char(c);
        }
        self.last_char = Some(c);
    }

    #[inline]
    fn push_js_string(&mut self, s: &str) {
        self.push_char('"');
        let inner_len: usize = if s.is_ascii() {
            s.as_bytes()
                .iter()
                .map(|&b| match b {
                    b'"' | b'\\' | b'\n' | b'\r' | b'\t' | 0x08 | 0x0b | 0x0c => 2,
                    0x00..=0x1f | 0x7f => 4,
                    _ => 1,
                })
                .sum()
        } else {
            s.chars()
                .map(|ch| match ch {
                    '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' | '\u{b}' => 2,
                    '\u{2028}' | '\u{2029}' => 6,
                    c if (c as u32) < 0x20
                        || c as u32 == 0x7f
                        || (0x80..0x100).contains(&(c as u32)) =>
                    {
                        4
                    }
                    c => c.len_utf8(),
                })
                .sum()
        };
        self.len += inner_len;
        self.push_char('"');
    }

    #[inline]
    fn ends_with_newline(&self) -> bool {
        self.last_char == Some('\n')
    }

    #[inline]
    fn pop_if_semi(&mut self) {
        if self.last_char == Some(';') {
            self.len -= 1;
            self.last_char = None;
        }
    }

    #[inline]
    fn begin_glue(&mut self) -> CountingGlueMark {
        let before = self.last_char;
        let prev = self.glue_watch.replace(GlueWatch {
            start: self.len,
            after: None,
        });
        debug_assert!(prev.as_ref().is_none_or(|w| w.after.is_some()));
        CountingGlueMark { before, prev }
    }

    #[inline]
    fn end_glue(&mut self, mark: CountingGlueMark) {
        let watch = self.glue_watch.take();
        self.glue_watch = mark.prev;
        if let (
            Some(before),
            Some(GlueWatch {
                after: Some(after), ..
            }),
        ) = (mark.before, watch)
        {
            if need_space(before, after) {
                self.len += 1;
            }
        }
    }

    #[inline]
    fn begin_stmt_parens(&mut self) -> CountingParensMark {
        let prev = self.parens_watch.replace(StmtParensState::Start);
        debug_assert!(prev.is_none_or(|p| matches!(p, StmtParensState::Decided(_))));
        CountingParensMark {
            start: self.len,
            prev,
        }
    }

    #[inline]
    fn end_stmt_parens(&mut self, mark: CountingParensMark) {
        let state = self.parens_watch.take().expect("paired begin_stmt_parens");
        self.parens_watch = mark.prev;
        if state.needs_parens() {
            // Inserting `'('` at `mark.start` shifts the first character seen by any enclosing
            // `glue` whose boundary is right at `mark.start` (e.g., `else (function(){});`).
            self.len += 1;
            if let Some(gw) = &mut self.glue_watch {
                if gw.start == mark.start {
                    gw.after = Some('(');
                }
            }
            self.push_char(')');
        }
    }
}

/// Whether two characters that met in the output would read as one token, or as the start of a
/// comment, and so need a space between them.
///
/// js_of_ocaml's table (`js_output.ml`): two identifier characters fuse into one identifier, `//`
/// opens a comment, `--` and `++` are operators of their own, and `<!`/`-->` are the HTML comment
/// delimiters that a `<script>` body still honours.
fn need_space(a: char, b: char) -> bool {
    let part_of_ident =
        |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$' || !c.is_ascii();
    if part_of_ident(a) && part_of_ident(b) {
        return true;
    }
    matches!(
        (a, b),
        ('/', '/') | ('-', '-') | ('+', '+') | ('-', '>') | ('<', '!')
    )
}

/// Whether the leftmost token of a printed expression makes it unusable as a statement on its
/// own, which happens for object literals and for function or class expressions.
fn needs_stmt_parens(printed: &str) -> bool {
    printed.starts_with('{')
        || starts_with_word(printed, "function")
        || starts_with_word(printed, "class")
}

/// Whether `text` starts with `word` followed by something that cannot continue it.
fn starts_with_word(text: &str, word: &str) -> bool {
    match text.strip_prefix(word) {
        Some(rest) => !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_' || c == '$'),
        None => false,
    }
}

/// Fixed-capacity stack buffer for formatting finite `f64` literals without heap allocation.
struct StackBuf<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    fn new() -> Self {
        Self {
            bytes: [0; N],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).expect("ASCII numeric formatting")
    }
}

impl<const N: usize> fmt::Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let src = s.as_bytes();
        if self.len + src.len() > N {
            return Err(fmt::Error);
        }
        self.bytes[self.len..self.len + src.len()].copy_from_slice(src);
        self.len += src.len();
        Ok(())
    }
}

fn decimal_i32_len(v: i32) -> i32 {
    let mut n = v.unsigned_abs();
    let mut len = if v < 0 { 2 } else { 1 };
    while n >= 10 {
        n /= 10;
        len += 1;
    }
    len
}

/// Writes a finite, strictly positive `f64` using the shortest exact IEEE-754 round-trip
/// JavaScript numeric literal (plain decimal vs integer-mantissa scientific notation
/// `<digits>e<exp>`).
fn write_positive_finite_number<W: PrintSink>(out: &mut W, abs: f64) {
    let start = out.len();
    let mut exp_buf = StackBuf::<32>::new();
    if write!(exp_buf, "{abs:e}").is_err() {
        let _ = write!(out, "{abs}");
        return;
    }
    let Some((mantissa, exp_str)) = exp_buf.as_str().split_once('e') else {
        out.push_str(exp_buf.as_str());
        return;
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        out.push_str(exp_buf.as_str());
        return;
    };

    // Strip any decimal point from the shortest-round-trip mantissa to obtain the minimal
    // integer significand `digits` and power-of-10 scale `pow10` (`abs == digits * 10^pow10`).
    let mut digits_buf = StackBuf::<32>::new();
    let pow10 = match mantissa.split_once('.') {
        Some((int_part, frac_part)) => {
            let _ = digits_buf.write_str(int_part);
            let _ = digits_buf.write_str(frac_part);
            exp - frac_part.len() as i32
        }
        None => {
            let _ = digits_buf.write_str(mantissa);
            exp
        }
    };
    let digits = digits_buf.as_str();
    let k = digits.len() as i32;

    // Exact byte lengths of plain decimal vs `<digits>e<pow10>`.
    let plain_len = if pow10 >= 0 {
        k + pow10
    } else if -pow10 < k {
        k + 1
    } else {
        2 - pow10
    };
    let sci_len = k + 1 + decimal_i32_len(pow10);

    if pow10 != 0 && sci_len < plain_len {
        out.push_str(digits);
        out.push_char('e');
        let _ = write!(out, "{pow10}");
    } else if pow10 >= 0 {
        out.push_str(digits);
        for _ in 0..pow10 {
            out.push_char('0');
        }
    } else if -pow10 < k {
        let split = (k + pow10) as usize;
        out.push_str(&digits[..split]);
        out.push_char('.');
        out.push_str(&digits[split..]);
    } else {
        out.push_str("0.");
        for _ in 0..(-pow10 - k) {
            out.push_char('0');
        }
        out.push_str(digits);
    }

    if let Some(slice) = out.debug_slice_from(start) {
        debug_assert_eq!(
            slice.parse::<f64>().map(f64::to_bits),
            Ok(abs.to_bits()),
            "formatted f64 `{slice}` must round-trip bit-exactly to {abs:?}",
        );
    }
}

/// Writes a number as a JavaScript literal.
pub(super) fn write_number<W: PrintSink>(out: &mut W, n: f64) {
    if n.is_nan() {
        out.push_str("NaN");
    } else if n.is_infinite() {
        out.push_str(if n > 0.0 { "Infinity" } else { "-Infinity" });
    } else if n == 0.0 {
        out.push_str(if n.is_sign_negative() { "-0" } else { "0" });
    } else {
        if n.is_sign_negative() {
            out.push_char('-');
        }
        write_positive_finite_number(out, n.abs());
    }
}
