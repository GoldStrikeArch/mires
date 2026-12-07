//! JavaScript pretty-printer, compact emitter, and source-map offset resolver.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use rcgjs_object::ident::write_js_string;
use rcgjs_object::item::{ItemKind, JsItem, JsName, Linkage, Zombie};
use rcgjs_object::opts::{EcmaTarget, Opts, StrRepr};

use super::ast::{
    ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, ImportSpecifiers, Loc, Mapping,
    Stmt, SwitchCase, UnOp, PREC_ASSIGN, PREC_CALL, PREC_COND, PREC_UNARY,
};
use super::build::{is_plain_ident, lower_logical_assignment};

/// How much whitespace the printer spends.
///
/// [`Style::Readable`] is the default and the only style anything but `-Cllvm-args=js-minify=on`
/// ever asks for; every rule below is conditional on the style, so readable output is byte for byte
/// what it was before compact printing existed.
///
/// [`Style::Compact`] drops the indentation, the newlines inside a declaration and the spaces that
/// only separate tokens, elides the semicolon before a `}`, drops the braces around a
/// single-statement `if`/`while` body that cannot be an `if` itself, and spells `true`, `false` and
/// `undefined` as `!0`, `!1` and `void 0`. Where two tokens would fuse — `a - -b`, `a + +b`, the
/// `//` of an accidental comment, the `<!` and `-->` of an HTML comment — a space goes back in;
/// `need_space` is the whole of that rule and is checked *after* the second token is written, on
/// the characters that actually met.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Style {
    Readable,
    Compact,
}

/// Configuration for rendering JavaScript AST nodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrintOptions {
    pub style: Style,
    pub target: EcmaTarget,
    pub str_repr: StrRepr,
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self {
            style: Style::Readable,
            target: EcmaTarget::Latest,
            str_repr: StrRepr::Bytes,
        }
    }
}

impl PrintOptions {
    /// Derives printer options from backend/linker [`Opts`].
    pub fn from_opts(opts: &Opts) -> Self {
        Self {
            style: if opts.link.minify.is_enabled() {
                Style::Compact
            } else {
                Style::Readable
            },
            target: opts.link.ecma_target,
            str_repr: opts.link.str_repr,
        }
    }
}

/// Renders a list of top level statements as a JavaScript program.
///
/// Function declarations are spaced out from their neighbours, and a comment that introduces one
/// travels with it: the blank line goes *before* the comment, never between the comment and the
/// declaration it describes. Anything else would read as a comment about the code above it.
pub fn program_to_string(items: &[Stmt]) -> String {
    program_to_string_styled(items, Style::Readable)
}

/// Renders a program in the requested [`Style`].
pub fn program_to_string_styled(items: &[Stmt], style: Style) -> String {
    program_to_string_styled_for_target(items, style, EcmaTarget::Latest)
}

/// Renders a program in the requested style and JavaScript syntax target.
pub fn program_to_string_styled_for_target(
    items: &[Stmt],
    style: Style,
    target: EcmaTarget,
) -> String {
    program_to_string_with_str_repr(items, style, target, StrRepr::Bytes)
}

/// Renders a program in the requested style, JavaScript syntax target, and string representation.
pub fn program_to_string_with_str_repr(
    stmts: &[Stmt],
    style: Style,
    target: EcmaTarget,
    str_repr: StrRepr,
) -> String {
    program_to_string_with_options(
        stmts,
        PrintOptions {
            style,
            target,
            str_repr,
        },
    )
}

/// Renders a program using explicit [`PrintOptions`].
pub fn program_to_string_with_options(stmts: &[Stmt], options: PrintOptions) -> String {
    let mut printer = Printer::new(options);
    print_program(&mut printer, stmts);
    printer.out
}

/// Returns the exact UTF-8 byte length that [`program_to_string_with_options`] would produce,
/// without allocating an output buffer.
pub fn program_printed_len_with_options(stmts: &[Stmt], options: PrintOptions) -> usize {
    let mut printer = Printer::new_counting(options);
    print_program(&mut printer, stmts);
    printer.out.len()
}

/// Returns the exact UTF-8 byte length that [`program_to_string_with_str_repr`] would produce,
/// without allocating an output buffer.
pub fn program_printed_len_with_str_repr(
    stmts: &[Stmt],
    style: Style,
    target: EcmaTarget,
    str_repr: StrRepr,
) -> usize {
    program_printed_len_with_options(
        stmts,
        PrintOptions {
            style,
            target,
            str_repr,
        },
    )
}

/// Returns the exact compact UTF-8 byte length of `stmts` (matching
/// `program_to_string_with_str_repr(stmts, Style::Compact, target, str_repr).len()`), without
/// allocating an output buffer.
pub fn program_compact_len_with_str_repr(
    stmts: &[Stmt],
    target: EcmaTarget,
    str_repr: StrRepr,
) -> usize {
    program_printed_len_with_str_repr(stmts, Style::Compact, target, str_repr)
}

/// Returns the exact compact UTF-8 byte length of a single top-level declaration (matching
/// `program_to_string_with_str_repr(std::slice::from_ref(decl), Style::Compact, target, str_repr).len()`),
/// without cloning `decl` or allocating an output buffer.
pub fn decl_compact_len_with_str_repr(decl: &Stmt, target: EcmaTarget, str_repr: StrRepr) -> usize {
    program_compact_len_with_str_repr(std::slice::from_ref(decl), target, str_repr)
}

/// Renders a program and the source map entries for it.
///
/// `names` maps an emitted JavaScript name to the Rust name it stands for; an entry is what turns
/// a declaration's mapping into a `Gen_Ori_Name` one, which is how a debugger shows `acc` where the
/// output says `acc$1`. `at` is the location in effect before the first [`Stmt::Loc`] marker — the
/// item's own span, so that its header line maps somewhere useful.
///
/// The generated positions come out resolved: the printer records byte offsets as it goes and this
/// converts them to line and UTF-16 column in one pass at the end, which is what keeps the sixty
/// odd `push_str` sites in the printer from having to count anything.
pub fn program_to_string_mapped(
    items: &[Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
) -> (String, Vec<Mapping>) {
    program_to_string_mapped_styled(items, names, at, Style::Readable)
}

/// Renders a program and its source map entries in the requested [`Style`].
///
/// A [`Style::Compact`] program tracks positions exactly like readable output. The minifier moves
/// the map's emitted-name keys with local renames and rebases columns after link-time item renames.
pub fn program_to_string_mapped_styled(
    items: &[Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    style: Style,
) -> (String, Vec<Mapping>) {
    program_to_string_mapped_styled_for_target(items, names, at, style, EcmaTarget::Latest)
}

/// Renders a mapped program in the requested style and JavaScript syntax target.
pub fn program_to_string_mapped_styled_for_target(
    items: &[Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    style: Style,
    target: EcmaTarget,
) -> (String, Vec<Mapping>) {
    render_mapped(
        items,
        names,
        at,
        PrintOptions {
            style,
            target,
            str_repr: StrRepr::Bytes,
        },
    )
}

/// Renders a mapped program in the requested style, JavaScript syntax target, and string
/// representation.
pub fn program_to_string_mapped_with_str_repr(
    stmts: &[Stmt],
    style: Style,
    target: EcmaTarget,
    str_repr: StrRepr,
) -> (String, Vec<Mapping>) {
    render_mapped(
        stmts,
        BTreeMap::new(),
        None,
        PrintOptions {
            style,
            target,
            str_repr,
        },
    )
}

/// Renders a mapped program with explicit source-map names, starting location, style, syntax target,
/// and string representation.
pub fn program_to_string_mapped_for(
    items: &[Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    style: Style,
    target: EcmaTarget,
    str_repr: StrRepr,
) -> (String, Vec<Mapping>) {
    render_mapped(
        items,
        names,
        at,
        PrintOptions {
            style,
            target,
            str_repr,
        },
    )
}

/// Renders a mapped program with explicit [`PrintOptions`].
pub fn program_to_string_mapped_with_options(
    items: &[Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    options: PrintOptions,
) -> (String, Vec<Mapping>) {
    render_mapped(items, names, at, options)
}

/// Renders a mapped program from statement references without cloning the statements.
pub fn program_refs_to_string_mapped_styled_for_target(
    items: &[&Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    style: Style,
    target: EcmaTarget,
) -> (String, Vec<Mapping>) {
    render_mapped(
        items,
        names,
        at,
        PrintOptions {
            style,
            target,
            str_repr: StrRepr::Bytes,
        },
    )
}

/// Renders a mapped program from statement references with explicit style, syntax target, and
/// string representation without cloning the statements.
pub fn program_refs_to_string_mapped_for(
    items: &[&Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    style: Style,
    target: EcmaTarget,
    str_repr: StrRepr,
) -> (String, Vec<Mapping>) {
    render_mapped(
        items,
        names,
        at,
        PrintOptions {
            style,
            target,
            str_repr,
        },
    )
}

/// Renders a mapped program from statement references with explicit [`PrintOptions`].
pub fn program_refs_to_string_mapped_with_options(
    items: &[&Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    options: PrintOptions,
) -> (String, Vec<Mapping>) {
    render_mapped(items, names, at, options)
}

/// Renders one top-level declaration and its source-map entries using `opts`.
///
/// Prepends a `// <debug_path>` header comment when `comments` is true and `kind != ItemKind::Const`.
pub fn render_item_mapped(
    decl: &Stmt,
    kind: ItemKind,
    debug_path: &str,
    loc: Option<Loc>,
    names: &[(String, String)],
    comments: bool,
    opts: &Opts,
) -> (String, Vec<Mapping>) {
    let comments = comments && kind != ItemKind::Const;
    let names: BTreeMap<String, String> = names.iter().cloned().collect();
    let print_opts = PrintOptions::from_opts(opts);
    if comments {
        let header = super::build::comment(debug_path.to_owned());
        program_refs_to_string_mapped_with_options(&[&header, decl], names, loc, print_opts)
    } else {
        program_to_string_mapped_with_options(std::slice::from_ref(decl), names, loc, print_opts)
    }
}

/// Builds a wire [`JsItem`] from a JavaScript [`Stmt`] by printing it in readable form and
/// collecting its free identifiers as outgoing `refs`. Primarily useful in linker tests that
/// serialize synthetic object files.
pub fn js_item_from_stmt(
    name: JsName,
    kind: ItemKind,
    decl: &Stmt,
    zombies: Vec<Zombie>,
    linkage: Linkage,
    debug_path: String,
) -> JsItem {
    let mut refs = BTreeSet::new();
    super::visit::visit_free_idents(decl, &mut |ident| {
        if ident != name.as_str() {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });
    let js = stmt_to_string(decl);
    JsItem::new_raw(name, kind, js, refs, zombies, linkage, debug_path)
}

fn render_mapped<S: Borrow<Stmt>>(
    items: &[S],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    options: PrintOptions,
) -> (String, Vec<Mapping>) {
    let mut printer = Printer::new(options);
    printer.maps = Some(MapState {
        names,
        pending: at,
        current: None,
        named: false,
        raw: Vec::new(),
    });
    print_program(&mut printer, items);
    let state = printer.maps.take().expect("just installed");
    let mappings = resolve_offsets(&printer.out, state.raw);
    (printer.out, mappings)
}

fn print_program<S: Borrow<Stmt>, W: PrintSink>(printer: &mut Printer<W>, items: &[S]) {
    for (i, item) in items.iter().enumerate() {
        let item = item.borrow();
        // Compact output has no blank lines to give, but it does keep one newline per top level
        // declaration. Not for looks: an object file's `//# rcgjs:` footer has to start a line, and
        // a finished program is a concatenation of item texts that must not fuse at the seams.
        if printer.compact() {
            printer.stmt(item);
            if !printer.out.is_empty() && !printer.out.ends_with_newline() {
                printer.out.push_char('\n');
            }
            continue;
        }
        let starts_group = is_decl(item) || introduces_decl(items, i);
        let ends_group = i > 0 && is_decl(items[i - 1].borrow());
        // ... and never inside one: a comment and the declaration it introduces are one unit.
        let inside_group = i > 0 && introduces_decl(items, i - 1);
        if i > 0 && (starts_group || ends_group) && !inside_group {
            printer.out.push_char('\n');
        }
        printer.stmt(item);
    }
}

/// Whether item `i` is a comment (or a run of them) introducing a declaration.
fn introduces_decl<S: Borrow<Stmt>>(items: &[S], i: usize) -> bool {
    if !matches!(items[i].borrow(), Stmt::Comment(_)) {
        return false;
    }
    items[i + 1..]
        .iter()
        .map(Borrow::borrow)
        .find(|item| !matches!(item, Stmt::Comment(_)))
        .is_some_and(is_decl)
}

/// Renders a single statement, including its trailing newline.
pub fn stmt_to_string(stmt: &Stmt) -> String {
    stmt_to_string_styled(stmt, Style::Readable)
}

/// Renders a single statement in the requested [`Style`].
pub fn stmt_to_string_styled(stmt: &Stmt, style: Style) -> String {
    stmt_to_string_styled_for_target(stmt, style, EcmaTarget::Latest)
}

/// Renders a statement in the requested style and JavaScript syntax target.
pub fn stmt_to_string_styled_for_target(stmt: &Stmt, style: Style, target: EcmaTarget) -> String {
    stmt_to_string_with_options(
        stmt,
        PrintOptions {
            style,
            target,
            str_repr: StrRepr::Bytes,
        },
    )
}

/// Renders a single statement using explicit [`PrintOptions`].
pub fn stmt_to_string_with_options(stmt: &Stmt, options: PrintOptions) -> String {
    let mut printer = Printer::new(options);
    printer.stmt(stmt);
    printer.out
}

/// Returns the exact UTF-8 byte length that [`stmt_to_string_with_options`] would produce,
/// without allocating an output buffer.
pub fn stmt_printed_len_with_options(stmt: &Stmt, options: PrintOptions) -> usize {
    let mut printer = Printer::new_counting(options);
    printer.stmt(stmt);
    printer.out.len()
}

/// Renders a single expression.
pub fn expr_to_string(expr: &Expr) -> String {
    expr_to_string_styled(expr, Style::Readable)
}

/// Renders a single expression in the requested [`Style`].
pub fn expr_to_string_styled(expr: &Expr, style: Style) -> String {
    expr_to_string_styled_for_target(expr, style, EcmaTarget::Latest)
}

/// Renders an expression in the requested style and JavaScript syntax target.
pub fn expr_to_string_styled_for_target(expr: &Expr, style: Style, target: EcmaTarget) -> String {
    let mut printer = Printer::new(PrintOptions {
        style,
        target,
        str_repr: StrRepr::Bytes,
    });
    printer.expr(expr, 0);
    printer.out
}

/// Whether a statement is a top level declaration, which [`print_program`] spaces out.
fn is_decl(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::FunctionDecl { .. } | Stmt::Import { .. })
}

/// The source map half of the printer's state. Absent unless a map was asked for.
struct MapState {
    /// Emitted JavaScript name to the Rust name behind it. See [`program_to_string_mapped`].
    names: BTreeMap<String, String>,
    /// The location the next statement will be mapped to, set by a [`Stmt::Loc`] marker.
    pending: Option<Loc>,
    /// The location in effect, so that a run of statements from one line emits one mapping.
    current: Option<Loc>,
    /// Whether the last mapping carried a name. A named mapping must not bleed onto the text after
    /// the identifier — Chrome reads the name of whatever mapping covers a variable — so the next
    /// mapping is emitted even when the location did not change (js_of_ocaml does the same).
    named: bool,
    /// Mappings by *byte offset* into `out`, resolved to line and column once printing is done.
    raw: Vec<(usize, Loc, Option<String>)>,
}

/// Output sink for [`Printer`], specialized for either building a [`String`] or counting exact
/// UTF-8 byte lengths with zero heap allocations via [`CountingSink`].
trait PrintSink: fmt::Write {
    type GlueMark;
    type ParensMark;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn push_str(&mut self, s: &str);
    fn push_char(&mut self, c: char);
    fn push_js_string(&mut self, s: &str, str_repr: StrRepr);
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
    fn push_js_string(&mut self, s: &str, str_repr: StrRepr) {
        write_js_string(self, s, str_repr);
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
struct CountingGlueMark {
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
struct CountingParensMark {
    start: usize,
    prev: Option<StmtParensState>,
}

/// Zero-allocation [`PrintSink`] that tracks only exact UTF-8 byte count, the trailing character
/// needed for token-separation and trailing-semicolon checks, and O(1) streaming boundary watches.
#[derive(Default)]
struct CountingSink {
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
    fn push_js_string(&mut self, s: &str, str_repr: StrRepr) {
        self.push_char('"');
        let bytes = str_repr == StrRepr::Bytes;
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
                        || (bytes && (0x80..0x100).contains(&(c as u32))) =>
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

/// The rendering state: an output sink and the current indentation depth.
struct Printer<W: PrintSink = String> {
    out: W,
    indent: usize,
    maps: Option<MapState>,
    style: Style,
    target: EcmaTarget,
    str_repr: StrRepr,
}

impl Printer<String> {
    fn new(options: PrintOptions) -> Self {
        Printer {
            out: String::new(),
            indent: 0,
            maps: None,
            style: options.style,
            target: options.target,
            str_repr: options.str_repr,
        }
    }
}

impl Printer<CountingSink> {
    fn new_counting(options: PrintOptions) -> Self {
        Printer {
            out: CountingSink::default(),
            indent: 0,
            maps: None,
            style: options.style,
            target: options.target,
            str_repr: options.str_repr,
        }
    }
}

impl<W: PrintSink> Printer<W> {
    fn compact(&self) -> bool {
        self.style == Style::Compact
    }

    /// Writes `text`, and the space after it that only readable output wants.
    ///
    /// The space is what separates a keyword from what follows it (`return x`, `case 1`); in
    /// compact output [`Printer::end_glue`] puts one back only where the two tokens would fuse.
    fn spaced(&mut self, text: &str) {
        self.out.push_str(text);
        if !self.compact() {
            self.out.push_char(' ');
        }
    }

    /// Writes `text`, surrounded by the spaces that only readable output wants.
    fn spaced_around(&mut self, text: &str) {
        if self.compact() {
            self.out.push_str(text);
        } else {
            self.out.push_char(' ');
            self.out.push_str(text);
            self.out.push_char(' ');
        }
    }

    /// Marks the boundary between two tokens that may require a separating space once the second
    /// token is written.
    fn begin_glue(&mut self) -> W::GlueMark {
        self.out.begin_glue()
    }

    /// Separates two tokens that met at `mark` and must not fuse.
    ///
    /// Called *after* the second one is written, so the characters compared are the ones that
    /// actually ended up next to each other — the second token's first character is not knowable
    /// from its AST node (`-1`, `(a + b)`, `!0` all start differently). A no-op in readable output,
    /// where the space is already there.
    fn end_glue(&mut self, mark: W::GlueMark) {
        self.out.end_glue(mark);
    }

    /// A newline, unless the style has none.
    fn newline(&mut self) {
        if !self.compact() {
            self.out.push_char('\n');
        }
    }

    /// The `;` and the newline that end a statement.
    fn end_stmt(&mut self) {
        self.out.push_char(';');
        self.newline();
    }

    /// Drops the `;` a compact block's last statement left behind: `{a=1;}` is `{a=1}`.
    ///
    /// Only ever called immediately before a `}`, where the grammar inserts the semicolon back.
    fn drop_final_semi(&mut self) {
        if self.compact() {
            self.out.pop_if_semi();
        }
    }

    /// The precedence an expression is printed at, which the style can change.
    ///
    /// `true` is a primary expression but `!0` is a unary one, so `x.f` over a boolean has to gain
    /// the parentheses it did not need. Nothing in this backend writes that, and the printer is
    /// still the wrong place to be lucky.
    fn prec_of(&self, expr: &Expr) -> u8 {
        if self.compact() && matches!(expr, Expr::Bool(_) | Expr::Undefined) {
            return PREC_UNARY;
        }
        expr.prec()
    }

    /// Opens a mapping for the statement about to be printed at the current offset.
    ///
    /// A marker that repeats the location already in effect emits nothing: a run of statements
    /// lowered from one Rust line is one stepping stop, not one per statement.
    fn map_stmt(&mut self) {
        let offset = self.out.len();
        let Some(state) = &mut self.maps else { return };
        let Some(loc) = state.pending.take() else {
            return;
        };
        if state.current.as_ref() == Some(&loc) && !state.named {
            return;
        }
        state.raw.push((offset, loc.clone(), None));
        state.current = Some(loc);
        state.named = false;
    }

    /// Writes a declared name, mapping it to the Rust name it stands for when one is known.
    fn declared_name(&mut self, name: &str) {
        let offset = self.out.len();
        self.out.push_str(name);
        let after = self.out.len();
        self.name_mapping(name, offset, after);
    }

    /// Records a mapping naming `name` over the output range `offset..after`.
    ///
    /// A debugger reads the name off whatever mapping covers the identifier, so the range is
    /// closed with a nameless mapping — otherwise the name would go on describing the initializer,
    /// or the parameter list, that follows it.
    fn name_mapping(&mut self, name: &str, offset: usize, after: usize) {
        let Some(state) = &mut self.maps else { return };
        let (Some(loc), Some(original)) = (state.current.clone(), state.names.get(name)) else {
            return;
        };
        state
            .raw
            .push((offset, loc.clone(), Some(original.clone())));
        state.raw.push((after, loc, None));
        state.named = false;
    }

    fn write_indent(&mut self) {
        if self.compact() {
            return;
        }
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
    }

    /// Writes an expression, parenthesizing it when it binds looser than `min_prec`.
    fn expr(&mut self, expr: &Expr, min_prec: u8) {
        let parens = self.prec_of(expr) < min_prec;
        if parens {
            self.out.push_char('(');
        }
        self.expr_bare(expr);
        if parens {
            self.out.push_char(')');
        }
    }

    fn expr_bare(&mut self, expr: &Expr) {
        match expr {
            Expr::Num(n) => write_number(&mut self.out, *n),
            Expr::RawNum(s) => self.out.push_str(s),
            Expr::BigInt(digits) => self.bigint_expr(digits),
            Expr::Str(s) => self.out.push_js_string(s, self.str_repr),
            // `!0`/`!1` are the shortest spellings of the booleans, and `void 0` of `undefined`,
            // which is also how this backend spells unit and every zero sized type.
            Expr::Bool(b) => self.out.push_str(match (self.compact(), b) {
                (false, true) => "true",
                (false, false) => "false",
                (true, true) => "!0",
                (true, false) => "!1",
            }),
            Expr::Undefined => self.out.push_str(if self.compact() {
                "void 0"
            } else {
                "undefined"
            }),
            Expr::Null => self.out.push_str("null"),
            Expr::Ident(name) => self.out.push_str(name),
            Expr::Member(obj, name) => self.member_expr(obj, name),
            Expr::Index(obj, index) => {
                self.object_of_access(obj);
                self.out.push_char('[');
                self.expr(index, 0);
                self.out.push_char(']');
            }
            Expr::Call(callee, args) => {
                self.object_of_access(callee);
                self.args(args);
            }
            Expr::New(callee, args) => self.new_expr(callee, args),
            Expr::Unary(op, operand) => self.unary_expr(*op, operand),
            Expr::Binary(op, lhs, rhs) => self.binary_expr(*op, lhs, rhs),
            Expr::Assign(target, value) => {
                self.assign_target(target);
                self.spaced_around("=");
                self.expr(value, PREC_ASSIGN);
            }
            Expr::CompoundAssign(op, target, value) => {
                self.compound_assign_expr(*op, target, value);
            }
            Expr::Cond(test, consequent, alternate) => {
                self.expr(test, PREC_COND + 1);
                self.spaced_around("?");
                self.expr(consequent, PREC_ASSIGN);
                self.spaced_around(":");
                self.expr(alternate, PREC_ASSIGN);
            }
            Expr::Object(entries) => self.object_expr(entries),
            Expr::Array(items) => self.array_expr(items),
            Expr::Arrow(params, body) => self.arrow_expr(params, body),
            Expr::Seq(items) => self.seq_expr(items),
            Expr::Raw(text) => self.out.push_str(text),
        }
    }

    fn bigint_expr(&mut self, digits: &str) {
        if self.target == EcmaTarget::Es2018 {
            self.out.push_str("BigInt(");
            self.out.push_js_string(digits, self.str_repr);
            self.out.push_char(')');
        } else {
            self.out.push_str(digits);
            self.out.push_char('n');
        }
    }

    fn member_expr(&mut self, obj: &Expr, name: &str) {
        self.object_of_access(obj);
        if is_plain_ident(name) {
            self.out.push_char('.');
            self.out.push_str(name);
        } else {
            self.out.push_char('[');
            self.out.push_js_string(name, self.str_repr);
            self.out.push_char(']');
        }
    }

    fn assign_target(&mut self, target: &AssignTarget) {
        match target {
            AssignTarget::Ident(name) => self.out.push_str(name),
            AssignTarget::Member(obj, name) => self.member_expr(obj, name),
            AssignTarget::Index(obj, index) => {
                self.object_of_access(obj);
                self.out.push_char('[');
                self.expr(index, 0);
                self.out.push_char(']');
            }
        }
    }

    fn arg_or_elem(&mut self, item: &ArgOrElem) {
        match item {
            ArgOrElem::Value(expr) => self.expr(expr, PREC_ASSIGN),
            ArgOrElem::Spread(inner) => {
                self.out.push_str("...");
                self.expr(inner, PREC_ASSIGN);
            }
        }
    }

    fn new_expr(&mut self, callee: &Expr, args: &[ArgOrElem]) {
        self.spaced("new");
        let mark = self.begin_glue();
        if callee.head_is_call() {
            self.out.push_char('(');
            self.expr_bare(callee);
            self.out.push_char(')');
        } else {
            self.object_of_access(callee);
        }
        self.end_glue(mark);
        self.args(args);
    }

    fn unary_expr(&mut self, op: UnOp, operand: &Expr) {
        let symbol = op.symbol();
        if self.compact() {
            self.out.push_str(symbol.trim_end());
        } else {
            self.out.push_str(symbol);
        }
        let mark = self.begin_glue();
        self.expr(operand, PREC_UNARY);
        // `- -x` and `+ +x` need the space, otherwise they read as `--` and `++`; so does
        // `typeof x`, once the word operator has lost its trailing space.
        self.end_glue(mark);
    }

    fn binary_expr(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr) {
        let prec = op.prec();
        self.expr(lhs, prec);
        self.spaced_around(op.symbol());
        let mark = self.begin_glue();
        self.expr(rhs, prec + 1);
        self.end_glue(mark);
    }

    fn compound_assign_expr(&mut self, op: CompoundOp, target: &AssignTarget, value: &Expr) {
        if self.target == EcmaTarget::Es2018 && matches!(op, CompoundOp::And | CompoundOp::Or) {
            let lowered = lower_logical_assignment(op.to_bin_op(), target, value);
            self.expr_bare(&lowered);
            return;
        }
        self.assign_target(target);
        if !self.compact() {
            self.out.push_char(' ');
        }
        self.out.push_str(op.symbol());
        self.spaced("=");
        let mark = self.begin_glue();
        self.expr(value, PREC_ASSIGN);
        self.end_glue(mark);
    }

    fn object_expr(&mut self, entries: &[(String, Expr)]) {
        if entries.is_empty() {
            self.out.push_str("{}");
            return;
        }
        self.out.push_char('{');
        if !self.compact() {
            self.out.push_char(' ');
        }
        for (i, (key, value)) in entries.iter().enumerate() {
            if i > 0 {
                self.separator();
            }
            if key == "__proto__" {
                // Bare `__proto__:` or quoted `"__proto__":` in an object literal sets
                // `[[Prototype]]` in JS instead of defining an own data property; computed
                // property syntax creates a normal own property in ES2015+.
                self.out.push_str("[\"__proto__\"]");
            } else if is_plain_ident(key) {
                self.out.push_str(key);
            } else {
                self.out.push_js_string(key, self.str_repr);
            }
            self.spaced(":");
            self.expr(value, PREC_ASSIGN);
        }
        if !self.compact() {
            self.out.push_char(' ');
        }
        self.out.push_char('}');
    }

    fn array_expr(&mut self, items: &[ArgOrElem]) {
        self.out.push_char('[');
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.separator();
            }
            self.arg_or_elem(item);
        }
        self.out.push_char(']');
    }

    fn arrow_expr(&mut self, params: &[String], body: &ArrowBody) {
        // `a => ..` rather than `(a) => ..`. Only for exactly one parameter, which is the only
        // shape the grammar allows bare — and the only shape this AST can build, having no
        // destructuring and no defaults.
        match (self.compact(), params) {
            (true, [only]) => self.out.push_str(only),
            _ => self.params(params),
        }
        match body {
            // An object literal body would read as a block, so it needs parens.
            ArrowBody::Expr(value) if matches!(**value, Expr::Object(_)) => {
                self.spaced_around("=>");
                self.out.push_char('(');
                self.expr_bare(value);
                self.out.push_char(')');
            }
            ArrowBody::Expr(value) => {
                self.spaced_around("=>");
                self.expr(value, PREC_ASSIGN);
            }
            // A block writes its own leading space, so the arrow must not write one too.
            ArrowBody::Block(stmts) => {
                self.out.push_str(if self.compact() { "=>" } else { " =>" });
                self.body(stmts);
            }
        }
    }

    fn seq_expr(&mut self, items: &[Expr]) {
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.separator();
            }
            self.expr(item, PREC_ASSIGN);
        }
    }

    /// Writes the object of a member access, an index or a call. A number literal always gets
    /// parentheses so that `1 .toString()` never comes out as `1.toString()`.
    fn object_of_access(&mut self, obj: &Expr) {
        if matches!(obj, Expr::Num(_) | Expr::RawNum(_) | Expr::BigInt(_)) {
            self.out.push_char('(');
            self.expr_bare(obj);
            self.out.push_char(')');
        } else {
            self.expr(obj, PREC_CALL);
        }
    }

    /// The `, ` between list elements, without the space in compact output.
    fn separator(&mut self) {
        self.spaced(",");
    }

    fn args(&mut self, args: &[ArgOrElem]) {
        self.out.push_char('(');
        for (i, arg) in args.iter().enumerate() {
            if i > 0 {
                self.separator();
            }
            self.arg_or_elem(arg);
        }
        self.out.push_char(')');
    }

    fn params(&mut self, params: &[String]) {
        self.out.push_char('(');
        for (i, param) in params.iter().enumerate() {
            if i > 0 {
                self.separator();
            }
            self.out.push_str(param);
        }
        self.out.push_char(')');
    }

    /// Writes ` { .. }` for a statement body, leaving the cursor after the closing brace.
    fn body(&mut self, stmts: &[Stmt]) {
        if stmts.is_empty() {
            self.out.push_str(if self.compact() { "{}" } else { " {}" });
            return;
        }
        self.out.push_str(if self.compact() { "{" } else { " {\n" });
        self.indent += 1;
        for stmt in stmts {
            self.stmt(stmt);
        }
        self.indent -= 1;
        self.drop_final_semi();
        self.write_indent();
        self.out.push_char('}');
    }

    /// Writes the body of an `if`, a `while` or a `for (;;)`, dropping the braces when compact
    /// output can.
    ///
    /// Only a body that is exactly one statement of a *terminal* kind loses its braces: an
    /// expression, a `return`, a `break`, a `continue` or a `throw`. None of those can contain an
    /// `if`, which is what makes the rule immune to the dangling-else problem — `if (a) if (b) x;
    /// else y;` binds the `else` to the inner `if`, so the braces of an outer `then` branch are
    /// load bearing whenever that branch could hold one. Declarations are excluded too: a `let` is
    /// not a statement the grammar allows there at all.
    fn branch_body(&mut self, stmts: &[Stmt]) {
        if self.compact() {
            if let [only] = stmts {
                if is_terminal_stmt(only) {
                    self.stmt(only);
                    return;
                }
            }
        }
        self.body(stmts);
    }

    /// Writes a statement on its own line, including the indentation and the newline.
    ///
    /// A [`Stmt::Loc`] marker writes nothing at all, indentation included: it only arms the
    /// mapping the next statement opens.
    fn stmt(&mut self, stmt: &Stmt) {
        if let Stmt::Loc(loc) = stmt {
            if let Some(state) = &mut self.maps {
                state.pending = Some(loc.clone());
            }
            return;
        }
        // A comment has no compact spelling: it would need the newline that compact output does
        // not have, and it says nothing to a reader who is not reading this anyway.
        if self.compact() && matches!(stmt, Stmt::Comment(_)) {
            return;
        }
        self.write_indent();
        self.map_stmt();
        self.stmt_bare(stmt);
    }

    /// Writes a statement assuming the indentation is already there. Always ends with a
    /// newline.
    fn stmt_bare(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ExprStmt(expr) => self.expr_stmt_bare(expr),
            Stmt::Let(name, init) => {
                self.declaration("let", std::iter::once((name.as_str(), init.as_ref())));
            }
            Stmt::Lets(decls) => {
                self.declaration(
                    "let",
                    decls
                        .iter()
                        .map(|(name, init)| (name.as_str(), init.as_ref())),
                );
            }
            Stmt::Const(name, init) => {
                self.declaration("const", std::iter::once((name.as_str(), Some(init))));
            }
            Stmt::Return(value) => self.return_stmt(value.as_ref()),
            Stmt::If(test, then, els) => {
                self.if_chain(test, then, els.as_deref());
                self.newline();
            }
            Stmt::Switch(disc, cases) => self.switch_stmt(disc, cases),
            Stmt::Labeled(label, inner) => {
                self.out.push_str(label);
                self.spaced(":");
                self.stmt_bare(inner);
            }
            Stmt::LoopForever(body) => {
                self.out.push_str(if self.compact() {
                    "for(;;)"
                } else {
                    "for (;;)"
                });
                self.branch_body(body);
                self.newline();
            }
            Stmt::While(test, body) => {
                self.spaced("while");
                self.out.push_char('(');
                self.expr(test, 0);
                self.out.push_char(')');
                self.branch_body(body);
                self.newline();
            }
            Stmt::Continue(label) => self.jump_stmt("continue", label.as_deref()),
            Stmt::Break(label) => self.jump_stmt("break", label.as_deref()),
            Stmt::Throw(value) => self.throw_stmt(value),
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => self.try_catch_stmt(body, binding, handler),
            Stmt::FunctionDecl { name, params, body } => {
                self.function_decl_stmt(name, params, body)
            }
            Stmt::Import { specifiers, source } => self.import_stmt(specifiers, source),
            Stmt::Block(stmts) => self.block_stmt(stmts),
            Stmt::Comment(text) => self.comment_stmt(text),
            Stmt::Raw(text) => self.raw_stmt(text),
            // Handled by `stmt`, which never reaches here with one.
            Stmt::Loc(_) => {}
        }
    }

    fn expr_stmt_bare(&mut self, expr: &Expr) {
        let mark = self.out.begin_stmt_parens();
        self.expr(expr, 0);
        self.out.end_stmt_parens(mark);
        self.end_stmt();
    }

    fn return_stmt(&mut self, value: Option<&Expr>) {
        self.out.push_str("return");
        if let Some(value) = value {
            if !self.compact() {
                self.out.push_char(' ');
            }
            let mark = self.begin_glue();
            self.expr(value, 0);
            self.end_glue(mark);
        }
        self.end_stmt();
    }

    fn switch_stmt(&mut self, disc: &Expr, cases: &[SwitchCase]) {
        self.spaced("switch");
        self.out.push_char('(');
        self.expr(disc, 0);
        self.out.push_char(')');
        self.out.push_str(if self.compact() { "{" } else { " {\n" });
        self.indent += 1;
        for case in cases {
            match case {
                SwitchCase::Default { body } => {
                    self.write_indent();
                    self.out.push_str("default:");
                    self.newline();
                    self.indent += 1;
                    for stmt in body {
                        self.stmt(stmt);
                    }
                    self.indent -= 1;
                }
                SwitchCase::Cases { first, rest, body } => {
                    for test in std::iter::once(first).chain(rest.iter()) {
                        self.write_indent();
                        self.spaced("case");
                        let mark = self.begin_glue();
                        self.expr(test, PREC_ASSIGN);
                        self.end_glue(mark);
                        self.out.push_char(':');
                        self.newline();
                    }
                    self.indent += 1;
                    for stmt in body {
                        self.stmt(stmt);
                    }
                    self.indent -= 1;
                }
            }
        }
        self.indent -= 1;
        self.drop_final_semi();
        self.write_indent();
        self.out.push_char('}');
        self.newline();
    }

    fn jump_stmt(&mut self, keyword: &str, label: Option<&str>) {
        self.out.push_str(keyword);
        if let Some(label) = label {
            self.out.push_char(' ');
            self.out.push_str(label);
        }
        self.end_stmt();
    }

    fn throw_stmt(&mut self, value: &Expr) {
        self.out.push_str("throw");
        if !self.compact() {
            self.out.push_char(' ');
        }
        let mark = self.begin_glue();
        self.expr(value, 0);
        self.end_glue(mark);
        self.end_stmt();
    }

    fn try_catch_stmt(&mut self, body: &[Stmt], binding: &str, handler: &[Stmt]) {
        self.out.push_str("try");
        self.body(body);
        self.out
            .push_str(if self.compact() { "catch(" } else { " catch (" });
        let start = self.out.len();
        self.out.push_str(binding);
        self.name_mapping(binding, start, self.out.len());
        self.out.push_char(')');
        self.body(handler);
        self.newline();
    }

    fn function_decl_stmt(&mut self, name: &str, params: &[String], body: &[Stmt]) {
        // The space is not optional: a declaration always names the function.
        self.out.push_str("function ");
        let start = self.out.len();
        self.out.push_str(name);
        let paren = self.out.len();
        self.params(params);
        // Chrome takes a bound name from the mapping at the identifier and a *function's*
        // stack name from the one at its opening parenthesis, so the named range covers
        // both and stops before the parameters, which have names of their own.
        self.name_mapping(name, start, paren + 1);
        self.body(body);
        self.newline();
    }

    fn import_stmt(&mut self, specifiers: &ImportSpecifiers, source: &str) {
        // The keyword is followed by `*` or `{`, neither of which can fuse with it, so the
        // space after it is the compact printer's to drop. The one before `from` is not:
        // `as ns from` and `}from` are the tightest either form gets.
        self.out.push_str("import");
        match specifiers {
            ImportSpecifiers::Namespace(name) => {
                if !self.compact() {
                    self.out.push_char(' ');
                }
                self.out.push_char('*');
                if !self.compact() {
                    self.out.push_char(' ');
                }
                self.out.push_str("as ");
                self.out.push_str(name);
                self.out.push_char(' ');
            }
            ImportSpecifiers::Named(names) => {
                if !self.compact() {
                    self.out.push_char(' ');
                }
                self.out.push_char('{');
                for (i, (exported, local)) in names.iter().enumerate() {
                    if i > 0 {
                        self.out.push_char(',');
                    }
                    if !self.compact() {
                        self.out.push_char(' ');
                    }
                    self.out.push_str(exported);
                    if exported != local {
                        self.out.push_str(" as ");
                        self.out.push_str(local);
                    }
                }
                self.out.push_str(if self.compact() { "}" } else { " } " });
            }
        }
        self.out.push_str("from");
        if !self.compact() {
            self.out.push_char(' ');
        }
        self.out.push_js_string(source, self.str_repr);
        self.end_stmt();
    }

    fn block_stmt(&mut self, stmts: &[Stmt]) {
        if stmts.is_empty() {
            self.out.push_str("{}");
            self.newline();
            return;
        }
        self.out.push_char('{');
        self.newline();
        self.indent += 1;
        for stmt in stmts {
            self.stmt(stmt);
        }
        self.indent -= 1;
        self.drop_final_semi();
        self.write_indent();
        self.out.push_char('}');
        self.newline();
    }

    fn comment_stmt(&mut self, text: &str) {
        self.out.push_str("// ");
        for ch in text.chars() {
            self.out
                .push_char(if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                    ' '
                } else {
                    ch
                });
        }
        self.out.push_char('\n');
    }

    fn raw_stmt(&mut self, text: &str) {
        for (i, line) in text.lines().enumerate() {
            if i > 0 {
                self.write_indent();
            }
            self.out.push_str(line);
            self.out.push_char('\n');
        }
    }

    fn declaration<'a>(
        &mut self,
        keyword: &str,
        decls: impl IntoIterator<Item = (&'a str, Option<&'a Expr>)>,
    ) {
        self.out.push_str(keyword);
        self.out.push_char(' ');
        for (i, (name, init)) in decls.into_iter().enumerate() {
            if i > 0 {
                self.separator();
            }
            self.declared_name(name);
            if let Some(init) = init {
                self.spaced_around("=");
                self.expr(init, PREC_ASSIGN);
            }
        }
        self.end_stmt();
    }

    /// Writes an `if` with its `else if` chain, without the trailing newline.
    ///
    /// The `then` branch keeps its braces whenever there is an `else`: a braceless branch of the
    /// one statement kind that could hold an `if` is what the dangling-else problem is made of, and
    /// [`Printer::branch_body`] refuses those anyway — this is the second lock on the same door.
    fn if_chain(&mut self, test: &Expr, then: &[Stmt], els: Option<&[Stmt]>) {
        self.spaced("if");
        self.out.push_char('(');
        self.expr(test, 0);
        self.out.push_char(')');
        match els {
            None => self.branch_body(then),
            Some(_) => self.body(then),
        }
        match els.map(single_if) {
            None => {}
            Some(Some(SingleIf {
                markers,
                test,
                then,
                els,
            })) => {
                self.spaced_around("else");
                if self.compact() {
                    self.out.push_char(' ');
                }
                // The markers print nothing; running them here is what puts the `if` they
                // describe on the mapping it deserves instead of breaking the chain in two.
                for marker in markers {
                    self.stmt(marker);
                }
                self.map_stmt();
                self.if_chain(test, then, els);
            }
            Some(None) => {
                if !self.compact() {
                    self.out.push_char(' ');
                }
                self.out.push_str("else");
                let mark = self.begin_glue();
                self.branch_body(els.unwrap_or_default());
                self.end_glue(mark);
            }
        }
    }
}

/// Whether a statement can stand as an unbraced `if`/`while` body in compact output.
///
/// Nothing here can contain an `if`, so nothing here can catch an `else` that was meant for an
/// enclosing one, and nothing here is a declaration, which the grammar does not allow in that
/// position at all.
fn is_terminal_stmt(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::ExprStmt(_) | Stmt::Return(_) | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Throw(_)
    )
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

/// The parts of an `else` branch that is a single `if`, markers aside.
struct SingleIf<'a> {
    markers: &'a [Stmt],
    test: &'a Expr,
    then: &'a [Stmt],
    els: Option<&'a [Stmt]>,
}

/// A [`Stmt::Loc`] prints nothing, so a branch of markers and one `if` is still an `else if`
/// chain. Reading it as one is what keeps `-Cllvm-args=js-source-map=on` from changing the
/// JavaScript it is supposed to only describe.
fn single_if(stmts: &[Stmt]) -> Option<SingleIf<'_>> {
    let (last, markers) = stmts.split_last()?;
    if !markers.iter().all(|stmt| matches!(stmt, Stmt::Loc(_))) {
        return None;
    }
    match last {
        Stmt::If(test, then, els) => Some(SingleIf {
            markers,
            test,
            then,
            els: els.as_deref(),
        }),
        _ => None,
    }
}

/// Turns the byte offsets the printer recorded into generated line and column positions.
///
/// The offsets only ever increase, so one walk over the text serves all of them. Columns count
/// UTF-16 code units — a non-ASCII character in a string literal is one unit, an astral one is two
/// — because that is the unit the source map format and the browser's view of the file agree on.
fn resolve_offsets(out: &str, raw: Vec<(usize, Loc, Option<String>)>) -> Vec<Mapping> {
    let mut mappings = Vec::with_capacity(raw.len());
    let mut cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    for (offset, loc, name) in raw {
        let offset = offset.min(out.len());
        while cursor < offset {
            // The text is UTF-8 and every offset the printer records is a character boundary, so
            // stepping by character is safe and the width in UTF-16 units is the character's.
            let ch = out[cursor..]
                .chars()
                .next()
                .expect("offset is a character boundary");
            cursor += ch.len_utf8();
            if ch == '\n' {
                line += 1;
                col = 0;
            } else {
                col += ch.len_utf16() as u32;
            }
        }
        mappings.push(Mapping {
            gen_line: line,
            gen_col: col,
            loc,
            name,
        });
    }
    mappings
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
fn write_number<W: PrintSink>(out: &mut W, n: f64) {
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

#[cfg(test)]
mod str_repr_tests {
    use super::*;
    use crate::jsast;

    #[test]
    fn write_number_uses_shortest_exact_scientific_notation() {
        let fmt_num = |n: f64| {
            let mut s = String::new();
            write_number(&mut s, n);
            s
        };

        assert_eq!(fmt_num(0.0), "0");
        assert_eq!(fmt_num(-0.0), "-0");
        assert_eq!(fmt_num(f64::NAN), "NaN");
        assert_eq!(fmt_num(f64::INFINITY), "Infinity");
        assert_eq!(fmt_num(f64::NEG_INFINITY), "-Infinity");

        // Plain forms win or tie when scientific notation is not strictly shorter.
        assert_eq!(fmt_num(1.0), "1");
        assert_eq!(fmt_num(42.0), "42");
        assert_eq!(fmt_num(100.0), "100");
        assert_eq!(fmt_num(0.5), "0.5");
        assert_eq!(fmt_num(0.01), "0.01");
        assert_eq!(fmt_num(0.1 + 0.2), "0.30000000000000004");

        // Strictly shorter scientific notation for trailing/leading zero runs.
        assert_eq!(fmt_num(1_000.0), "1e3");
        assert_eq!(fmt_num(10_000.0), "1e4");
        assert_eq!(fmt_num(1_000_000.0), "1e6");
        assert_eq!(fmt_num(1_230_000.0), "123e4");
        assert_eq!(fmt_num(1e21), "1e21");
        assert_eq!(fmt_num(1e308), "1e308");
        assert_eq!(fmt_num(-1e100), "-1e100");
        assert_eq!(fmt_num(0.001), "1e-3");
        assert_eq!(fmt_num(0.0001), "1e-4");
        assert_eq!(fmt_num(1.5e-5), "15e-6");
        assert_eq!(fmt_num(f64::from_bits(1)), "5e-324");
        assert_eq!(fmt_num(f64::MAX), "17976931348623157e292");
        assert_eq!(fmt_num(f64::MIN_POSITIVE), "22250738585072014e-324");

        // Exact IEEE-754 bit-for-bit round-trip across every decimal power of 10 and edge floats.
        for exp in -324..=308 {
            let v: f64 = format!("1e{exp}").parse().unwrap();
            for x in [v, -v] {
                let s = fmt_num(x);
                assert_eq!(
                    s.parse::<f64>().unwrap().to_bits(),
                    x.to_bits(),
                    "round-trip mismatch for 1e{exp}: `{s}`"
                );
                assert!(
                    s.len() <= format!("{x}").len(),
                    "expected `{s}` to be no longer than Display for 1e{exp}"
                );
            }
        }
        for bits in [
            0u64,
            1,
            2,
            0x000f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            0x3fe0_0000_0000_0000,
            0x3ff0_0000_0000_0001,
            0x433f_ffff_ffff_ffff,
            0x7fef_ffff_ffff_ffff,
        ] {
            for sign in [0u64, 1u64 << 63] {
                let x = f64::from_bits(bits | sign);
                let s = fmt_num(x);
                assert_eq!(
                    s.parse::<f64>().unwrap().to_bits(),
                    x.to_bits(),
                    "round-trip mismatch for bits {:#018x}: `{s}`",
                    bits | sign
                );
            }
        }
    }

    #[test]
    fn explicit_str_repr_controls_latin1_escaping() {
        let stmts = [jsast::let_("s", jsast::string("caf\u{e9} \u{1f600}"))];
        assert_eq!(
            program_to_string_with_str_repr(
                &stmts,
                Style::Readable,
                EcmaTarget::Latest,
                StrRepr::Bytes,
            ),
            "let s = \"caf\\xe9 \u{1f600}\";\n"
        );
        assert_eq!(
            program_to_string_with_str_repr(
                &stmts,
                Style::Readable,
                EcmaTarget::Latest,
                StrRepr::Utf16,
            ),
            "let s = \"caf\u{e9} \u{1f600}\";\n"
        );

        let (mapped_bytes, _) = program_to_string_mapped_with_str_repr(
            &stmts,
            Style::Compact,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
        );
        assert_eq!(mapped_bytes, "let s=\"caf\\xe9 \u{1f600}\";\n");

        let (mapped_utf16, _) = program_to_string_mapped_with_str_repr(
            &stmts,
            Style::Compact,
            EcmaTarget::Es2018,
            StrRepr::Utf16,
        );
        assert_eq!(mapped_utf16, "let s=\"caf\u{e9} \u{1f600}\";\n");
    }

    #[test]
    fn counting_sink_matches_string_printer_across_tricky_edge_cases() {
        let assert_exact_all_modes = |stmts: &[Stmt]| {
            for style in [Style::Readable, Style::Compact] {
                for target in [EcmaTarget::Es2018, EcmaTarget::Latest] {
                    for str_repr in [StrRepr::Bytes, StrRepr::Utf16] {
                        let opts = PrintOptions {
                            style,
                            target,
                            str_repr,
                        };
                        let printed = program_to_string_with_options(stmts, opts);
                        let counted = program_printed_len_with_options(stmts, opts);
                        assert_eq!(
                            counted,
                            printed.len(),
                            "program len mismatch for {opts:?}:\n{printed}"
                        );
                        if style == Style::Compact {
                            assert_eq!(
                                program_compact_len_with_str_repr(stmts, target, str_repr),
                                printed.len(),
                                "program_compact_len mismatch for {opts:?}"
                            );
                        }
                        for stmt in stmts {
                            let s_printed = stmt_to_string_with_options(stmt, opts);
                            let s_counted = stmt_printed_len_with_options(stmt, opts);
                            assert_eq!(
                                s_counted,
                                s_printed.len(),
                                "stmt len mismatch for {opts:?}:\n{s_printed}"
                            );
                            if style == Style::Compact {
                                let d_printed = program_to_string_with_str_repr(
                                    std::slice::from_ref(stmt),
                                    Style::Compact,
                                    target,
                                    str_repr,
                                );
                                assert_eq!(
                                    decl_compact_len_with_str_repr(stmt, target, str_repr),
                                    d_printed.len(),
                                    "decl_compact_len mismatch for {opts:?}:\n{d_printed}"
                                );
                            }
                        }
                    }
                }
            }
        };

        // 1. Token fusion & glue edge cases (`+ +`, `- -`, `/ /`, `- >`, `< !`, keywords, `new`,
        //    `typeof`, `void`, `return`, `throw`, `case`, `else`).
        let fusion_fn = jsast::function(
            "fusion",
            vec!["a".into(), "b".into()],
            vec![
                jsast::expr_stmt(jsast::binary(
                    BinOp::Add,
                    jsast::id("a"),
                    Expr::Unary(UnOp::Pos, Box::new(jsast::id("b"))),
                )),
                jsast::expr_stmt(jsast::binary(
                    BinOp::Sub,
                    jsast::id("a"),
                    Expr::Unary(UnOp::Neg, Box::new(jsast::id("b"))),
                )),
                jsast::expr_stmt(jsast::binary(BinOp::Sub, jsast::id("a"), jsast::num(-1.0))),
                jsast::expr_stmt(jsast::binary(
                    BinOp::Div,
                    jsast::id("a"),
                    Expr::Raw("/re/".into()),
                )),
                jsast::expr_stmt(jsast::binary(
                    BinOp::Sub,
                    jsast::id("a"),
                    Expr::Raw(">b".into()),
                )),
                jsast::expr_stmt(jsast::binary(
                    BinOp::Lt,
                    jsast::id("a"),
                    jsast::boolean(true),
                )),
                jsast::expr_stmt(Expr::Unary(
                    UnOp::Neg,
                    Box::new(Expr::Unary(UnOp::Neg, Box::new(jsast::id("a")))),
                )),
                jsast::expr_stmt(Expr::Unary(UnOp::TypeOf, Box::new(jsast::id("a")))),
                jsast::expr_stmt(Expr::Unary(UnOp::Void, Box::new(jsast::num(0.0)))),
                jsast::expr_stmt(Expr::New(Box::new(jsast::id("Foo")), vec![])),
                jsast::expr_stmt(Expr::New(
                    Box::new(jsast::call(jsast::id("getCtor"), vec![])),
                    vec![],
                )),
                Stmt::Switch(
                    jsast::id("a"),
                    vec![
                        SwitchCase::Cases {
                            first: jsast::id("x"),
                            rest: vec![jsast::num(-1.0), jsast::string("k")],
                            body: vec![Stmt::Return(Some(Expr::Unary(
                                UnOp::Neg,
                                Box::new(Expr::Unary(UnOp::Neg, Box::new(jsast::id("b")))),
                            )))],
                        },
                        SwitchCase::Default {
                            body: vec![Stmt::Throw(jsast::id("b"))],
                        },
                    ],
                ),
                // `else` followed by expression statements needing vs not needing parens.
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Raw("function(){}".into()))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Raw("function_name".into()))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Raw("function\u{00e9}".into()))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Raw("class".into()))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Raw("classA".into()))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Object(vec![(
                        "k".into(),
                        jsast::num(1.0),
                    )]))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Raw(String::new()))]),
                ),
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![Stmt::Return(Some(Expr::Raw(String::new())))]),
                ),
                // Nested arrow block with inner object-literal expression statement inside `else`.
                Stmt::If(
                    jsast::id("a"),
                    vec![jsast::expr_stmt(jsast::id("a"))],
                    Some(vec![jsast::expr_stmt(Expr::Arrow(
                        vec!["f".into()],
                        ArrowBody::Block(vec![jsast::expr_stmt(Expr::Object(vec![]))]),
                    ))]),
                ),
                // `function` identifier followed by `- -a` (tests `parens_watch` + inner `glue`).
                jsast::expr_stmt(jsast::binary(
                    BinOp::Sub,
                    jsast::id("function"),
                    Expr::Unary(UnOp::Neg, Box::new(jsast::id("a"))),
                )),
            ],
        );

        // 2. Strings (ASCII, control chars, escapes, Latin-1 `0x80..0x100`, line separators
        //    U+2028/U+2029, astral emoji), BigInts, edge numbers, `__proto__`, logical compound
        //    assignments, TryCatch, Imports, Comments, Raw, Loc.
        let mut all_ctrl = String::new();
        for cp in 0u32..=0x105 {
            if let Some(ch) = char::from_u32(cp) {
                all_ctrl.push(ch);
            }
        }
        all_ctrl.push_str("\u{2028}\u{2029}\u{1f600}\"'\\");

        let rich_fn = jsast::function(
            "rich",
            vec!["obj".into()],
            vec![
                Stmt::Comment("header\nwith\u{2028}breaks".into()),
                jsast::loc("src/test.rs", 10, 2),
                jsast::let_("s", jsast::string(all_ctrl)),
                jsast::let_("bi", Expr::BigInt("18446744073709551615".into())),
                jsast::let_(
                    "nums",
                    jsast::array(vec![
                        Expr::Num(0.0),
                        Expr::Num(-0.0),
                        Expr::Num(f64::NAN),
                        Expr::Num(f64::INFINITY),
                        Expr::Num(f64::NEG_INFINITY),
                        Expr::Num(1e-300),
                        Expr::Num(f64::from_bits(1)),
                        Expr::Num(f64::MAX),
                        Expr::Num(1_230_000.0),
                        Expr::RawNum("0xff".into()),
                    ]),
                ),
                jsast::let_(
                    "o",
                    Expr::Object(vec![
                        ("__proto__".into(), Expr::Null),
                        ("caf\u{e9}".into(), Expr::Undefined),
                        ("plain".into(), Expr::Bool(false)),
                    ]),
                ),
                jsast::expr_stmt(Expr::CompoundAssign(
                    CompoundOp::And,
                    AssignTarget::member(jsast::id("obj"), "flag"),
                    Box::new(Expr::Unary(UnOp::Neg, Box::new(jsast::id("x")))),
                )),
                jsast::expr_stmt(Expr::CompoundAssign(
                    CompoundOp::Or,
                    AssignTarget::ident("x"),
                    Box::new(jsast::num(42.0)),
                )),
                Stmt::TryCatch {
                    body: vec![Stmt::Block(vec![jsast::expr_stmt(jsast::id("s"))])],
                    binding: "err".into(),
                    handler: vec![Stmt::Raw("/* raw */\nlet r = 1;".into())],
                },
                Stmt::Return(Some(jsast::id("o"))),
            ],
        );

        let import_ns = Stmt::Import {
            specifiers: ImportSpecifiers::Namespace("ns".into()),
            source: "./mod\u{e9}.js".into(),
        };
        let import_named = Stmt::Import {
            specifiers: ImportSpecifiers::Named(vec![
                ("a".into(), "a".into()),
                ("b".into(), "c".into()),
            ]),
            source: "./named.js".into(),
        };

        assert_exact_all_modes(&[]);
        assert_exact_all_modes(&[Stmt::Comment("only comment".into())]);
        assert_exact_all_modes(&[Stmt::Raw(String::new())]);
        assert_exact_all_modes(&[import_ns.clone(), import_named.clone(), fusion_fn.clone()]);
        assert_exact_all_modes(&[
            Stmt::Comment("intro".into()),
            fusion_fn,
            rich_fn,
            import_ns,
            import_named,
        ]);
    }
}
