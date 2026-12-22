//! JavaScript pretty-printer, compact emitter, and source-map offset resolver.

mod noinline;
mod sink;

#[cfg(test)]
mod tests;

use std::borrow::Borrow;
use std::collections::BTreeMap;

use mires_object::item::ItemKind;
use mires_object::opts::{EcmaTarget, Opts, Profile};

use super::ast::{
    ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, ImportSpecifiers, Loc, Mapping,
    Stmt, SwitchCase, UnOp, PREC_ASSIGN, PREC_CALL, PREC_COND, PREC_UNARY,
};
use super::build::{is_plain_ident, lower_logical_assignment};
use super::prop::PropKey;
use noinline::{NoinlineTracker, NOINLINE_COMMENT};
use sink::{write_number, CountingSink, PrintSink};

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
    Compact {
        /// Whether to emit `/*#__NOINLINE__*/` annotations on single-use/arrow calls.
        /// Enabled under `ReleaseSpeed` (preventing Terser `reduce_funcs` IIFE regressions) and
        /// disabled under `ReleaseSize` so size builds omit the 17-byte hint comments.
        emit_noinline: bool,
    },
}

impl Style {
    /// Compact output with `/*#__NOINLINE__*/` annotations enabled.
    pub const fn compact() -> Self {
        Self::Compact {
            emit_noinline: true,
        }
    }

    /// Compact output without `/*#__NOINLINE__*/` annotations (e.g. size builds).
    pub const fn compact_no_noinline() -> Self {
        Self::Compact {
            emit_noinline: false,
        }
    }

    /// Returns `true` for any [`Style::Compact`] variant.
    pub const fn is_compact(self) -> bool {
        matches!(self, Self::Compact { .. })
    }

    /// Returns `true` when `/*#__NOINLINE__*/` annotations should be emitted.
    pub const fn emit_noinline(self) -> bool {
        matches!(
            self,
            Self::Compact {
                emit_noinline: true
            }
        )
    }
}

/// Configuration for rendering JavaScript AST nodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrintOptions {
    pub style: Style,
    pub target: EcmaTarget,
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self {
            style: Style::Readable,
            target: EcmaTarget::Latest,
        }
    }
}

impl PrintOptions {
    /// Derives printer options from backend/linker [`Opts`].
    pub fn from_opts(opts: &Opts) -> Self {
        let style = if opts.minify().is_enabled() {
            Style::Compact {
                emit_noinline: opts.profile() == Some(Profile::ReleaseSpeed),
            }
        } else {
            Style::Readable
        };
        Self {
            style,
            target: opts.ecma_target(),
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
    program_to_string_with_options(items, PrintOptions { style, target })
}

/// Renders a program using explicit [`PrintOptions`].
pub fn program_to_string_with_options(stmts: &[Stmt], options: PrintOptions) -> String {
    let mut printer = Printer::new(options.style, options.target);
    print_program(&mut printer, stmts);
    printer.out
}

/// Returns the exact compact UTF-8 byte length of a single top-level declaration (matching
/// `program_to_string_styled_for_target(std::slice::from_ref(decl), Style::compact(), target).len()`),
/// without cloning `decl` or allocating an output buffer.
pub fn decl_compact_len(decl: &Stmt, target: EcmaTarget) -> usize {
    let mut printer = Printer::new_counting(Style::compact(), target);
    print_program(&mut printer, std::slice::from_ref(decl));
    printer.out.len()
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
    render_mapped(
        items,
        names,
        at,
        PrintOptions {
            style,
            target: EcmaTarget::Latest,
        },
    )
}

/// Renders a mapped program with explicit source-map names, starting location, style, and syntax
/// target.
pub fn program_to_string_mapped_for(
    items: &[Stmt],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    style: Style,
    target: EcmaTarget,
) -> (String, Vec<Mapping>) {
    render_mapped(items, names, at, PrintOptions { style, target })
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
        render_mapped(&[&header, decl], names, loc, print_opts)
    } else {
        render_mapped(std::slice::from_ref(decl), names, loc, print_opts)
    }
}

fn render_mapped<S: Borrow<Stmt>>(
    items: &[S],
    names: BTreeMap<String, String>,
    at: Option<Loc>,
    options: PrintOptions,
) -> (String, Vec<Mapping>) {
    let mut printer = Printer::new(options.style, options.target);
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
    let prev_noinline = printer.style.emit_noinline().then(|| {
        printer
            .noinline
            .replace(NoinlineTracker::for_program(items, printer.target))
    });
    for (i, item) in items.iter().enumerate() {
        let item = item.borrow();
        // Compact output has no blank lines to give, but it does keep one newline per top level
        // declaration. Not for looks: an object file's `//# mires:` footer has to start a line, and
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
    if let Some(prev) = prev_noinline {
        printer.noinline = prev;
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
    let mut printer = Printer::new(style, target);
    printer.stmt(stmt);
    printer.out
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
    let mut printer = Printer::new(style, target);
    printer.expr(expr, 0);
    printer.out
}

fn raw_stmt_compact_len(stmt: &Stmt, target: EcmaTarget) -> usize {
    let mut printer = Printer::new_counting(Style::compact(), target);
    printer.stmt(stmt);
    printer.out.len()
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

/// The rendering state: an output sink and the current indentation depth.
struct Printer<W: PrintSink = String> {
    out: W,
    indent: usize,
    maps: Option<MapState>,
    style: Style,
    target: EcmaTarget,
    noinline: Option<NoinlineTracker>,
}

impl Printer<String> {
    fn new(style: Style, target: EcmaTarget) -> Self {
        Printer {
            out: String::new(),
            indent: 0,
            maps: None,
            style,
            target,
            noinline: None,
        }
    }
}

impl Printer<CountingSink> {
    fn new_counting(style: Style, target: EcmaTarget) -> Self {
        Printer {
            out: CountingSink::default(),
            indent: 0,
            maps: None,
            style,
            target,
            noinline: None,
        }
    }
}

impl<W: PrintSink> Printer<W> {
    fn compact(&self) -> bool {
        self.style.is_compact()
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
            Expr::BigInt(digits) => self.bigint_expr(digits),
            Expr::Str(s) => self.out.push_js_string(s),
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
                if self
                    .noinline
                    .as_ref()
                    .is_some_and(|tracker| tracker.should_emit_call(callee))
                {
                    self.out.push_str(NOINLINE_COMMENT);
                }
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
        if !self.target.supports_bigint_literals() {
            self.out.push_str("BigInt(");
            self.out.push_js_string(digits);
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
            self.out.push_js_string(name);
            self.out.push_char(']');
        }
    }

    fn assign_target(&mut self, target: &AssignTarget) {
        match target {
            AssignTarget::Ident(name) => self.out.push_str(name),
            AssignTarget::Member { object, prop } => self.member_expr(object, prop.as_str()),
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
        if matches!(op, BinOp::Instanceof) {
            if self.compact() {
                let mark_op = self.begin_glue();
                self.out.push_str(op.symbol());
                self.end_glue(mark_op);
            } else {
                self.out.push_char(' ');
                self.out.push_str(op.symbol());
                self.out.push_char(' ');
            }
        } else {
            self.spaced_around(op.symbol());
        }
        let mark = self.begin_glue();
        self.expr(rhs, prec + 1);
        self.end_glue(mark);
    }

    fn compound_assign_expr(&mut self, op: CompoundOp, target: &AssignTarget, value: &Expr) {
        if !self.target.supports_logical_assignment()
            && matches!(op, CompoundOp::And | CompoundOp::Or)
        {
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

    fn object_expr(&mut self, entries: &[(PropKey, Expr)]) {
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
            match key {
                PropKey::Proto => {
                    // Bare `__proto__:` or quoted `"__proto__":` in an object literal sets
                    // `[[Prototype]]` in JS instead of defining an own data property; computed
                    // property syntax creates a normal own property in ES2015+.
                    self.out.push_str("[\"__proto__\"]");
                }
                PropKey::Plain(name) => {
                    let raw = name.as_str();
                    if is_plain_ident(raw) {
                        self.out.push_str(raw);
                    } else {
                        self.out.push_js_string(raw);
                    }
                }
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
        let pushed_scope = self
            .noinline
            .as_mut()
            .map(|tracker| tracker.enter_arrow(params, body));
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
        if let (Some(tracker), Some(pushed_scope)) = (self.noinline.as_mut(), pushed_scope) {
            tracker.exit_arrow(pushed_scope);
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
        if matches!(obj, Expr::Num(_) | Expr::BigInt(_)) {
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
        let prev_top = self
            .noinline
            .as_mut()
            .and_then(|tracker| tracker.enter_function_decl(params, body));
        self.body(body);
        if let (Some(tracker), Some(prev_top)) = (self.noinline.as_mut(), prev_top) {
            tracker.exit_function_decl(prev_top);
        }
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
        self.out.push_js_string(source);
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
