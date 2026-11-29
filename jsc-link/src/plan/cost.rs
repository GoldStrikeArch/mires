//! The representation planner's cost model, in minified-byte equivalents (Phase 4, D9).
//!
//! Every finite term the min-cut solver weighs comes from a compact lowering rather than a source
//! heuristic. The min-cut is only a proposal: `plan/representation.rs::program_cost` validates
//! each proposed label vector by lowering the complete program, recomputing reachability and
//! deduplication, renaming final items, and charging unique helpers and final JavaScript literal
//! sites. Only that exact whole-program result may authorize a commit.
//!
//! * **per-item bytes** ([`measure_item`]): the item lowered at a label vector by the real phase-C
//!   pipeline on a clone, printed compact through [`crate::minify::shorten_locals_for_measurement`]
//!   — the same `bytes_min` entry point the lane sidecar reports, never the raw print. Cached in
//!   [`Cost`] by the [`LabelVector::digest`] of the item's labels, so a solver round that revisits
//!   a labeling never lowers it twice.
//! * **helper bytes** ([`helper_bytes`]): a `Helper(member)` facility node costs its
//!   `runtime/shim.js` member's source bytes once program-wide. Adapter expressions never include
//!   helper source bytes, so several adapters cannot multiply-charge one facility.
//! * **allocation term** ([`Cost::alloc_term`]): `w_alloc * 4^min(depth, 3)` per fresh literal in
//!   the final lowered JavaScript AST, reported by [`crate::analysis::js_alloc`]. `w_alloc` comes
//!   from the link-only `js-opt-weight-alloc` option and defaults to 24.
//! * **adapter bytes** ([`measure_expr`]): the printed compact bytes of a `Convert`'s spelling at
//!   an edge crossing.
//! * **version fixed cost** ([`measure_decl`]): the measured bytes of a `$n` version clone.
//!
//! The solver runs at most three solve-measure rounds. A failed transaction forces its complete
//! region baseline and starts another solve, so surviving neighbors are measured again without
//! relying on the rolled-back labeling. Exact program costs are cached by the complete label
//! vector.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::analysis::js_alloc::JsAllocSites;
use crate::jir::decline::Decline;
use crate::jir::repr::Func;
use crate::jsast;
use crate::lower::{LowerInput, LoweredItem};
use crate::opt::OptStats;
use crate::opts::{OptimizerMode, Opts};

/// The consumer-side runtime, whose members price helper closures.
pub(crate) const SHIM: &str = include_str!("../../../runtime/shim.js");

pub fn runtime_source_sha256() -> String {
    rcgjs_object::artifact::sha256(SHIM.as_bytes())
}

/// Option-fed weights for allocation cost pricing.
#[derive(Clone, Debug, Default)]
pub struct Cost {
    weight_alloc: u64,
}

/// One function lowered through the measurement pipeline, with its allocation-weight term.
pub struct MeasuredItem {
    pub lowered: LoweredItem,
    pub alloc_term: u64,
}

impl Cost {
    pub fn new(opts: &Opts) -> Cost {
        Cost {
            weight_alloc: opts.weight_alloc,
        }
    }

    /// The allocation term of one final JavaScript declaration.
    pub fn alloc_term(&self, sites: &JsAllocSites) -> u64 {
        sites.weighted_term(self.weight_alloc)
    }
}

/// Lowers one function with optimizer mode forced on, returning the exact declaration and the
/// allocation term of the final JIR-R body.
pub fn lower_item(input: &LowerInput<'_>, func: &Func) -> Result<MeasuredItem, Decline> {
    crate::profile::bump(crate::profile::Counter::LowerItem);
    let mut func = func.clone();
    let mut opts = input.opts.clone();
    opts.optimizer = OptimizerMode::On;
    let input = LowerInput {
        opts: &opts,
        ..*input
    };
    let mut stats = OptStats::default();
    crate::profile::time("cost.opt_probe", || {
        crate::opt::optimize_for_probe(&mut func, input.table, input.interns, &opts, &mut stats)
    })?;
    let lowered = crate::profile::time("cost.lower_func", || {
        crate::lower::lower_func(&input, &func)
    })?;
    let alloc_term = Cost::new(&opts).alloc_term(&JsAllocSites::of(&lowered.decl));
    Ok(MeasuredItem {
        lowered,
        alloc_term,
    })
}

/// Prices an inlining probe with the program's allocated item names.
pub fn measure_inline_item(
    input: &LowerInput<'_>,
    func: &Func,
    renames: &BTreeMap<String, String>,
) -> Option<(u64, BTreeSet<crate::item::JsName>)> {
    crate::profile::bump(crate::profile::Counter::LowerInline);
    let measured = lower_item(input, func).ok()?;
    let bytes = crate::profile::time("cost.compact_rename", || {
        let compact = compact_decl(&measured.lowered.decl);
        crate::minify::apply_renames(&compact, renames).len() as u64
    });
    Some((bytes, measured.lowered.refs))
}

fn compact_decl(decl: &jsast::Stmt) -> String {
    let mut measured = decl.clone();
    crate::minify::shorten_locals_for_measurement(&mut measured);
    jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&measured),
        jsast::Style::Compact,
        crate::opts::get().ecma_target,
    )
}

/// Every `__rt` member's source bytes, by name: the price of a `Helper(member)` facility node.
///
/// Parsed from the bundled `runtime/shim.js` exactly as `scripts/minimal-shim.mjs` slices
/// members, so the byte a helper is priced at is the byte `minimal-shim` ships.
pub fn helper_bytes() -> BTreeMap<String, u64> {
    shim()
        .members
        .iter()
        .map(|(name, source)| (name.clone(), source.len() as u64))
        .collect()
}

/// The transitive runtime members reached by `direct`, using the same member statements and
/// reference closure as `scripts/minimal-shim.mjs`.
pub fn helper_closure(direct: &BTreeSet<String>) -> BTreeSet<String> {
    shim().closure(direct)
}

/// Every runtime helper directly mentioned by a compact program.
pub fn runtime_members(program: &str) -> BTreeSet<String> {
    referenced_members(program)
}

/// Deterministic source for the transitive runtime-helper closure of `direct`.
#[cfg(test)]
pub fn helper_program(direct: &BTreeSet<String>) -> String {
    let shim = shim();
    let mut program = String::new();
    for member in shim.closure(direct) {
        if let Some(source) = shim.members.get(&member) {
            program.push_str(source);
            program.push('\n');
        }
    }
    program
}

/// The bundled `runtime/shim.js`, parsed once per process.
pub(crate) fn shim() -> &'static ShimIndex {
    static SHIM_INDEX: OnceLock<ShimIndex> = OnceLock::new();
    SHIM_INDEX.get_or_init(|| ShimIndex::of(SHIM))
}

/// One shim source's member statements, and each member's direct dependencies under
/// `minimal-shim.mjs`'s closure rule. Neither depends on which members a program reaches, so a
/// closure is a walk over this index rather than a re-parse.
pub(crate) struct ShimIndex {
    /// Member names in original `runtime/shim.js` declaration order.
    pub(crate) order: Vec<String>,
    /// Every member's statement, by name ([`shim_members_ordered`]).
    pub(crate) members: BTreeMap<String, String>,
    /// The members each member's statement reaches directly: the runtime members it references,
    /// and the owner of every lexical helper binding it mentions.
    dependencies: BTreeMap<String, BTreeSet<String>>,
}

impl ShimIndex {
    pub(crate) fn of(source: &str) -> ShimIndex {
        let (order, members) = shim_members_ordered(source);
        // Match minimal-shim's source groups: lexical helper declarations travel
        // with the runtime member preceding them, even when another member calls them.
        let mut bindings = BTreeMap::new();
        for (name, source) in &members {
            for line in source.lines() {
                let Some(declaration) = ["const ", "let ", "var ", "function "]
                    .into_iter()
                    .find_map(|prefix| line.strip_prefix(prefix))
                else {
                    continue;
                };
                let binding = declaration
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                    .next()
                    .and_then(ident);
                if let Some(binding) = binding {
                    bindings.insert(binding.to_owned(), name.clone());
                }
            }
        }
        let dependencies = members
            .iter()
            .map(|(name, statement)| {
                let mut dependencies = BTreeSet::new();
                scan_js(statement, |event| match event {
                    JsScanEvent::RtMember(member) => {
                        dependencies.insert(member.to_owned());
                    }
                    JsScanEvent::Ident(token) => {
                        if let Some(owner) = bindings.get(token) {
                            dependencies.insert(owner.clone());
                        }
                    }
                });
                (name.clone(), dependencies)
            })
            .collect();
        ShimIndex {
            order,
            members,
            dependencies,
        }
    }

    /// `direct` and every member it transitively depends on. A name that is not a member is
    /// kept and has no dependencies.
    pub(crate) fn closure(&self, direct: &BTreeSet<String>) -> BTreeSet<String> {
        crate::profile::bump(crate::profile::Counter::ShimClosure);
        let mut needed = direct.clone();
        let mut queue: Vec<&str> = direct.iter().map(String::as_str).collect();
        while let Some(name) = queue.pop() {
            let Some(dependencies) = self.dependencies.get(name) else {
                continue;
            };
            for dependency in dependencies {
                if needed.insert(dependency.clone()) {
                    queue.push(dependency);
                }
            }
        }
        needed
    }
}

/// Every member statement in any shim source, alongside original declaration order.
/// Split out so the parser and closure are testable.
///
/// The shim's rigid shape (its own documented contract, relied on by `minimal-shim.mjs`): one
/// opening `globalThis.__rt = { name: body, … };` literal, then one top-level
/// `globalThis.__rt.name = …` assignment per member, each ending immediately before the next
/// member's leading comments.
fn shim_members_ordered(source: &str) -> (Vec<String>, BTreeMap<String, String>) {
    crate::profile::bump(crate::profile::Counter::ShimMembers);
    let lines: Vec<&str> = source.lines().collect();
    let mut order = Vec::new();
    let mut members = BTreeMap::new();

    let open = lines
        .iter()
        .position(|line| line.starts_with("globalThis.__rt = {"))
        .expect("the shim opens with `globalThis.__rt = {`");
    let close = lines[open..]
        .iter()
        .position(|line| *line == "};")
        .map(|offset| open + offset)
        .expect("the shim's opening object literal is closed");

    // The literal's entries, spelled as the standalone assignment minimal-shim publishes them as.
    let mut entry: Option<(String, Vec<&str>)> = None;
    let flush = |entry: &mut Option<(String, Vec<&str>)>,
                 order: &mut Vec<String>,
                 members: &mut BTreeMap<String, String>| {
        if let Some((name, body)) = entry.take() {
            let body = body.join("\n");
            let body = body.trim_end().trim_end_matches(',');
            let statement = format!("globalThis.__rt.{name} = {body};");
            if !members.contains_key(&name) {
                order.push(name.clone());
            }
            members.insert(name, statement);
        }
    };
    for line in &lines[open + 1..close] {
        if let Some((name, rest)) = literal_entry(line) {
            flush(&mut entry, &mut order, &mut members);
            entry = Some((name, vec![rest]));
        } else if let Some((_, body)) = entry.as_mut() {
            if !line.trim_start().starts_with("//") {
                body.push(line);
            }
        }
    }
    flush(&mut entry, &mut order, &mut members);

    // The later members: assignment start to the last non-blank, non-comment line before the next.
    let starts: Vec<(usize, String)> = lines
        .iter()
        .enumerate()
        .skip(close + 1)
        .filter_map(|(index, line)| Some((index, assignment_name(line)?)))
        .collect();
    for (position, (from, name)) in starts.iter().enumerate() {
        let mut to = starts
            .get(position + 1)
            .map_or(lines.len(), |(next, _)| *next)
            - 1;
        while to > *from && (lines[to].trim().is_empty() || lines[to].starts_with("//")) {
            to -= 1;
        }
        if !members.contains_key(name) {
            order.push(name.clone());
        }
        members.insert(name.clone(), lines[*from..=to].join("\n"));
    }
    (order, members)
}

#[cfg(test)]
fn shim_members(source: &str) -> BTreeMap<String, String> {
    shim_members_ordered(source).1
}

/// The closure of `direct` over any shim source, parsed here. The bundled shim's closure is
/// [`helper_closure`], served from its parsed-once index.
#[cfg(test)]
fn shim_helper_closure(source: &str, direct: &BTreeSet<String>) -> BTreeSet<String> {
    ShimIndex::of(source).closure(direct)
}

/// Every runtime member reference in JavaScript source, skipping strings, template literal text,
/// comments, and regular expression literals. Mirrors `scripts/minimal-shim.mjs::referencedMembers`.
fn referenced_members(source: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    scan_js(source, |event| {
        if let JsScanEvent::RtMember(member) = event {
            found.insert(member.to_owned());
        }
    });
    found
}

#[derive(Clone, Copy)]
enum JsScanEvent<'a> {
    RtMember(&'a str),
    Ident(&'a str),
}

fn is_js_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

fn is_js_ident_continue(b: u8) -> bool {
    is_js_ident_start(b) || b.is_ascii_digit()
}

fn is_js_ascii_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn is_regex_after_keyword(ident: &str) -> bool {
    matches!(
        ident,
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

fn skip_line_comment(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'\n' || c == b'\r' {
            break;
        }
        // Unicode line terminators U+2028 (LS) and U+2029 (PS) in UTF-8.
        if c == 0xe2
            && i + 2 < bytes.len()
            && bytes[i + 1] == 0x80
            && matches!(bytes[i + 2], 0xa8 | 0xa9)
        {
            break;
        }
        i += 1;
    }
    i
}

fn skip_block_comment(bytes: &[u8], mut i: usize) -> usize {
    while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
        i += 1;
    }
    if i + 1 < bytes.len() {
        i + 2
    } else {
        bytes.len()
    }
}

fn skip_regex_literal(bytes: &[u8], mut i: usize) -> usize {
    let mut in_class = false;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'\n' || c == b'\r' {
            break;
        }
        if c == b'\\' {
            if i + 1 < bytes.len() && bytes[i + 1] != b'\n' && bytes[i + 1] != b'\r' {
                i += 2;
            } else {
                i += 1;
            }
        } else if in_class {
            if c == b']' {
                in_class = false;
            }
            i += 1;
        } else if c == b'[' {
            in_class = true;
            i += 1;
        } else if c == b'/' {
            i += 1;
            break;
        } else {
            i += 1;
        }
    }
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    i
}

fn skip_quoted_string(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'\\' {
            i = (i + 2).min(bytes.len());
        } else if c == quote {
            i += 1;
            break;
        } else {
            i += 1;
        }
    }
    i
}

fn skip_number_literal(bytes: &[u8], mut i: usize) -> usize {
    if bytes[i] == b'0'
        && i + 1 < bytes.len()
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        return i;
    }
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if i < bytes.len() && bytes[i] == b'n' {
        i += 1;
    }
    i
}

fn skip_template_text(bytes: &[u8], mut i: usize) -> (usize, bool) {
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i = (i + 2).min(bytes.len());
        } else if b == b'`' {
            return (i + 1, false);
        } else if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            return (i + 2, true);
        } else {
            i += 1;
        }
    }
    (i, false)
}

fn skip_non_ascii_ident(source: &str, bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i] < 0x80 {
            if is_js_ident_continue(bytes[i]) {
                i += 1;
            } else {
                break;
            }
        } else {
            let next = source[i..].chars().next().expect("valid UTF-8");
            if next.is_whitespace() || next == '\u{feff}' {
                break;
            }
            i += next.len_utf8();
        }
    }
    i
}

/// Scans JavaScript source once outside string literals, template literal text, comments, and
/// regular expression literals, emitting [`JsScanEvent::RtMember`] for every
/// `(globalThis.)?__rt.<name>` reference and [`JsScanEvent::Ident`] for every standalone
/// (non-property-access) identifier.
///
/// Mirrors `scripts/minimal-shim.mjs::scanJs` so linker manifests and shim extraction agree
/// exactly on runtime member references and lexical helper dependencies.
fn scan_js<'a>(source: &'a str, mut on_event: impl FnMut(JsScanEvent<'a>)) {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RtState {
        None,
        Dot,
        GlobalThis,
        GlobalThisDot,
        Rt,
        RtDot,
    }

    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut allow_regex = true;
    let mut prev_was_control_kw = false;
    let mut rt_state = RtState::None;
    let mut paren_stack: Vec<bool> = Vec::new();
    // `true` = `${` template interpolation, `false` = ordinary `{`.
    let mut brace_stack: Vec<bool> = Vec::new();
    let mut in_template = false;

    while i < len {
        if in_template {
            let (next_i, entered_expr) = skip_template_text(bytes, i);
            i = next_i;
            in_template = false;
            if entered_expr {
                brace_stack.push(true);
                allow_regex = true;
            } else {
                allow_regex = false;
            }
            prev_was_control_kw = false;
            rt_state = RtState::None;
            continue;
        }

        let b = bytes[i];
        if is_js_ascii_whitespace(b) {
            i += 1;
            continue;
        }

        if b == b'/' {
            if i + 1 < len && bytes[i + 1] == b'/' {
                i = skip_line_comment(bytes, i + 2);
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'*' {
                i = skip_block_comment(bytes, i + 2);
                continue;
            }
            if allow_regex {
                i = skip_regex_literal(bytes, i + 1);
                allow_regex = false;
            } else {
                i += if i + 1 < len && bytes[i + 1] == b'=' {
                    2
                } else {
                    1
                };
                allow_regex = true;
            }
            prev_was_control_kw = false;
            rt_state = RtState::None;
            continue;
        }

        if b == b'\'' || b == b'"' {
            i = skip_quoted_string(bytes, i + 1, b);
            allow_regex = false;
            prev_was_control_kw = false;
            rt_state = RtState::None;
            continue;
        }

        if b == b'`' {
            i += 1;
            in_template = true;
            continue;
        }

        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            i = skip_number_literal(bytes, i);
            allow_regex = false;
            prev_was_control_kw = false;
            rt_state = RtState::None;
            continue;
        }

        if is_js_ident_start(b) {
            let start = i;
            i += 1;
            while i < len && is_js_ident_continue(bytes[i]) {
                i += 1;
            }
            let name = &source[start..i];
            let was_after_dot = matches!(
                rt_state,
                RtState::Dot | RtState::GlobalThisDot | RtState::RtDot
            );
            if rt_state == RtState::RtDot {
                on_event(JsScanEvent::RtMember(name));
                rt_state = RtState::None;
            } else if rt_state == RtState::GlobalThisDot && name == "__rt" {
                rt_state = RtState::Rt;
            } else if !was_after_dot {
                on_event(JsScanEvent::Ident(name));
                rt_state = match name {
                    "globalThis" => RtState::GlobalThis,
                    "__rt" => RtState::Rt,
                    _ => RtState::None,
                };
            } else {
                rt_state = RtState::None;
            }
            prev_was_control_kw = !was_after_dot && matches!(name, "if" | "while" | "for" | "with");
            allow_regex = !was_after_dot && is_regex_after_keyword(name);
            continue;
        }

        if b >= 0x80 {
            let ch = source[i..].chars().next().expect("valid UTF-8");
            i += ch.len_utf8();
            if ch.is_whitespace() || ch == '\u{feff}' {
                continue;
            }
            i = skip_non_ascii_ident(source, bytes, i);
            allow_regex = false;
            prev_was_control_kw = false;
            rt_state = RtState::None;
            continue;
        }

        if b == b'\\' {
            i += 1;
            while i < len && is_js_ident_continue(bytes[i]) {
                i += 1;
            }
            allow_regex = false;
            prev_was_control_kw = false;
            rt_state = RtState::None;
            continue;
        }

        match b {
            b'.' if i + 2 < len && bytes[i + 1] == b'.' && bytes[i + 2] == b'.' => {
                i += 3;
                allow_regex = true;
                rt_state = RtState::None;
            }
            b'.' => {
                i += 1;
                allow_regex = false;
                rt_state = match rt_state {
                    RtState::GlobalThis => RtState::GlobalThisDot,
                    RtState::Rt => RtState::RtDot,
                    _ => RtState::Dot,
                };
            }
            b'(' => {
                i += 1;
                paren_stack.push(prev_was_control_kw);
                allow_regex = true;
                rt_state = RtState::None;
            }
            b')' => {
                i += 1;
                allow_regex = paren_stack.pop().unwrap_or(false);
                rt_state = RtState::None;
            }
            b']' => {
                i += 1;
                allow_regex = false;
                rt_state = RtState::None;
            }
            b'{' => {
                i += 1;
                brace_stack.push(false);
                allow_regex = true;
                rt_state = RtState::None;
            }
            b'}' => {
                i += 1;
                if brace_stack.pop() == Some(true) {
                    in_template = true;
                    continue;
                }
                allow_regex = true;
                rt_state = RtState::None;
            }
            b'+' | b'-' if i + 1 < len && bytes[i + 1] == b => {
                i += 2;
                allow_regex = false;
                rt_state = RtState::None;
            }
            _ => {
                i += 1;
                allow_regex = true;
                rt_state = RtState::None;
            }
        }
        prev_was_control_kw = false;
    }
}

/// `  name: rest` at the top of one opening-literal entry, or `None`.
fn literal_entry(line: &str) -> Option<(String, &str)> {
    let rest = line.strip_prefix("  ")?;
    if rest.starts_with(' ') {
        return None;
    }
    let colon = rest.find(':')?;
    let name = &rest[..colon];
    ident(name)?;
    Some((name.to_owned(), rest[colon + 1..].trim_start()))
}

/// `globalThis.__rt.name =` at the top of one member assignment, or `None`.
fn assignment_name(line: &str) -> Option<String> {
    let rest = line.strip_prefix("globalThis.__rt.")?;
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(rest.len());
    let name = ident(&rest[..end])?;
    rest[end..]
        .trim_start()
        .starts_with('=')
        .then(|| name.to_owned())
}

/// `name` when it is a JavaScript identifier, `None` otherwise.
fn ident(name: &str) -> Option<&str> {
    let mut chars = name.chars();
    let first = chars.next()?;
    (first.is_ascii_alphabetic() || first == '_' || first == '$')
        .then_some(())
        .filter(|()| chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .map(|()| name)
}

#[cfg(test)]
mod tests {
    #[test]
    fn lexical_helper_dependencies_retain_the_owning_member() {
        let source = "globalThis.__rt = {\n};\n\
globalThis.__rt.inner = value => value;\n\
globalThis.__rt.unused = () => 0;\n\
globalThis.__rt.owner = () => 0;\n\
const localHelper = value => globalThis.__rt.inner(value);\n\
globalThis.__rt.caller = () => localHelper(7);\n";
        assert_eq!(
            super::shim_helper_closure(
                source,
                &std::collections::BTreeSet::from(["caller".to_owned()])
            ),
            ["caller", "inner", "owner"]
                .map(str::to_owned)
                .into_iter()
                .collect(),
        );
    }

    use super::*;

    /// Final JavaScript literals, including ones introduced by lowering, feed the allocation
    /// term.
    #[test]
    fn the_alloc_term_reads_the_final_js_ast() {
        let decl = jsast::Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: Vec::new(),
            body: vec![
                jsast::Stmt::ExprStmt(jsast::Expr::Object(Vec::new())),
                jsast::Stmt::While(
                    jsast::Expr::Bool(true),
                    vec![jsast::Stmt::ExprStmt(jsast::Expr::Array(Vec::new()))],
                ),
            ],
        };
        let sites = JsAllocSites::of(&decl);
        let cost = Cost { weight_alloc: 24 };
        assert_eq!(cost.alloc_term(&sites), 24 * (1 + 4));
        assert_eq!(cost.alloc_term(&JsAllocSites::default()), 0);
    }

    /// `compact_decl` measures the shortened compact print, not the lowering's own local names.
    #[test]
    fn a_declaration_is_measured_with_its_locals_shortened() {
        let decl = jsast::function(
            "f$h1".to_owned(),
            vec!["a_very_long_parameter".to_owned()],
            vec![jsast::Stmt::Return(Some(jsast::Expr::Ident(
                "a_very_long_parameter".to_owned(),
            )))],
        );
        let raw =
            jsast::program_to_string_styled(std::slice::from_ref(&decl), jsast::Style::Compact)
                .len() as u64;
        let measured = compact_decl(&decl).len() as u64;
        assert!(measured < raw, "{measured} vs {raw}");
        // Measured on a clone: the declaration itself keeps its names.
        assert!(
            jsast::program_to_string(std::slice::from_ref(&decl)).contains("a_very_long_parameter")
        );
    }

    /// The shim parser prices every member the runtime installs, the opening literal's entries
    /// spelled exactly as `minimal-shim.mjs` publishes them.
    #[test]
    fn the_shim_members_are_priced() {
        let members = helper_bytes();
        assert_eq!(
            members.get("js_log_i32").copied(),
            Some("globalThis.__rt.js_log_i32 = (x) => console.log(x);".len() as u64)
        );
        for member in ["js_abort", "str_bytes", "bytes_str", "native_f64_to_string"] {
            assert!(
                members.get(member).is_some_and(|bytes| *bytes > 0),
                "missing or empty member {member}"
            );
        }
        // Deterministic: two parses agree exactly.
        assert_eq!(members, helper_bytes());
    }

    #[test]
    fn helper_costs_follow_transitive_runtime_references() {
        let source = r#"globalThis.__rt = {
  leaf: () => 1,
  middle: () => __rt.leaf(),
};

globalThis.__rt.root = () => globalThis.__rt.middle();
"#;
        let direct = BTreeSet::from(["root".to_owned()]);
        assert_eq!(
            shim_helper_closure(source, &direct),
            BTreeSet::from(["leaf".to_owned(), "middle".to_owned(), "root".to_owned(),])
        );
        assert_eq!(
            referenced_members("x__rt.nope(); obj.__rt.nope(); __rt.yes();"),
            BTreeSet::from(["yes".to_owned()])
        );
    }

    /// The closure as it was computed before the shim was indexed: a fresh parse, and the
    /// dependencies of each member re-derived as the walk reaches it.
    fn uncached_closure(source: &str, direct: &BTreeSet<String>) -> BTreeSet<String> {
        let members = shim_members(source);
        let mut bindings = BTreeMap::new();
        for (name, source) in &members {
            for line in source.lines() {
                let Some(declaration) = ["const ", "let ", "var ", "function "]
                    .into_iter()
                    .find_map(|prefix| line.strip_prefix(prefix))
                else {
                    continue;
                };
                let binding = declaration
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                    .next()
                    .and_then(ident);
                if let Some(binding) = binding {
                    bindings.insert(binding.to_owned(), name.clone());
                }
            }
        }
        let mut needed = direct.clone();
        let mut queue: Vec<String> = direct.iter().cloned().collect();
        while let Some(name) = queue.pop() {
            let Some(statement) = members.get(&name) else {
                continue;
            };
            let mut dependencies = BTreeSet::new();
            scan_js(statement, |event| match event {
                JsScanEvent::RtMember(member) => {
                    dependencies.insert(member.to_owned());
                }
                JsScanEvent::Ident(token) => {
                    if let Some(owner) = bindings.get(token) {
                        dependencies.insert(owner.clone());
                    }
                }
            });
            for dependency in dependencies {
                if needed.insert(dependency.clone()) {
                    queue.push(dependency);
                }
            }
        }
        needed
    }

    /// `helper_program` before the shim was indexed.
    fn uncached_helper_program(direct: &BTreeSet<String>) -> String {
        let members = shim_members(SHIM);
        let closure = uncached_closure(SHIM, direct);
        let mut program = String::new();
        for member in closure {
            if let Some(source) = members.get(&member) {
                program.push_str(source);
                program.push('\n');
            }
        }
        program
    }

    /// The parsed-once shim answers exactly what a fresh parse per call did: for no member,
    /// every member alone, members `minimal-shim.mjs` would be handed by real programs, names
    /// the shim does not define, and every member at once.
    #[test]
    fn the_indexed_shim_matches_a_fresh_parse() {
        let members = shim_members(SHIM);
        let declares = |line: &str| {
            ["const ", "let ", "function "]
                .iter()
                .any(|p| line.starts_with(p))
        };
        assert!(
            members
                .values()
                .flat_map(|statement| statement.lines())
                .any(declares),
            "the shim declares lexical helpers, so the binding rule is exercised"
        );
        let set = |names: &[&str]| -> BTreeSet<String> {
            names.iter().map(|name| (*name).to_owned()).collect()
        };
        let mut directs = vec![
            BTreeSet::new(),
            set(&["js_log_i32", "js_abort"]),
            set(&["str_bytes", "bytes_str", "native_f64_to_string"]),
            set(&["not_a_member", "bytes_str"]),
            set(&["not_a_member"]),
            members.keys().cloned().collect(),
        ];
        directs.extend(members.keys().map(|name| set(&[name.as_str()])));
        let mut reaches_further = false;
        for direct in &directs {
            let closure = helper_closure(direct);
            assert_eq!(closure, uncached_closure(SHIM, direct), "{direct:?}");
            assert_eq!(
                helper_program(direct),
                uncached_helper_program(direct),
                "{direct:?}"
            );
            reaches_further |= closure.len() > direct.len();
        }
        assert!(reaches_further, "some member depends on another");
        assert_eq!(
            helper_bytes(),
            members
                .iter()
                .map(|(name, source)| (name.clone(), source.len() as u64))
                .collect::<BTreeMap<_, _>>()
        );
    }

    #[test]
    fn plain_vec_closure_excludes_byte_view_machinery() {
        let bytes = helper_bytes();
        assert!(
            !bytes.contains_key("_alloc_byte_proxy"),
            "eager proxy helper must stay deleted from runtime/shim.js"
        );
        let vec_direct: BTreeSet<String> = [
            "alloc",
            "alloc_zeroed",
            "realloc",
            "dealloc",
            "unscale",
            "unscale_scalar",
            "unscale_uninit",
            "retype",
            "scale",
            "slice_from_parts",
            "byte_slice_ref",
            "copy",
            "copy_nonoverlapping",
            "write_bytes",
            "ptr_eq",
            "ptr_cmp",
            "addr",
            "offset",
            "thin",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let closure = helper_closure(&vec_direct);
        for forbidden in [
            "_bv_enable",
            "_byte_view",
            "_byte_load",
            "_byte_store",
            "_prep_copy",
            "_unwrap_view",
            "_alloc_byte_proxy",
        ] {
            assert!(
                !closure.contains(forbidden),
                "plain Vec/Box helper set unexpectedly pulled `{forbidden}`: {closure:?}"
            );
        }
        for trigger in ["scale_scalar", "byte_sign", "read_byte", "write_byte"] {
            let direct: BTreeSet<String> = [trigger.to_owned()].into_iter().collect();
            let trigger_closure = helper_closure(&direct);
            assert!(
                trigger_closure.contains("_bv_enable"),
                "`{trigger}` must pull `_bv_enable`: {trigger_closure:?}"
            );
        }
    }

    #[test]
    fn referenced_members_skips_strings_templates_comments_and_regex() {
        let js = r#"
const a = "__rt.not_a_helper";
const b = '__rt.also_fake';
const c = "escaped \" __rt.escaped_fake";
// __rt.comment
/* __rt.block */
const d = `__rt.tpl`;
const e = `escaped \${__rt.esc_tpl} ${__rt.inside_tpl}`;
const f = `${ { k: 1 } } __rt.after_obj ${`inner ${__rt.nested_tpl} __rt.fake_inner`} __rt.fake_outer`;
const g = /__rt.regex/;
const h = /[a/]__rt.in_class/gi;
if (cond) /__rt.after_if/.test(s);
function r() { return /__rt.after_ret/.test(s); }
const div1 = (x + y) / __rt.after_div();
const div2 = x / __rt.after_ident_div();
const div3 = x++ / __rt.after_inc_div();
const div4 = obj.return / __rt.after_prop_div();
const arr = [...__rt.spread];
foo__rt.bar();
obj.__rt.prop();
obj.globalThis.__rt.prop2();
λ__rt.unicode_prefix();
__rt.real();
globalThis.__rt.global_real();
"#;
        let expected: BTreeSet<String> = [
            "inside_tpl",
            "nested_tpl",
            "after_div",
            "after_ident_div",
            "after_inc_div",
            "after_prop_div",
            "spread",
            "real",
            "global_real",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(referenced_members(js), expected);
    }

    #[test]
    fn shim_index_skips_lexical_bindings_in_comments_strings_and_properties() {
        let source = r#"globalThis.__rt = {
};
globalThis.__rt.owner = () => 0;
const localHelper = () => 42;
globalThis.__rt.clean = (obj) => {
  // localHelper
  /* localHelper */
  const s = "localHelper";
  const t = `localHelper`;
  const r = /localHelper/;
  return [s, t, r, obj.localHelper];
};
globalThis.__rt.tpl_caller = () => `${localHelper()}`;
"#;
        assert_eq!(
            shim_helper_closure(source, &BTreeSet::from(["clean".to_owned()])),
            BTreeSet::from(["clean".to_owned()])
        );
        assert_eq!(
            shim_helper_closure(source, &BTreeSet::from(["tpl_caller".to_owned()])),
            BTreeSet::from(["owner".to_owned(), "tpl_caller".to_owned()])
        );
    }

    #[test]
    fn bstr_and_byte_store_closures_do_not_leak_unrelated_helpers() {
        let units = helper_closure(&BTreeSet::from(["_bstr_units".to_owned()]));
        for forbidden in ["bytes_str", "_ASCII_CHUNK", "_decoder"] {
            assert!(
                !units.contains(forbidden),
                "`_bstr_units` unexpectedly pulled `{forbidden}`: {units:?}"
            );
        }
        assert!(
            !helper_program(&BTreeSet::from(["_bstr_units".to_owned()]))
                .contains("_bstr_utf8_to_latin1"),
            "`_bstr_units` should not carry `bstr_in`'s `_bstr_utf8_to_latin1` helper"
        );

        let bstr_in = helper_closure(&BTreeSet::from(["bstr_in".to_owned()]));
        for forbidden in ["bytes_str", "_ASCII_CHUNK", "_decoder"] {
            assert!(
                !bstr_in.contains(forbidden),
                "`bstr_in` unexpectedly pulled `{forbidden}`: {bstr_in:?}"
            );
        }

        let bstr_out = helper_closure(&BTreeSet::from(["bstr_out".to_owned()]));
        assert!(
            !bstr_out.contains("bytes_is_ascii"),
            "`bstr_out` unexpectedly pulled `bytes_is_ascii`: {bstr_out:?}"
        );

        let bstr_utf8_bytes = helper_closure(&BTreeSet::from(["bstr_utf8_bytes".to_owned()]));
        assert!(
            !bstr_utf8_bytes.contains("_bstr_sub_reset"),
            "`bstr_utf8_bytes` unexpectedly pulled `_bstr_sub_reset`: {bstr_utf8_bytes:?}"
        );

        let bstr_of = helper_closure(&BTreeSet::from(["bstr_of".to_owned()]));
        for forbidden in ["bytes_str", "_ASCII_CHUNK", "_decoder"] {
            assert!(
                !bstr_of.contains(forbidden),
                "`bstr_of` unexpectedly pulled `{forbidden}`: {bstr_of:?}"
            );
        }
        assert!(
            !helper_program(&BTreeSet::from(["bstr_of".to_owned()])).contains("_bstr_buf_from"),
            "`bstr_of` / `_bstr_sub_reset` should not carry `bstr_bytes`'s `_bstr_buf_from` helper"
        );

        let byte_store = helper_closure(&BTreeSet::from(["_byte_store".to_owned()]));
        assert!(
            !byte_store.contains("_byte_load"),
            "`_byte_store` unexpectedly pulled `_byte_load`: {byte_store:?}"
        );
    }
}
