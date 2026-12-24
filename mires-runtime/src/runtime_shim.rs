//! Index the embedded [`SHIM`] once. Helper pricing and runtime extraction need
//! the same statement boundaries and transitive dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use mires_object::jslex::{self, TokenKind};

static SHIM_MEMBERS_PARSES: AtomicU64 = AtomicU64::new(0);
static SHIM_CLOSURE_CALLS: AtomicU64 = AtomicU64::new(0);

/// Returns `(members_parses, closure_calls)` observed in this process.
pub fn shim_counts() -> (u64, u64) {
    (
        SHIM_MEMBERS_PARSES.load(Ordering::Relaxed),
        SHIM_CLOSURE_CALLS.load(Ordering::Relaxed),
    )
}

macro_rules! define_shim_parts {
    ($($file:literal),+ $(,)?) => {
        /// Ordered `(filename, source)` registry of the modular `runtime/shim/*.js` fragments.
        ///
        /// Matches `runtime/shim/manifest.json` in exact declaration order and concatenates
        /// byte-for-byte into [`SHIM`].
        pub const SHIM_PARTS: &[(&str, &str)] = &[
            $(($file, include_str!(concat!("../../runtime/shim/", $file))),)+
        ];

        /// The consumer-side runtime, whose members price helper closures and supply emitted shims.
        ///
        /// Assembled directly from the modular `runtime/shim/*.js` sources so Cargo tracks every
        /// fragment automatically without a `build.rs`.
        pub const SHIM: &str = concat!(
            $(include_str!(concat!("../../runtime/shim/", $file)),)+
        );
    };
}

define_shim_parts!(
    "00_core.js",
    "01_slots_boxes.js",
    "02_addrs.js",
    "03_ptr_ops.js",
    "04_views_arrays.js",
    "05_pod_views.js",
    "06_utf8_bstr.js",
    "07_num_fmt_parse.js",
    "08_heap.js",
    "09_host_async.js",
    "10_native_collections.js",
    "11_std_interop.js",
    "12_table_decoders.js",
    "13_world2_heap.js",
    "14_devtools_formatters.js",
);

/// SHA-256 hex digest of the bundled `runtime/shim.js` source.
pub fn runtime_source_sha256() -> String {
    mires_jsast::artifact::sha256(SHIM.as_bytes())
}

pub fn helper_bytes() -> BTreeMap<String, u64> {
    shim()
        .members
        .iter()
        .map(|(name, source)| (name.clone(), source.len() as u64))
        .collect()
}

pub fn helper_closure(direct: &BTreeSet<String>) -> BTreeSet<String> {
    shim().closure(direct)
}

/// Every runtime helper directly mentioned by a compact program.
pub fn runtime_members(program: &str) -> BTreeSet<String> {
    referenced_members(program)
}

/// Deterministic source for the transitive runtime-helper closure of `direct`.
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
pub fn shim() -> &'static ShimIndex {
    static SHIM_INDEX: OnceLock<ShimIndex> = OnceLock::new();
    SHIM_INDEX.get_or_init(|| ShimIndex::of(SHIM))
}

/// Typed index identifying a single canonical member defined in a [`ShimIndex`], ordered by its
/// declaration position in `runtime/shim.js`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ShimMemberId(u32);

impl ShimMemberId {
    /// Zero-based declaration-order index into [`ShimIndex::order`].
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Raw `u32` representation of this declaration-order index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Structural classification of a top-level `let` declaration in a runtime shim.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TopLevelLetKind {
    /// Single-declarator boolean flag initialized to literal `false` (`let <name> = false;`),
    /// eligible for dead-flag folding to `const <name> = false;` and branch pruning when never
    /// written in the active runtime closure.
    FalseInit,
    /// General mutable top-level binding (`let <name> = ...;`, `let <name>;`, multi-declarator,
    /// or destructuring), lowered to `var` in lexical shims to eliminate top-level TDZ checks.
    MutableState,
}

/// Structural kind of a top-level lexical helper declaration attached to a runtime shim member.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ShimDeclKind {
    /// Top-level `const` declaration.
    Const,
    /// Top-level `let` declaration, structurally classified by initializer shape.
    Let(TopLevelLetKind),
    /// Top-level `var` declaration.
    Var,
    /// Top-level `function` declaration.
    Function,
}

/// Metadata for a top-level lexical helper binding owned by a runtime shim member.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ShimLexicalBinding {
    /// Owning runtime member (`globalThis.__rt.<owner>`) that carries this declaration.
    pub owner: ShimMemberId,
    /// Structural declaration kind.
    pub kind: ShimDeclKind,
}

/// A structurally parsed top-level declaration (`const`, `let`, `var`, or `function`) with the byte
/// span of its introducing keyword and its bound ASCII identifiers.
pub(crate) struct TopLevelDecl<'a> {
    pub(crate) kw_start: usize,
    pub(crate) kw_end: usize,
    pub(crate) kind: ShimDeclKind,
    pub(crate) names: Vec<&'a str>,
}

pub struct ShimIndex {
    /// Member names in original `runtime/shim.js` declaration order.
    pub order: Vec<String>,
    /// Every member's statement, by name (parsed by `shim_members_ordered`).
    pub members: BTreeMap<String, String>,
    /// Member name -> declaration-order [`ShimMemberId`].
    name_to_id: BTreeMap<String, ShimMemberId>,
    /// Top-level lexical helper bindings (`const`/`let`/`var`/`function`) -> owning member + kind.
    bindings: BTreeMap<String, ShimLexicalBinding>,
    /// Per-member top-level lexical declarations in declaration order, indexed by
    /// [`ShimMemberId::index`].
    member_decls: Vec<Vec<(String, ShimDeclKind)>>,
    /// The members each member's statement reaches directly: the runtime members it references,
    /// and the owner of every lexical helper binding it mentions.
    dependencies: BTreeMap<String, BTreeSet<String>>,
    /// Pre-resolved known dependency [`ShimMemberId`]s indexed by [`ShimMemberId::index`].
    dep_ids: Vec<Vec<ShimMemberId>>,
    /// Any undefined `__rt.<name>` dependencies referenced directly by each member, indexed by
    /// [`ShimMemberId::index`].
    unknown_deps: Vec<Vec<String>>,
}

impl ShimIndex {
    /// Parses `source` into an indexed member and dependency table.
    pub fn of(source: &str) -> ShimIndex {
        let (order, members) = shim_members_ordered(source);
        let name_to_id: BTreeMap<String, ShimMemberId> = order
            .iter()
            .enumerate()
            .map(|(idx, name)| {
                let id = u32::try_from(idx).expect("shim member count exceeds u32::MAX");
                (name.clone(), ShimMemberId(id))
            })
            .collect();
        // Lexical helper declarations travel with the runtime member preceding them, even when
        // another member calls them. Parse them structurally via `jslex` rather than line prefixes.
        let mut bindings = BTreeMap::new();
        let mut member_decls = Vec::with_capacity(order.len());
        for (idx, name) in order.iter().enumerate() {
            let owner =
                ShimMemberId(u32::try_from(idx).expect("shim member count exceeds u32::MAX"));
            let statement = &members[name];
            let mut own_decls = Vec::new();
            for decl in scan_top_level_decls(statement) {
                for binding in decl.names {
                    bindings.insert(
                        binding.to_owned(),
                        ShimLexicalBinding {
                            owner,
                            kind: decl.kind,
                        },
                    );
                    own_decls.push((binding.to_owned(), decl.kind));
                }
            }
            member_decls.push(own_decls);
        }
        let mut index = ShimIndex {
            order,
            members,
            name_to_id,
            bindings,
            member_decls,
            dependencies: BTreeMap::new(),
            dep_ids: Vec::new(),
            unknown_deps: Vec::new(),
        };
        index.dependencies = index
            .members
            .iter()
            .map(|(name, statement)| (name.clone(), index.statement_dependencies(statement)))
            .collect();
        let mut dep_ids = Vec::with_capacity(index.order.len());
        let mut unknown_deps = Vec::with_capacity(index.order.len());
        for name in &index.order {
            let mut known = Vec::new();
            let mut unknown = Vec::new();
            if let Some(deps) = index.dependencies.get(name) {
                for dep in deps {
                    if let Some(&id) = index.name_to_id.get(dep) {
                        known.push(id);
                    } else {
                        unknown.push(dep.clone());
                    }
                }
            }
            dep_ids.push(known);
            unknown_deps.push(unknown);
        }
        index.dep_ids = dep_ids;
        index.unknown_deps = unknown_deps;
        index
    }

    /// Looks up the typed [`ShimMemberId`] for a member name defined in this shim.
    #[must_use]
    pub fn member_id(&self, name: &str) -> Option<ShimMemberId> {
        self.name_to_id.get(name).copied()
    }

    /// Returns the member name for a valid [`ShimMemberId`] from this index.
    #[must_use]
    pub fn member_name(&self, id: ShimMemberId) -> &str {
        self.order[id.index()].as_str()
    }

    /// Returns the source statement for a valid [`ShimMemberId`] from this index.
    #[must_use]
    pub fn member_source(&self, id: ShimMemberId) -> &str {
        self.members[self.member_name(id)].as_str()
    }

    /// Iterates every [`ShimMemberId`] in original `runtime/shim.js` declaration order.
    pub fn member_ids(&self) -> impl ExactSizeIterator<Item = ShimMemberId> {
        (0..self.order.len()).map(|idx| ShimMemberId(idx as u32))
    }

    /// Looks up the structurally classified top-level lexical binding metadata (`owner` +
    /// [`ShimDeclKind`]) for a helper identifier declared inside this shim.
    #[must_use]
    pub fn lexical_binding(&self, name: &str) -> Option<ShimLexicalBinding> {
        self.bindings.get(name).copied()
    }

    /// Returns every top-level lexical binding `(name, kind)` attached to `id` in declaration order.
    #[must_use]
    pub fn member_lexical_bindings(&self, id: ShimMemberId) -> &[(String, ShimDeclKind)] {
        self.member_decls[id.index()].as_slice()
    }

    /// Collects every structurally classified [`TopLevelLetKind::FalseInit`] binding name owned by
    /// any member in `members`.
    #[must_use]
    pub fn false_init_let_candidates<'a>(
        &self,
        members: impl IntoIterator<Item = &'a str>,
    ) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for name in members {
            let Some(id) = self.member_id(name) else {
                continue;
            };
            for (binding, kind) in &self.member_decls[id.index()] {
                if *kind == ShimDeclKind::Let(TopLevelLetKind::FalseInit) {
                    out.insert(binding.clone());
                }
            }
        }
        out
    }

    /// Direct runtime member dependencies of any JS statement (both `(globalThis.)?__rt.<member>`
    /// references and top-level lexical helper bindings owned by another runtime member).
    pub fn statement_dependencies(&self, statement: &str) -> BTreeSet<String> {
        let mut dependencies = BTreeSet::new();
        scan_js(statement, |event| match event {
            JsScanEvent::RtMember(member) => {
                dependencies.insert(member.to_owned());
            }
            JsScanEvent::Ident(token) => {
                if let Some(binding) = self.bindings.get(token) {
                    dependencies.insert(self.member_name(binding.owner).to_owned());
                }
            }
        });
        dependencies
    }

    /// `direct` and every member it transitively depends on. A name that is not a member is
    /// kept and has no dependencies.
    ///
    /// Prefer [`Self::try_closure`] or [`Self::try_closure_ids`] when unknown member references
    /// must be rejected instead of silently retained.
    pub fn closure(&self, direct: &BTreeSet<String>) -> BTreeSet<String> {
        SHIM_CLOSURE_CALLS.fetch_add(1, Ordering::Relaxed);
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

    /// Validated transitive closure over typed [`ShimMemberId`]s.
    ///
    /// Returns every reachable [`ShimMemberId`] in declaration order, or `Err(missing)` listing
    /// every sorted, deduplicated unknown member reached directly or transitively.
    pub fn try_closure_ids(
        &self,
        direct: &BTreeSet<String>,
    ) -> Result<BTreeSet<ShimMemberId>, Vec<String>> {
        SHIM_CLOSURE_CALLS.fetch_add(1, Ordering::Relaxed);
        let mut visited = vec![false; self.order.len()];
        let mut queue: Vec<ShimMemberId> = Vec::with_capacity(direct.len());
        let mut missing: BTreeSet<String> = BTreeSet::new();

        for name in direct {
            if let Some(id) = self.member_id(name) {
                if !visited[id.index()] {
                    visited[id.index()] = true;
                    queue.push(id);
                }
            } else {
                missing.insert(name.clone());
            }
        }

        while let Some(id) = queue.pop() {
            for unknown in &self.unknown_deps[id.index()] {
                missing.insert(unknown.clone());
            }
            for &dep in &self.dep_ids[id.index()] {
                if !visited[dep.index()] {
                    visited[dep.index()] = true;
                    queue.push(dep);
                }
            }
        }

        if !missing.is_empty() {
            return Err(missing.into_iter().collect());
        }

        let ids = visited
            .into_iter()
            .enumerate()
            .filter_map(|(idx, seen)| seen.then_some(ShimMemberId(idx as u32)))
            .collect();
        Ok(ids)
    }

    /// Validated transitive closure of `direct`, rejecting any unknown direct or transitive
    /// member instead of silently retaining it as [`Self::closure`] does.
    pub fn try_closure(&self, direct: &BTreeSet<String>) -> Result<BTreeSet<String>, Vec<String>> {
        let ids = self.try_closure_ids(direct)?;
        Ok(ids
            .into_iter()
            .map(|id| self.member_name(id).to_owned())
            .collect())
    }
}

// The initial object literal groups several members. Subsequent top-level
// assignments each start a new member after any leading comments.
fn shim_members_ordered(source: &str) -> (Vec<String>, BTreeMap<String, String>) {
    SHIM_MEMBERS_PARSES.fetch_add(1, Ordering::Relaxed);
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
/// comments, and regular expression literals.
pub fn referenced_members(source: &str) -> BTreeSet<String> {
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

/// Scans JavaScript source once outside string literals, template literal text, comments, and
/// regular expression literals, emitting [`JsScanEvent::RtMember`] for every
/// `(globalThis.)?__rt.<name>` reference and [`JsScanEvent::Ident`] for every standalone
/// (non-property-access) identifier.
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

    let mut rt_state = RtState::None;
    jslex::for_each_non_trivia_token(source, |tok, text| match tok.kind {
        TokenKind::Ident => {
            let was_after_dot = matches!(
                rt_state,
                RtState::Dot | RtState::GlobalThisDot | RtState::RtDot
            );
            if rt_state == RtState::RtDot {
                if jslex::is_ascii_ident(text) {
                    on_event(JsScanEvent::RtMember(text));
                }
                rt_state = RtState::None;
            } else if rt_state == RtState::GlobalThisDot && text == "__rt" {
                rt_state = RtState::Rt;
            } else if !was_after_dot {
                if jslex::is_ascii_ident(text) {
                    on_event(JsScanEvent::Ident(text));
                }
                rt_state = match text {
                    "globalThis" => RtState::GlobalThis,
                    "__rt" => RtState::Rt,
                    _ => RtState::None,
                };
            } else {
                rt_state = RtState::None;
            }
        }
        TokenKind::Punct if matches!(text, "." | "?.") => {
            rt_state = match rt_state {
                RtState::GlobalThis => RtState::GlobalThisDot,
                RtState::Rt => RtState::RtDot,
                _ => RtState::Dot,
            };
        }
        _ => {
            rt_state = RtState::None;
        }
    });
}

#[derive(Clone, Copy)]
struct ScannedTopTok {
    token: jslex::Token,
    at_top_level: bool,
}

fn prev_continues_expr(prev_text: &str) -> bool {
    matches!(
        prev_text,
        "." | "?."
            | "="
            | ","
            | ":"
            | "?"
            | "=>"
            | "&&"
            | "||"
            | "??"
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "("
            | "["
            | "return"
            | "throw"
    )
}

fn is_top_level_decl_start(source: &str, tokens: &[ScannedTopTok], idx: usize, kw: &str) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = tokens[idx - 1].token;
    let prev_text = prev.text(source);
    if prev.kind == TokenKind::Punct && matches!(prev_text, ";" | "}") {
        return true;
    }
    if prev.kind == TokenKind::Ident && prev_text == "export" {
        return true;
    }
    if kw == "function" && prev.kind == TokenKind::Ident && prev_text == "async" {
        return is_top_level_decl_start(source, tokens, idx - 1, "async");
    }
    jslex::contains_line_terminator(&source[prev.end..tokens[idx].token.start])
        && !prev_continues_expr(prev_text)
}

fn parse_top_level_var_decl_list<'a>(
    source: &'a str,
    tokens: &[ScannedTopTok],
    kw_idx: usize,
) -> (Vec<&'a str>, usize, bool) {
    let mut names = Vec::new();
    let mut p = kw_idx + 1;
    let mut expect_binding = true;
    while p < tokens.len() {
        let cur = tokens[p];
        let text = cur.token.text(source);
        if expect_binding {
            if cur.at_top_level && cur.token.kind == TokenKind::Ident && jslex::is_ascii_ident(text)
            {
                names.push(text);
                expect_binding = false;
                p += 1;
                continue;
            }
            if cur.at_top_level && cur.token.kind == TokenKind::Punct && matches!(text, "[" | "{") {
                // Skip destructuring pattern tokens until returning to top level.
                p += 1;
                while p < tokens.len() && !tokens[p].at_top_level {
                    p += 1;
                }
                if p < tokens.len() {
                    p += 1;
                }
                expect_binding = false;
                continue;
            }
            break;
        }
        if cur.at_top_level {
            if cur.token.kind == TokenKind::Punct {
                if text == "," {
                    expect_binding = true;
                    p += 1;
                    continue;
                }
                if text == ";" {
                    p += 1;
                    break;
                }
            } else if cur.token.kind == TokenKind::Ident
                && matches!(text, "const" | "let" | "var" | "function" | "export")
                && p > kw_idx + 1
            {
                let prev = tokens[p - 1].token;
                if jslex::contains_line_terminator(&source[prev.end..cur.token.start])
                    && !prev_continues_expr(prev.text(source))
                {
                    break;
                }
            }
        }
        p += 1;
    }

    let single_false_init = names.len() == 1
        && p == kw_idx + 5
        && tokens[kw_idx + 1].token.kind == TokenKind::Ident
        && tokens[kw_idx + 2].token.kind == TokenKind::Punct
        && tokens[kw_idx + 2].token.text(source) == "="
        && tokens[kw_idx + 3].token.kind == TokenKind::Ident
        && tokens[kw_idx + 3].token.text(source) == "false"
        && tokens[kw_idx + 4].token.kind == TokenKind::Punct
        && tokens[kw_idx + 4].token.text(source) == ";";

    (names, p, single_false_init)
}

/// Structurally scans every top-level `const`, `let`, `var`, and `function` declaration in
/// JavaScript `source` using [`mires_object::jslex`], ignoring comments, string/template/regex
/// literals, property accesses, function expressions, and nested scopes.
pub(crate) fn scan_top_level_decls(source: &str) -> Vec<TopLevelDecl<'_>> {
    let mut tokens = Vec::new();
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;

    jslex::for_each_non_trivia_token(source, |token, text| {
        let at_top_level = paren_depth == 0 && bracket_depth == 0 && brace_depth == 0;
        tokens.push(ScannedTopTok {
            token,
            at_top_level,
        });
        match token.kind {
            TokenKind::TemplateHead => brace_depth += 1,
            TokenKind::TemplateTail => brace_depth = brace_depth.saturating_sub(1),
            TokenKind::Punct => match text {
                "(" => paren_depth += 1,
                ")" => paren_depth = paren_depth.saturating_sub(1),
                "[" => bracket_depth += 1,
                "]" => bracket_depth = bracket_depth.saturating_sub(1),
                "{" => brace_depth += 1,
                "}" => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            },
            _ => {}
        }
    });

    let mut decls = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let cur = tokens[idx];
        if !cur.at_top_level || cur.token.kind != TokenKind::Ident {
            idx += 1;
            continue;
        }
        let kw = cur.token.text(source);
        if !matches!(kw, "const" | "let" | "var" | "function")
            || !is_top_level_decl_start(source, &tokens, idx, kw)
        {
            idx += 1;
            continue;
        }

        if kw == "function" {
            let mut name_idx = idx + 1;
            if name_idx < tokens.len()
                && tokens[name_idx].token.kind == TokenKind::Punct
                && tokens[name_idx].token.text(source) == "*"
            {
                name_idx += 1;
            }
            if name_idx < tokens.len() && tokens[name_idx].token.kind == TokenKind::Ident {
                let name = tokens[name_idx].token.text(source);
                if jslex::is_ascii_ident(name) {
                    decls.push(TopLevelDecl {
                        kw_start: cur.token.start,
                        kw_end: cur.token.end,
                        kind: ShimDeclKind::Function,
                        names: vec![name],
                    });
                }
            }
            idx += 1;
            continue;
        }

        let Some(next) = tokens.get(idx + 1) else {
            break;
        };
        let next_text = next.token.text(source);
        let next_starts_binding = (next.token.kind == TokenKind::Ident
            && jslex::is_ascii_ident(next_text))
            || (next.token.kind == TokenKind::Punct && matches!(next_text, "[" | "{"));
        if !next_starts_binding {
            idx += 1;
            continue;
        }

        let (names, end_idx, single_false_init) =
            parse_top_level_var_decl_list(source, &tokens, idx);
        let kind = match kw {
            "const" => ShimDeclKind::Const,
            "var" => ShimDeclKind::Var,
            "let" if single_false_init => ShimDeclKind::Let(TopLevelLetKind::FalseInit),
            "let" => ShimDeclKind::Let(TopLevelLetKind::MutableState),
            _ => unreachable!(),
        };
        decls.push(TopLevelDecl {
            kw_start: cur.token.start,
            kw_end: cur.token.end,
            kind,
            names,
        });
        idx = end_idx;
    }
    decls
}

/// `  name: rest` at the top of one opening-literal entry, or `None`.
fn literal_entry(line: &str) -> Option<(String, &str)> {
    let rest = line.strip_prefix("  ")?;
    if rest.starts_with(' ') {
        return None;
    }
    let colon = rest.find(':')?;
    let name = &rest[..colon];
    jslex::is_ascii_ident(name).then(|| (name.to_owned(), rest[colon + 1..].trim_start()))
}

/// `globalThis.__rt.name =` at the top of one member assignment, or `None`.
fn assignment_name(line: &str) -> Option<String> {
    let rest = line.strip_prefix("globalThis.__rt.")?;
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(rest.len());
    let name = &rest[..end];
    (jslex::is_ascii_ident(name) && rest[end..].trim_start().starts_with('='))
        .then(|| name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_helper_dependencies_retain_the_owning_member() {
        let source = "globalThis.__rt = {\n};\n\
globalThis.__rt.inner = value => value;\n\
globalThis.__rt.unused = () => 0;\n\
globalThis.__rt.owner = () => 0;\n\
const localHelper = value => globalThis.__rt.inner(value);\n\
globalThis.__rt.caller = () => localHelper(7);\n";
        assert_eq!(
            shim_helper_closure(source, &BTreeSet::from(["caller".to_owned()])),
            ["caller", "inner", "owner"]
                .map(str::to_owned)
                .into_iter()
                .collect(),
        );
    }

    #[test]
    fn the_shim_members_are_priced() {
        let members = helper_bytes();
        assert_eq!(
            members.get("js_log_i32").copied(),
            Some("globalThis.__rt.js_log_i32 = (x) => console.log(x);".len() as u64)
        );
        for member in ["js_abort", "bstr_bytes", "bstr_of", "native_f64_to_string"] {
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
            BTreeSet::from(["leaf".to_owned(), "middle".to_owned(), "root".to_owned()])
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
                    .filter(|candidate| jslex::is_ascii_ident(candidate));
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
            set(&["bstr_bytes", "bstr_of", "native_f64_to_string"]),
            set(&["not_a_member", "bstr_of"]),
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
            "unscale_pod_scalar",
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
            "_w2_enable",
            "_w2_u8",
            "_w2_i8",
            "_w2_i16",
            "_w2_u16",
            "_w2_i32",
            "_w2_u32",
            "_w2_f32",
            "_w2_f64",
            "_w2_dv",
            "_w2_live",
            "w2_alloc",
            "w2_alloc_zeroed",
            "w2_static",
            "w2_realloc",
            "w2_dealloc",
            "w2_check_live",
            "w2_halloc",
            "w2_sp_push",
        ] {
            assert!(
                !closure.contains(forbidden),
                "plain Vec/Box helper set unexpectedly pulled `{forbidden}`: {closure:?}"
            );
        }
        for w2_trigger in [
            "w2_alloc",
            "w2_alloc_zeroed",
            "w2_static",
            "w2_load_i32",
            "w2_sp_push",
            "w2_check_live",
            "_w2_u8",
            "_w2_i8",
            "_w2_i16",
            "_w2_u16",
            "_w2_i32",
            "_w2_u32",
            "_w2_f32",
            "_w2_f64",
            "_w2_dv",
            "_w2_live",
        ] {
            let direct: BTreeSet<String> = [w2_trigger.to_owned()].into_iter().collect();
            let trigger_closure = helper_closure(&direct);
            assert!(
                trigger_closure.contains("_w2_enable"),
                "`{w2_trigger}` must pull `_w2_enable`: {trigger_closure:?}"
            );
        }
        // Only byte-view creators pull `_bv_enable`; raw byte reads/writes handle
        // plain and retyped buffers directly without pulling byte-view machinery.
        for trigger in [
            "scale_scalar",
            "byte_sign",
            "pod_byte_view",
            "pod_unbyte_view",
        ] {
            let direct: BTreeSet<String> = [trigger.to_owned()].into_iter().collect();
            let trigger_closure = helper_closure(&direct);
            assert!(
                trigger_closure.contains("_bv_enable"),
                "`{trigger}` must pull `_bv_enable`: {trigger_closure:?}"
            );
        }
        for reader in ["read_byte", "write_byte", "read_byte_at", "write_byte_at"] {
            let direct: BTreeSet<String> = [reader.to_owned()].into_iter().collect();
            let reader_closure = helper_closure(&direct);
            assert!(
                !reader_closure.contains("_bv_enable"),
                "`{reader}` must NOT pull `_bv_enable`: {reader_closure:?}"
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
        for forbidden in ["fstr_out", "_decoder"] {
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
        for forbidden in ["fstr_out", "_decoder"] {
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
        for forbidden in ["fstr_out", "_decoder"] {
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

    #[test]
    fn shim_lexical_helpers_have_no_cross_model_leaks() {
        let shim = shim();
        let assert_no_leaks = |seed: &str, forbidden: &[&str]| {
            assert!(
                shim.members.contains_key(seed),
                "audited shim member `{seed}` is missing from runtime/shim.js"
            );
            let closure = shim.closure(&BTreeSet::from([seed.to_owned()]));
            for &name in forbidden {
                assert!(
                    !closure.contains(name),
                    "`{seed}` closure unexpectedly pulled `{name}`: {closure:?}"
                );
            }
            closure
        };

        // Legacy UTF-16 string helpers must stay removed from `runtime/shim.js`.
        for removed in [
            "str_bytes",
            "str_bytes_mut",
            "bytes_str",
            "str_len",
            "_ASCII_CHUNK",
            "_str_memo",
            "_str_memo_clear",
            "_utf8",
            "_utf8_scratch",
            "_str_wf",
            "str_to_lowercase",
            "str_to_uppercase",
        ] {
            assert!(
                !shim.members.contains_key(removed),
                "retired UTF-16 helper `{removed}` must not reappear in runtime/shim.js"
            );
        }
        const BYTE_VIEW_HELPERS: &[&str] = &[
            "_bv_enable",
            "_byte_view",
            "_byte_load",
            "_byte_store",
            "_prep_copy",
            "_unwrap_view",
        ];
        const GENERAL_HEAP_HELPERS: &[&str] = &["alloc", "dealloc", "realloc", "_blocks", "_addrs"];
        const BSTR_CODECS: &[&str] = &[
            "bstr_in",
            "bstr_out",
            "bstr_bytes",
            "_bstr_memo",
            "_bstr_sub_reset",
            "_encoder",
            "_decoder",
        ];

        // 1) Byte-string helpers must never pull byte-view, general heap, NativeVec, or
        //    Tier-A machinery, nor leak unrelated sibling codecs.
        let units = assert_no_leaks("_bstr_units", BYTE_VIEW_HELPERS);
        assert_eq!(units, BTreeSet::from(["_bstr_units".to_owned()]));
        assert!(
            !helper_program(&BTreeSet::from(["_bstr_units".to_owned()]))
                .contains("_bstr_utf8_to_latin1"),
            "`_bstr_units` must not carry `bstr_in`'s `_bstr_utf8_to_latin1` lexical helper"
        );

        for seed in [
            "_bstr_units",
            "bstr_in",
            "bstr_out",
            "bstr_of",
            "bstr_bytes",
            "bstr_utf8_bytes",
        ] {
            assert_no_leaks(seed, BYTE_VIEW_HELPERS);
            assert_no_leaks(seed, GENERAL_HEAP_HELPERS);
            assert_no_leaks(seed, &["_nv_et", "_nv_ea", "t_alloc_arr"]);
        }
        assert_no_leaks(
            "bstr_in",
            &[
                "_decoder",
                "_bstr_memo",
                "_bstr_sub_reset",
                "bstr_out",
                "bstr_bytes",
            ],
        );
        assert_no_leaks(
            "bstr_out",
            &[
                "_encoder",
                "_bstr_memo",
                "_bstr_sub_reset",
                "bstr_in",
                "bytes_is_ascii",
                "_bstr_units",
            ],
        );
        assert_no_leaks(
            "bstr_of",
            &[
                "_encoder",
                "_decoder",
                "_bstr_memo",
                "_bstr_sub_reset",
                "bstr_in",
                "bstr_out",
                "bstr_bytes",
            ],
        );
        assert!(
            !helper_program(&BTreeSet::from(["bstr_of".to_owned()])).contains("_bstr_buf_from"),
            "`bstr_of` must not carry `bstr_bytes`'s `_bstr_buf_from` lexical helper"
        );
        assert_no_leaks(
            "bstr_utf8_bytes",
            &["_decoder", "_bstr_sub_reset", "bstr_bytes"],
        );

        // 2) `_byte_store` must stay completely self-contained (separate `_fbuf_w` scratch).
        let byte_store = assert_no_leaks("_byte_store", BSTR_CODECS);
        assert_eq!(byte_store, BTreeSet::from(["_byte_store".to_owned()]));

        // 3) Flat NativeVec (`nv_*`) helpers must stay isolated from byte-string,
        //    byte-view, general WeakMap heap, and sibling TypedArray element widths.
        for seed in [
            "nv_with_cap_u32",
            "nv_zeroed_u32",
            "nv_grow_u32",
            "nv_reserve_u32",
        ] {
            assert_no_leaks(seed, BSTR_CODECS);
            assert_no_leaks(seed, BYTE_VIEW_HELPERS);
            assert_no_leaks(seed, GENERAL_HEAP_HELPERS);
            assert_no_leaks(
                seed,
                &[
                    "_boxes",
                    "nv_with_cap_u8",
                    "nv_with_cap_f64",
                    "nv_grow_u8",
                    "nv_reserve_f64",
                ],
            );
        }

        // 4) Native `{ s, cap }` String (`nstr_*`) helpers must stay isolated from
        //    byte-string codecs/memos, byte-views, and the general heap (with `nstr_into_vec`
        //    only referencing `_blocks` behind an elidable `!== null` guard for `!typed_heap`
        //    `String::into_bytes` soundness).
        for seed in [
            "nstr_with_cap",
            "nstr_reserve",
            "nstr_into_nvec",
            "nstr_ascii_lower",
            "nstr_ascii_upper",
            "nstr_repeat",
        ] {
            assert_no_leaks(seed, BSTR_CODECS);
            assert_no_leaks(seed, BYTE_VIEW_HELPERS);
            assert_no_leaks(seed, GENERAL_HEAP_HELPERS);
            assert_no_leaks(seed, &["_boxes"]);
        }
        assert_no_leaks("nstr_into_vec", BSTR_CODECS);
        assert_no_leaks("nstr_into_vec", BYTE_VIEW_HELPERS);
        assert_no_leaks(
            "nstr_into_vec",
            &["alloc", "dealloc", "realloc", "_addrs", "_boxes"],
        );
        assert_no_leaks("nstr_ascii_lower", &["nstr_ascii_upper"]);
        assert_no_leaks("nstr_ascii_upper", &["nstr_ascii_lower"]);

        // 4b) Compact constant-table decoders stay completely self-contained.
        for decoder in ["hex_u8", "hex_u8_tuples", "hex_u64", "av46_pairs"] {
            let closure = assert_no_leaks(decoder, GENERAL_HEAP_HELPERS);
            assert_eq!(closure, BTreeSet::from([decoder.to_owned()]));
        }

        // 5) Tier-A typed heap (`t_*`) helpers must stay isolated from string models,
        //    byte-views, and the slow-path general WeakMap heap.
        for seed in [
            "t_alloc_arr",
            "t_alloc_z",
            "t_box_new_tracked",
            "t_realloc_ta",
            "t_realloc_arr",
        ] {
            assert_no_leaks(seed, BSTR_CODECS);
            assert_no_leaks(seed, BYTE_VIEW_HELPERS);
            assert_no_leaks(seed, GENERAL_HEAP_HELPERS);
        }
        for seed in [
            "t_box_new_blk",
            "t_box_new_blk_tracked",
            "t_alloc_ta_blk",
            "t_alloc_arr_blk",
        ] {
            assert_no_leaks(seed, BSTR_CODECS);
            assert_no_leaks(seed, BYTE_VIEW_HELPERS);
            assert_no_leaks(seed, &["alloc", "dealloc", "realloc", "_addrs"]);
            if seed != "t_box_new_blk_tracked" {
                assert_no_leaks(seed, &["_boxes"]);
            }
        }

        // 6) Monomorphic `slice_sort_*` helpers stay mutually isolated and `slice_sort_val`
        //    must stay completely self-contained (zero `_boxes` or `_blk_get` dependencies).
        let sort_val = assert_no_leaks(
            "slice_sort_val",
            &[
                "slice_sort",
                "slice_sort_ind",
                "slice_sort_str",
                "_boxes",
                "_blk_get",
            ],
        );
        assert_eq!(sort_val, BTreeSet::from(["slice_sort_val".to_owned()]));
        for seed in ["slice_sort_ind", "slice_sort_str"] {
            assert_no_leaks(seed, BSTR_CODECS);
            assert_no_leaks(seed, BYTE_VIEW_HELPERS);
            assert_no_leaks(
                seed,
                &["alloc", "dealloc", "realloc", "_addrs", "slice_sort"],
            );
        }
        assert_no_leaks("slice_sort_ind", &["slice_sort_val", "slice_sort_str"]);
        assert_no_leaks("slice_sort_str", &["slice_sort_val", "slice_sort_ind"]);

        // 7) `cb_fn` only depends on `_drop_fr` and never leaks unrelated heap/codec helpers.
        let cb_fn = assert_no_leaks("cb_fn", BSTR_CODECS);
        assert_no_leaks("cb_fn", BYTE_VIEW_HELPERS);
        assert_no_leaks("cb_fn", GENERAL_HEAP_HELPERS);
        assert_eq!(
            cb_fn,
            BTreeSet::from(["cb_fn".to_owned(), "_drop_fr".to_owned()])
        );
    }

    fn has_non_abort_throw(source: &str) -> bool {
        let mut tokens: Vec<(TokenKind, &str)> = Vec::new();
        jslex::for_each_non_trivia_token(source, |tok, text| {
            tokens.push((tok.kind, text));
        });
        for (i, &(kind, text)) in tokens.iter().enumerate() {
            if kind != TokenKind::Ident || text != "throw" {
                continue;
            }
            if i > 0 && tokens[i - 1] == (TokenKind::Punct, ".") {
                continue;
            }
            if tokens.get(i + 1) == Some(&(TokenKind::Punct, ":")) {
                continue;
            }
            let rest = &tokens[i + 1..];
            let is_short_abort = matches!(
                rest.get(..4),
                Some([
                    (TokenKind::Ident, "__rt"),
                    (TokenKind::Punct, "."),
                    (TokenKind::Ident, "abort_error"),
                    (TokenKind::Punct, "("),
                ])
            );
            let is_global_abort = matches!(
                rest.get(..6),
                Some([
                    (TokenKind::Ident, "globalThis"),
                    (TokenKind::Punct, "."),
                    (TokenKind::Ident, "__rt"),
                    (TokenKind::Punct, "."),
                    (TokenKind::Ident, "abort_error"),
                    (TokenKind::Punct, "("),
                ])
            );
            if !is_short_abort && !is_global_abort {
                return true;
            }
        }
        false
    }

    #[test]
    fn prune_invoke_non_throwing_allowlist_matches_real_shim_members() {
        let shim = shim();

        // 1) Zero duplicate member definitions in `runtime/shim.js`.
        let lines: Vec<&str> = SHIM.lines().collect();
        let open = lines
            .iter()
            .position(|line| line.starts_with("globalThis.__rt = {"))
            .expect("opening literal");
        let close = lines[open..]
            .iter()
            .position(|line| *line == "};")
            .map(|offset| open + offset)
            .expect("closing brace");
        let mut seen = BTreeSet::new();
        for line in &lines[open + 1..close] {
            if let Some((name, _)) = literal_entry(line) {
                assert!(
                    seen.insert(name.clone()),
                    "duplicate opening-literal member `{name}` in runtime/shim.js"
                );
            }
        }
        for line in &lines[close + 1..] {
            if let Some(name) = assignment_name(line) {
                assert!(
                    seen.insert(name.clone()),
                    "duplicate top-level member `{name}` in runtime/shim.js"
                );
            }
        }
        assert_eq!(seen.len(), shim.order.len());
        assert_eq!(seen.len(), shim.members.len());

        // 2) Every `__rt.<name>` referenced inside `runtime/shim.js` exists in `shim.members`.
        for (owner, statement) in &shim.members {
            for target in referenced_members(statement) {
                assert!(
                    shim.members.contains_key(&target),
                    "shim member `{owner}` references undefined `__rt.{target}`"
                );
            }
        }

        // 3) Sanity-check the non-abort throw scanner against known throwing helpers.
        for throwing in [
            "bstr_utf8_bytes",
            "bstr_str_in",
            "fstr_str_in",
            "js_panic_error",
            "u8array_length",
        ] {
            let src = shim
                .members
                .get(throwing)
                .unwrap_or_else(|| panic!("expected throwing member `{throwing}` in shim.js"));
            assert!(
                has_non_abort_throw(src),
                "throw scanner must detect bare throw in `{throwing}`"
            );
        }

        // 4) Deliberately excluded throwing / callback / Proxy helpers must exist in shim.js
        //    and MUST NOT be accepted by `rt_helper::is_non_throwing_sysroot_member`.
        const EXCLUDED_THROWING: &[&str] = &[
            "bstr_utf8_bytes",
            "bstr_str_in",
            "fstr_str_in",
            "bstr_ref",
            "bstr_ref_in",
            "bstr_sub",
            "bstr_sub_from",
            "bstr_sub_to",
            "js_panic_error",
            "js_catch_unwind",
            "nstr_with_cap",
            "nstr_reserve",
            "nstr_repeat",
            "nv_with_cap_u32",
            "nv_grow_u32",
            "nv_reserve_u32",
            "u8array_length",
            "u8array_into_bytes",
            "host_add",
            "host_spawn",
        ];
        for &excluded in EXCLUDED_THROWING {
            assert!(
                shim.members.contains_key(excluded),
                "excluded throwing member `{excluded}` is missing from runtime/shim.js"
            );
            assert!(
                !crate::rt_helper::is_non_throwing_sysroot_member(excluded),
                "throwing/callback/Proxy helper `{excluded}` must never enter non-throwing allowlist"
            );
        }

        // 5) Representative core shim members across every allowlisted family must exist in
        //    `shim.members` and remain accepted by `is_non_throwing_sysroot_member`.
        for expected in [
            "alloc",
            "dealloc",
            "realloc",
            "alloc_zeroed",
            "alloc_error",
            "js_abort",
            "abort_error",
            "copy",
            "copy_nonoverlapping",
            "write_bytes",
            "compare_bytes",
            "overwrite",
            "_put",
            "box",
            "slice_from_parts",
            "sfp",
            "fstr_out",
            "bstr_in",
            "bstr_out",
            "bstr_of",
            "bstr_bytes",
            "bstr_get",
            "bstr_trim",
            "nstr_into_vec",
            "nstr_ascii_lower",
            "nstr_ascii_upper",
            "t_box_new_tracked",
            "t_alloc_arr",
            "t_alloc_z",
            "t_realloc_ta",
            "t_realloc_arr",
            "t_dealloc_maybe",
            "nv_box_track_slot",
            "nv_try_reserve_ta",
            "nv_try_reserve_arr",
            "nv_shrink_ta",
            "nv_shrink_arr",
        ] {
            assert!(
                shim.members.contains_key(expected),
                "allowlisted shim member `{expected}` was removed or renamed in runtime/shim.js"
            );
            assert!(
                crate::rt_helper::is_non_throwing_sysroot_member(expected),
                "expected `{expected}` to remain in non-throwing allowlist"
            );
        }

        // 6) Every real shim member accepted by `is_non_throwing_sysroot_member` must
        //    have a transitive closure free of bare non-abort throws and excluded helpers.
        let allowlisted_real: Vec<&str> = shim
            .members
            .keys()
            .map(String::as_str)
            .filter(|name| crate::rt_helper::is_non_throwing_sysroot_member(name))
            .collect();
        assert!(
            allowlisted_real.len() >= 150,
            "expected at least 150 allowlisted real shim members, found {}",
            allowlisted_real.len()
        );
        for name in allowlisted_real {
            let closure = shim.closure(&BTreeSet::from([name.to_owned()]));
            for dep in &closure {
                assert!(
                    !EXCLUDED_THROWING.contains(&dep.as_str()),
                    "allowlisted non-throwing member `{name}` transitively reaches excluded `{dep}`"
                );
                if let Some(src) = shim.members.get(dep) {
                    assert!(
                        !has_non_abort_throw(src),
                        "allowlisted non-throwing member `{name}` transitively reaches non-abort \
                         `throw` in `{dep}`"
                    );
                }
            }
        }
    }

    #[test]
    fn shim_member_id_and_try_closure_validate_direct_and_transitive_members() {
        let shim = shim();
        assert_eq!(shim.member_ids().len(), shim.order.len());
        for (idx, id) in shim.member_ids().enumerate() {
            assert_eq!(id.index(), idx);
            let name = shim.member_name(id);
            assert_eq!(name, shim.order[idx]);
            assert_eq!(shim.member_id(name), Some(id));
            assert_eq!(shim.member_source(id), shim.members[name]);
        }
        assert_eq!(shim.member_id("definitely_not_a_member"), None);

        // Valid closure matches `closure` identically and preserves declaration order on IDs.
        let valid_direct = BTreeSet::from(["js_catch_unwind".to_owned(), "bstr_in".to_owned()]);
        let expected = shim.closure(&valid_direct);
        assert_eq!(shim.try_closure(&valid_direct), Ok(expected.clone()));
        let ids = shim
            .try_closure_ids(&valid_direct)
            .expect("valid closure IDs");
        let id_names: Vec<&str> = ids.iter().map(|&id| shim.member_name(id)).collect();
        let expected_order: Vec<&str> = shim
            .order
            .iter()
            .filter(|name| expected.contains(*name))
            .map(String::as_str)
            .collect();
        assert_eq!(id_names, expected_order);

        // Direct unknown member is rejected (sorted, deduplicated) instead of silently retained.
        let bad_direct = BTreeSet::from([
            "bstr_in".to_owned(),
            "missing_z".to_owned(),
            "missing_a".to_owned(),
        ]);
        assert_eq!(
            shim.try_closure(&bad_direct),
            Err(vec!["missing_a".to_owned(), "missing_z".to_owned()])
        );

        // Transitive unknown member is also rejected.
        let synthetic = ShimIndex::of(
            "globalThis.__rt = {\n};\n\
             globalThis.__rt.ok = () => __rt.dangling_dep();\n",
        );
        assert_eq!(
            synthetic.try_closure(&BTreeSet::from(["ok".to_owned()])),
            Err(vec!["dangling_dep".to_owned()])
        );
    }

    #[test]
    fn ptr_prop_tags_match_runtime_shim_bidirectionally() {
        use mires_jsast::ptr::PtrProp;

        // Scan every `$`-prefixed property accessed via `.` / `?.` or defined as an object literal
        // property key (`{ $x:` / `, $x:`) outside comments/strings/regexes in `runtime/shim.js`.
        let mut tokens: Vec<(TokenKind, &str)> = Vec::new();
        jslex::for_each_non_trivia_token(SHIM, |tok, text| {
            tokens.push((tok.kind, text));
        });

        let mut shim_props: BTreeSet<&str> = BTreeSet::new();
        for (i, &(kind, text)) in tokens.iter().enumerate() {
            if kind != TokenKind::Ident || !text.starts_with('$') || text.len() < 2 {
                continue;
            }
            let prev = i.checked_sub(1).map(|p| tokens[p]);
            let next = tokens.get(i + 1).copied();
            let is_member_access = matches!(prev, Some((TokenKind::Punct, "." | "?.")));
            let is_object_key = matches!(prev, Some((TokenKind::Punct, "{" | ",")))
                && matches!(next, Some((TokenKind::Punct, ":")));
            if is_member_access || is_object_key {
                shim_props.insert(text);
            }
        }

        let declared_props: BTreeSet<&str> = PtrProp::ALL.iter().map(|p| p.as_str()).collect();
        for &prop in PtrProp::ALL {
            assert!(
                shim_props.contains(prop.as_str()),
                "PtrProp::{prop:?} (`{}`) does not appear as a property tag in runtime/shim.js",
                prop.as_str()
            );
        }
        assert_eq!(
            shim_props, declared_props,
            "PtrProp::ALL must stay in 1:1 lockstep with `$`-prefixed property tags in runtime/shim.js"
        );
    }

    #[test]
    fn modular_shim_parts_match_manifest_and_bundle_byte_for_byte() {
        let bundled = include_str!("../../runtime/shim.js");
        assert_eq!(
            SHIM.as_bytes(),
            bundled.as_bytes(),
            "SHIM assembled from runtime/shim/*.js drifted from runtime/shim.js; \
             run `node scripts/build-shim.mjs`"
        );

        let joined: String = SHIM_PARTS.iter().map(|(_, src)| *src).collect();
        assert_eq!(joined.as_bytes(), SHIM.as_bytes());

        let manifest_raw = include_str!("../../runtime/shim/manifest.json");
        let inner = manifest_raw
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .expect("runtime/shim/manifest.json must be a JSON array");
        let manifest_names: Vec<&str> = inner
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                entry
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or_else(|| {
                        panic!("invalid JSON string entry `{entry}` in runtime/shim/manifest.json")
                    })
            })
            .collect();
        let part_names: Vec<&str> = SHIM_PARTS.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            part_names, manifest_names,
            "SHIM_PARTS filenames must match runtime/shim/manifest.json in exact order"
        );
    }

    #[test]
    fn region_and_opaque_bytes_elide_without_triggers_and_stay_sound_when_live() {
        use crate::runtime_emit::{
            emit_standalone_shim, BoxSymMode, RuntimeBundleOptions, RuntimeFormat,
        };

        let opts = RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            ..Default::default()
        };
        let set = |names: &[&str]| -> BTreeSet<String> {
            names.iter().map(|s| (*s).to_owned()).collect()
        };
        let region_members = [
            "_rg",
            "_region_of",
            "_region_find_at",
            "_region_dealloc",
            "_region_get_or_create",
            "_region_byte",
        ];
        let opaque_members = ["_op", "_opaque_bytes", "_opaque_copy", "_opaque_prop"];

        // 1) `slice_from_parts` alone must prune all region, opaque-byte, refuse-view, and heap-block machinery.
        let sfp_only = emit_standalone_shim(
            None,
            Some(&set(&["slice_from_parts", "sfp"])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit sfp_only");
        for dead in region_members.iter().chain(opaque_members.iter()).chain(
            [
                "_unscale_refuse_of",
                "_uninit_owner",
                "_blocks",
                "_split_of",
            ]
            .iter(),
        ) {
            assert!(
                !sfp_only.names.iter().any(|n| n == dead),
                "slice_from_parts/sfp unexpectedly kept `{dead}`: {:?}",
                sfp_only.names
            );
        }

        // 2) `sha2`/`chacha20poly1305`-like closure (alloc + array/slice/copy/write_bytes, no retype/scale/resolve_addr)
        //    must elide ALL multi-region, opaque-byte, and uninit-owner machinery.
        let sha2_like = emit_standalone_shim(
            None,
            Some(&set(&[
                "alloc",
                "dealloc",
                "slice_from_parts",
                "read_array",
                "array_ref",
                "write_array",
                "chunk_slice",
                "write_bytes",
                "copy",
                "copy_nonoverlapping",
                "read_byte",
                "write_byte",
                "ptr_eq",
                "addr",
                "t_dealloc_maybe",
            ])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit sha2_like");
        for dead in region_members
            .iter()
            .chain(opaque_members.iter())
            .chain(["_uninit_owner"].iter())
        {
            assert!(
                !sha2_like.names.iter().any(|n| n == dead),
                "sha2-like closure unexpectedly kept `{dead}`: {:?}",
                sha2_like.names
            );
        }

        // 3) `rustfft`-like closure (`scale` without `copy`/`_retype`) must elide both region and opaque-byte machinery.
        let rustfft_like = emit_standalone_shim(
            None,
            Some(&set(&[
                "alloc",
                "dealloc",
                "slice_from_parts",
                "scale",
                "addr",
                "ptr_eq",
            ])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit rustfft_like");
        for dead in region_members
            .iter()
            .chain(opaque_members.iter())
            .chain(["_uninit_owner"].iter())
        {
            assert!(
                !rustfft_like.names.iter().any(|n| n == dead),
                "rustfft-like closure unexpectedly kept `{dead}`: {:?}",
                rustfft_like.names
            );
        }

        // 4) `serde_json`-like closure (`alloc` + `unscale` + `copy_nonoverlapping`, no `scale`/`resolve_addr`/`_bv_enable`)
        //    must elide `_opaque_bytes` and `_uninit_owner` while retaining `_region_*` for mixed-width raw unscale.
        let serde_like = emit_standalone_shim(
            None,
            Some(&set(&[
                "alloc",
                "dealloc",
                "unscale",
                "thin",
                "copy",
                "copy_nonoverlapping",
                "slice_from_parts",
                "addr",
                "ptr_eq",
            ])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit serde_like");
        for dead in opaque_members.iter().chain(["_uninit_owner"].iter()) {
            assert!(
                !serde_like.names.iter().any(|n| n == dead),
                "serde_json-like closure unexpectedly kept `{dead}`: {:?}",
                serde_like.names
            );
        }
        assert!(serde_like
            .names
            .iter()
            .any(|n| n == "_region_get_or_create"));

        // 5) `dyn_from_raw` without `alloc` must prune `_blocks` and all `_region_*` helpers.
        let dyn_only = emit_standalone_shim(
            None,
            Some(&set(&["dyn_from_raw", "box"])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit dyn_only");
        for dead in region_members.iter().chain(["_blocks"].iter()) {
            assert!(
                !dyn_only.names.iter().any(|n| n == dead),
                "dyn_from_raw without alloc unexpectedly kept `{dead}`: {:?}",
                dyn_only.names
            );
        }

        assert!(
            !dyn_only.names.iter().any(|n| n == "_blocks"),
            "dyn_from_raw without alloc unexpectedly kept `_blocks`"
        );
    }

    #[test]
    fn bytes_hot_fast_paths_stay_tiny_and_live_region_opaque_esm_runs_in_node() {
        use crate::runtime_emit::{
            emit_inline_direct_prelude_with_box_sym, emit_standalone_shim, BoxSymMode,
            RuntimeBundleOptions, RuntimeFormat,
        };
        let opts = RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            ..Default::default()
        };
        let set = |names: &[&str]| -> BTreeSet<String> {
            names.iter().map(|s| (*s).to_owned()).collect()
        };

        // `bytes`-like direct prelude must prune `_uninit_owner`, keep `slice_from_parts` tiny
        // (no `_blk_get` or `.regions` inside its fast path), and keep `thin`/`unscale`/`dealloc`/
        // `t_dealloc_maybe`/`ptr_eq` fast paths split out of slow paths.
        let bytes_direct = set(&[
            "bstr_bytes_const",
            "hex_u8",
            "unscale",
            "abort_error",
            "alloc",
            "dealloc",
            "byte_slice_ref",
            "slice_from_parts",
            "bstr_of",
            "alloc_zeroed",
            "alloc_error",
            "ptr_is_null",
            "unproject_field_or",
            "t_realloc_ta_checked",
            "t_alloc_ta_blk",
            "t_realloc_arr_checked",
            "t_dealloc_maybe",
            "_put",
            "_view_sym",
            "_blk_get",
            "_freed",
            "_retyped",
            "copy_nonoverlapping",
            "ptr_align_mask",
            "pod_elem_view",
            "addr",
            "t_box_new_blk",
            "unwindow",
            "offset",
            "_track_field",
            "erase",
            "thin",
            "offset_from",
            "resolve_addr",
            "copy",
            "ptr_eq",
            "_track_elem",
            "js_abort",
            "bstr_out",
            "unref",
        ]);
        let bytes_esm =
            emit_standalone_shim(None, Some(&bytes_direct), RuntimeFormat::EsmModule, opts)
                .expect("emit bytes_esm");
        assert!(
            !bytes_esm.names.iter().any(|n| n == "_uninit_owner"),
            "bytes closure without uninit_cast must prune _uninit_owner"
        );
        let bytes_direct_prelude = emit_inline_direct_prelude_with_box_sym(
            &bytes_direct,
            &BTreeSet::new(),
            BoxSymMode::FastDirect,
        )
        .expect("emit bytes inline direct prelude");
        let fn_body = |name: &str| {
            let src = bytes_direct_prelude.source.as_str();
            let id = &bytes_direct_prelude.member_idents[name];
            let decl = format!("function {id}(");
            let st = src
                .find(&decl)
                .unwrap_or_else(|| panic!("missing `{name}` decl `{decl}`"));
            let en = src[st + decl.len()..]
                .find("\nfunction ")
                .map(|off| st + decl.len() + off)
                .unwrap_or(src.len());
            &src[st..en]
        };
        let sfp_body = fn_body("slice_from_parts");
        assert!(
            !sfp_body.contains(".regions") && !sfp_body.contains(".has("),
            "slice_from_parts fast path must not check .regions or WeakMap .has():\n{sfp_body}"
        );
        assert!(
            sfp_body.len() < 260,
            "slice_from_parts fast path must stay tiny for V8 TurboFan inlining ({} B):\n{sfp_body}",
            sfp_body.len()
        );
        for (helper, max_bytes) in [
            ("thin", 400usize),
            ("unscale", 450),
            ("t_dealloc_maybe", 260),
            ("dealloc", 850),
            ("ptr_eq", 1050),
        ] {
            let body = fn_body(helper);
            assert!(
                body.len() < max_bytes,
                "`{helper}` fast path regressed past {max_bytes} B ({} B):\n{body}",
                body.len()
            );
        }

        // 7) Live multi-region + opaque-byte ESM bundle executes soundly in Node after elision & mangling.
        let live_esm = emit_standalone_shim(
            None,
            Some(&set(&[
                "alloc",
                "dealloc",
                "t_dealloc_maybe",
                "unscale",
                "unscale_scalar",
                "thin",
                "slice_from_parts",
                "sfp",
                "read_byte",
                "write_byte",
                "addr",
                "ptr_align_mask",
                "ptr_eq",
                "scale",
                "box",
                "copy_nonoverlapping",
                "uninit_cast",
            ])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit live_esm");
        for needed in [
            "_rg",
            "_region_of",
            "_region_get_or_create",
            "_op",
            "_opaque_bytes",
            "_opaque_copy",
            "_uninit_owner",
        ] {
            assert!(
                live_esm.names.iter().any(|n| n == needed),
                "live multi-region/opaque closure must keep `{needed}`"
            );
        }
        let script = format!(
            r#"const mod = await import("data:text/javascript;base64," + Buffer.from({src:?}).toString("base64"));
const arena = mod.alloc(64, 16);
mod.write_byte({{ $b: arena.$b, $o: 0 }}, 0x5a);
const r4 = mod.unscale({{ $b: arena.$b, $o: 4 }}, 4, () => ({{ v: 0 }}));
r4.$b[0] = {{ v: 42 }};
const sl = mod.slice_from_parts({{ $b: arena.$b, $o: 16 }}, 4, 1);
sl.$b[sl.$o] = 0x7e;
if (mod.read_byte({{ $b: arena.$b, $o: 16 }}, false) !== 0x7e) throw new Error("region byte mismatch");
if (mod.addr(r4, 4) !== ((mod.addr(arena, 1) + 4) >>> 0)) throw new Error("region addr mismatch");
if (mod.ptr_align_mask(r4, 4, 7) !== 4) throw new Error("region align mismatch");
if (!mod.ptr_eq(r4, {{ $b: arena.$b, $o: 4 }})) throw new Error("region ptr_eq mismatch");
if (mod.thin(r4, 4) !== r4) throw new Error("region thin mismatch");
mod.t_dealloc_maybe(r4);
const obj = {{ k: "live" }};
const raw1 = new Uint8Array(16), raw2 = new Uint8Array(16), dst = [undefined];
mod.copy_nonoverlapping({{ $b: raw1, $o: 0 }}, mod.scale(mod.box(obj), 16), 16);
mod.copy_nonoverlapping({{ $b: raw2, $o: 0 }}, {{ $b: raw1, $o: 0 }}, 16);
mod.copy_nonoverlapping(mod.uninit_cast({{ $b: dst, $o: 0 }}, 16, 1), {{ $b: raw2, $o: 0 }}, 16);
if (dst[0]?.k !== "live") throw new Error("opaque copy mismatch");
"#,
            src = live_esm.source
        );
        let mut child = std::process::Command::new("node")
            .arg("--input-type=module")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn node for live multi-region/opaque ESM test");
        {
            use std::io::Write as _;
            child
                .stdin
                .as_mut()
                .expect("piped stdin")
                .write_all(script.as_bytes())
                .expect("write script to node stdin");
        }
        let out = child
            .wait_with_output()
            .expect("wait for node live multi-region/opaque ESM test");
        assert!(
            out.status.success(),
            "minified live ESM failed in Node:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn fmt_float_parts_split_closures_isolate_f64_and_f32_shortest_dk() {
        use crate::runtime_emit::{emit_standalone_shim, RuntimeBundleOptions, RuntimeFormat};

        let f64_closure = helper_closure(&BTreeSet::from(["mires_fmt_f64_parts".to_owned()]));
        for required in [
            "mires_fmt_f64_parts",
            "_fmt_float_core",
            "_f64_shortest_dk",
            "_f64_decomp",
            "_num_dv",
        ] {
            assert!(
                f64_closure.contains(required),
                "`mires_fmt_f64_parts` closure missing `{required}`: {f64_closure:?}"
            );
        }
        for forbidden in [
            "_f32_shortest_dk",
            "mires_fmt_f32_parts",
            "mires_fmt_float_parts",
        ] {
            assert!(
                !f64_closure.contains(forbidden),
                "`mires_fmt_f64_parts` closure unexpectedly pulled `{forbidden}`: {f64_closure:?}"
            );
        }

        let f32_closure = helper_closure(&BTreeSet::from(["mires_fmt_f32_parts".to_owned()]));
        for required in [
            "mires_fmt_f32_parts",
            "_fmt_float_core",
            "_f32_shortest_dk",
            "_f64_decomp",
            "_num_dv",
        ] {
            assert!(
                f32_closure.contains(required),
                "`mires_fmt_f32_parts` closure missing `{required}`: {f32_closure:?}"
            );
        }
        for forbidden in [
            "_f64_shortest_dk",
            "mires_fmt_f64_parts",
            "mires_fmt_float_parts",
        ] {
            assert!(
                !f32_closure.contains(forbidden),
                "`mires_fmt_f32_parts` closure unexpectedly pulled `{forbidden}`: {f32_closure:?}"
            );
        }

        let legacy_closure = helper_closure(&BTreeSet::from(["mires_fmt_float_parts".to_owned()]));
        for required in [
            "mires_fmt_float_parts",
            "_fmt_float_core",
            "_f64_shortest_dk",
            "_f32_shortest_dk",
        ] {
            assert!(
                legacy_closure.contains(required),
                "`mires_fmt_float_parts` closure missing `{required}`: {legacy_closure:?}"
            );
        }
        for forbidden in ["mires_fmt_f64_parts", "mires_fmt_f32_parts"] {
            assert!(
                !legacy_closure.contains(forbidden),
                "`mires_fmt_float_parts` closure unexpectedly pulled `{forbidden}`: {legacy_closure:?}"
            );
        }

        for sibling in [
            "fmt_float_fixed",
            "native_f64_to_string",
            "native_f32_to_string",
            "fmt_int_dec",
        ] {
            let closure = helper_closure(&BTreeSet::from([sibling.to_owned()]));
            assert!(
                !closure.contains("_fmt_float_core"),
                "`{sibling}` unexpectedly pulled `_fmt_float_core`: {closure:?}"
            );
        }

        let opts = RuntimeBundleOptions {
            minify: true,
            ..Default::default()
        };
        let f64_esm = emit_standalone_shim(
            None,
            Some(&BTreeSet::from(["mires_fmt_f64_parts".to_owned()])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit minified f64_parts ESM");
        assert!(!f64_esm.names.iter().any(|n| n == "_f32_shortest_dk"));
        let f32_esm = emit_standalone_shim(
            None,
            Some(&BTreeSet::from(["mires_fmt_f32_parts".to_owned()])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit minified f32_parts ESM");
        assert!(!f32_esm.names.iter().any(|n| n == "_f64_shortest_dk"));
        let legacy_esm = emit_standalone_shim(
            None,
            Some(&BTreeSet::from(["mires_fmt_float_parts".to_owned()])),
            RuntimeFormat::EsmModule,
            opts,
        )
        .expect("emit minified legacy float_parts ESM");
        assert!(
            f64_esm.source.len() < legacy_esm.source.len(),
            "minified f64-only shim ({} B) must be smaller than combined shim ({} B)",
            f64_esm.source.len(),
            legacy_esm.source.len()
        );
        assert!(
            f32_esm.source.len() < legacy_esm.source.len(),
            "minified f32-only shim ({} B) must be smaller than combined shim ({} B)",
            f32_esm.source.len(),
            legacy_esm.source.len()
        );

        let script = format!(
            r#"const f64Mod = await import("data:text/javascript;base64," + Buffer.from({f64_src:?}).toString("base64"));
const f32Mod = await import("data:text/javascript;base64," + Buffer.from({f32_src:?}).toString("base64"));
function render(fn, args) {{
  const obuf = new Uint8Array(800), mbuf = new Uint32Array(10);
  fn(...args, {{ $b: obuf, $o: 0 }}, {{ $b: mbuf, $o: 0 }});
  const sign = mbuf[0] === 1 ? "-" : mbuf[0] === 2 ? "+" : "";
  let s = sign;
  for (let i = 0; i < mbuf[1]; i++) {{
    const k = mbuf[2 + i * 2], a = mbuf[3 + i * 2];
    if (k === 0) {{
      const st = a >> 16, ln = a & 0xffff;
      for (let j = 0; j < ln; j++) s += String.fromCharCode(obuf[st + j]);
    }} else s += "0".repeat(a);
  }}
  return s;
}}
const v = Math.fround(0.1);
if (render(f64Mod.mires_fmt_f64_parts, [v, 1, 0, 0]) !== "0.10000000149011612") throw new Error("f64 shortest mismatch");
if (render(f32Mod.mires_fmt_f32_parts, [v, 1, 0, 0]) !== "0.1") throw new Error("f32 shortest mismatch");
if (render(f64Mod.mires_fmt_f64_parts, [3.141592653589793, 0, 4, 1]) !== "+3.1416") throw new Error("f64 fixed mismatch");
if (render(f32Mod.mires_fmt_f32_parts, [-Math.fround(123.5), 4, 0, 0]) !== "-1.235e2") throw new Error("f32 exp mismatch");
"#,
            f64_src = f64_esm.source,
            f32_src = f32_esm.source,
        );
        let mut child = std::process::Command::new("node")
            .arg("--input-type=module")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn node for split float parts ESM test");
        {
            use std::io::Write as _;
            child
                .stdin
                .as_mut()
                .expect("piped stdin")
                .write_all(script.as_bytes())
                .expect("write script to node stdin");
        }
        let out = child
            .wait_with_output()
            .expect("wait for node split float parts ESM test");
        assert!(
            out.status.success(),
            "minified split float parts ESM failed in Node:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn structural_top_level_decl_classification_handles_real_shim_and_edge_cases() {
        let index = shim();

        // Real `runtime/shim.js` capability flags classify as `Let(FalseInit)`.
        for (flag, expected_owner) in [
            ("_has_boxed", "_boxed"),
            ("_has_dangling", "_dangling_of"),
            ("_has_views", "_view_sym"),
            ("_has_exotic_blocks", "_view_sym"),
            ("_has_resolve_addr", "_need_live_addrs"),
            ("_has_resolve_fn_addr", "_need_live_addrs"),
            ("_has_minted_addrs", "_addrHeap"),
            ("_has_byte_views", "_byte_view_of"),
            ("_has_prefix_views", "_prefix_of"),
            ("_has_bstr_of", "_bstr_src_tbl"),
            ("_has_freed_ta", "_freed"),
            ("_has_retyped", "_retyped"),
            ("_has_typed_blocks", "_retyped"),
        ] {
            let binding = index
                .lexical_binding(flag)
                .unwrap_or_else(|| panic!("missing lexical binding `{flag}` in shim"));
            assert_eq!(
                binding.kind,
                ShimDeclKind::Let(TopLevelLetKind::FalseInit),
                "`{flag}` must classify as Let(FalseInit)"
            );
            assert_eq!(index.member_name(binding.owner), expected_owner);
        }

        // Mutable top-level `let` slots classify as `Let(MutableState)`.
        for (name, expected_owner) in [
            ("_box_fb", "_boxes"),
            ("_bstr_out_buf", "bstr_out"),
            ("_t1_seed", "_t1_alloc"),
            ("_panic_errors_cache", "js_eprint_str"),
        ] {
            let binding = index
                .lexical_binding(name)
                .unwrap_or_else(|| panic!("missing lexical binding `{name}` in shim"));
            assert_eq!(
                binding.kind,
                ShimDeclKind::Let(TopLevelLetKind::MutableState),
                "`{name}` must classify as Let(MutableState)"
            );
            assert_eq!(index.member_name(binding.owner), expected_owner);
        }

        assert_eq!(
            index.lexical_binding("_box_sym").map(|b| b.kind),
            Some(ShimDeclKind::Const)
        );
        assert_eq!(
            index.lexical_binding("_box_get_fb").map(|b| b.kind),
            Some(ShimDeclKind::Function)
        );
        assert_eq!(
            index.false_init_let_candidates(["_boxed", "_boxes", "_retyped"]),
            BTreeSet::from([
                "_has_boxed".to_owned(),
                "_has_retyped".to_owned(),
                "_has_typed_blocks".to_owned(),
            ])
        );

        // Synthetic edge cases: comments, multiline templates, nested scopes, function
        // expressions, multi-declarators, and same-line declarations.
        let synthetic = ShimIndex::of(
            "globalThis.__rt = {\n};\n\
             globalThis.__rt.owner = () => {\n\
             let inside_fn = false;\n\
             };\n\
             /*\n\
             let fake_comment = false;\n\
             */\n\
             const tpl_val = `\n\
             let fake_tpl = false;\n\
             const fake_const = 1;\n\
             `;\n\
             const fn_expr = function fake_expr_name() {};\n\
             const same_a = 1; let flag_one = false;\n\
             let multi_a = false, multi_b = 1;\n\
             let expr_false = false || same_a;\n\
             let uninit_slot;\n\
             var legacy_slot = 0;\n\
             function helper_fn() {}\n\
             async function async_helper() {}\n\
             for (let loop_var = 0; loop_var < 1; loop_var++) {}\n\
             globalThis.__rt.user = () => multi_b + flag_one;\n",
        );

        let owner_id = synthetic.member_id("owner").expect("owner member");
        assert_eq!(
            synthetic.lexical_binding("tpl_val"),
            Some(ShimLexicalBinding {
                owner: owner_id,
                kind: ShimDeclKind::Const,
            })
        );
        assert_eq!(
            synthetic.lexical_binding("fn_expr"),
            Some(ShimLexicalBinding {
                owner: owner_id,
                kind: ShimDeclKind::Const,
            })
        );
        assert_eq!(
            synthetic.lexical_binding("same_a"),
            Some(ShimLexicalBinding {
                owner: owner_id,
                kind: ShimDeclKind::Const,
            })
        );
        assert_eq!(
            synthetic.lexical_binding("flag_one"),
            Some(ShimLexicalBinding {
                owner: owner_id,
                kind: ShimDeclKind::Let(TopLevelLetKind::FalseInit),
            })
        );
        for mutable in ["multi_a", "multi_b", "expr_false", "uninit_slot"] {
            assert_eq!(
                synthetic.lexical_binding(mutable),
                Some(ShimLexicalBinding {
                    owner: owner_id,
                    kind: ShimDeclKind::Let(TopLevelLetKind::MutableState),
                }),
                "`{mutable}` must classify as Let(MutableState)"
            );
        }
        assert_eq!(
            synthetic.lexical_binding("legacy_slot"),
            Some(ShimLexicalBinding {
                owner: owner_id,
                kind: ShimDeclKind::Var,
            })
        );
        for func_name in ["helper_fn", "async_helper"] {
            assert_eq!(
                synthetic.lexical_binding(func_name),
                Some(ShimLexicalBinding {
                    owner: owner_id,
                    kind: ShimDeclKind::Function,
                }),
                "`{func_name}` must classify as Function"
            );
        }
        for bogus in [
            "inside_fn",
            "fake_comment",
            "fake_tpl",
            "fake_const",
            "fake_expr_name",
            "loop_var",
        ] {
            assert_eq!(
                synthetic.lexical_binding(bogus),
                None,
                "non-top-level `{bogus}` must not be indexed as a top-level lexical binding"
            );
        }
        assert_eq!(
            synthetic.false_init_let_candidates(["owner"]),
            BTreeSet::from(["flag_one".to_owned()])
        );
        // `user` references `multi_b` (second declarator of `let multi_a, multi_b`), pulling `owner`.
        assert_eq!(
            synthetic.closure(&BTreeSet::from(["user".to_owned()])),
            BTreeSet::from(["owner".to_owned(), "user".to_owned()])
        );
    }
}
