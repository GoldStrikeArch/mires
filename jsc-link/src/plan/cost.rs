//! Lowering-based cost measurement primitives for the lane driver and inliner.
//!
//! * [`lower_item`]: lowers one function through the real phase-C probe optimizer and JS lowerer,
//!   returning the lowered declaration alongside its parsed allocation sites and weighted
//!   allocation term ([`Cost::alloc_term`]) from [`crate::analysis::js_alloc`].
//! * [`measure_inline_item`]: prices an inlining candidate by lowering it, shortening locals in
//!   place via [`crate::minify::shorten_locals_for_measurement`], and computing its renamed compact
//!   UTF-8 byte length without allocating an intermediate printed JS buffer via
//!   [`jsast::decl_compact_len_with_str_repr`].
//!
//! Runtime shim indexing and helper closure queries live in [`crate::runtime_shim`] and are
//! re-exported here for callers that still reference them via `plan::cost`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use crate::analysis::js_alloc::JsAllocSites;
use crate::jir::decline::Decline;
use crate::jir::repr::VerifiedFunc;
use crate::jsast;
use crate::lower::{LowerInput, LoweredItem, LoweringPhase};
use crate::opt::OptStats;
use crate::opts::{EcmaTarget, Opts};

#[cfg(test)]
#[expect(
    unused_imports,
    reason = "compatibility re-export for callers migrating to crate::runtime_shim"
)]
pub use crate::runtime_shim::helper_program;
pub use crate::runtime_shim::{helper_bytes, helper_closure, runtime_source_sha256};
#[expect(
    unused_imports,
    reason = "compatibility re-exports for callers migrating to crate::runtime_shim"
)]
pub(crate) use crate::runtime_shim::{shim, ShimIndex, SHIM};

/// Fast conservative pre-check for whether `source` could contain a lexical
/// `(globalThis.)?__rt.<name>` or `(globalThis.)?__rt?.<name>` runtime member access.
///
/// Guarantees zero false negatives with respect to `runtime_shim::referenced_members`: returns
/// `true` whenever `"__rt"` is followed (after optional ASCII whitespace) by `.`, `?.`, `/`
/// (possible comment), or any non-ASCII byte (possible Unicode whitespace or line terminator).
pub(crate) fn has_rt_member_candidate(source: &str) -> bool {
    let bytes = source.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = source[search..].find("__rt") {
        let after = search + rel + 4;
        let mut i = after;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
        }
        match bytes.get(i).copied() {
            Some(b'.' | b'/' | 0x80..=0xff) => return true,
            Some(b'?') if bytes.get(i + 1) == Some(&b'.') => return true,
            _ => {}
        }
        search = after;
    }
    false
}

/// Scans `source` for directly referenced `(globalThis.)?__rt.<name>` runtime helper names,
/// inserting borrowed slices into `found` without per-occurrence `String` allocations.
///
/// Mirrors `crate::runtime_shim::referenced_members` exactly while skipping sources that fail
/// [`has_rt_member_candidate`].
pub(crate) fn scan_runtime_members_borrowed<'a>(source: &'a str, found: &mut BTreeSet<&'a str>) {
    use crate::jslex::TokenKind;

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum RtState {
        None,
        Dot,
        GlobalThis,
        GlobalThisDot,
        Rt,
        RtDot,
    }

    if !has_rt_member_candidate(source) {
        return;
    }

    let mut rt_state = RtState::None;
    crate::jslex::for_each_non_trivia_token(source, |tok, text| match tok.kind {
        TokenKind::Ident => {
            let was_after_dot = matches!(
                rt_state,
                RtState::Dot | RtState::GlobalThisDot | RtState::RtDot
            );
            if rt_state == RtState::RtDot {
                if crate::jslex::is_ascii_ident(text) {
                    found.insert(text);
                }
                rt_state = RtState::None;
            } else if rt_state == RtState::GlobalThisDot && text == "__rt" {
                rt_state = RtState::Rt;
            } else if !was_after_dot {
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

/// Inserts every runtime helper directly mentioned by `source` into `found`.
pub(crate) fn runtime_members_into(source: &str, found: &mut BTreeSet<String>) {
    let mut borrowed = BTreeSet::new();
    scan_runtime_members_borrowed(source, &mut borrowed);
    for member in borrowed {
        if !found.contains(member) {
            found.insert(member.to_owned());
        }
    }
}

/// Every runtime helper directly mentioned by a compact or readable JavaScript program.
#[cfg(test)]
pub fn runtime_members(program: &str) -> BTreeSet<String> {
    let mut borrowed = BTreeSet::new();
    scan_runtime_members_borrowed(program, &mut borrowed);
    borrowed.into_iter().map(str::to_owned).collect()
}

/// Collects every runtime helper directly mentioned across independent JS slices in parallel,
/// using byte-balanced LPT chunks and borrowed per-chunk sets to avoid per-occurrence `String`
/// allocations.
pub(crate) fn runtime_members_parallel(sources: &[&str]) -> BTreeSet<String> {
    let total_bytes: usize = sources.iter().map(|s| s.len()).sum();
    let workers = crate::par::num_threads();
    if workers <= 1 || sources.len() <= 1 || total_bytes < 32 * 1024 {
        let mut borrowed = BTreeSet::new();
        for &src in sources {
            scan_runtime_members_borrowed(src, &mut borrowed);
        }
        return borrowed.into_iter().map(str::to_owned).collect();
    }

    let target_chunk_bytes = (total_bytes / (workers * 8)).max(16 * 1024);
    let mut chunks: Vec<(usize, &[&str])> = Vec::with_capacity(workers * 8 + 1);
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, &src) in sources.iter().enumerate() {
        acc += src.len();
        if acc >= target_chunk_bytes {
            chunks.push((acc, &sources[start..=i]));
            start = i + 1;
            acc = 0;
        }
    }
    if start < sources.len() {
        chunks.push((acc, &sources[start..]));
    }
    chunks.sort_by(|a, b| b.0.cmp(&a.0));

    let partials: Vec<BTreeSet<&str>> = crate::par::map(&chunks, |&(_, chunk)| {
        let mut local = BTreeSet::new();
        for &src in chunk {
            scan_runtime_members_borrowed(src, &mut local);
        }
        local
    });
    let mut merged: BTreeSet<&str> = BTreeSet::new();
    for partial in partials {
        merged.extend(partial);
    }
    merged.into_iter().map(str::to_owned).collect()
}

/// Option-fed weights for allocation cost pricing.
#[derive(Clone, Debug, Default)]
pub struct Cost {
    weight_alloc: u64,
}

/// One function lowered through the measurement pipeline, with its allocation sites and weighted
/// allocation term.
pub struct MeasuredItem {
    pub lowered: LoweredItem,
    pub sites: JsAllocSites,
    pub alloc_term: u64,
}

impl Cost {
    pub fn new(opts: &Opts) -> Cost {
        Cost {
            weight_alloc: opts.weight_alloc(),
        }
    }

    /// The allocation term of one final JavaScript declaration.
    pub fn alloc_term(&self, sites: &JsAllocSites) -> u64 {
        sites.weighted_term(self.weight_alloc)
    }
}

/// Whether an inline sizing probe candidate already passed through `opt::inline::clean_candidate`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProbePreClean {
    Raw,
    PostCleanCandidate,
}

/// Runs the probe optimizer and JS lowerer for one verified function with `OptimizerMode::On`.
fn lower_for_probe<'a, S>(
    input: &LowerInput<'a>,
    func: &VerifiedFunc<S>,
    phase: LoweringPhase<'a>,
    pre_clean: ProbePreClean,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Result<(LoweredItem, Cow<'a, Opts>), Decline> {
    crate::profile::bump(crate::profile::Counter::LowerItem);
    let func = func.clone();
    let opts: Cow<'a, Opts> = if input.opts.is_optimized() {
        Cow::Borrowed(input.opts)
    } else {
        let mut owned = input.opts.clone();
        owned.link.optimizer = owned.link.optimizer.enabled();
        Cow::Owned(owned)
    };
    let probe_input = LowerInput {
        opts: opts.as_ref(),
        phase,
        ..*input
    };
    let mut stats = OptStats::default();
    let func = crate::profile::time("cost.opt_probe", || {
        if phase.is_inline_sizing_probe() {
            match pre_clean {
                ProbePreClean::Raw => crate::opt::optimize_verified_for_inline_probe(
                    func,
                    probe_input.table,
                    probe_input.interns,
                    opts.as_ref(),
                    &mut stats,
                ),
                ProbePreClean::PostCleanCandidate => {
                    crate::opt::pipeline::optimize_verified_for_inline_probe_precleaned(
                        func,
                        probe_input.table,
                        probe_input.interns,
                        opts.as_ref(),
                        &mut stats,
                    )
                }
            }
        } else {
            crate::opt::optimize_verified_for_probe(
                func,
                probe_input.table,
                probe_input.interns,
                opts.as_ref(),
                &mut stats,
            )
        }
    })?;
    let lowered = crate::profile::time("cost.lower_func", || {
        crate::lower::lower_func_with_pass_plans(
            &probe_input,
            &func,
            crate::lower::LowerPassPlans {
                pod_flat,
                ..crate::lower::LowerPassPlans::default()
            },
        )
    })?;
    Ok((lowered, opts))
}

/// Lowers one verified function with optimizer mode forced on, returning the exact declaration, its
/// allocation sites, and the allocation term of the final JIR-R body.
pub fn lower_item<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Result<MeasuredItem, Decline> {
    let (lowered, opts) = lower_for_probe(
        input,
        func,
        LoweringPhase::CostTrial {
            abi: input.phase.abi(),
        },
        ProbePreClean::Raw,
        pod_flat,
    )?;
    let sites = JsAllocSites::of(&lowered.decl);
    let alloc_term = Cost::new(&opts).alloc_term(&sites);
    Ok(MeasuredItem {
        lowered,
        sites,
        alloc_term,
    })
}

/// Prices an inlining probe with the program's allocated item names.
pub fn measure_inline_item<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    renames: &BTreeMap<String, String>,
) -> Option<(u64, BTreeSet<crate::item::JsName>)> {
    measure_inline_item_with(input, func, renames, ProbePreClean::Raw)
}

/// Prices an inlining probe whose candidate is fresh out of `opt::inline::clean_candidate`,
/// skipping the duplicate initial `promote_cell_borrows` + `dce` pre-clean when `host_args` makes
/// no changes.
pub(crate) fn measure_inline_item_precleaned<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    renames: &BTreeMap<String, String>,
) -> Option<(u64, BTreeSet<crate::item::JsName>)> {
    measure_inline_item_with(input, func, renames, ProbePreClean::PostCleanCandidate)
}

fn measure_inline_item_with<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    renames: &BTreeMap<String, String>,
    pre_clean: ProbePreClean,
) -> Option<(u64, BTreeSet<crate::item::JsName>)> {
    crate::profile::bump(crate::profile::Counter::LowerInline);
    let (mut lowered, opts) = lower_for_probe(
        input,
        func,
        LoweringPhase::InlineSizingProbe,
        pre_clean,
        None,
    )
    .ok()?;
    let bytes = crate::profile::time("cost.compact_rename", || {
        compact_renamed_len_in_place(&mut lowered.decl, &opts, renames)
    });
    Some((bytes, lowered.refs))
}

fn compact_renamed_len_in_place(
    decl: &mut jsast::Stmt,
    opts: &Opts,
    renames: &BTreeMap<String, String>,
) -> u64 {
    let target = opts.link.ecma_target;
    let str_repr = opts.link.str_repr;
    if renames.is_empty() {
        if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
            let base = jsast::decl_compact_len_with_str_repr(decl, target, str_repr) as isize;
            return usize::try_from(base + delta)
                .expect("shortened compact byte length stays nonnegative")
                as u64;
        }
        crate::minify::shorten_locals_for_measurement(decl);
        return jsast::decl_compact_len_with_str_repr(decl, target, str_repr) as u64;
    }

    crate::minify::shorten_locals_for_measurement(decl);
    if let Some(delta) = item_rename_delta(decl, target, renames) {
        let base = jsast::decl_compact_len_with_str_repr(decl, target, str_repr) as isize;
        return usize::try_from(base + delta).expect("renamed compact byte length stays nonnegative")
            as u64;
    }

    let compact = jsast::program_to_string_with_str_repr(
        std::slice::from_ref(decl),
        jsast::Style::Compact,
        target,
        str_repr,
    );
    crate::minify::renamed_len(&compact, renames) as u64
}

/// Computes the exact signed compact-byte delta that `crate::minify::renamed_len` would apply to
/// `decl` without printing or lexing `decl`, returning `None` when `decl` contains opaque `Raw`
/// text, `Import` statements, renamed labels, or ES2018 logical-assignment duplication that must
/// fall back to exact printed lexing.
fn item_rename_delta(
    decl: &jsast::Stmt,
    target: EcmaTarget,
    renames: &BTreeMap<String, String>,
) -> Option<isize> {
    let mut visitor = ItemRenameDelta {
        renames,
        target,
        delta: 0,
    };
    match jsast::TryVisit::visit_stmt(&mut visitor, decl) {
        ControlFlow::Continue(()) => Some(visitor.delta),
        ControlFlow::Break(()) => None,
    }
}

struct ItemRenameDelta<'a> {
    renames: &'a BTreeMap<String, String>,
    target: EcmaTarget,
    delta: isize,
}

impl ItemRenameDelta<'_> {
    #[inline]
    fn account_ident(&mut self, name: &str) {
        if let Some(short) = self.renames.get(name) {
            self.delta += short.len() as isize - name.len() as isize;
        }
    }
}

impl jsast::TryVisit for ItemRenameDelta<'_> {
    type Break = ();

    fn visit_stmt(&mut self, stmt: &jsast::Stmt) -> ControlFlow<()> {
        match stmt {
            jsast::Stmt::FunctionDecl { name, params, body } => {
                self.account_ident(name);
                for param in params {
                    self.account_ident(param);
                }
                self.visit_stmts(body)
            }
            jsast::Stmt::Let(name, init) => {
                self.account_ident(name);
                if let Some(init) = init {
                    self.visit_expr(init)?;
                }
                ControlFlow::Continue(())
            }
            jsast::Stmt::Lets(decls) => {
                for (name, init) in decls {
                    self.account_ident(name);
                    if let Some(init) = init {
                        self.visit_expr(init)?;
                    }
                }
                ControlFlow::Continue(())
            }
            jsast::Stmt::Const(name, init) => {
                self.account_ident(name);
                self.visit_expr(init)
            }
            jsast::Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.visit_stmts(body)?;
                self.account_ident(binding);
                self.visit_stmts(handler)
            }
            jsast::Stmt::Labeled(label, inner) => {
                if self.renames.contains_key(label.as_str()) {
                    return ControlFlow::Break(());
                }
                self.visit_stmt(inner)
            }
            jsast::Stmt::Continue(label) | jsast::Stmt::Break(label) => {
                if let Some(label) = label {
                    self.account_ident(label);
                }
                ControlFlow::Continue(())
            }
            jsast::Stmt::Import { .. } => ControlFlow::Break(()),
            _ => jsast::try_walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &jsast::Expr) -> ControlFlow<()> {
        match expr {
            jsast::Expr::Ident(name) => {
                self.account_ident(name);
                ControlFlow::Continue(())
            }
            jsast::Expr::Arrow(params, _) => {
                for param in params {
                    self.account_ident(param);
                }
                jsast::try_walk_expr(self, expr)
            }
            jsast::Expr::CompoundAssign(jsast::CompoundOp::And | jsast::CompoundOp::Or, _, _)
                if self.target == EcmaTarget::Es2018 =>
            {
                ControlFlow::Break(())
            }
            jsast::Expr::BigInt(_)
                if self.target == EcmaTarget::Es2018 && self.renames.contains_key("BigInt") =>
            {
                ControlFlow::Break(())
            }
            jsast::Expr::Num(n)
                if !n.is_finite()
                    && (self.renames.contains_key("NaN")
                        || self.renames.contains_key("Infinity")) =>
            {
                ControlFlow::Break(())
            }
            jsast::Expr::Raw(_) => ControlFlow::Break(()),
            _ => jsast::try_walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &jsast::AssignTarget) -> ControlFlow<()> {
        match target {
            jsast::AssignTarget::Ident(name) => {
                self.account_ident(name);
                ControlFlow::Continue(())
            }
            _ => jsast::try_walk_assign_target(self, target),
        }
    }
}

#[cfg(test)]
mod tests {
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

    /// `compact_renamed_len_in_place` measures the shortened compact print, not the lowering's own
    /// local names.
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
        let mut cloned = decl.clone();
        let measured =
            compact_renamed_len_in_place(&mut cloned, &Opts::default(), &BTreeMap::new());
        assert!(measured < raw, "{measured} vs {raw}");
        assert!(
            jsast::program_to_string(std::slice::from_ref(&decl)).contains("a_very_long_parameter")
        );
    }

    #[test]
    fn zero_alloc_renamed_len_matches_printed_lexing_exactly() {
        let renames = BTreeMap::from([
            ("caller_fn$h0123456789abcdef".to_owned(), "$a".to_owned()),
            ("helper_fn$h0123456789abcdef".to_owned(), "$b".to_owned()),
            ("global_slot$h0123456789abcdef".to_owned(), "$c".to_owned()),
            ("prop_key".to_owned(), "$d".to_owned()),
        ]);

        let decls = vec![
            jsast::function(
                "caller_fn$h0123456789abcdef".to_owned(),
                vec!["long_param_one".to_owned(), "long_param_two".to_owned()],
                vec![
                    jsast::Stmt::Lets(vec![
                        (
                            "local_acc".to_owned(),
                            Some(jsast::Expr::Call(
                                Box::new(jsast::Expr::Ident(
                                    "helper_fn$h0123456789abcdef".to_owned(),
                                )),
                                vec![
                                    jsast::Expr::Ident("long_param_one".to_owned()).into(),
                                    jsast::Expr::Member(
                                        Box::new(jsast::Expr::Ident("long_param_two".to_owned())),
                                        "prop_key".to_owned(),
                                    )
                                    .into(),
                                ],
                            )),
                        ),
                        ("uninit_tmp".to_owned(), None),
                    ]),
                    jsast::Stmt::ExprStmt(jsast::Expr::CompoundAssign(
                        jsast::CompoundOp::Or,
                        jsast::AssignTarget::ident("global_slot$h0123456789abcdef"),
                        Box::new(jsast::Expr::Object(vec![
                            (
                                "prop_key".to_owned(),
                                jsast::Expr::Ident("helper_fn$h0123456789abcdef".to_owned()),
                            ),
                            (
                                "fn_val".to_owned(),
                                jsast::Expr::Arrow(
                                    vec!["arrow_arg".to_owned()],
                                    jsast::ArrowBody::Expr(Box::new(jsast::Expr::Binary(
                                        jsast::BinOp::Add,
                                        Box::new(jsast::Expr::Ident("arrow_arg".to_owned())),
                                        Box::new(jsast::Expr::Ident(
                                            "global_slot$h0123456789abcdef".to_owned(),
                                        )),
                                    ))),
                                ),
                            ),
                        ])),
                    )),
                    jsast::Stmt::Labeled(
                        "outer_loop".to_owned(),
                        Box::new(jsast::Stmt::While(
                            jsast::Expr::Bool(true),
                            vec![jsast::Stmt::Break(Some("outer_loop".to_owned()))],
                        )),
                    ),
                    jsast::Stmt::TryCatch {
                        body: vec![jsast::Stmt::Return(Some(jsast::Expr::Ident(
                            "local_acc".to_owned(),
                        )))],
                        binding: "caught_err".to_owned(),
                        handler: vec![jsast::Stmt::Throw(jsast::Expr::Ident(
                            "caught_err".to_owned(),
                        ))],
                    },
                ],
            ),
            // Raw JS fallback case.
            jsast::function(
                "caller_fn$h0123456789abcdef".to_owned(),
                vec!["arg".to_owned()],
                vec![jsast::Stmt::Return(Some(jsast::Expr::Raw(
                    "helper_fn$h0123456789abcdef(arg)".to_owned(),
                )))],
            ),
        ];

        for target in [EcmaTarget::Latest, EcmaTarget::Es2018] {
            for str_repr in [crate::opts::StrRepr::Bytes, crate::opts::StrRepr::Utf16] {
                let mut opts = Opts::default();
                opts.link.ecma_target = target;
                opts.link.str_repr = str_repr;
                for decl in &decls {
                    for map in [BTreeMap::new(), renames.clone()] {
                        let mut ref_decl = decl.clone();
                        crate::minify::shorten_locals_for_measurement(&mut ref_decl);
                        let printed = jsast::program_to_string_with_str_repr(
                            std::slice::from_ref(&ref_decl),
                            jsast::Style::Compact,
                            target,
                            str_repr,
                        );
                        let expected = crate::minify::renamed_len(&printed, &map) as u64;

                        let mut fast_decl = decl.clone();
                        let actual = compact_renamed_len_in_place(&mut fast_decl, &opts, &map);
                        assert_eq!(
                            actual, expected,
                            "mismatch for target={target:?} str_repr={str_repr:?} renames={} printed={printed}",
                            map.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fast_and_parallel_runtime_members_match_reference_lexer_exactly() {
        assert!(!has_rt_member_candidate(
            "function f(x) { return x + 1; }\n"
        ));
        assert!(!has_rt_member_candidate(
            "import * as __rt from \"./shim.js\";\n"
        ));
        assert!(!has_rt_member_candidate("const __rt_local = __rt2.foo;\n"));
        assert!(has_rt_member_candidate("__rt.alloc(8, 4)"));
        assert!(has_rt_member_candidate("__rt?.alloc(8, 4)"));
        assert!(has_rt_member_candidate("__rt /* c */ .alloc(8, 4)"));
        assert!(has_rt_member_candidate("__rt\u{00a0}.alloc(8, 4)"));

        let tricky_items = [
            "import * as __rt from \"./shim.js\";\n",
            "function s() { const a = \"__rt.in_double\"; const b = '__rt.in_single'; const c = \"esc \\\" __rt.esc\"; return a + b + c; }\n",
            "function t(x) { // __rt.line_comment\n /* __rt.block_comment */ return `__rt.tpl \\${__rt.esc_tpl} ${__rt.inside_tpl(x)} ${ { k: 1 } } __rt.after_obj ${`nested ${__rt.nested_tpl}`} __rt.tail`; }\n",
            "function r(s, x, y, obj) { const re = /__rt.regex/; const cls = /[a/]__rt.cls/gi; if (x) /__rt.after_if/.test(s); const d1 = (x + y) / __rt.after_div(); const d2 = obj.return / __rt.after_prop_div(); return re.test(s) && cls.test(s) ? d1 : d2; }\n",
            "function edge(obj) { foo__rt.no1(); obj.__rt.no2(); obj.globalThis.__rt.no3(); λ__rt.no4(); __rt.ok1(); globalThis.__rt.ok2(); globalThis?.__rt?.ok3(); __rt /* c */ .ok4(); __rt\u{00a0}.ok5(); }\n",
            "function plain() { return 1 + 2; }\n",
        ];

        // Pad to >64 KB so `runtime_members_parallel` exercises the parallel chunked path too.
        let mut big_items: Vec<String> = tricky_items.iter().map(|s| (*s).to_owned()).collect();
        for idx in 0..256 {
            if idx % 3 == 0 {
                big_items.push(format!(
                    "function gen_{idx}(a) {{ const pad = \"{}\"; return __rt.h_{}(a, pad.length); }}\n",
                    "x".repeat(200),
                    idx % 11
                ));
            } else {
                big_items.push(format!(
                    "function pure_{idx}(a) {{ const pad = \"{}\"; return a + pad.length; }}\n",
                    "y".repeat(200)
                ));
            }
        }
        let slices: Vec<&str> = big_items.iter().map(String::as_str).collect();
        let concatenated: String = slices.concat();

        let reference = crate::runtime_shim::runtime_members(&concatenated);
        let fast_single = runtime_members(&concatenated);
        let fast_parallel = runtime_members_parallel(&slices);

        assert_eq!(fast_single, reference);
        assert_eq!(fast_parallel, reference);
        for expected in [
            "inside_tpl",
            "nested_tpl",
            "after_div",
            "after_prop_div",
            "ok1",
            "ok2",
            "ok3",
            "ok4",
            "ok5",
            "h_0",
            "h_10",
        ] {
            assert!(reference.contains(expected), "missing {expected}");
        }
        for forbidden in [
            "in_double",
            "in_single",
            "esc",
            "line_comment",
            "block_comment",
            "tpl",
            "esc_tpl",
            "after_obj",
            "tail",
            "regex",
            "cls",
            "after_if",
            "no1",
            "no2",
            "no3",
            "no4",
        ] {
            assert!(!reference.contains(forbidden), "unexpected {forbidden}");
        }
    }
}
