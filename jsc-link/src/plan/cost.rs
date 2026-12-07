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
pub use crate::runtime_shim::{
    helper_bytes, helper_closure, runtime_members, runtime_source_sha256,
};
#[expect(
    unused_imports,
    reason = "compatibility re-exports for callers migrating to crate::runtime_shim"
)]
pub(crate) use crate::runtime_shim::{shim, ShimIndex, SHIM};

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
        crate::lower::lower_func(&probe_input, &func)
    })?;
    Ok((lowered, opts))
}

/// Lowers one verified function with optimizer mode forced on, returning the exact declaration, its
/// allocation sites, and the allocation term of the final JIR-R body.
pub fn lower_item<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
) -> Result<MeasuredItem, Decline> {
    let (lowered, opts) = lower_for_probe(
        input,
        func,
        LoweringPhase::CostTrial {
            abi: input.phase.abi(),
        },
        ProbePreClean::Raw,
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
    let (mut lowered, opts) =
        lower_for_probe(input, func, LoweringPhase::InlineSizingProbe, pre_clean).ok()?;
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
            jsast::Stmt::Raw(_) | jsast::Stmt::Import { .. } => ControlFlow::Break(()),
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
            jsast::Expr::RawNum(s)
                if s.bytes()
                    .any(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'$') =>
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
                vec![jsast::Stmt::Raw(
                    "return helper_fn$h0123456789abcdef(arg);".to_owned(),
                )],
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
}
