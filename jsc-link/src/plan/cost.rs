//! Lowering-based cost measurement primitives for the lane driver and inliner.
//!
//! * [`lower_item`]: lowers one function through the real phase-C probe optimizer and JS lowerer,
//!   returning the lowered declaration alongside its parsed allocation sites and weighted
//!   allocation term ([`Cost::alloc_term`]) from [`crate::analysis::js_alloc`].
//! * [`measure_inline_item`]: prices an inlining candidate by lowering it, shortening locals in
//!   place via [`crate::minify::shorten_locals_for_measurement`], printing compact JS, and
//!   computing the renamed byte length in one streaming pass via [`crate::minify::renamed_len`].
//!
//! Runtime shim indexing and helper closure queries live in [`crate::runtime_shim`] and are
//! re-exported here for callers that still reference them via `plan::cost`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::js_alloc::JsAllocSites;
use crate::jir::decline::Decline;
use crate::jir::repr::VerifiedFunc;
use crate::jsast;
use crate::lower::{LowerInput, LoweredItem};
use crate::opt::OptStats;
use crate::opts::{OptimizerMode, Opts};

#[cfg(test)]
#[allow(
    unused_imports,
    reason = "compatibility re-export for callers migrating to crate::runtime_shim"
)]
pub use crate::runtime_shim::helper_program;
pub use crate::runtime_shim::{
    helper_bytes, helper_closure, runtime_members, runtime_source_sha256,
};
#[allow(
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
            weight_alloc: opts.weight_alloc,
        }
    }

    /// The allocation term of one final JavaScript declaration.
    pub fn alloc_term(&self, sites: &JsAllocSites) -> u64 {
        sites.weighted_term(self.weight_alloc)
    }
}

/// Runs the probe optimizer and JS lowerer for one verified function with `OptimizerMode::On`.
fn lower_for_probe<'a, S>(
    input: &LowerInput<'a>,
    func: &VerifiedFunc<S>,
    inline_sizing: bool,
) -> Result<(LoweredItem, Cow<'a, Opts>), Decline> {
    crate::profile::bump(crate::profile::Counter::LowerItem);
    let func = func.clone();
    let opts: Cow<'a, Opts> = if input.opts.optimizer == OptimizerMode::On {
        Cow::Borrowed(input.opts)
    } else {
        let mut owned = input.opts.clone();
        owned.optimizer = OptimizerMode::On;
        Cow::Owned(owned)
    };
    let probe_input = LowerInput {
        opts: opts.as_ref(),
        ..*input
    };
    let mut stats = OptStats::default();
    let func = crate::profile::time("cost.opt_probe", || {
        if inline_sizing {
            crate::opt::optimize_verified_for_inline_probe(
                func,
                probe_input.table,
                probe_input.interns,
                opts.as_ref(),
                &mut stats,
            )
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
        if inline_sizing {
            crate::lower::js::function::with_inline_sizing_probe(|| {
                crate::lower::lower_func(&probe_input, &func)
            })
        } else {
            crate::lower::lower_func(&probe_input, &func)
        }
    })?;
    Ok((lowered, opts))
}

/// Lowers one verified function with optimizer mode forced on, returning the exact declaration, its
/// allocation sites, and the allocation term of the final JIR-R body.
pub fn lower_item<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
) -> Result<MeasuredItem, Decline> {
    let (lowered, opts) = lower_for_probe(input, func, false)?;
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
    crate::profile::bump(crate::profile::Counter::LowerInline);
    let (mut lowered, opts) = lower_for_probe(input, func, true).ok()?;
    let bytes = crate::profile::time("cost.compact_rename", || {
        let compact = compact_decl_in_place(&mut lowered.decl, &opts);
        crate::minify::renamed_len(&compact, renames) as u64
    });
    Some((bytes, lowered.refs))
}

fn compact_decl_in_place(decl: &mut jsast::Stmt, opts: &Opts) -> String {
    crate::minify::shorten_locals_for_measurement(decl);
    jsast::program_to_string_with_str_repr(
        std::slice::from_ref(decl),
        jsast::Style::Compact,
        opts.ecma_target,
        opts.str_repr,
    )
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

    /// `compact_decl_in_place` measures the shortened compact print, not the lowering's own local
    /// names.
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
        let measured = compact_decl_in_place(&mut cloned, &Opts::default()).len() as u64;
        assert!(measured < raw, "{measured} vs {raw}");
        assert!(
            jsast::program_to_string(std::slice::from_ref(&decl)).contains("a_very_long_parameter")
        );
    }
}
