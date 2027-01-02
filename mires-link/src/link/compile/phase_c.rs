//! Phase A SSA construction and Phase C batch / pipelined-streaming JS lowering.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::HeapPlan;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::{Decline, LowerDecline, OpClass, ProofDecline};
use crate::jir::repr::{AbiRewritten, Func, PreAbi, RCallee, VerifiedFunc};
use crate::jsast;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::{
    lower_func_final_verified, lower_item_verified, ActiveAbi, CommittedReprBundle, FinalPhase,
    LowerInput, LoweredItem, StrWireRepr, WholeProgramPlans,
};
use crate::opt::pass_config::PassConfig;
use crate::opt::post_dce::{optimize_whole_program_post_dce, PostDceInput};
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::flat_fields::FlatFieldsPlan;
use crate::plan::flat_i64_array::FlatI64ArrayPlan;
use crate::plan::native_types::{NativeBody, ReprOutcome};
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;

use super::commit::{
    prepare_apply, refs_of, refusal, ApplyCtx, ApplyFlags, CommitAction, PreparedCommit,
};
use super::fat_region::InstalledStrRegion;
use super::stage6_synth::str_range_from;

/// One row produced by Phase C streaming lowering, unifying retained full-AST items,
/// already-streamed hoist-free items, and declined items into a single canonical vector.
pub(crate) enum PhaseCRow<C = PreparedCommit> {
    /// Hoist-free item already streamed through `prepare_apply` with its `Stmt` AST dropped.
    Streamed {
        name: JsName,
        has_dts: bool,
        commit: C,
        facts: Option<crate::link::hoist_consts::HoistSkippedItemFacts>,
    },
    /// Item retained with its full lowered body/AST until after Stage 6 (`hoist_consts`).
    Retained(Box<LoweredRow>),
    /// Item whose JIR lowering declined.
    Declined {
        name: JsName,
        decline: Decline,
        stats: OptStats,
        alloc: Option<String>,
    },
}

pub(super) struct LoweringResult {
    pub(super) rows: Vec<PhaseCRow>,
    pub(super) final_soa_plan: Arc<SoaPlan>,
    pub(super) pruned_flat_fields: Option<FlatFieldsPlan>,
    pub(super) plan_retries: u32,
    pub(super) recursive_fns: Option<BTreeSet<JsName>>,
}

/// What every lowering of one lane pass shares: the options and the program-wide indexes/analyses.
pub(super) struct Ctx<'a> {
    pub(super) opts: &'a Opts,
    pub(super) devirt_policy: crate::link::DevirtWorldPolicy,
    pub(super) items: &'a ItemIndex,
    pub(super) drop_glue: &'a DropGlueIndex,
    pub(super) vec_oob_asserts: &'a VecOobAssertIndex,
    pub(super) vtables: &'a VtableIndex,
    pub(super) byte_views: ByteViewPlan,
    pub(super) heap: &'a HeapPlan,
    pub(super) fat_str: bool,
    pub(super) track_panic_unwind: bool,
}

/// The names the lane offers to the lowerer, sorted and deduplicated.
pub(super) fn offered(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    _opts: &Opts,
) -> Vec<JsName> {
    let mut names: Vec<JsName> = reachable
        .iter()
        .filter(|name| {
            let Some(item) = table.get(*name) else {
                return false;
            };
            // A body the link step decoded is the whole of what the lowerer can be given: an item
            // without one was never encoded (it is synthesized) and is not a lane decision at all.
            matches!(
                (item.jir.body(), item.jir.summary(), item.jir.interns()),
                (Some(_), Some(_), Some(_))
            )
        })
        .cloned()
        .collect();
    names.sort();
    names.dedup();
    names
}

#[derive(Clone)]
pub(crate) struct DeclPayload {
    stmt: Arc<jsast::Stmt>,
    /// Immutable cached AST digest and hoist pre-scan valid ONLY while `stmt` is untouched.
    /// Automatically cleared on every mutation through [`Decl::edit_mut`] or [`Decl::edit_if_changed`].
    cached: Option<Arc<super::phase_c_cache::CachedRetainedAst>>,
}

/// Verified declaration proof wrapper.
///
/// The wrapped `jsast::Stmt` cannot be mutably borrowed without demoting back to
/// [`Decl::Unverified`] through [`Decl::edit_mut`] or [`Decl::edit_if_changed`].
#[derive(Clone)]
pub(crate) struct VerifiedDecl {
    payload: DeclPayload,
}

/// Self-invalidating declaration AST carrying its verification proof and CoW cached AST metadata
/// inline.
///
/// Replaces the parallel `ast_verified_flags: Vec<bool>` and manual `rewrote_decl` /
/// `coalesced` / `hoist_touched` verification checks.
#[derive(Clone)]
pub(crate) enum Decl {
    Unverified(DeclPayload),
    Verified(VerifiedDecl),
}

impl Decl {
    #[inline]
    pub(crate) fn from_stmt(stmt: jsast::Stmt, ast_verified: bool) -> Self {
        let payload = DeclPayload {
            stmt: Arc::new(stmt),
            cached: None,
        };
        if ast_verified {
            Self::Verified(VerifiedDecl { payload })
        } else {
            Self::Unverified(payload)
        }
    }

    /// Constructs a CoW [`Decl`] sharing an immutable cached `Arc<jsast::Stmt>` and its
    /// precomputed digest/scan metadata with zero AST cloning until mutated.
    #[inline]
    pub(crate) fn from_cached_arc(
        cached: Arc<super::phase_c_cache::CachedRetainedAst>,
        ast_verified: bool,
    ) -> Self {
        let payload = DeclPayload {
            stmt: Arc::clone(&cached.stmt),
            cached: Some(cached),
        };
        if ast_verified {
            Self::Verified(VerifiedDecl { payload })
        } else {
            Self::Unverified(payload)
        }
    }

    #[inline]
    fn payload(&self) -> &DeclPayload {
        match self {
            Self::Unverified(p) => p,
            Self::Verified(v) => &v.payload,
        }
    }

    #[inline]
    fn payload_mut(&mut self) -> &mut DeclPayload {
        match self {
            Self::Unverified(p) => p,
            Self::Verified(v) => &mut v.payload,
        }
    }

    #[inline]
    pub(crate) fn as_stmt(&self) -> &jsast::Stmt {
        self.payload().stmt.as_ref()
    }

    #[inline]
    pub(crate) fn as_stmt_arc(&self) -> &Arc<jsast::Stmt> {
        &self.payload().stmt
    }

    #[inline]
    pub(crate) fn cached_ast(&self) -> Option<&super::phase_c_cache::CachedRetainedAst> {
        self.payload().cached.as_deref()
    }

    #[inline]
    pub(crate) fn cached_ast_arc(&self) -> Option<Arc<super::phase_c_cache::CachedRetainedAst>> {
        self.payload().cached.as_ref().map(Arc::clone)
    }

    #[inline]
    pub(crate) fn cached_stmt_hash(&self) -> Option<mires_object::jir::hash::Hash128> {
        self.payload()
            .cached
            .as_ref()
            .map(|c| c.stmt_canonical_hash)
    }

    /// Attaches a freshly built [`CachedRetainedAst`] sharing the exact same underlying `Arc<Stmt>`
    /// (zero AST clone; fails closed via debug assertion if the `Arc` pointer disagrees).
    #[inline]
    pub(crate) fn attach_cached_ast(
        &mut self,
        cached: Arc<super::phase_c_cache::CachedRetainedAst>,
    ) {
        let p = self.payload_mut();
        debug_assert!(Arc::ptr_eq(&p.stmt, &cached.stmt));
        p.cached = Some(cached);
    }

    #[inline]
    pub(crate) fn is_verified(&self) -> bool {
        matches!(self, Self::Verified(_))
    }

    /// Demotes `Verified` -> `Unverified` and invalidates any cached immutable AST metadata
    /// before returning `&mut jsast::Stmt` via copy-on-write.
    pub(crate) fn edit_mut(&mut self) -> &mut jsast::Stmt {
        if matches!(self, Self::Verified(_)) {
            let dummy = DeclPayload {
                stmt: Arc::new(jsast::Stmt::Return(None)),
                cached: None,
            };
            let prev = std::mem::replace(self, Self::Unverified(dummy));
            let Self::Verified(VerifiedDecl { payload }) = prev else {
                unreachable!("matched Verified above");
            };
            *self = Self::Unverified(payload);
        }
        let Self::Unverified(payload) = self else {
            unreachable!("demoted above");
        };
        // Drop `cached` before `Arc::make_mut` so a single-owner AST mutates in place.
        payload.cached = None;
        Arc::make_mut(&mut payload.stmt)
    }

    /// Runs `f` on the statement, automatically demoting `Verified` -> `Unverified` and clearing
    /// cached AST metadata iff `f` reports a mutation (`true`).
    pub(crate) fn edit_if_changed(&mut self, f: impl FnOnce(&mut jsast::Stmt) -> bool) -> bool {
        let prev_cached = self.payload_mut().cached.take();
        let changed = f(Arc::make_mut(&mut self.payload_mut().stmt));
        if changed {
            if matches!(self, Self::Verified(_)) {
                let dummy = DeclPayload {
                    stmt: Arc::new(jsast::Stmt::Return(None)),
                    cached: None,
                };
                let prev = std::mem::replace(self, Self::Unverified(dummy));
                let Self::Verified(VerifiedDecl { payload }) = prev else {
                    unreachable!("matched Verified above");
                };
                *self = Self::Unverified(payload);
            }
            self.payload_mut().cached = None;
        } else if let Some(cached) = prev_cached {
            let p = self.payload_mut();
            p.stmt = Arc::clone(&cached.stmt);
            p.cached = Some(cached);
        }
        changed
    }

    /// Replaces the declaration with a cached post-rewrite [`CachedRetainedAst`] without cloning
    /// the AST, preserving its precomputed canonical digest and BigInt scan metadata.
    ///
    /// When `demote_verified` is `true`, always demotes `Verified` -> `Unverified` so rewritten
    /// ASTs are never treated as pre-verified.
    #[inline]
    pub(crate) fn replace_with_cached_arc(
        &mut self,
        cached: Arc<super::phase_c_cache::CachedRetainedAst>,
        demote_verified: bool,
    ) {
        let payload = DeclPayload {
            stmt: Arc::clone(&cached.stmt),
            cached: Some(cached),
        };
        if demote_verified || matches!(self, Self::Unverified(_)) {
            *self = Self::Unverified(payload);
        } else {
            *self = Self::Verified(VerifiedDecl { payload });
        }
    }

    /// Verifies the declaration against `cfg` when `Unverified`, promoting it to `Verified`.
    pub(super) fn ensure_verified(
        &mut self,
        item_name: &JsName,
        phase_label: &str,
        cfg: &crate::lower::js::verify_ast::VerifyConfig<'_>,
    ) -> Result<(), (String, Decline)> {
        if matches!(self, Self::Verified(_)) {
            return Ok(());
        }
        if let Err(errors) = crate::lower::js::verify_ast::verify_decl(self.as_stmt(), cfg) {
            let message = format!(
                "internal error: JS-AST invariant verification failed for `{}` after {phase_label}: {}",
                item_name,
                crate::lower::js::verify_ast::format_errors(&errors),
            );
            return Err((message, Decline::Proof(ProofDecline::Witness)));
        }
        let dummy = DeclPayload {
            stmt: Arc::new(jsast::Stmt::Return(None)),
            cached: None,
        };
        let prev = std::mem::replace(self, Self::Unverified(dummy));
        let Self::Unverified(payload) = prev else {
            unreachable!("checked not Verified above");
        };
        *self = Self::Verified(VerifiedDecl { payload });
        Ok(())
    }

    #[inline]
    pub(super) fn into_stmt(self) -> jsast::Stmt {
        let payload = match self {
            Self::Unverified(payload) => payload,
            Self::Verified(VerifiedDecl { payload }) => payload,
        };
        drop(payload.cached);
        Arc::unwrap_or_clone(payload.stmt)
    }
}

/// Owned lowered item payload paired with a self-invalidating [`Decl`].
#[derive(Clone)]
pub(crate) struct LoweredBody {
    pub(crate) decl: Decl,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) names: Vec<(String, String)>,
    pub(crate) loc: Option<jsast::Loc>,
    pub(crate) dts: Option<crate::dts::Dts>,
    pub(crate) zombies: Vec<crate::item::Zombie>,
    pub(crate) js_alloc_origins: Vec<crate::analysis::js_alloc::Origin>,
    pub(crate) bigints: BTreeSet<String>,
    pub(crate) hoisted_consts: BTreeMap<JsName, jsast::Expr>,
}

impl LoweredBody {
    pub(crate) fn from_item(item: LoweredItem, ast_verified: bool) -> Self {
        Self {
            decl: Decl::from_stmt(item.decl, ast_verified),
            refs: item.refs,
            names: item.names,
            loc: item.loc,
            dts: item.dts,
            zombies: item.zombies,
            js_alloc_origins: item.js_alloc_origins,
            bigints: item.bigints,
            hoisted_consts: item.hoisted_consts,
        }
    }

    pub(crate) fn into_item(self) -> LoweredItem {
        LoweredItem {
            decl: self.decl.into_stmt(),
            refs: self.refs,
            names: self.names,
            loc: self.loc,
            dts: self.dts,
            zombies: self.zombies,
            js_alloc_origins: self.js_alloc_origins,
            bigints: self.bigints,
            hoisted_consts: self.hoisted_consts,
        }
    }
}

/// One item's lowered declaration (with inline verification state), or the decline that stopped
/// it, what the passes did to it, and its alloc-site accounting as the sidecar's `alloc` block
/// (`None` for an item with no `Func`).
#[derive(Clone)]
pub(crate) struct LoweredRow {
    pub(crate) name: JsName,
    pub(crate) result: Result<LoweredBody, Decline>,
    pub(crate) stats: OptStats,
    pub(crate) alloc: Option<String>,
}

pub(super) fn to_hoist_rows(
    rows: Vec<LoweredRow>,
) -> (Vec<crate::link::hoist_consts::LoweredRow>, Vec<bool>) {
    let mut out = Vec::with_capacity(rows.len());
    let mut was_verified = Vec::with_capacity(rows.len());
    for row in rows {
        let verified = row.result.as_ref().is_ok_and(|b| b.decl.is_verified());
        was_verified.push(verified);
        out.push((
            row.name,
            row.result.map(LoweredBody::into_item),
            row.stats,
            row.alloc,
        ));
    }
    (out, was_verified)
}

pub(super) fn from_hoist_rows(
    rows: Vec<crate::link::hoist_consts::LoweredRow>,
    was_verified: &[bool],
    hoist_touched: bool,
) -> Vec<LoweredRow> {
    rows.into_iter()
        .enumerate()
        .map(|(i, (name, result, stats, alloc))| {
            let keep_verified = !hoist_touched && was_verified.get(i).copied().unwrap_or(false);
            LoweredRow {
                name,
                result: result.map(|item| LoweredBody::from_item(item, keep_verified)),
                stats,
                alloc,
            }
        })
        .collect()
}

/// The lowerer's view of one item, or `None` when the item is not a lane decision.
pub(super) fn lower_input<'a>(
    name: &'a JsName,
    item: &'a LinkItem,
    ctx: &Ctx<'a>,
    plans: &'a WholeProgramPlans<'a>,
    call_retargets: &'a crate::lower::CallRetargets,
    str_repr: StrWireRepr,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
) -> Option<LowerInput<'a>> {
    let interns = item.jir.interns()?;
    Some(LowerInput {
        name,
        summary: item.jir.summary()?,
        body: item.jir.body_ref()?,
        origins: item.jir.origins(),
        origin_object: item.jir.object().map(Arc::as_ref),
        interns,
        table: &interns.types,
        opts: ctx.opts,
        plans,
        call_retargets,
        str_repr,
        ascii,
    })
}

/// A `static` and a vtable are absent: they have no `Func`, and phase C lowers them from the
/// body's own tree.
pub(super) fn build_funcs(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    ctx: &Ctx<'_>,
) -> BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> {
    let mut eligible: Vec<(&JsName, &LinkItem)> = names
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            let body = item.jir.body()?;
            if item.jir.summary().is_none() || item.jir.interns().is_none() || !body.is_function() {
                return None;
            }
            Some((name, item))
        })
        .collect();
    eligible.sort_by(|(a_name, a_item), (b_name, b_item)| {
        let blocks = |item: &LinkItem| {
            item.jir
                .body()
                .and_then(crate::jir::Body::as_fn)
                .map_or(0, |fn_body| fn_body.blocks.len())
        };
        blocks(b_item)
            .cmp(&blocks(a_item))
            .then_with(|| a_name.cmp(b_name))
    });
    let built = crate::par::map(&eligible, |&(name, item)| {
        // Phase A builds SSA only; whole-program plans are not needed yet.
        let input = lower_input(
            name,
            item,
            ctx,
            &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
            crate::lower::EMPTY_CALL_RETARGETS,
            StrWireRepr::from_fat(ctx.fat_str),
            None,
        )
        .expect("eligible item has JIR inputs");
        crate::lower::build_func(&input)
    });
    eligible
        .into_iter()
        .zip(built)
        .map(|((name, _), res)| (name.clone(), res))
        .collect()
}

pub(super) fn opt_debug_func() -> Option<&'static str> {
    static FILTER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    FILTER
        .get_or_init(|| crate::env::read_knob(crate::env::EnvKnob::OptDebugFunc))
        .as_deref()
}

pub(super) fn repr_debug_solve() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::ReprDebugSolve))
}

/// Shared immutable inputs for [`prepare_opt_func`].
pub(super) struct OptFuncCx<'a> {
    pub(super) opts: &'a Opts,
    pub(super) bounds_facts: Option<&'a ProgramBoundsFacts>,
    pub(super) effects: Option<&'a EffectsSummaries>,
}

/// Op-weighted cost heuristic for LPT work scheduling so giant low-block functions launch at t=0.
pub(super) fn func_op_weight(func: &Func) -> usize {
    func.blocks.iter().map(|b| b.plain_ops.len() + 2).sum()
}

fn build_evicted_fn_header(
    fn_body: &crate::jir::FnBody,
    interns: Option<&crate::jir::Interns>,
    live_jir_fn_ids: &HashSet<crate::jir::semantic::ItemId>,
    live_jir_fn_names: &HashSet<&str>,
) -> crate::item::FnBodyHeader {
    let mut caller_location_tys = Vec::new();
    let mut has_host_block_or_extern = matches!(
        fn_body.semantic,
        crate::jir::semantic::BodySemantic::JsExportOut
            | crate::jir::semantic::BodySemantic::JsMarshalToJs
            | crate::jir::semantic::BodySemantic::JsMarshalFromJs
            | crate::jir::semantic::BodySemantic::JsCodecToJs
            | crate::jir::semantic::BodySemantic::JsCodecFromJs
    ) && crate::link::partition::body_needs_box_sym_non_enum(
        Some(&crate::jir::Body::Function(crate::jir::FnBody {
            item: fn_body.item,
            signature: fn_body.signature.clone(),
            locals: Default::default(),
            blocks: Default::default(),
            semantic: fn_body.semantic,
        })),
        interns,
    );
    let mut boundary_call_tys = Vec::new();
    let mut boundary_host_helpers = Vec::new();
    let mut std_call_crates = Vec::new();
    for block in &fn_body.blocks {
        let crate::jir::semantic::Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if let crate::jir::semantic::CallSemantic::Standard(op) = call.semantic {
            if let crate::jir::semantic::Callee::Direct(callee_ref) = &call.callee {
                let entry = (op, callee_ref.item.definition.crate_id);
                if !std_call_crates.contains(&entry) {
                    std_call_crates.push(entry);
                }
            }
        }
        if crate::link::emit::host_call_may_expose_box_sym(interns, call) {
            has_host_block_or_extern = true;
        }
        if let Some(interns) = interns {
            let types = &interns.types;
            if let crate::jir::semantic::Callee::Intrinsic { name, .. } = &call.callee {
                if interns.str(*name) == Some("caller_location") {
                    let loc_ty = crate::lower::js::value::pointee_of(types, call.destination.ty)
                        .unwrap_or(call.destination.ty);
                    caller_location_tys.push(types.peeled(loc_ty));
                }
            }
            let is_boundary_call =
                matches!(
                    call.semantic,
                    crate::jir::semantic::CallSemantic::Host(_)
                        | crate::jir::semantic::CallSemantic::RawParts
                ) || (matches!(
                    call.callee,
                    crate::jir::semantic::Callee::Foreign { .. }
                        | crate::jir::semantic::Callee::Runtime { .. }
                ) && !crate::plan::enum_repr::is_representation_opaque_runtime(
                    &call.callee,
                    interns,
                )) || match &call.callee {
                    crate::jir::semantic::Callee::Direct(target) => {
                        !live_jir_fn_ids.contains(&target.item)
                            && !interns
                                .str(target.link_name)
                                .is_some_and(|n| live_jir_fn_names.contains(n))
                    }
                    _ => false,
                };
            if is_boundary_call {
                for arg in &call.arguments {
                    boundary_call_tys.push(arg.ty);
                }
                boundary_call_tys.push(call.destination.ty);
                if let Some(host) = call.semantic.host_payload() {
                    for (_, helper) in host.helpers() {
                        boundary_host_helpers.push(helper.item);
                    }
                }
            }
        }
    }
    crate::item::FnBodyHeader {
        item: fn_body.item,
        semantic: fn_body.semantic,
        signature: fn_body.signature.clone(),
        caller_location_tys,
        has_host_block_or_extern,
        boundary_call_tys,
        boundary_host_helpers,
        std_call_crates,
    }
}

/// Evicts JIR-S `Body::Function` `locals`/`blocks` CFGs into compact `LinkJir::EvictedFn` headers
/// for every successfully built function with a backing `Object`, keeping `Static`/`Vtable` and
/// declined functions decoded. Skipped when `--js-opt-report` or `--jir-dump-conflicts` needs full
/// JIR-S bodies later in the link.
pub(super) fn evict_phase_a_fn_bodies<S>(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    opts: &Opts,
) {
    if opts.optimization_report().is_some() || opts.jir_dump_conflicts().is_some() {
        return;
    }
    let mut live_jir_fn_ids: HashSet<crate::jir::semantic::ItemId> =
        HashSet::with_capacity(funcs.len());
    let mut live_jir_fn_names: HashSet<&str> = HashSet::with_capacity(funcs.len());
    for (name, res) in funcs {
        if let Ok(func) = res {
            live_jir_fn_ids.insert(func.item);
            live_jir_fn_names.insert(name.as_str());
        }
    }
    for (name, res) in funcs {
        if res.is_err() {
            continue;
        }
        if let Some(item) = table.get_mut(name) {
            item.jir.evict_fn_body(|fn_body, interns| {
                build_evicted_fn_header(fn_body, interns, &live_jir_fn_ids, &live_jir_fn_names)
            });
        }
    }
}

/// Re-decodes any [`crate::item::LinkJir::EvictedFn`] items in `names` back into full decoded
/// `Body::Function`s from backing `Object` section S3 (used only on rare Phase B1/C retries).
pub(super) fn redecode_evicted_fn_bodies(
    table: &mut BTreeMap<JsName, LinkItem>,
    names: &[JsName],
) -> Vec<JsName> {
    let to_redecode: Vec<JsName> = names
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| item.jir.fn_header().is_some())
        })
        .cloned()
        .collect();
    if to_redecode.is_empty() {
        return Vec::new();
    }
    if crate::par::num_threads() > 1 && to_redecode.len() > 1 {
        let taken: Vec<(JsName, crate::item::LinkJir)> = to_redecode
            .iter()
            .filter_map(|name| {
                let item = table.get_mut(name)?;
                Some((name.clone(), std::mem::take(&mut item.jir)))
            })
            .collect();
        let restored = crate::par::map_owned(taken, |(name, mut jir)| {
            jir.ensure_decoded_fn()
                .expect("invariant: backing object S3 body remains available during lane retry");
            (name, jir)
        });
        for (name, jir) in restored {
            if let Some(item) = table.get_mut(&name) {
                item.jir = jir;
            }
        }
    } else {
        for name in &to_redecode {
            if let Some(item) = table.get_mut(name) {
                item.jir.ensure_decoded_fn().expect(
                    "invariant: backing object S3 body remains available during lane retry",
                );
            }
        }
    }
    to_redecode
}

/// Shared immutable inputs for Phase C [`lower_all`] / [`lower_all_streaming`].
pub(super) struct LowerAllCx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) names: &'a [JsName],
    pub(super) ctx: &'a Ctx<'a>,
    pub(super) plan: &'a AbiPlan,
    pub(super) repr: &'a ReprOutcome,
    pub(super) repr_body_overrides:
        Option<&'a BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    pub(super) soa: &'a SoaPlan,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) flat_i64_array: &'a FlatI64ArrayPlan,
    pub(super) flat_fields: &'a FlatFieldsPlan,
    pub(super) str_region: &'a InstalledStrRegion,
    pub(super) effects: Option<&'a EffectsSummaries>,
    pub(super) windowed_chunk_slice_params: &'a BTreeMap<JsName, u64>,
    pub(super) has_int_to_ptr: bool,
    pub(super) defined: &'a BTreeSet<JsName>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) fault: Option<&'a str>,
    pub(super) bigints: Option<&'a crate::lower::bigint::BigIntNames>,
    pub(super) vtable_pics: Option<&'a crate::lower::js::unsize::VtablePicIndex>,
}

/// Extracts `(param_count, peeled_non_receiver_arg_tys, peeled_non_zst_ret_ty)` from a vtable
/// method's JIR `Signature`, unpacking `"rust-call"` spread tuples when present.
fn unpack_vtable_pic_method_sig(
    sig: &mires_object::jir::semantic::Signature,
    types: &crate::jir::types::TypeTable,
) -> Option<(
    usize,
    Vec<crate::jir::types::TypeId>,
    Option<crate::jir::types::TypeId>,
)> {
    if sig.abi.caller_location || sig.arguments.is_empty() {
        return None;
    }
    let mut arg_tys = Vec::new();
    for (idx, &arg_ty) in sig.arguments.iter().enumerate().skip(1) {
        let is_spread = sig
            .abi
            .spread
            .is_some_and(|sp| sp.local.0 as usize == idx + 1);
        if is_spread {
            let sp = sig.abi.spread.expect("checked is_some_and");
            let peeled = types.peeled(arg_ty);
            let mires_object::jir::types::TypeKind::Tuple(elems) = &types.get(peeled)?.kind else {
                return None;
            };
            if elems.len() != usize::from(sp.arity) {
                return None;
            }
            for &elem in elems {
                arg_tys.push(types.peeled(elem));
            }
        } else {
            arg_tys.push(types.peeled(arg_ty));
        }
    }
    let ret_ty = (!types.is_zst(sig.result)).then(|| types.peeled(sig.result));
    Some((1 + arg_tys.len(), arg_tys, ret_ty))
}

/// Builds a deterministic signature-tagged guarded polymorphic inline cache index from live
/// decoded `ItemKind::Vtable` items.
pub(crate) fn build_vtable_pic_index(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> crate::lower::js::unsize::VtablePicIndex {
    use crate::lower::js::unsize::{
        VtablePicEntry, VtablePicIndex, VtablePicMethod, MAX_VIRTUAL_PIC_CANDIDATES,
    };
    use mires_object::jir::semantic::{TraitRefKey, VtableMethod};

    let mut pics: VtablePicIndex = BTreeMap::new();
    let mut disqualified: BTreeSet<TraitRefKey> = BTreeSet::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(vtable), Some(interns)) = (
            item.jir.body().and_then(|b| b.as_vtable()),
            item.jir.interns(),
        ) else {
            continue;
        };
        let Some(principal) = vtable.trait_ref else {
            continue;
        };
        if disqualified.contains(&principal) {
            continue;
        }
        let entry = pics.entry(principal).or_default();
        if entry.len() >= MAX_VIRTUAL_PIC_CANDIDATES {
            pics.remove(&principal);
            disqualified.insert(principal);
            continue;
        }
        let mut methods = BTreeMap::new();
        for (idx, method) in vtable.methods.iter().enumerate() {
            if let VtableMethod::Method(direct_ref) = method {
                let Some(fn_name) = interns.str(direct_ref.link_name) else {
                    continue;
                };
                if !live.contains(fn_name) {
                    continue;
                }
                let Some(fn_item) = table
                    .get(fn_name)
                    .filter(|f| f.kind == ItemKind::Fn && f.zombies.is_empty())
                else {
                    continue;
                };
                let (Some(fn_sig), Some(fn_interns)) =
                    (fn_item.jir.fn_signature(), fn_item.jir.interns())
                else {
                    continue;
                };
                let Some((param_count, arg_tys, ret_ty)) =
                    unpack_vtable_pic_method_sig(fn_sig, &fn_interns.types)
                else {
                    continue;
                };
                methods.insert(
                    3u32 + idx as u32,
                    VtablePicMethod {
                        name: fn_name.to_owned(),
                        param_count,
                        arg_tys,
                        ret_ty,
                    },
                );
            }
        }
        entry.push(VtablePicEntry {
            vtable: name.as_str().to_owned(),
            methods,
        });
    }
    pics.retain(|_, entries| entries.iter().any(|e| !e.methods.is_empty()));
    pics
}

/// On a failed proof, replay can recover the pre-pass IR. Preserve the failure
/// count so strict links still reject the result.
pub(super) fn prepare_opt_func(
    name: &JsName,
    func: VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    opt_cx: &OptFuncCx<'_>,
) -> Result<(VerifiedFunc<AbiRewritten>, OptStats, Option<String>), Decline> {
    prepare_opt_func_with_plans(name, func, interns, opt_cx, None)
}

fn prepare_opt_func_with_plans(
    name: &JsName,
    func: VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    opt_cx: &OptFuncCx<'_>,
    native_plans: Option<(&WholeProgramPlans<'_>, Option<&AbiPlan>, bool)>,
) -> Result<(VerifiedFunc<AbiRewritten>, OptStats, Option<String>), Decline> {
    let func = if let Some((plans, abi, is_fat_str)) = native_plans {
        let func = if plans.heap.native_rc_enabled() {
            crate::opt::native_rc_lower::lower_native_rc(
                func,
                &interns.types,
                interns,
                plans,
                is_fat_str,
            )?
        } else {
            func
        };
        let func = if plans.heap.native_vec_enabled() {
            crate::opt::native_vec_lower::lower_native_vec(
                func,
                &interns.types,
                interns,
                plans,
                abi,
            )?
        } else {
            func
        };
        if plans.heap.native_vec_enabled() && plans.soa.is_some_and(|soa| !soa.is_empty()) {
            crate::opt::soa_vec_lower::lower_soa_vec(func, &interns.types, interns, plans, abi)?
        } else {
            func
        }
    } else {
        func
    };
    let mut stats = OptStats::default();
    let saved = crate::opt::witness::enabled().then(|| func.clone());
    let outcome = crate::opt::pipeline::optimize_verified_with_facts_and_effects_named(
        func,
        &interns.types,
        interns,
        opt_cx.opts,
        opt_cx.bounds_facts,
        opt_cx.effects,
        Some(name.as_str()),
        &mut stats,
    );
    match outcome {
        Err(Decline::Proof(_)) if saved.is_some() => {
            let func = saved.expect("checked above");
            let recorded = stats.witnesses_recorded;
            let failed = stats.witnesses_failed.max(1);
            stats = OptStats {
                witnesses_recorded: recorded,
                witnesses_failed: failed,
                ..OptStats::default()
            };
            let alloc = opt_cx
                .opts
                .needs_lane_telemetry()
                .then(|| crate::analysis::alloc_sites::AllocSites::of(&func, interns).to_json());
            Ok((func, stats, alloc))
        }
        Err(decline) => {
            if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
                eprintln!("opt-func: {} declined: {decline}", name.as_str());
            }
            Err(decline)
        }
        Ok(func) => {
            // The `MIRES_O_DEBUG_FUNC` precedent, after the per-item passes: the exact `Func`
            // the alloc analysis counts and the printer prints.
            if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
                eprintln!("opt-func: {} = {:#?}", name.as_str(), func.as_func());
            }
            let alloc = opt_cx
                .opts
                .needs_lane_telemetry()
                .then(|| crate::analysis::alloc_sites::AllocSites::of(&func, interns).to_json());
            Ok((func, stats, alloc))
        }
    }
}

fn build_opt_plans<'a>(
    lcx: &LowerAllCx<'a>,
    opt_cx: &OptFuncCx<'a>,
    item: &LinkItem,
) -> WholeProgramPlans<'a> {
    let heap = lcx.ctx.heap;
    let skip_soa = heap.skips_hook(Some(item));
    WholeProgramPlans {
        items: lcx.ctx.items,
        drop_glue: lcx.ctx.drop_glue,
        vec_oob_asserts: lcx.ctx.vec_oob_asserts,
        vtables: lcx.str_region.vtables_for(false, lcx.ctx.vtables),
        vtable_pics: lcx
            .vtable_pics
            .unwrap_or(&crate::lower::js::unsize::EMPTY_VTABLE_PICS),
        byte_views: lcx.ctx.byte_views,
        heap,
        soa: (!skip_soa).then_some(lcx.soa),
        pod_flat: Some(lcx.pod_flat),
        flat_i64_array: Some(lcx.flat_i64_array),
        flat_fields: Some(lcx.flat_fields),
        repr: CommittedReprBundle::from_outcome(lcx.repr),
        windowed_chunk_slice_params: Some(lcx.windowed_chunk_slice_params),
        has_int_to_ptr: lcx.has_int_to_ptr,
        readonly_callees: None,
        bounds_facts: opt_cx.bounds_facts,
        erased_cast_info: crate::lower::js::ErasedCastInfo::Conservative,
        track_panic_unwind: lcx.ctx.track_panic_unwind,
    }
}

pub(super) fn prepare_opt_funcs(
    lcx: &LowerAllCx<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    opt_cx: &OptFuncCx<'_>,
    prepared_meta: &mut BTreeMap<JsName, (OptStats, Option<String>)>,
) {
    let mut work: Vec<(
        JsName,
        &LinkItem,
        VerifiedFunc<AbiRewritten>,
        &crate::jir::Interns,
    )> = Vec::new();
    for name in lcx.names {
        if lcx.repr.bodies.contains_key(name) || lcx.str_region.is_fat(name, Some(lcx.plan)) {
            continue;
        }
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.jir.summary().is_none() || item.jir.body_ref().is_none() {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(Ok(func)) = funcs.remove(name) {
            work.push((name.clone(), item, func, interns));
        }
    }
    work.sort_by(|(a_name, _, a_func, _), (b_name, _, b_func, _)| {
        func_op_weight(b_func.as_func())
            .cmp(&func_op_weight(a_func.as_func()))
            .then_with(|| a_name.cmp(b_name))
    });
    let prepared = crate::par::map_owned(work, |(name, item, func, interns)| {
        let plans = build_opt_plans(lcx, opt_cx, item);
        let res = prepare_opt_func_with_plans(
            &name,
            func,
            interns,
            opt_cx,
            Some((&plans, Some(lcx.plan), false)),
        );
        (name, res)
    });
    for (name, res) in prepared {
        match res {
            Ok((func, opt_stats, opt_alloc)) => {
                funcs.insert(name.clone(), Ok(func));
                prepared_meta.insert(name, (opt_stats, opt_alloc));
            }
            Err(decline) => {
                funcs.insert(name, Err(decline));
            }
        }
    }
}

pub(super) fn compute_bstr_ascii(
    lcx: &LowerAllCx<'_>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> crate::analysis::ascii::AsciiFacts {
    let live_funcs: BTreeMap<JsName, &Func> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if lcx.repr.bodies.contains_key(name)
                || lcx
                    .repr_body_overrides
                    .is_some_and(|overrides| overrides.contains_key(name))
                || lcx.str_region.is_fat(name, Some(lcx.plan))
            {
                return None;
            }
            res.as_ref().ok().map(|f| (name.clone(), f.as_func()))
        })
        .collect();
    let roots: BTreeSet<JsName> = lcx
        .ctx
        .opts
        .roots()
        .iter()
        .map(|r| JsName::new(r.clone()))
        .collect();
    crate::analysis::ascii::compute(
        &live_funcs,
        lcx.table,
        lcx.repr,
        lcx.plan,
        &roots,
        lcx.defined,
        lcx.live,
    )
}

pub(super) struct LowerWorkItem<'a> {
    pub(super) idx: usize,
    pub(super) name: &'a JsName,
    pub(super) item: &'a LinkItem,
    pub(super) func: Option<Result<VerifiedFunc<AbiRewritten>, Decline>>,
    pub(super) prepared: Option<(OptStats, Option<String>)>,
    pub(super) abi_plan: Option<&'a AbiPlan>,
    pub(super) heap_override: Option<&'a HeapPlan>,
    pub(super) windowed_override: Option<&'a BTreeMap<JsName, u64>>,
}

/// Computes whole-program ZST-erasure facts (`erased_cast_targets` + `non_arith_zst_erasers`)
/// across all live non-`repr.bodies` JIR functions, failing closed to `None` when unoptimized or
/// when any live non-JIR function is empty or calls `__rt.thin(`.
pub(super) fn compute_program_erased_cast_facts(
    lcx: &LowerAllCx<'_>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> Option<crate::lower::js::ptr::ErasedCastFacts> {
    if !lcx.ctx.opts.is_optimized() {
        return None;
    }
    let mut all_funcs: Vec<(&Func, &crate::jir::Interns)> = Vec::new();
    let mut allow_non_arith_zst = lcx.ctx.opts.is_optimized();
    for name in lcx.live {
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || lcx.repr.bodies.contains_key(name) {
            continue;
        }
        if let Some(Ok(func)) = funcs.get(name) {
            let interns = item.jir.interns()?;
            all_funcs.push((func.as_func(), interns));
        } else if item.js.is_empty() || item.js.contains("__rt.thin(") {
            return None;
        } else {
            allow_non_arith_zst = false;
        }
    }
    Some(crate::lower::js::ptr::compute_erased_cast_facts(
        &all_funcs,
        allow_non_arith_zst,
    ))
}

pub(super) fn lower_one_item(
    lcx: &LowerAllCx<'_>,
    opt_cx: &OptFuncCx<'_>,
    ascii: Option<&crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&crate::lower::js::ptr::ErasedCastFacts>,
    work: LowerWorkItem<'_>,
) -> (usize, LoweredRow, bool) {
    let LowerWorkItem {
        idx,
        name,
        item,
        func,
        prepared,
        abi_plan,
        heap_override,
        windowed_override,
    } = work;
    let plan = abi_plan.unwrap_or(lcx.plan);
    let str_repr = lcx.str_region.str_repr_for(name, Some(plan));
    let is_fat = str_repr.is_fat();
    let plan_retargets = plan.call_retargets(name);
    let merged = lcx
        .str_region
        .merged_retargets_for(str_repr, plan_retargets);
    let retargets = merged.as_ref().unwrap_or(plan_retargets);
    let heap = heap_override.unwrap_or(lcx.ctx.heap);
    let skip_soa = heap.skips_hook(Some(item));
    let plans = WholeProgramPlans {
        items: lcx.ctx.items,
        drop_glue: lcx.ctx.drop_glue,
        vec_oob_asserts: lcx.ctx.vec_oob_asserts,
        vtables: lcx.str_region.vtables_for(is_fat, lcx.ctx.vtables),
        vtable_pics: (!is_fat)
            .then_some(lcx.vtable_pics)
            .flatten()
            .unwrap_or(&crate::lower::js::unsize::EMPTY_VTABLE_PICS),
        byte_views: lcx.ctx.byte_views,
        heap,
        soa: (!skip_soa).then_some(lcx.soa),
        pod_flat: Some(lcx.pod_flat),
        flat_i64_array: Some(lcx.flat_i64_array),
        flat_fields: Some(lcx.flat_fields),
        repr: CommittedReprBundle::from_outcome(lcx.repr),
        windowed_chunk_slice_params: Some(
            windowed_override.unwrap_or(lcx.windowed_chunk_slice_params),
        ),
        has_int_to_ptr: lcx.has_int_to_ptr,
        readonly_callees,
        bounds_facts: opt_cx.bounds_facts,
        erased_cast_info: erased_cast_facts.map_or(
            crate::lower::js::ErasedCastInfo::Conservative,
            crate::lower::js::ErasedCastInfo::Facts,
        ),
        track_panic_unwind: lcx.ctx.track_panic_unwind,
    };
    let final_phase = FinalPhase {
        abi: Some(ActiveAbi::new(plan)),
        bigints: lcx.bigints,
    };
    let input = lower_input(
        name,
        item,
        lcx.ctx,
        &plans,
        retargets,
        str_repr,
        (!is_fat).then(|| ascii.map(|a| a.for_item(name))).flatten(),
    )
    .expect("pre-filtered item has JIR inputs");
    crate::profile::bump(crate::profile::Counter::LowerFinal);
    let mut stats = OptStats::default();
    let mut alloc = None;
    let mut func_for_soa: Option<VerifiedFunc<AbiRewritten>> = None;
    let mut pre_opt_soa_touched: Option<bool> = None;
    let mut result: Result<LoweredBody, Decline> = match lcx
        .repr_body_overrides
        .and_then(|m| m.get(name))
        .or_else(|| lcx.repr.bodies.get(name))
    {
        // A committed standard-operation item: the registry's native body replaces the `Func`
        // whole.
        Some(body) => {
            if let Some(Ok(f)) = func {
                func_for_soa = Some(f);
            }
            Ok(LoweredBody::from_item(
                native_body_item(
                    name,
                    body,
                    (!lcx.ctx.opts.is_optimized())
                        .then_some(lcx.bigints)
                        .flatten(),
                ),
                false,
            ))
        }
        None => match func {
            // A `static` or a vtable: no `Func`, no passes, lowered from its own tree using the
            // exact same `&plans` as functions (eliminating `..default()` divergence).
            None => lower_item_verified(&input, final_phase.into_phase())
                .map(|out| LoweredBody::from_item(out.item, out.ast_verified)),
            Some(Err(decline)) => Err(decline),
            Some(Ok(func)) => {
                let prepared = match prepared {
                    Some((opt_stats, opt_alloc)) => {
                        let func = if plans.heap.native_rc_enabled()
                            && !func
                                .carrier_policy()
                                .allows(crate::jir::repr::Carrier::NativeRc)
                        {
                            crate::opt::native_rc_lower::lower_native_rc(
                                func,
                                input.table,
                                input.interns,
                                &plans,
                                is_fat,
                            )
                        } else {
                            Ok(func)
                        };
                        let func = func.and_then(|func| {
                            if plans.heap.native_vec_enabled()
                                && !func
                                    .carrier_policy()
                                    .allows(crate::jir::repr::Carrier::NativeVec)
                            {
                                crate::opt::native_vec_lower::lower_native_vec(
                                    func,
                                    input.table,
                                    input.interns,
                                    &plans,
                                    Some(plan),
                                )
                            } else {
                                Ok(func)
                            }
                        });
                        let func = func.and_then(|func| {
                            if plans.heap.native_vec_enabled()
                                && plans.soa.is_some_and(|soa| !soa.is_empty())
                                && !func
                                    .carrier_policy()
                                    .allows(crate::jir::repr::Carrier::SoaVec)
                            {
                                crate::opt::soa_vec_lower::lower_soa_vec(
                                    func,
                                    input.table,
                                    input.interns,
                                    &plans,
                                    Some(plan),
                                )
                            } else {
                                Ok(func)
                            }
                        });
                        func.map(|f| (f, opt_stats, opt_alloc))
                    }
                    None => {
                        if !skip_soa && !lcx.soa.is_empty() {
                            pre_opt_soa_touched = Some(lcx.soa.func_may_touch_soa(
                                name,
                                func.as_func(),
                                Some(input.body),
                                input.interns,
                            ));
                        }
                        prepare_opt_func_with_plans(
                            name,
                            func,
                            input.interns,
                            opt_cx,
                            Some((&plans, Some(plan), is_fat)),
                        )
                    }
                };
                match prepared {
                    Err(decline) => Err(decline),
                    Ok((func, opt_stats, opt_alloc)) => {
                        stats = opt_stats;
                        alloc = opt_alloc;
                        let lowered = lower_func_final_verified(&input, &func, final_phase)
                            .map(|out| LoweredBody::from_item(out.item, out.ast_verified));
                        func_for_soa = Some(func);
                        lowered
                    }
                }
            }
        },
    };
    if let Err(decline) = &result {
        if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
            eprintln!("opt-func: {} declined: {decline}", name.as_str());
        }
    }
    let touched = plan.touches(name) || lcx.repr.touched.contains(name);
    if touched && lcx.fault.is_some_and(|item| name.as_str().contains(item)) {
        result = Err(Decline::Lower(LowerDecline::Other {
            op: OpClass::Region,
            detail: "MIRES_JIR_ABI_FAULT".to_owned(),
        }));
    }
    if touched && repr_debug_solve() {
        if let Err(decline) = &result {
            eprintln!("lane-retry: `{}` declined: {decline:?}", name.as_str());
        }
    }
    let pre_abi_name = plan.clones().get(name).unwrap_or(name);
    let post_o_audited = lcx.flat_fields.is_item_audited(pre_abi_name)
        && lcx.flat_i64_array.is_item_audited(pre_abi_name)
        && (skip_soa || lcx.soa.is_item_audited(name));
    let pod_flat_touched = !lcx.pod_flat.is_empty();
    let flat_i64_touched = !lcx.flat_i64_array.is_empty();
    let flat_fields_touched = !lcx.flat_fields.is_empty();
    let str_plan_touched =
        lcx.str_region.is_speculative_region() || input.plans.utf16_str_enabled();
    let other_touched =
        touched || pod_flat_touched || flat_i64_touched || flat_fields_touched || str_plan_touched;
    let item_retry = post_o_audited
        && match &result {
            Err(_) => true,
            Ok(lowering) => refusal(
                item,
                lowering,
                &refs_of(lowering.decl.as_stmt(), name),
                lcx.defined,
                lcx.live,
            )
            .is_err(),
        }
        && (other_touched
            || (!skip_soa
                && !lcx.soa.is_empty()
                && match func_for_soa.as_ref() {
                    Some(f) => lcx.soa.func_may_touch_soa(
                        name,
                        f.as_func(),
                        Some(input.body),
                        input.interns,
                    ),
                    None => pre_opt_soa_touched.unwrap_or_else(|| lcx.soa.item_may_touch_soa(item)),
                }));
    (
        idx,
        LoweredRow {
            name: name.clone(),
            result,
            stats,
            alloc,
        },
        item_retry,
    )
}

/// Computes the set of functions sitting on any direct-call cycle (self-recursive or mutually
/// recursive SCC) directly from the post-ABI JIR-R call graph + `repr.bodies` using an iterative
/// Tarjan SCC walk, avoiding a post-lowering JS-AST scan across all 15k+ items.
pub(super) fn compute_recursive_function_names_jir(
    lcx: &LowerAllCx<'_>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> BTreeSet<JsName> {
    let mut node_names: Vec<&JsName> = Vec::with_capacity(lcx.names.len());
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for name in lcx.names {
        if funcs.get(name).is_some_and(Result::is_ok) || lcx.repr.bodies.contains_key(name) {
            let idx = node_names.len();
            node_names.push(name);
            name_to_idx.insert(name.as_str(), idx);
        }
    }
    let n = node_names.len();
    if n == 0 {
        return BTreeSet::new();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (caller_idx, &caller_name) in node_names.iter().enumerate() {
        if let Some(native_body) = lcx.repr.bodies.get(caller_name) {
            for stmt in &native_body.statements {
                jsast::visit_idents(stmt, &mut |ident| {
                    if let Some(&callee_idx) = name_to_idx.get(ident) {
                        adj[caller_idx].push(callee_idx);
                    }
                });
            }
            continue;
        }
        let Some(Ok(func)) = funcs.get(caller_name) else {
            continue;
        };
        let Some(interns) = lcx.table.get(caller_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let str_repr = lcx.str_region.str_repr_for(caller_name, Some(lcx.plan));
        let plan_retargets = lcx.plan.call_retargets(caller_name);
        let merged = lcx
            .str_region
            .merged_retargets_for(str_repr, plan_retargets);
        let retargets = merged.as_ref().unwrap_or(plan_retargets);
        let mut record_callee = |callee: &RCallee| {
            let RCallee::Direct { item, link_name } = callee else {
                return;
            };
            let target_str = retargets
                .get(item)
                .map(JsName::as_str)
                .or_else(|| lcx.ctx.items.get(item).map(|e| e.name.as_str()))
                .or_else(|| interns.str(*link_name));
            if let Some(callee_idx) = target_str.and_then(|s| name_to_idx.get(s).copied()) {
                adj[caller_idx].push(callee_idx);
            }
        };
        for block in &func.blocks {
            // `all_ops()` yields both plain ops and the embedded `RTerm::Invoke` op.
            for op in block.all_ops() {
                if let mires_jir_ssa::repr::OpKind::Call { callee, .. } = &op.kind {
                    record_callee(callee);
                }
            }
        }
    }
    for edges in &mut adj {
        edges.sort_unstable();
        edges.dedup();
    }

    // Iterative Tarjan SCC.
    const UNVISITED: u32 = u32::MAX;
    let mut index_of = vec![UNVISITED; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut next_index = 0u32;
    let mut recursive = BTreeSet::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if index_of[start] != UNVISITED {
            continue;
        }
        index_of[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, edge_pos)) = call_stack.last_mut() {
            let v = *v;
            if *edge_pos < adj[v].len() {
                let w = adj[v][*edge_pos];
                *edge_pos += 1;
                if index_of[w] == UNVISITED {
                    index_of[w] = next_index;
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index_of[w]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == index_of[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    let is_cycle = scc.len() > 1 || adj[v].binary_search(&v).is_ok();
                    if is_cycle {
                        for idx in scc {
                            recursive.insert(node_names[idx].clone());
                        }
                    }
                }
            }
        }
    }
    recursive
}

pub(super) fn build_readonly_callees(lcx: &LowerAllCx<'_>) -> Option<Arc<BTreeSet<JsName>>> {
    lcx.effects.map(|effects| {
        let mut set = BTreeSet::new();
        for (name, state) in effects.iter() {
            if state
                .usable()
                .is_some_and(|summary| summary.purity != crate::analysis::effects::Purity::Effect)
                && !lcx.repr.bodies.contains_key(name)
                && !lcx.repr.touched.contains(name)
            {
                set.insert(name.clone());
            }
        }
        for (clone, source) in lcx.plan.clones() {
            if set.contains(source) {
                set.insert(clone.clone());
            }
        }
        Arc::new(set)
    })
}

/// Phase C (batch mode for partitioned baseline fallback): optimize and print each item.
pub(super) fn lower_all(
    lcx: &LowerAllCx<'_>,
    mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> (Vec<LoweredRow>, bool) {
    let bounds_facts = lcx.ctx.opts.is_optimized().then(|| {
        crate::analysis::arena::analyze(
            lcx.table,
            &funcs,
            &lcx.repr.bodies,
            lcx.live,
            lcx.ctx.opts,
            lcx.ctx.heap,
        )
    });
    let opt_cx = OptFuncCx {
        opts: lcx.ctx.opts,
        bounds_facts: bounds_facts.as_ref(),
        effects: lcx.effects,
    };
    let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
    let run_ascii =
        PassConfig::from_opts(lcx.ctx.opts).ascii_analysis() && lcx.str_region.has_non_fat_items();
    if run_ascii {
        prepare_opt_funcs(lcx, &mut funcs, &opt_cx, &mut prepared_meta);
    }
    let post_dce_out = lcx.ctx.opts.is_optimized().then(|| {
        crate::profile::time("lane.C.post_dce", || {
            let can_use_native_string = |name: &JsName| {
                lcx.ctx.heap.native_string_enabled() && !lcx.str_region.is_fat(name, Some(lcx.plan))
            };
            optimize_whole_program_post_dce(
                &mut funcs,
                PostDceInput {
                    table: lcx.table,
                    live: lcx.live,
                    items: lcx.ctx.items,
                    repr: lcx.repr,
                    str_region: lcx.str_region,
                    opts: lcx.ctx.opts,
                    can_use_native_string: &can_use_native_string,
                    pinned_loc_items: None,
                },
            )
        })
    });
    let effective_ctx = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_items.as_ref())
        .map(|items| Ctx { items, ..*lcx.ctx });
    let repr_overrides = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_repr_bodies.as_ref());
    let effective_lcx = (effective_ctx.is_some() || repr_overrides.is_some()).then(|| LowerAllCx {
        ctx: effective_ctx.as_ref().unwrap_or(lcx.ctx),
        repr_body_overrides: repr_overrides,
        ..*lcx
    });
    let lcx = effective_lcx.as_ref().unwrap_or(lcx);

    let ascii = run_ascii.then(|| compute_bstr_ascii(lcx, &funcs));

    let erased_cast_facts = crate::profile::time("lane.C.erased_cast_facts", || {
        compute_program_erased_cast_facts(lcx, &funcs)
    });

    let mut work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(lcx.names.len());
    for name in lcx.names {
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.jir.interns().is_none()
            || item.jir.summary().is_none()
            || item.jir.body_ref().is_none()
        {
            continue;
        }
        let func = funcs.remove(name);
        let prepared = prepared_meta.remove(name);
        let idx = work.len();
        work.push(LowerWorkItem {
            idx,
            name,
            item,
            func,
            prepared,
            abi_plan: None,
            heap_override: None,
            windowed_override: None,
        });
    }
    let total = work.len();
    work.sort_by(|a, b| {
        let weight = |w: &LowerWorkItem<'_>| {
            w.func
                .as_ref()
                .and_then(|res| res.as_ref().ok())
                .map_or(0, |f| func_op_weight(f.as_func()))
        };
        weight(b).cmp(&weight(a)).then_with(|| a.name.cmp(b.name))
    });
    let readonly_callees = build_readonly_callees(lcx);
    let results = crate::par::map_owned(work, |item_work| {
        lower_one_item(
            lcx,
            &opt_cx,
            ascii.as_ref(),
            readonly_callees.as_ref(),
            erased_cast_facts.as_ref(),
            item_work,
        )
    });

    let mut ordered: Vec<Option<LoweredRow>> = (0..total).map(|_| None).collect();
    let mut retry = false;
    for (idx, row, item_retry) in results {
        retry |= item_retry;
        ordered[idx] = Some(row);
    }
    let lowered = ordered
        .into_iter()
        .map(|slot| slot.expect("every lowered item populated"))
        .collect();
    (lowered, retry)
}

pub(super) fn absorb_const_into_fat_str_opt(decl: &jsast::Stmt, fat_str_opt: &mut FatStrOptCtx) {
    if let jsast::Stmt::Const(name, jsast::Expr::Call(callee, args)) = decl {
        if args.len() == 1
            && matches!(
                callee.as_ref(),
                jsast::Expr::Member(obj, member)
                    if member == "bstr_bytes"
                        && matches!(obj.as_ref(), jsast::Expr::Ident(id) if id == "__rt")
            )
        {
            if let jsast::ArgOrElem::Value(jsast::Expr::Str(encoded)) = &args[0] {
                fat_str_opt
                    .const_bytes
                    .insert(name.clone(), encoded.clone());
            }
        }
    }
}

/// Pipelined Phase C → Stage 7 streaming lowering: lowers non-`Fn` items (`Static`/`Vtable`) in a
/// fast pre-wave so `fat_str_opt.const_bytes` is finalized, precomputes recursive functions from
/// JIR-R, then lowers functions in op-weighted order — running `prepare_apply` immediately inside
/// each worker and dropping the `jsast::Stmt` AST for every function proven hoist-free by
/// `hoist_consts::prescan_item_for_hoist_consts`.
pub(super) fn lower_all_streaming(
    lcx: &LowerAllCx<'_>,
    fat_str_opt_base: &FatStrOptCtx,
    plain_box_only: bool,
    mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> (Vec<PhaseCRow>, Option<BTreeSet<JsName>>, bool) {
    let opts = lcx.ctx.opts;
    let bounds_facts = opts.is_optimized().then(|| {
        crate::analysis::arena::analyze(
            lcx.table,
            &funcs,
            &lcx.repr.bodies,
            lcx.live,
            opts,
            lcx.ctx.heap,
        )
    });
    let opt_cx = OptFuncCx {
        opts,
        bounds_facts: bounds_facts.as_ref(),
        effects: lcx.effects,
    };
    let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
    let run_ascii =
        PassConfig::from_opts(opts).ascii_analysis() && lcx.str_region.has_non_fat_items();
    if run_ascii {
        prepare_opt_funcs(lcx, &mut funcs, &opt_cx, &mut prepared_meta);
    }
    let post_dce_out = opts.is_optimized().then(|| {
        crate::profile::time("lane.C.post_dce", || {
            let can_use_native_string = |name: &JsName| {
                lcx.ctx.heap.native_string_enabled() && !lcx.str_region.is_fat(name, Some(lcx.plan))
            };
            optimize_whole_program_post_dce(
                &mut funcs,
                PostDceInput {
                    table: lcx.table,
                    live: lcx.live,
                    items: lcx.ctx.items,
                    repr: lcx.repr,
                    str_region: lcx.str_region,
                    opts,
                    can_use_native_string: &can_use_native_string,
                    pinned_loc_items: None,
                },
            )
        })
    });
    let effective_ctx = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_items.as_ref())
        .map(|items| Ctx { items, ..*lcx.ctx });
    let repr_overrides = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_repr_bodies.as_ref());
    let effective_lcx = (effective_ctx.is_some() || repr_overrides.is_some()).then(|| LowerAllCx {
        ctx: effective_ctx.as_ref().unwrap_or(lcx.ctx),
        repr_body_overrides: repr_overrides,
        ..*lcx
    });
    let lcx = effective_lcx.as_ref().unwrap_or(lcx);

    let ascii = run_ascii.then(|| compute_bstr_ascii(lcx, &funcs));

    let erased_cast_facts = crate::profile::time("lane.C.erased_cast_facts", || {
        compute_program_erased_cast_facts(lcx, &funcs)
    });

    let passes = PassConfig::from_opts(opts);
    let run_bstr_opt = passes.bstr_opt();
    let run_post_opt = passes.post_opt();
    let is_size_mode = opts.profile() == Some(crate::opts::Profile::ReleaseSize);
    let recursive_fns = (!is_size_mode && run_post_opt && opts.is_optimized()).then(|| {
        crate::profile::time("lane.C.recursive_fns_jir", || {
            compute_recursive_function_names_jir(lcx, &funcs)
        })
    });

    let mut non_fn_work: Vec<LowerWorkItem<'_>> = Vec::new();
    let mut fn_work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(lcx.names.len());
    let mut total = 0usize;
    for name in lcx.names {
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.jir.interns().is_none()
            || item.jir.summary().is_none()
            || item.jir.body_ref().is_none()
        {
            continue;
        }
        let func = funcs.remove(name);
        let prepared = prepared_meta.remove(name);
        let idx = total;
        total += 1;
        let is_non_fn = func.is_none() && !lcx.repr.bodies.contains_key(name);
        let work_item = LowerWorkItem {
            idx,
            name,
            item,
            func,
            prepared,
            abi_plan: None,
            heap_override: None,
            windowed_override: None,
        };
        if is_non_fn {
            non_fn_work.push(work_item);
        } else {
            fn_work.push(work_item);
        }
    }
    drop(funcs);
    drop(prepared_meta);

    let readonly_callees = build_readonly_callees(lcx);

    // Pre-wave: lower `Static` and `Vtable` items first (always `Retained`) so
    // `fat_str_opt.const_bytes` is populated before streaming function workers launch.
    let pre_wave_results = crate::par::map_owned(non_fn_work, |item_work| {
        lower_one_item(
            lcx,
            &opt_cx,
            ascii.as_ref(),
            readonly_callees.as_ref(),
            erased_cast_facts.as_ref(),
            item_work,
        )
    });

    let mut stream_fat_str_opt = fat_str_opt_base.clone();

    let mut ordered_rows: Vec<Option<PhaseCRow>> = (0..total).map(|_| None).collect();
    let mut retry = false;

    for (idx, row, item_retry) in pre_wave_results {
        retry |= item_retry;
        let phase_row = match row.result {
            Ok(body) => {
                if run_bstr_opt && lcx.str_region.has_fat_items() && opts.is_optimized() {
                    absorb_const_into_fat_str_opt(body.decl.as_stmt(), &mut stream_fat_str_opt);
                }
                PhaseCRow::Retained(Box::new(LoweredRow {
                    name: row.name,
                    result: Ok(body),
                    stats: row.stats,
                    alloc: row.alloc,
                }))
            }
            Err(decline) => PhaseCRow::Declined {
                name: row.name,
                decline,
                stats: row.stats,
                alloc: row.alloc,
            },
        };
        ordered_rows[idx] = Some(phase_row);
    }

    // Main wave: op-weighted LPT scheduling for functions, streaming hoist-free items straight
    // through `prepare_apply` and dropping their `jsast::Stmt` ASTs inside each worker.
    fn_work.sort_by(|a, b| {
        let weight = |w: &LowerWorkItem<'_>| {
            w.func
                .as_ref()
                .and_then(|res| res.as_ref().ok())
                .map_or(0, |f| func_op_weight(f.as_func()))
        };
        weight(b).cmp(&weight(a)).then_with(|| a.name.cmp(b.name))
    });

    let verify_cfg = crate::opt::witness::enabled().then(|| {
        let mut known_globals: BTreeSet<&str> = lcx.defined.iter().map(JsName::as_str).collect();
        for spill in lcx.plan.spill_names() {
            known_globals.insert(spill.as_str());
        }
        let sentinel_err = lcx.plan.sentinel_err_name().map(JsName::as_str);
        if let Some(se) = sentinel_err {
            known_globals.insert(se);
        }
        crate::lower::js::verify_ast::VerifyConfig {
            spills: lcx.plan.spill_names(),
            spills_exact: true,
            sentinel_err,
            known_globals,
        }
    });
    let apply_ctx = ApplyCtx {
        defined: lcx.defined,
        live: lcx.live,
        opts,
        fat_str_opt: &stream_fat_str_opt,
        plain_box_only,
        verify_cfg: verify_cfg.as_ref(),
    };
    let needs_telemetry = opts.needs_lane_telemetry();
    let hoist_enabled = passes.hoist_consts();

    let stream_cx = StreamWorkerCx {
        lcx,
        opt_cx: &opt_cx,
        ascii: ascii.as_ref(),
        readonly_callees: readonly_callees.as_ref(),
        erased_cast_facts: erased_cast_facts.as_ref(),
        apply_ctx: &apply_ctx,
        recursive_fns: recursive_fns.as_ref(),
        needs_telemetry,
        hoist_enabled,
    };

    let fn_results = crate::par::map_owned(fn_work, |item_work| {
        stream_or_retain_fn_item(&stream_cx, item_work)
    });

    for (idx, phase_row, item_retry) in fn_results {
        retry |= item_retry;
        ordered_rows[idx] = Some(phase_row);
    }

    let rows = ordered_rows
        .into_iter()
        .map(|slot| slot.expect("every phase-C row populated"))
        .collect();
    (rows, recursive_fns, retry)
}

struct StreamWorkerCx<'a> {
    lcx: &'a LowerAllCx<'a>,
    opt_cx: &'a OptFuncCx<'a>,
    ascii: Option<&'a crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&'a Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&'a crate::lower::js::ptr::ErasedCastFacts>,
    apply_ctx: &'a ApplyCtx<'a>,
    recursive_fns: Option<&'a BTreeSet<JsName>>,
    needs_telemetry: bool,
    hoist_enabled: bool,
}

fn stream_or_retain_fn_item(
    scx: &StreamWorkerCx<'_>,
    item_work: LowerWorkItem<'_>,
) -> (usize, PhaseCRow, bool) {
    use crate::link::hoist_consts::{prescan_item_for_hoist_consts, HoistPreScan};

    let lcx = scx.lcx;
    let opts = lcx.ctx.opts;
    let fat_str = lcx.str_region.has_fat_items();
    let link_item = item_work.item;
    let (idx, row, item_retry) = lower_one_item(
        lcx,
        scx.opt_cx,
        scx.ascii,
        scx.readonly_callees,
        scx.erased_cast_facts,
        item_work,
    );
    let LoweredRow {
        name,
        result,
        stats,
        alloc,
    } = row;
    if item_retry {
        let phase_row = match result {
            Ok(lowering) => PhaseCRow::Retained(Box::new(LoweredRow {
                name,
                result: Ok(lowering),
                stats,
                alloc,
            })),
            Err(decline) => PhaseCRow::Declined {
                name,
                decline,
                stats,
                alloc,
            },
        };
        return (idx, phase_row, true);
    }
    match result {
        Err(decline) => (
            idx,
            PhaseCRow::Declined {
                name,
                decline,
                stats,
                alloc,
            },
            false,
        ),
        Ok(lowered_body) => {
            // Any non-function decl, item with hoisted consts / pre-hoisted ES2018 BigInts,
            // or item referencing Stage-6-materialized spill registers or unregistered clone
            // helpers stays Retained so Stage 6 registers those bindings before `prepare_apply`.
            let clone_prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
            let has_unregistered_clone_helper = lowered_body
                .refs
                .range::<str, _>(str_range_from(clone_prefix))
                .take_while(|r| r.as_str().starts_with(clone_prefix))
                .any(|r| !lcx.defined.contains(r));
            let references_abi_spill = lcx
                .plan
                .spill_names()
                .iter()
                .any(|spill| lowered_body.refs.contains(spill));
            let prescan = if !matches!(
                lowered_body.decl.as_stmt(),
                jsast::Stmt::FunctionDecl { .. }
            ) || !lowered_body.hoisted_consts.is_empty()
                || !lowered_body.bigints.is_empty()
                || has_unregistered_clone_helper
                || references_abi_spill
            {
                HoistPreScan::Retain
            } else {
                prescan_item_for_hoist_consts(
                    &name,
                    lowered_body.decl.as_stmt(),
                    &lowered_body.refs,
                    false,
                    lcx.table,
                    opts,
                    fat_str,
                )
            };
            match prescan {
                HoistPreScan::Retain => (
                    idx,
                    PhaseCRow::Retained(Box::new(LoweredRow {
                        name,
                        result: Ok(lowered_body),
                        stats,
                        alloc,
                    })),
                    false,
                ),
                HoistPreScan::Skip(facts) => {
                    let has_dts = lowered_body.dts.is_some();
                    let js_alloc_json = scx.needs_telemetry.then(|| {
                        crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                            lowered_body.decl.as_stmt(),
                            &lowered_body.js_alloc_origins,
                        )
                        .to_json()
                    });
                    let is_recursive = scx.recursive_fns.is_some_and(|set| set.contains(&name));
                    let item_fat = lcx.str_region.is_fat(&name, Some(lcx.plan));
                    let action = match prepare_apply(
                        link_item,
                        lowered_body,
                        scx.apply_ctx,
                        ApplyFlags {
                            fat_str: item_fat,
                            is_recursive,
                        },
                    ) {
                        Ok(ready) => CommitAction::Applied(Box::new(ready)),
                        Err((message, decline)) => CommitAction::Refused { message, decline },
                    };
                    let commit = PreparedCommit {
                        name: name.clone(),
                        stats,
                        alloc,
                        js_alloc_json,
                        action,
                    };
                    (
                        idx,
                        PhaseCRow::Streamed {
                            name,
                            has_dts,
                            commit,
                            facts: scx.hoist_enabled.then_some(facts),
                        },
                        false,
                    )
                }
            }
        }
    }
}

/// The [`LoweredItem`] of one committed standard-operation body: the registry's statements as a
/// function declaration, its BigInt constants hoisted as `js::function::finish` hoists them, its
/// refs exactly as `finish` reports them (the driver demands equality with the declaration's own
/// identifiers).
pub(super) fn native_body_item(
    name: &JsName,
    body: &NativeBody,
    bigint_names: Option<&crate::lower::bigint::BigIntNames>,
) -> LoweredItem {
    let mut decl = jsast::function(
        name.as_str().to_owned(),
        body.parameters.clone(),
        body.statements.clone(),
    );
    let mut bigints = BTreeSet::new();
    if let Some(names) = bigint_names {
        crate::lower::bigint::hoist(&mut decl, names, &mut bigints);
    }
    let refs = refs_of(&decl, name);
    LoweredItem {
        decl,
        refs,
        names: Vec::new(),
        loc: None,
        dts: None,
        zombies: Vec::new(),
        js_alloc_origins: Vec::new(),
        bigints,
        hoisted_consts: BTreeMap::new(),
    }
}
