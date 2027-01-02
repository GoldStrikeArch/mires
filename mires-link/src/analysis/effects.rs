//! Interprocedural effects summaries over phase A's [`Func`]s.
//!
//! Computed at lane time, bottom-up over the Tarjan components of
//! [`crate::analysis::callgraph`]. A summary is a sound over-approximation of
//! what a function can do on two axes:
//!
//! ```text
//! Summary {
//!     purity:     Const <= Read <= Effect
//!     may_unwind: false <= true
//! }
//! ```
//!
//! Join is the pointwise least upper bound; the order is `Summary::le`. `Purity`
//! says whether the caller's world can observe the call at all: `Const` reads
//! nothing outside its arguments and frame-local storage, `Read` may read
//! caller-reachable storage, `Effect` may write it or perform host effects.
//! Panics are tracked separately by `may_unwind`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_runtime::rt_helper::{EffectMask, ShimHelper};

use crate::analysis::callgraph::{self, Callgraph};
use crate::analysis::graph::Lattice;
use crate::analysis::program_index::{FuncIdx, ProgramIndex};
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::descriptor::{Descriptor, JsOp, MemberRoot, ObservationFact, ReturnKind};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{
    CellId, Func, NativeRcAction, NativeRcOp, NativeVecAction, NativeVecOp, OpKind, Proj, RCallee,
    RTerm, Root, SoaVecAction, SoaVecOp, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, ConstTree, DropGlue, GlobalReference, HostPayload, ItemId,
    StandardOperation, TypeId,
};
use crate::jir::types::{AllocatorIdentity, BoundaryKind, IntRepr, TypeKind, TypeTable};
use crate::lower::semantic_ops;

/// Strictly pure, immutable host operations on a canonical [`BoundaryKind::JsString`] receiver.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum PureJsStringOp {
    /// `s.length` (`#[js(get = "length")]` on `JsString`).
    Len,
    /// `s.charCodeAt(idx)` (`#[js(method = "charCodeAt")]` on `JsString` with numeric integer `idx`).
    CharCodeAt,
}

#[inline]
pub(crate) fn is_js_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|desc| desc.boundary_kind() == BoundaryKind::JsString)
}

/// Classifies a `#[js_extern]` call as a strictly pure immutable `JsString` operation, failing
/// closed on non-`JsString` receivers (such as `JsObject`/`JsArray`/`JsValue`), non-`Number`
/// indices, non-argument roots, variadic/nullable/fallible/throwing descriptors, or `str`-crossing
/// return conversions.
pub(crate) fn classify_pure_js_string_op(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    semantic: &CallSemantic,
    args: &[ValueId],
    result: Option<ValueId>,
) -> Option<PureJsStringOp> {
    let CallSemantic::Host(HostPayload::Extern(bytes_id)) = semantic else {
        return None;
    };
    if let Some(res_ty) = result.and_then(|r| func.ty(r)) {
        if crate::lower::bstr::reaches_str(table, res_ty) {
            return None;
        }
    }
    let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
    let desc = Descriptor::decode(text).ok()?;
    if desc
        .slots
        .values()
        .any(|facts| facts.has_observation(ObservationFact::Throws))
    {
        return None;
    }
    match &desc.op {
        JsOp::Get {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
        } if desc.name == "length" && args.len() == 1 => {
            let recv_ty = func.ty(args[0])?;
            is_js_string_ty(table, recv_ty).then_some(PureJsStringOp::Len)
        }
        JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        } if desc.name == "charCodeAt" && args.len() == 2 => {
            let recv_ty = func.ty(args[0])?;
            let idx_ty = func.ty(args[1])?;
            let idx_is_num_int = table
                .int_facts(idx_ty)
                .is_some_and(|int| int.repr() == IntRepr::Number);
            (is_js_string_ty(table, recv_ty) && idx_is_num_int)
                .then_some(PureJsStringOp::CharCodeAt)
        }
        _ => None,
    }
}

pub use mires_jir_ssa::repr::Purity;

/// One function's effects summary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Summary {
    pub purity: Purity,
    pub may_unwind: bool,
    /// Whether the function may terminate execution via an uncatchable abort (`OpKind::Assert`
    /// under `panic=abort`, or an opaque/unknown operation). Distinct from `may_unwind` so
    /// copy-back optimization can proceed across aborting bounds checks while summary-driven
    /// pure-call DCE never deletes a call that may abort.
    pub may_abort: bool,
}

impl Summary {
    /// The most precise element: the fixpoint seed inside a recursive component.
    pub fn bottom() -> Summary {
        Summary {
            purity: Purity::Const,
            may_unwind: false,
            may_abort: false,
        }
    }

    /// Knows nothing: equivalent to no summary at all.
    pub fn top() -> Summary {
        Summary {
            purity: Purity::Effect,
            may_unwind: true,
            may_abort: true,
        }
    }

    pub fn is_top(&self) -> bool {
        *self == Summary::top()
    }

    /// Whether a call to a function with this summary can be deleted when its result is unused.
    pub fn is_deletable_when_unused(&self) -> bool {
        self.purity != Purity::Effect && !self.may_unwind && !self.may_abort
    }

    /// Pointwise least upper bound, in place.
    pub fn join(&mut self, other: &Summary) {
        self.purity = self.purity.max(other.purity);
        self.may_unwind |= other.may_unwind;
        self.may_abort |= other.may_abort;
    }

    /// Pointwise order: whether every claim of `self` is at least as strong as `other`'s.
    #[cfg(test)]
    pub fn le(&self, other: &Summary) -> bool {
        self.purity <= other.purity
            && (!self.may_unwind || other.may_unwind)
            && (!self.may_abort || other.may_abort)
    }
}

impl Lattice for Summary {
    fn bottom() -> Self {
        Summary::bottom()
    }

    fn join(&mut self, other: &Self) -> bool {
        let previous = *self;
        Summary::join(self, other);
        *self != previous
    }
}

/// A verified non-`Top` summary guaranteed to carry at least one actionable claim
/// (`purity != Effect || !may_unwind || !may_abort`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UsableSummary(Summary);

impl UsableSummary {
    /// Wraps `summary` when it is strictly below [`Summary::top`].
    pub fn try_new(summary: Summary) -> Option<Self> {
        (!summary.is_top()).then_some(Self(summary))
    }

    /// Borrows the underlying non-top [`Summary`].
    pub fn summary(&self) -> &Summary {
        &self.0
    }
}

impl std::ops::Deref for UsableSummary {
    type Target = Summary;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Published summary state for one function in [`Summaries`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SummaryState {
    /// Strictly below top: carries at least one usable purity/unwind/abort claim.
    Usable(UsableSummary),
    /// Top (`Effect`, `may_unwind = true`, `may_abort = true`): carries no actionable claim.
    Top,
}

impl SummaryState {
    /// Classifies `summary` into [`Self::Usable`] or [`Self::Top`].
    pub fn from_summary(summary: Summary) -> Self {
        match UsableSummary::try_new(summary) {
            Some(usable) => Self::Usable(usable),
            None => Self::Top,
        }
    }

    /// Returns the usable summary, or `None` when [`Self::Top`].
    pub fn usable(&self) -> Option<&Summary> {
        match self {
            Self::Usable(usable) => Some(usable.summary()),
            Self::Top => None,
        }
    }

    /// Whether this entry is [`Self::Top`].
    pub fn is_top(&self) -> bool {
        matches!(self, Self::Top)
    }

    /// Converts back to the lattice [`Summary`] value (for tests and diagnostics).
    #[cfg(test)]
    pub fn as_summary(&self) -> Summary {
        match self {
            Self::Usable(usable) => usable.0,
            Self::Top => Summary::top(),
        }
    }
}

/// The published summaries of one lane pass, by link name.
#[derive(Clone, Debug, Default)]
pub struct Summaries {
    by_name: BTreeMap<JsName, SummaryState>,
}

impl Summaries {
    /// The raw state (`Usable` or `Top`). Prefer [`Summaries::usable`] for optimization decisions.
    #[cfg(test)]
    pub fn get(&self, name: &JsName) -> Option<SummaryState> {
        self.by_name.get(name).copied()
    }

    /// The summary a decision may rely on: `None` for a body that was never summarized or
    /// whose summary is [`SummaryState::Top`].
    pub fn usable(&self, name: &JsName) -> Option<&Summary> {
        self.by_name.get(name).and_then(SummaryState::usable)
    }

    /// The usable summary of a direct callee, resolved by its `link_name` through the calling
    /// object's interns.
    pub fn callee(&self, interns: &Interns, link_name: StrId) -> Option<&Summary> {
        let name = interns.str(link_name)?;
        self.by_name.get(name).and_then(SummaryState::usable)
    }

    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&JsName, &SummaryState)> {
        self.by_name.iter()
    }

    /// A deterministic one-line-per-item rendering, for tests and debugging.
    #[cfg(test)]
    pub fn dump(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        for (name, state) in &self.by_name {
            let summary = state.as_summary();
            let _ = writeln!(out, "{} {summary:?}", name.as_str());
        }
        out
    }
}

/// How many rounds a recursive component's fixpoint may take before every member goes to top.
pub const SCC_ROUNDS: usize = 8;

/// Program-level options controlling effect precision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EffectsOptions {
    /// Whether a custom or conflicting `#[global_allocator]` is present (so `Registry` alloc/free
    /// ops may call into unwinding `__rust_alloc` / `__rust_dealloc`).
    pub has_custom_allocator: bool,
    /// Whether assertions and capacity checks can trigger a catchable unwind.
    pub has_unwinding_panic: bool,
}

impl Default for EffectsOptions {
    fn default() -> Self {
        Self {
            has_custom_allocator: false,
            has_unwinding_panic: true,
        }
    }
}

/// Derives [`EffectsOptions`] for a linked program from its item table and lowered functions.
pub fn options_for_program<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> EffectsOptions {
    let has_custom_allocator = table.values().any(|item| {
        matches!(
            item.allocator_provider,
            crate::item::AllocatorProvider::Custom | crate::item::AllocatorProvider::Conflict
        )
    });
    let has_unwinding_panic = crate::opt::prune_invoke::program_has_unwinding_panic(table, funcs);
    EffectsOptions {
        has_custom_allocator,
        has_unwinding_panic,
    }
}

/// Computes the summary of every `Ok` func, bottom-up over `graph`'s components.
///
/// Defaults to `has_custom_allocator = false` and `has_unwinding_panic = true` so callers without
/// full program context stay conservatively sound.
#[cfg(test)]
pub fn compute<F: std::borrow::Borrow<Func>>(
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
    graph: &Callgraph,
) -> Summaries {
    compute_with_options(funcs, interns, graph, EffectsOptions::default())
}

/// Computes the summary of every `Ok` func, bottom-up over `graph`'s components, accounting
/// for whether a custom/conflicting global allocator can unwind out of `CallKind::Registry` ops.
#[cfg(test)]
pub fn compute_with_allocator<F: std::borrow::Borrow<Func>>(
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
    graph: &Callgraph,
    has_custom_allocator: bool,
) -> Summaries {
    compute_with_options(
        funcs,
        interns,
        graph,
        EffectsOptions {
            has_custom_allocator,
            has_unwinding_panic: true,
        },
    )
}

/// Computes the summary of every `Ok` func, bottom-up over `graph`'s components, using explicit
/// program-level allocator and panic-strategy options.
pub fn compute_with_options<F: std::borrow::Borrow<Func>>(
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
    graph: &Callgraph,
    options: EffectsOptions,
) -> Summaries {
    let cx = Cx::new(funcs, interns, graph, options);
    let mut summaries: IndexVec<FuncIdx, Option<Summary>> =
        IndexVec::from_elem(None, cx.program.len());

    for scc in &graph.sccs {
        let recursive = scc.len() > 1
            || scc.iter().any(|name| {
                graph
                    .callees
                    .get(name)
                    .is_some_and(|callees| callees.contains(name))
            });
        if !recursive {
            let Some(idx) = scc
                .first()
                .and_then(|name| cx.program.idx_of(name.as_str()))
            else {
                continue;
            };
            summaries[idx] = Some(summarize(&cx, idx, &summaries));
            continue;
        }
        let members: Vec<FuncIdx> = scc
            .iter()
            .filter_map(|name| cx.program.idx_of(name.as_str()))
            .collect();
        for &idx in &members {
            summaries[idx] = Some(Summary::bottom());
        }
        let mut converged = false;
        for _ in 0..SCC_ROUNDS {
            let mut changed = false;
            for &idx in &members {
                let next = summarize(&cx, idx, &summaries);
                if Lattice::join(
                    summaries[idx]
                        .as_mut()
                        .expect("SCC member was seeded before fixpoint iteration"),
                    &next,
                ) {
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            for &idx in &members {
                summaries[idx] = Some(Summary::top());
            }
        }
    }

    let mut by_name = BTreeMap::new();
    for (idx, name, _) in cx.program.iter() {
        if let Some(summary) = summaries[idx] {
            by_name.insert(name.clone(), SummaryState::from_summary(summary));
        }
    }
    Summaries { by_name }
}

/// Pure, self-contained local effect summary extracted from one function body without inspecting
/// any other function in the program.
///
/// Cacheable per `(func_digest, EffectsOptions)` and combined across the program via
/// [`compute_from_local_summaries`] to produce summaries bit-identical to
/// `callgraph::build` + [`compute_with_options`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LocalEffectsSummary {
    pub(crate) item: ItemId,
    pub(crate) base_summary: Summary,
    /// Direct callees (and direct drop glues) whose summaries contribute to this function's
    /// effects transfer (also edges in the callgraph).
    pub(crate) direct_deps: Vec<JsName>,
    /// Direct-callee names that add callgraph edges without participating in the effects transfer
    /// (e.g. `Host` / `GlobalAllocator` / `FormatArgsToString` direct calls).
    pub(crate) extra_graph_callees: Vec<JsName>,
    /// Indirect call signature types participating in both effects transfer and callgraph edges.
    pub(crate) indirect_sig_tys: Vec<TypeId>,
    /// Indirect call signature types participating only in callgraph edges.
    pub(crate) extra_graph_indirect_sigs: Vec<TypeId>,
    /// Reified `(fn_ptr_ty, target_item)` pairs produced by `OpKind::Cast`.
    pub(crate) reified_fn_ptrs: Vec<(TypeId, ItemId)>,
    /// `true` when this function alone forces `indirect_unclosed = true`.
    pub(crate) always_unclosed_fn_ptr: bool,
    /// Closed `FnDef`/`Closure` cast target `FnPtr` types whose targets must all be present in
    /// `by_item` for indirect calls to stay closed-world.
    pub(crate) reified_cast_fn_ptr_tys: Vec<TypeId>,
}

/// Extracts [`LocalEffectsSummary`] for a single function in one pass (including local-storage
/// provenance, callgraph edges, fn-pointer closure checks, and non-interprocedural effects).
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive single-pass local effect and callgraph-edge extractor over OpKind"
)]
pub(crate) fn extract_local_effects(
    func: &Func,
    interns: Option<&Interns>,
    options: EffectsOptions,
) -> LocalEffectsSummary {
    let types = interns.map(|i| &i.types);
    let (local_ptrs, local_vals) = compute_local_storage(func, types);

    let mut always_unclosed_fn_ptr = func
        .sig
        .arguments
        .iter()
        .any(|ty| types.is_none_or(|t| type_has_fn_ptr(*ty, t)));
    let mut reified_fn_ptrs: Vec<(TypeId, ItemId)> = Vec::new();
    let mut reified_cast_fn_ptr_tys: Vec<TypeId> = Vec::new();
    let mut direct_deps: Vec<JsName> = Vec::new();
    let mut extra_graph_callees: Vec<JsName> = Vec::new();
    let mut indirect_sig_tys: Vec<TypeId> = Vec::new();
    let mut extra_graph_indirect_sigs: Vec<TypeId> = Vec::new();

    let mut summary = Summary::bottom();
    let record_panic = |s: &mut Summary| {
        if options.has_unwinding_panic {
            s.may_unwind = true;
        } else {
            s.may_abort = true;
        }
    };
    let set_opaque = |s: &mut Summary| {
        *s = Summary::top();
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            // 1. Fn-pointer closure and reification scan (mirrors `has_unclosed_fn_ptrs` + `refs::scan_op`).
            match &op.kind {
                OpKind::Const(tree)
                    if !always_unclosed_fn_ptr
                        && op_const_has_fn_ptr(tree, op.result.and_then(|r| func.ty(r)), types) =>
                {
                    always_unclosed_fn_ptr = true;
                }
                OpKind::Cast { from, to, .. } => {
                    if let Some(t) = types {
                        let to_peeled = t.peeled(*to);
                        let from_peeled = t.peeled(*from);
                        let target_item = match t.get(from_peeled).map(|d| &d.kind) {
                            Some(TypeKind::FnDef {
                                instance: Some(instance),
                                ..
                            }) => Some(instance.item),
                            Some(TypeKind::Closure {
                                fn_pointer_shim: Some(shim),
                                ..
                            }) => Some(shim.item),
                            _ => None,
                        };
                        let to_is_fn_ptr = matches!(
                            t.get(to_peeled).map(|d| &d.kind),
                            Some(TypeKind::FnPtr { .. })
                        );
                        if to_is_fn_ptr {
                            if let Some(target) = target_item {
                                reified_fn_ptrs.push((to_peeled, target));
                            }
                        }
                        if !always_unclosed_fn_ptr && type_has_fn_ptr(*to, t) {
                            if to_is_fn_ptr && target_item.is_some() {
                                reified_cast_fn_ptr_tys.push(to_peeled);
                            } else {
                                always_unclosed_fn_ptr = true;
                            }
                        }
                    } else {
                        always_unclosed_fn_ptr = true;
                    }
                }
                OpKind::Host { args, .. }
                | OpKind::Intrinsic { args, .. }
                | OpKind::Call {
                    semantic: CallSemantic::Host(_),
                    args,
                    ..
                }
                | OpKind::Call {
                    callee:
                        RCallee::Foreign { .. } | RCallee::Runtime { .. } | RCallee::Virtual { .. },
                    args,
                    ..
                } if !always_unclosed_fn_ptr => {
                    let touches_fn_ptr = |val: ValueId| {
                        let Some(ty) = func.ty(val) else {
                            return true;
                        };
                        types.is_none_or(|t| type_has_fn_ptr(ty, t))
                    };
                    if op.result.is_some_and(touches_fn_ptr)
                        || args.iter().copied().any(touches_fn_ptr)
                    {
                        always_unclosed_fn_ptr = true;
                    }
                }
                _ => {}
            }

            // 2. Local effect summary & callgraph edge collection.
            match &op.kind {
                OpKind::Deref(ptr) => {
                    if !local_ptrs[*ptr] {
                        summary.purity = summary.purity.max(Purity::Read);
                    }
                }
                OpKind::StoreThrough { ptr, .. } => {
                    if !local_ptrs[*ptr] {
                        summary.purity = summary.purity.max(Purity::Effect);
                    }
                }
                OpKind::SetDiscriminant { base, .. } | OpKind::SetField { base, .. } => {
                    if !local_vals[*base] {
                        summary.purity = summary.purity.max(Purity::Effect);
                    }
                }
                OpKind::Assert { .. } => record_panic(&mut summary),
                OpKind::SpillRead(_) => {
                    summary.purity = summary.purity.max(Purity::Read);
                }
                OpKind::SpillWrite { .. } => {
                    summary.purity = summary.purity.max(Purity::Effect);
                }
                OpKind::NativeMap(nm) => {
                    if nm.may_panic() {
                        record_panic(&mut summary);
                    }
                    if nm.action.is_pure_no_heap() || nm.action.is_alloc() {
                    } else if nm.action.is_read_only() {
                        let is_local = nm
                            .action
                            .map_operand()
                            .is_some_and(|m| local_vals[m] || local_ptrs[m]);
                        if !is_local {
                            summary.purity = summary.purity.max(Purity::Read);
                        }
                    } else {
                        let is_local = nm
                            .action
                            .map_operand()
                            .is_some_and(|m| local_vals[m] || local_ptrs[m]);
                        if !is_local {
                            summary.purity = summary.purity.max(Purity::Effect);
                        }
                    }
                }
                OpKind::NativeRc(rc) => apply_native_rc_effects(&mut summary, rc),
                OpKind::NativeVec(nv) => apply_native_vec_effects(&mut summary, nv),
                OpKind::SoaVec(soa) => apply_soa_vec_effects(&mut summary, soa),
                OpKind::Intrinsic { name, .. } => {
                    if !interns
                        .and_then(|i| i.str(*name))
                        .is_some_and(is_pure_scalar_intrinsic)
                    {
                        set_opaque(&mut summary);
                    }
                }
                OpKind::Host { .. } => set_opaque(&mut summary),
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => {}
                    DropGlue::Direct(target) => match interns.and_then(|i| i.str(target.link_name))
                    {
                        Some(name) => direct_deps.push(JsName::new(name.to_owned())),
                        None => set_opaque(&mut summary),
                    },
                    DropGlue::Dynamic => set_opaque(&mut summary),
                },
                OpKind::Call {
                    callee,
                    semantic,
                    args,
                    ..
                } => {
                    let mut handled_by_semantic = false;
                    if let CallSemantic::Standard(operation) = semantic {
                        if let Some(mask) =
                            semantic_ops::call_effect_mask(*operation, types, func, op.result, args)
                        {
                            summary.purity = summary.purity.max(if mask.writes_heap() {
                                Purity::Effect
                            } else {
                                Purity::Read
                            });
                            let allocates = !matches!(
                                operation,
                                StandardOperation::StrByteAt | StandardOperation::StrSliceUnchecked
                            );
                            summary.may_unwind |= (mask.may_throw() || mask.diverges())
                                || (options.has_custom_allocator && allocates)
                                || registry_drop_may_unwind(*operation, types, func, args);
                            if let RCallee::Indirect { signature, .. } = callee {
                                extra_graph_indirect_sigs.push(*signature);
                            }
                            handled_by_semantic = true;
                        } else if *operation == StandardOperation::FormatArgsToString {
                            set_opaque(&mut summary);
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(name) = interns.and_then(|i| i.str(*link_name)) {
                                        extra_graph_callees.push(JsName::new(name.to_owned()));
                                    }
                                }
                                RCallee::Indirect { signature, .. } => {
                                    extra_graph_indirect_sigs.push(*signature);
                                }
                                _ => {}
                            }
                            handled_by_semantic = true;
                        }
                    } else if matches!(semantic, CallSemantic::GlobalAllocator) {
                        set_opaque(&mut summary);
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if let Some(name) = interns.and_then(|i| i.str(*link_name)) {
                                    extra_graph_callees.push(JsName::new(name.to_owned()));
                                }
                            }
                            RCallee::Indirect { signature, .. } => {
                                extra_graph_indirect_sigs.push(*signature);
                            }
                            _ => {}
                        }
                        handled_by_semantic = true;
                    } else if let CallSemantic::Host(host) = semantic {
                        let pure_js_str = interns
                            .zip(types)
                            .and_then(|(i, t)| {
                                classify_pure_js_string_op(func, t, i, semantic, args, op.result)
                            })
                            .is_some();
                        if !pure_js_str {
                            let descriptor = match host {
                                HostPayload::Extern(bytes) => interns
                                    .and_then(|i| i.bytes(*bytes))
                                    .and_then(|b| std::str::from_utf8(b).ok())
                                    .and_then(|text| Descriptor::decode(text).ok()),
                                _ => None,
                            };
                            summary.purity = summary.purity.max(Purity::Effect);
                            match descriptor {
                                Some(desc) => {
                                    summary.may_unwind |= desc.is_fallible()
                                        || desc.slots.values().any(|facts| {
                                            facts.has_observation(ObservationFact::Throws)
                                        });
                                }
                                None => summary.may_unwind = true,
                            }
                        }
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if let Some(name) = interns.and_then(|i| i.str(*link_name)) {
                                    extra_graph_callees.push(JsName::new(name.to_owned()));
                                }
                            }
                            RCallee::Indirect { signature, .. } => {
                                extra_graph_indirect_sigs.push(*signature);
                            }
                            _ => {}
                        }
                        handled_by_semantic = true;
                    }

                    if !handled_by_semantic {
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                match interns.and_then(|i| i.str(*link_name)) {
                                    Some(name) => direct_deps.push(JsName::new(name.to_owned())),
                                    None => set_opaque(&mut summary),
                                }
                            }
                            RCallee::Nop => {}
                            RCallee::Indirect { signature, .. } => {
                                indirect_sig_tys.push(*signature);
                            }
                            RCallee::Virtual { .. }
                            | RCallee::Foreign { .. }
                            | RCallee::Runtime { .. } => set_opaque(&mut summary),
                        }
                    }
                }
                // Frame-local storage and SSA value/address-forming ops never access
                // caller-reachable memory on their own (actual accesses go through `Deref`,
                // `StoreThrough`, `SetField`, and `SetDiscriminant`, checked above).
                OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Copy(_)
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Binary {
                    op: BinaryOp::Offset,
                    ..
                }
                | OpKind::Cast { .. } => {}
                // Pure value ops and any future `OpKind` fail closed via centralized `OpEffects`.
                other => {
                    let fx = other.effects();
                    summary.purity = summary.purity.max(fx.purity());
                    if fx.may_unwind() {
                        summary.may_unwind = true;
                    }
                    if fx.may_abort() {
                        summary.may_abort = true;
                    }
                }
            }
        }
        match &block.term {
            RTerm::Throw(_) | RTerm::Invoke { .. } => summary.may_unwind = true,
            RTerm::Return(_) | RTerm::Goto(..) | RTerm::Switch { .. } | RTerm::Unreachable => {}
        }
    }

    direct_deps.sort();
    direct_deps.dedup();
    extra_graph_callees.sort();
    extra_graph_callees.dedup();
    indirect_sig_tys.sort_unstable();
    indirect_sig_tys.dedup();
    extra_graph_indirect_sigs.sort_unstable();
    extra_graph_indirect_sigs.dedup();
    reified_fn_ptrs.sort_unstable();
    reified_fn_ptrs.dedup();
    reified_cast_fn_ptr_tys.sort_unstable();
    reified_cast_fn_ptr_tys.dedup();

    LocalEffectsSummary {
        item: func.item,
        base_summary: summary,
        direct_deps,
        extra_graph_callees,
        indirect_sig_tys,
        extra_graph_indirect_sigs,
        reified_fn_ptrs,
        always_unclosed_fn_ptr,
        reified_cast_fn_ptr_tys,
    }
}

/// Solves whole-program effects summaries from pre-extracted [`LocalEffectsSummary`] entries
/// sorted ascending by `JsName`, producing results bit-identical to `callgraph::build` +
/// [`compute_with_options`].
pub(crate) fn compute_from_local_summaries(
    ordered_locals: &[(&JsName, &LocalEffectsSummary)],
    has_declined: bool,
) -> Summaries {
    let n = ordered_locals.len();
    if n == 0 {
        return Summaries::default();
    }

    let mut name_to_idx: crate::fast_hash::LookupMap<&str, usize> =
        crate::fast_hash::LookupMap::with_capacity(n);
    let mut by_item: BTreeMap<ItemId, Vec<usize>> = BTreeMap::new();
    let mut fn_pointer_targets: BTreeMap<TypeId, BTreeSet<ItemId>> = BTreeMap::new();

    for (idx, &(name, local)) in ordered_locals.iter().enumerate() {
        name_to_idx.insert(name.as_str(), idx);
        by_item.entry(local.item).or_default().push(idx);
        for &(ty, target) in &local.reified_fn_ptrs {
            fn_pointer_targets.entry(ty).or_default().insert(target);
        }
    }

    let indirect_unclosed = has_declined
        || ordered_locals.iter().any(|(_, local)| {
            local.always_unclosed_fn_ptr
                || local.reified_cast_fn_ptr_tys.iter().any(|ty| {
                    !fn_pointer_targets.get(ty).is_some_and(|targets| {
                        !targets.is_empty() && targets.iter().all(|id| by_item.contains_key(id))
                    })
                })
        });

    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut has_self_loop: Vec<bool> = vec![false; n];
    for (idx, &(_, local)) in ordered_locals.iter().enumerate() {
        let mut edges =
            Vec::with_capacity(local.direct_deps.len() + local.extra_graph_callees.len());
        for callee in local
            .direct_deps
            .iter()
            .chain(local.extra_graph_callees.iter())
        {
            if let Some(&target_idx) = name_to_idx.get(callee.as_str()) {
                edges.push(target_idx);
            }
        }
        for sig in local
            .indirect_sig_tys
            .iter()
            .chain(local.extra_graph_indirect_sigs.iter())
        {
            if let Some(targets) = fn_pointer_targets.get(sig) {
                for target in targets {
                    if let Some(target_idxs) = by_item.get(target) {
                        edges.extend_from_slice(target_idxs);
                    }
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        if edges.binary_search(&idx).is_ok() {
            has_self_loop[idx] = true;
        }
        adj.push(edges);
    }

    let sccs = crate::analysis::graph::tarjan_scc(n, |v| adj[v].iter().copied());
    let mut summaries: Vec<Option<Summary>> = vec![None; n];

    let transfer = |idx: usize, cur: &[Option<Summary>]| -> Summary {
        let local = ordered_locals[idx].1;
        let mut s = local.base_summary;
        if s.is_top() {
            return s;
        }
        for callee in &local.direct_deps {
            match name_to_idx.get(callee.as_str()).and_then(|&j| cur[j]) {
                Some(cs) => s.join(&cs),
                None => return Summary::top(),
            }
            if s.is_top() {
                return s;
            }
        }
        if !local.indirect_sig_tys.is_empty() {
            if indirect_unclosed {
                return Summary::top();
            }
            for sig in &local.indirect_sig_tys {
                let Some(targets) = fn_pointer_targets.get(sig) else {
                    return Summary::top();
                };
                if targets.is_empty() {
                    return Summary::top();
                }
                for target in targets {
                    let Some(target_idxs) = by_item.get(target) else {
                        return Summary::top();
                    };
                    for &j in target_idxs {
                        match cur[j] {
                            Some(cs) => s.join(&cs),
                            None => return Summary::top(),
                        }
                        if s.is_top() {
                            return s;
                        }
                    }
                }
            }
        }
        s
    };

    for mut members in sccs {
        let recursive = members.len() > 1 || (members.len() == 1 && has_self_loop[members[0]]);
        if !recursive {
            let idx = members[0];
            summaries[idx] = Some(transfer(idx, &summaries));
            continue;
        }
        members.sort_unstable();
        for &idx in &members {
            summaries[idx] = Some(Summary::bottom());
        }
        let mut converged = false;
        for _ in 0..SCC_ROUNDS {
            let mut changed = false;
            for &idx in &members {
                let next = transfer(idx, &summaries);
                if Lattice::join(
                    summaries[idx]
                        .as_mut()
                        .expect("SCC member was seeded before fixpoint iteration"),
                    &next,
                ) {
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            for &idx in &members {
                summaries[idx] = Some(Summary::top());
            }
        }
    }

    let mut by_name = BTreeMap::new();
    for (idx, &(name, _)) in ordered_locals.iter().enumerate() {
        if let Some(summary) = summaries[idx] {
            by_name.insert(name.clone(), SummaryState::from_summary(summary));
        }
    }
    Summaries { by_name }
}

/// Computes whole-program effects summaries in parallel (cold uncached path), extracting
/// [`LocalEffectsSummary`] across worker threads and solving SCCs deterministically.
pub(crate) fn compute_parallel_with_options<F: std::borrow::Borrow<Func> + Sync>(
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
    options: EffectsOptions,
) -> Summaries {
    let ok_items: Vec<(&JsName, &Func, Option<&Interns>)> = funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?.borrow();
            Some((name, func, interns.get(name).copied()))
        })
        .collect();
    let has_declined = funcs.len() != ok_items.len();
    let locals: Vec<LocalEffectsSummary> = if ok_items.len() > 64 && crate::par::num_threads() > 1 {
        crate::par::map(&ok_items, |&(_, func, intern)| {
            extract_local_effects(func, intern, options)
        })
    } else {
        ok_items
            .iter()
            .map(|&(_, func, intern)| extract_local_effects(func, intern, options))
            .collect()
    };
    let ordered: Vec<(&JsName, &LocalEffectsSummary)> = ok_items
        .iter()
        .zip(locals.iter())
        .map(|(&(name, _, _), local)| (name, local))
        .collect();
    compute_from_local_summaries(&ordered, has_declined)
}

/// Computes summaries and prints coverage under `MIRES_SUMMARY_REPORT=1`.
pub fn print_report<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
) {
    let interns_map: BTreeMap<JsName, &Interns> = table
        .iter()
        .filter_map(|(name, item)| Some((name.clone(), item.jir.interns()?)))
        .collect();
    let graph = callgraph::build(funcs, &interns_map);
    let summaries = compute_with_options(
        funcs,
        &interns_map,
        &graph,
        options_for_program(table, funcs),
    );
    let (mut items, mut non_top, mut bytes, mut non_top_bytes) = (0u64, 0u64, 0u64, 0u64);
    for (name, func) in funcs {
        items += 1;
        let size = table.get(name).map_or(0, |item| item.js.len() as u64);
        bytes += size;
        if func.as_ref().is_ok() && summaries.usable(name).is_some() {
            non_top += 1;
            non_top_bytes += size;
        }
    }
    let pct = |part: u64, whole: u64| {
        if whole == 0 {
            100.0
        } else {
            100.0 * part as f64 / whole as f64
        }
    };
    eprintln!(
        "mires-summary: items {items} non-top {non_top} ({:.1}%), bytes {bytes} non-top \
         {non_top_bytes} ({:.1}%), validate-failures 0",
        pct(non_top, items),
        pct(non_top_bytes, bytes),
    );
}

// ---------------------------------------------------------------------------------------------
// The transfer: one function summarized against the summaries computed so far.
// ---------------------------------------------------------------------------------------------

struct Cx<'a> {
    program: ProgramIndex<'a>,
    interns: IndexVec<FuncIdx, Option<&'a Interns>>,
    graph: &'a Callgraph,
    /// Whether indirect function-pointer targets may originate outside the lowered `ReifyFnPointer`
    /// set (unlowered bodies, `FnPtr` parameters, `ConstTree` globals/statics, or opaque calls).
    indirect_unclosed: bool,
    /// Whether a custom or conflicting `#[global_allocator]` is present (so `Registry` alloc/free
    /// ops may call into unwinding `__rust_alloc` / `__rust_dealloc`).
    has_custom_allocator: bool,
    /// Whether assertions and capacity checks can trigger a catchable unwind.
    has_unwinding_panic: bool,
}

impl<'a> Cx<'a> {
    fn new<F: std::borrow::Borrow<Func>>(
        funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        interns: &'a BTreeMap<JsName, &'a Interns>,
        graph: &'a Callgraph,
        options: EffectsOptions,
    ) -> Self {
        let program = ProgramIndex::from_results(funcs);
        let interns_by_idx =
            IndexVec::from_fn(program.len(), |idx| interns.get(program.name(idx)).copied());
        let has_declined = funcs.len() != program.len();
        let indirect_unclosed =
            has_declined || Self::has_unclosed_fn_ptrs(&program, &interns_by_idx, graph);
        Self {
            program,
            interns: interns_by_idx,
            graph,
            indirect_unclosed,
            has_custom_allocator: options.has_custom_allocator,
            has_unwinding_panic: options.has_unwinding_panic,
        }
    }

    fn has_unclosed_fn_ptrs(
        program: &ProgramIndex<'_>,
        interns: &IndexVec<FuncIdx, Option<&Interns>>,
        graph: &Callgraph,
    ) -> bool {
        for (idx, _, func) in program.iter() {
            let types = interns[idx].map(|i| &i.types);
            if func
                .sig
                .arguments
                .iter()
                .any(|ty| types.is_none_or(|t| type_has_fn_ptr(*ty, t)))
            {
                return true;
            }
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Const(tree)
                            if op_const_has_fn_ptr(
                                tree,
                                op.result.and_then(|r| func.ty(r)),
                                types,
                            ) =>
                        {
                            return true;
                        }
                        OpKind::Cast { from, to, .. } => {
                            if types.is_none_or(|t| type_has_fn_ptr(*to, t)) {
                                let closed_reify = types.is_some_and(|t| {
                                    let to_peeled = t.peeled(*to);
                                    let from_peeled = t.peeled(*from);
                                    let from_ok = matches!(
                                        t.get(from_peeled).map(|d| &d.kind),
                                        Some(
                                            TypeKind::FnDef {
                                                instance: Some(_),
                                                ..
                                            } | TypeKind::Closure {
                                                fn_pointer_shim: Some(_),
                                                ..
                                            }
                                        )
                                    );
                                    matches!(
                                        t.get(to_peeled).map(|d| &d.kind),
                                        Some(TypeKind::FnPtr { .. })
                                    ) && from_ok
                                        && graph.fn_pointer_targets.get(&to_peeled).is_some_and(
                                            |targets| {
                                                !targets.is_empty()
                                                    && targets
                                                        .iter()
                                                        .all(|id| graph.by_item.contains_key(id))
                                            },
                                        )
                                });
                                if !closed_reify {
                                    return true;
                                }
                            }
                        }
                        OpKind::Host { args, .. }
                        | OpKind::Intrinsic { args, .. }
                        | OpKind::Call {
                            semantic: CallSemantic::Host(_),
                            args,
                            ..
                        }
                        | OpKind::Call {
                            callee:
                                RCallee::Foreign { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Virtual { .. },
                            args,
                            ..
                        } => {
                            let touches_fn_ptr = |val: ValueId| {
                                let Some(ty) = func.ty(val) else {
                                    return true;
                                };
                                types.is_none_or(|t| type_has_fn_ptr(ty, t))
                            };
                            if op.result.is_some_and(touches_fn_ptr)
                                || args.iter().copied().any(touches_fn_ptr)
                            {
                                return true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        false
    }
}

fn type_has_fn_ptr(ty: TypeId, types: &TypeTable) -> bool {
    let mut found = false;
    types.visit_types(
        ty,
        mires_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if found {
                return;
            }
            if matches!(
                types.get(cur).map(|d| &d.kind),
                None | Some(TypeKind::FnPtr { .. })
            ) {
                found = true;
            }
        },
    );
    found
}

fn const_has_fn_ptr(tree: &ConstTree) -> bool {
    visit_const_tree_refs(tree, &mut |r| {
        if matches!(r, ConstTreeRef::Global(GlobalReference::Function { .. })) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .is_break()
}

fn const_has_static_global(tree: &ConstTree) -> bool {
    visit_const_tree_refs(tree, &mut |r| {
        if matches!(
            r,
            ConstTreeRef::Global(GlobalReference::Static(_)) | ConstTreeRef::StaticAccess(_)
        ) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .is_break()
}

fn op_const_has_fn_ptr(
    tree: &ConstTree,
    result_ty: Option<TypeId>,
    types: Option<&TypeTable>,
) -> bool {
    if const_has_fn_ptr(tree) {
        return true;
    }
    const_has_static_global(tree)
        && result_ty.is_none_or(|ty| types.is_none_or(|t| type_has_fn_ptr(ty, t)))
}

/// How a call site contributes, decided once and shared by the taint and facts passes.
enum CallKind<'a> {
    /// `drop_in_place` of nothing: no effect at all.
    Nop,
    /// A registry-covered standard operation: its canonical effect mask stands in for the body.
    Registry(StandardOperation, EffectMask),
    GlobalAllocator,
    /// A strictly pure, immutable host operation on `JsString` (`length` / `charCodeAt`).
    PureJsString,
    /// Authenticated sysroot read-only runtime query (e.g. `js_unwind_depth`): reads runtime
    /// state without mutating caller memory, throwing, or invoking user callbacks.
    SysrootRead,
    /// Authenticated sysroot diverging panic/abort helper (`js_abort`, `js_panic_error`,
    /// `_cap_overflow`, `HostIntrinsic::Abort`): never mutates Rust memory or invokes user
    /// callbacks, but unconditionally aborts/throws (`may_unwind = true`, `may_abort = true`).
    SysrootDiverge {
        reads_args: bool,
    },
    /// A host call, with the decoded `#[js_extern]` descriptor where one exists. `None` is raw
    /// JavaScript, a marker, or an undecodable declaration: fully unknown.
    Host(Option<Descriptor>),
    /// A plain direct call: the callee's summary answers, under its resolved link name.
    /// `None` where the caller's interns cannot spell the name: nothing can be known.
    Direct(Option<&'a str>),
    /// An indirect call, bounded by the program's reified targets where possible.
    Indirect(Option<&'a BTreeSet<ItemId>>),
    Virtual,
    /// A runtime member, foreign symbol, or unresolvable callee: unknown effects.
    Opaque,
}

/// Shared per-function context passed through effect scanning of ops, calls, and drops.
struct EffectScanCx<'a> {
    cx: &'a Cx<'a>,
    interns: Option<&'a Interns>,
    types: Option<&'a TypeTable>,
    func: &'a Func,
    local_ptrs: &'a IndexVec<ValueId, bool>,
    local_vals: &'a IndexVec<ValueId, bool>,
    summaries: &'a IndexVec<FuncIdx, Option<Summary>>,
}

impl<'a> EffectScanCx<'a> {
    fn lookup(&self, name: &str) -> Option<Summary> {
        let idx = self.cx.program.idx_of(name)?;
        self.summaries[idx]
    }

    fn classify(
        &self,
        result: Option<ValueId>,
        args: &[ValueId],
        callee: &RCallee,
        semantic: &CallSemantic,
    ) -> CallKind<'a> {
        if let CallSemantic::Standard(operation) = semantic {
            if let Some(mask) =
                semantic_ops::call_effect_mask(*operation, self.types, self.func, result, args)
            {
                return CallKind::Registry(*operation, mask);
            }
            if *operation == StandardOperation::FormatArgsToString {
                return CallKind::Opaque;
            }
        }
        if matches!(semantic, CallSemantic::GlobalAllocator) {
            return CallKind::GlobalAllocator;
        }
        if let CallSemantic::Host(host) = semantic {
            if is_host_abort_marker(host, self.interns) {
                return CallKind::SysrootDiverge { reads_args: false };
            }
            if let (Some(interns), Some(types)) = (self.interns, self.types) {
                if classify_pure_js_string_op(self.func, types, interns, semantic, args, result)
                    .is_some()
                {
                    return CallKind::PureJsString;
                }
            }
            let descriptor = match host {
                HostPayload::Extern(bytes) => self
                    .interns
                    .and_then(|interns| interns.bytes(*bytes))
                    .and_then(|bytes| std::str::from_utf8(bytes).ok())
                    .and_then(|text| Descriptor::decode(text).ok()),
                _ => None,
            };
            return CallKind::Host(descriptor);
        }
        match callee {
            RCallee::Direct { link_name, .. } => {
                CallKind::Direct(self.interns.and_then(|interns| interns.str(*link_name)))
            }
            RCallee::Nop => CallKind::Nop,
            RCallee::Indirect { signature, .. } => {
                CallKind::Indirect(self.cx.graph.fn_pointer_targets.get(signature))
            }
            RCallee::Virtual { .. } => CallKind::Virtual,
            RCallee::Runtime {
                member,
                sysroot: true,
            } => classify_sysroot_runtime_member(
                self.interns.and_then(|interns| interns.str(*member)),
                !args.is_empty(),
            ),
            RCallee::Foreign { .. } | RCallee::Runtime { sysroot: false, .. } => CallKind::Opaque,
        }
    }
}

/// Three-state lattice for local-pointer provenance inside one function frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LocalPtrState {
    Unvisited,
    Local,
    Escaping,
}

impl LocalPtrState {
    fn join(&mut self, incoming: Self) -> bool {
        let next = match (*self, incoming) {
            (Self::Unvisited, x) | (x, Self::Unvisited) => x,
            (Self::Local, Self::Local) => Self::Local,
            (Self::Escaping, _) | (_, Self::Escaping) => Self::Escaping,
        };
        if next != *self {
            *self = next;
            true
        } else {
            false
        }
    }
}

/// Four-state lattice for local-object provenance inside one function frame.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum LocalValState {
    Unvisited,
    DeepLocal,
    ShallowLocal,
    Escaping,
}

impl LocalValState {
    fn join(&mut self, incoming: Self) -> bool {
        let next = (*self).max(incoming);
        if next != *self {
            *self = next;
            true
        } else {
            false
        }
    }
}

fn is_scalar_non_aliasable(ty: Option<TypeId>, types: Option<&TypeTable>) -> bool {
    let (Some(ty), Some(types)) = (ty, types) else {
        return false;
    };
    let Some(desc) = types.get(types.peeled(ty)) else {
        return false;
    };
    desc.layout.is_zst()
        || matches!(
            desc.kind,
            TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float { .. }
        )
}

fn native_vec_local_val_state(nv: &NativeVecOp) -> LocalValState {
    match nv.action {
        NativeVecAction::New
        | NativeVecAction::WithCapacity { .. }
        | NativeVecAction::FromElemZeroed { .. } => LocalValState::DeepLocal,
        NativeVecAction::FromArray { .. }
        | NativeVecAction::Clone { .. }
        | NativeVecAction::FromElem { .. }
        | NativeVecAction::SliceToVec { .. }
        | NativeVecAction::SplitOff { .. }
        | NativeVecAction::IntoBoxedSlice { .. } => LocalValState::ShallowLocal,
        _ => LocalValState::Escaping,
    }
}

fn soa_vec_local_val_state(soa: &SoaVecOp) -> LocalValState {
    match soa.action {
        SoaVecAction::New
        | SoaVecAction::WithCapacity { .. }
        | SoaVecAction::FromElemZeroed { .. } => LocalValState::DeepLocal,
        SoaVecAction::FromArray { .. } | SoaVecAction::IntoBoxedSlice { .. } => {
            LocalValState::ShallowLocal
        }
        _ => LocalValState::Escaping,
    }
}

/// Computes which SSA values are proven pointers into this frame's own storage (`local_ptrs`) and
/// which SSA object values own frame-private storage (`local_vals`) so `Deref`, `StoreThrough`,
/// `SetField`, and `SetDiscriminant` distinguish local assembly from caller-visible mutations.
fn compute_local_storage(
    func: &Func,
    types: Option<&TypeTable>,
) -> (IndexVec<ValueId, bool>, IndexVec<ValueId, bool>) {
    let mut local_ptrs: IndexVec<ValueId, LocalPtrState> =
        IndexVec::from_elem(LocalPtrState::Unvisited, func.values.len());
    let mut local_vals: IndexVec<ValueId, LocalValState> =
        IndexVec::from_elem(LocalValState::Unvisited, func.values.len());
    let mut local_cells: IndexVec<CellId, LocalValState> =
        IndexVec::from_elem(LocalValState::Unvisited, func.cells.len());
    let mut mut_borrowed_cells: IndexVec<CellId, bool> =
        IndexVec::from_elem(false, func.cells.len());
    let mut mut_borrowed_vals: IndexVec<ValueId, bool> =
        IndexVec::from_elem(false, func.values.len());

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root,
                    mutable: true,
                    ..
                }
                | OpKind::RawView { root, .. } => match *root {
                    Root::Cell(c) => mut_borrowed_cells[c] = true,
                    Root::Value(v) => mut_borrowed_vals[v] = true,
                },
                _ => {}
            }
        }
    }

    for &param in func.params() {
        local_ptrs[param] = LocalPtrState::Escaping;
        local_vals[param] = if is_scalar_non_aliasable(func.ty(param), types) {
            LocalValState::DeepLocal
        } else {
            LocalValState::Escaping
        };
    }

    loop {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellAlloc(cell) => {
                        changed |= local_cells[*cell].join(LocalValState::DeepLocal);
                    }
                    OpKind::CellStore { cell, v } => {
                        changed |= local_cells[*cell].join(local_vals[*v]);
                    }
                    OpKind::SetField { base, v, .. } => {
                        if matches!(
                            local_vals[*v],
                            LocalValState::ShallowLocal | LocalValState::Escaping
                        ) {
                            changed |= local_vals[*base].join(LocalValState::ShallowLocal);
                        }
                    }
                    OpKind::StoreThrough { ptr, v }
                        if local_ptrs[*ptr] == LocalPtrState::Local
                            && matches!(
                                local_vals[*v],
                                LocalValState::ShallowLocal | LocalValState::Escaping
                            ) =>
                    {
                        let incoming = local_vals[*v];
                        for (cell, &borrowed) in mut_borrowed_cells.iter_enumerated() {
                            if borrowed {
                                changed |= local_cells[cell].join(incoming);
                            }
                        }
                        for (val, &borrowed) in mut_borrowed_vals.iter_enumerated() {
                            if borrowed {
                                changed |= local_vals[val].join(LocalValState::ShallowLocal);
                            }
                        }
                    }
                    _ => {}
                }

                let Some(result) = op.result else {
                    continue;
                };
                let ptr_incoming = match &op.kind {
                    OpKind::Copy(v)
                    | OpKind::Move(v)
                    | OpKind::Cast { v, .. }
                    | OpKind::SliceView { ptr: v, .. } => local_ptrs[*v],
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        if path.iter().any(|proj| matches!(proj, Proj::Deref)) {
                            LocalPtrState::Escaping
                        } else {
                            match *root {
                                Root::Cell(c) => {
                                    if path.is_empty() {
                                        LocalPtrState::Local
                                    } else {
                                        match local_cells[c] {
                                            LocalValState::Unvisited => LocalPtrState::Unvisited,
                                            LocalValState::DeepLocal
                                            | LocalValState::ShallowLocal => LocalPtrState::Local,
                                            LocalValState::Escaping => LocalPtrState::Escaping,
                                        }
                                    }
                                }
                                Root::Value(v) => match local_vals[v] {
                                    LocalValState::Unvisited => LocalPtrState::Unvisited,
                                    LocalValState::DeepLocal | LocalValState::ShallowLocal => {
                                        LocalPtrState::Local
                                    }
                                    LocalValState::Escaping => LocalPtrState::Escaping,
                                },
                            }
                        }
                    }
                    OpKind::Binary {
                        op: crate::jir::semantic::BinaryOp::Offset,
                        l,
                        ..
                    } => local_ptrs[*l],
                    _ => LocalPtrState::Escaping,
                };
                changed |= local_ptrs[result].join(ptr_incoming);

                let val_incoming = if is_scalar_non_aliasable(func.ty(result), types) {
                    LocalValState::DeepLocal
                } else {
                    match &op.kind {
                        OpKind::Aggregate { fields, .. } => {
                            if fields.iter().any(|f| {
                                matches!(
                                    local_vals[*f],
                                    LocalValState::ShallowLocal | LocalValState::Escaping
                                )
                            }) {
                                LocalValState::ShallowLocal
                            } else {
                                LocalValState::DeepLocal
                            }
                        }
                        OpKind::Repeat { v, .. } => {
                            if matches!(
                                local_vals[*v],
                                LocalValState::ShallowLocal | LocalValState::Escaping
                            ) {
                                LocalValState::ShallowLocal
                            } else {
                                LocalValState::DeepLocal
                            }
                        }
                        OpKind::NativeMap(op) if op.action.is_alloc() => LocalValState::DeepLocal,
                        OpKind::NativeRc(rc) => match rc.action {
                            NativeRcAction::NewCyclicAlloc | NativeRcAction::WeakNew => {
                                LocalValState::DeepLocal
                            }
                            NativeRcAction::New { val } => {
                                if rc.meta.needs_raw_map() {
                                    LocalValState::Escaping
                                } else if rc.meta.is_intrusive() {
                                    local_vals[val]
                                } else if matches!(
                                    local_vals[val],
                                    LocalValState::ShallowLocal | LocalValState::Escaping
                                ) {
                                    LocalValState::ShallowLocal
                                } else {
                                    LocalValState::DeepLocal
                                }
                            }
                            NativeRcAction::FromVec { .. }
                            | NativeRcAction::FromSliceCopy { .. }
                            | NativeRcAction::FromStr { .. }
                            | NativeRcAction::FromString { .. } => LocalValState::ShallowLocal,
                            _ => LocalValState::Escaping,
                        },
                        OpKind::NativeVec(nv) => native_vec_local_val_state(nv),
                        OpKind::SoaVec(soa) => soa_vec_local_val_state(soa),
                        OpKind::Const(tree) => {
                            if const_has_static_global(tree) {
                                LocalValState::Escaping
                            } else {
                                LocalValState::DeepLocal
                            }
                        }
                        OpKind::Copy(v) => {
                            if types.is_some_and(|t| {
                                func.ty(result).is_some_and(|ty| t.needs_clone(ty))
                            }) {
                                LocalValState::DeepLocal
                            } else {
                                local_vals[*v]
                            }
                        }
                        OpKind::Move(v) => local_vals[*v],
                        OpKind::Deref(ptr) => match local_ptrs[*ptr] {
                            LocalPtrState::Unvisited => LocalValState::Unvisited,
                            LocalPtrState::Local => LocalValState::ShallowLocal,
                            LocalPtrState::Escaping => LocalValState::Escaping,
                        },
                        OpKind::CellLoad(cell) => local_cells[*cell],
                        OpKind::Field { base, .. } => match local_vals[*base] {
                            LocalValState::Unvisited => LocalValState::Unvisited,
                            LocalValState::DeepLocal => LocalValState::DeepLocal,
                            LocalValState::ShallowLocal | LocalValState::Escaping => {
                                LocalValState::Escaping
                            }
                        },
                        _ => LocalValState::Escaping,
                    }
                };
                changed |= local_vals[result].join(val_incoming);
            }
            for (target, args) in block.term.edges() {
                for (&param, &arg) in func.blocks[target].params.iter().zip(args) {
                    let ptr_in = local_ptrs[arg];
                    let val_in = local_vals[arg];
                    changed |= local_ptrs[param].join(ptr_in);
                    changed |= local_vals[param].join(val_in);
                }
            }
        }
        if !changed {
            break;
        }
    }

    (
        local_ptrs
            .into_iter()
            .map(|state| state == LocalPtrState::Local)
            .collect(),
        local_vals
            .into_iter()
            .map(|state| {
                matches!(
                    state,
                    LocalValState::DeepLocal | LocalValState::ShallowLocal
                )
            })
            .collect(),
    )
}

/// The summary of one function, given `summaries` (finished components plus this component's
/// in-progress iterates, with `None` for unvisited functions).
fn summarize(cx: &Cx<'_>, idx: FuncIdx, summaries: &IndexVec<FuncIdx, Option<Summary>>) -> Summary {
    let func = cx.program.func(idx);
    let interns = cx.interns[idx];
    let types = interns.map(|interns| &interns.types);
    let (local_ptrs, local_vals) = compute_local_storage(func, types);
    let scan = EffectScanCx {
        cx,
        interns,
        types,
        func,
        local_ptrs: &local_ptrs,
        local_vals: &local_vals,
        summaries,
    };
    let mut facts = Facts {
        summary: Summary::bottom(),
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            facts.op(&scan, op);
        }
        facts.term(&block.term);
    }
    facts.summary
}

fn apply_native_rc_effects(summary: &mut Summary, rc: &NativeRcOp) {
    let fx = rc.effects();
    if fx.is_pure() {
        return;
    }
    if fx.calls_unknown() || fx.host_visible() {
        *summary = Summary::top();
        return;
    }
    if fx.may_unwind() {
        summary.may_unwind = true;
    }
    if fx.may_abort() {
        summary.may_abort = true;
    }
    if fx.may_mutate_memory() {
        summary.purity = summary.purity.max(Purity::Effect);
    } else if fx.reads_mem() {
        summary.purity = summary.purity.max(Purity::Read);
    }
}

fn apply_native_vec_effects(summary: &mut Summary, nv: &NativeVecOp) {
    let fx = nv.effects();
    if fx.is_pure() {
        return;
    }
    if fx.calls_unknown() || fx.host_visible() {
        *summary = Summary::top();
        return;
    }
    if fx.may_unwind() {
        summary.may_unwind = true;
    }
    if fx.may_abort() {
        summary.may_abort = true;
    }
    if fx.may_mutate_memory() {
        summary.purity = summary.purity.max(Purity::Effect);
    } else if fx.reads_mem() {
        summary.purity = summary.purity.max(Purity::Read);
    }
}

fn apply_soa_vec_effects(summary: &mut Summary, soa: &SoaVecOp) {
    let fx = soa.effects();
    if fx.is_pure() {
        return;
    }
    if fx.calls_unknown() || fx.host_visible() {
        *summary = Summary::top();
        return;
    }
    if fx.may_unwind() {
        summary.may_unwind = true;
    }
    if fx.may_abort() {
        summary.may_abort = true;
    }
    if fx.may_mutate_memory() {
        summary.purity = summary.purity.max(Purity::Effect);
    } else if fx.reads_mem() {
        summary.purity = summary.purity.max(Purity::Read);
    }
}

struct Facts {
    summary: Summary,
}

impl Facts {
    fn purity(&mut self, purity: Purity) {
        self.summary.purity = self.summary.purity.max(purity);
    }

    fn record_panic(&mut self, scan: &EffectScanCx<'_>) {
        if scan.cx.has_unwinding_panic {
            self.summary.may_unwind = true;
        } else {
            self.summary.may_abort = true;
        }
    }

    fn opaque(&mut self) {
        self.purity(Purity::Effect);
        self.summary.may_unwind = true;
        self.summary.may_abort = true;
    }

    fn op(&mut self, scan: &EffectScanCx<'_>, op: &crate::jir::repr::Op) {
        match &op.kind {
            OpKind::Deref(ptr) => {
                if !scan.local_ptrs[*ptr] {
                    self.purity(Purity::Read);
                }
            }
            OpKind::StoreThrough { ptr, .. } => {
                if !scan.local_ptrs[*ptr] {
                    self.purity(Purity::Effect);
                }
            }
            OpKind::SetDiscriminant { base, .. } | OpKind::SetField { base, .. } => {
                if !scan.local_vals[*base] {
                    self.purity(Purity::Effect);
                }
            }
            OpKind::Assert { .. } => self.record_panic(scan),
            OpKind::SpillRead(_) => self.purity(Purity::Read),
            OpKind::SpillWrite { .. } => self.purity(Purity::Effect),
            OpKind::NativeMap(op) => {
                if op.may_panic() {
                    self.record_panic(scan);
                }
                if op.action.is_pure_no_heap() || op.action.is_alloc() {
                    // Pure computation or fresh frame-local collection allocation.
                } else if op.action.is_read_only() {
                    let is_local = op
                        .action
                        .map_operand()
                        .is_some_and(|m| scan.local_vals[m] || scan.local_ptrs[m]);
                    if !is_local {
                        self.purity(Purity::Read);
                    }
                } else {
                    let is_local = op
                        .action
                        .map_operand()
                        .is_some_and(|m| scan.local_vals[m] || scan.local_ptrs[m]);
                    if !is_local {
                        self.purity(Purity::Effect);
                    }
                }
            }
            OpKind::NativeRc(rc) => apply_native_rc_effects(&mut self.summary, rc),
            OpKind::NativeVec(nv) => apply_native_vec_effects(&mut self.summary, nv),
            OpKind::SoaVec(soa) => apply_soa_vec_effects(&mut self.summary, soa),
            OpKind::Intrinsic { name, .. } => {
                match scan.interns.and_then(|interns| interns.str(*name)) {
                    Some(n) if is_pure_scalar_intrinsic(n) => {}
                    Some("abort" | "abort_immediate") => {
                        // Set BOTH `may_unwind` and `may_abort` so LICM (`purity <= Read &&
                        // !may_unwind`), DCE (`is_deletable_when_unused`), and `abi_flat`
                        // (`copy_back_unsafe`) never hoist, drop, or reorder traps even under
                        // `-C panic=abort`, while keeping read-only callers free of `Effect`.
                        self.summary.may_unwind = true;
                        self.summary.may_abort = true;
                    }
                    _ => self.opaque(),
                }
            }
            OpKind::Host { payload, .. } => {
                if is_host_abort_marker(payload, scan.interns) {
                    self.summary.may_unwind = true;
                    self.summary.may_abort = true;
                } else {
                    self.opaque();
                }
            }
            OpKind::Drop { glue, .. } => self.drop_glue(scan, glue),
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                let kind = scan.classify(op.result, args, callee, semantic);
                self.call(scan, &kind, args);
            }
            // Frame-local storage and SSA value/address-forming ops never access caller-reachable
            // memory on their own (actual accesses go through `Deref`, `StoreThrough`, `SetField`,
            // and `SetDiscriminant`, checked above).
            OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Copy(_)
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Binary {
                op: BinaryOp::Offset,
                ..
            }
            | OpKind::Cast { .. } => {}
            // Pure value ops and any future `OpKind` fail closed via centralized `OpEffects`.
            other => {
                let fx = other.effects();
                self.purity(fx.purity());
                if fx.may_unwind() {
                    self.summary.may_unwind = true;
                }
                if fx.may_abort() {
                    self.summary.may_abort = true;
                }
            }
        }
    }

    fn drop_glue(&mut self, scan: &EffectScanCx<'_>, glue: &DropGlue) {
        match glue {
            DropGlue::None => {}
            DropGlue::Direct(target) => {
                match scan
                    .interns
                    .and_then(|interns| interns.str(target.link_name))
                {
                    Some(name) => self.direct(name, scan),
                    None => self.opaque(),
                }
            }
            DropGlue::Dynamic => self.opaque(),
        }
    }

    fn call(&mut self, scan: &EffectScanCx<'_>, kind: &CallKind<'_>, args: &[ValueId]) {
        match kind {
            CallKind::Nop | CallKind::PureJsString => {}
            CallKind::SysrootRead => {
                self.purity(Purity::Read);
            }
            CallKind::SysrootDiverge { reads_args } => {
                if *reads_args {
                    self.purity(Purity::Read);
                }
                // Always set BOTH `may_unwind` and `may_abort` (even when `has_unwinding_panic`
                // is false) so LICM (`purity <= Read && !may_unwind`), DCE, and `abi_flat`
                // preserve trap ordering, reachability, and `&mut` copy-back semantics.
                self.summary.may_unwind = true;
                self.summary.may_abort = true;
            }
            CallKind::Registry(operation, mask) => {
                self.purity(if mask.writes_heap() {
                    Purity::Effect
                } else {
                    Purity::Read
                });
                let allocates = !matches!(
                    operation,
                    StandardOperation::StrByteAt | StandardOperation::StrSliceUnchecked
                );
                self.summary.may_unwind |= (mask.may_throw() || mask.diverges())
                    || (scan.cx.has_custom_allocator && allocates)
                    || registry_drop_may_unwind(*operation, scan.types, scan.func, args);
            }
            CallKind::GlobalAllocator => self.opaque(),
            CallKind::Host(descriptor) => {
                self.purity(Purity::Effect);
                match descriptor {
                    Some(descriptor) => {
                        self.summary.may_unwind |= descriptor.is_fallible()
                            || descriptor
                                .slots
                                .values()
                                .any(|facts| facts.has_observation(ObservationFact::Throws));
                    }
                    None => self.summary.may_unwind = true,
                }
            }
            CallKind::Direct(name) => match name {
                Some(name) => self.direct(name, scan),
                None => self.opaque(),
            },
            CallKind::Indirect(targets) => match targets {
                Some(targets) if !targets.is_empty() && !scan.cx.indirect_unclosed => {
                    for target in targets.iter() {
                        match scan.cx.graph.by_item.get(target) {
                            Some(names) => {
                                for name in names {
                                    self.direct(name.as_str(), scan);
                                }
                            }
                            None => self.opaque(),
                        }
                    }
                }
                _ => self.opaque(),
            },
            CallKind::Virtual | CallKind::Opaque => self.opaque(),
        }
    }

    fn direct(&mut self, name: &str, scan: &EffectScanCx<'_>) {
        match scan.lookup(name) {
            Some(summary) => {
                self.purity(summary.purity);
                self.summary.may_unwind |= summary.may_unwind;
                self.summary.may_abort |= summary.may_abort;
            }
            None => self.opaque(),
        }
    }

    fn term(&mut self, term: &RTerm) {
        match term {
            RTerm::Throw(_) | RTerm::Invoke { .. } => self.summary.may_unwind = true,
            RTerm::Return(_) | RTerm::Goto(..) | RTerm::Switch { .. } | RTerm::Unreachable => {}
        }
    }
}

fn is_host_abort_marker(payload: &HostPayload, interns: Option<&Interns>) -> bool {
    let HostPayload::Marker {
        section, helpers, ..
    } = payload
    else {
        return false;
    };
    helpers.is_empty()
        && interns
            .and_then(|i| i.str(*section))
            .and_then(HostIntrinsic::from_section)
            == Some(HostIntrinsic::Abort)
}

fn classify_sysroot_runtime_member(member: Option<&str>, has_args: bool) -> CallKind<'static> {
    let Some(name) = member else {
        return CallKind::Opaque;
    };
    if name == ShimHelper::JsAbort.js_name() || name == ShimHelper::JsPanicError.js_name() {
        CallKind::SysrootDiverge {
            reads_args: has_args,
        }
    } else if name == ShimHelper::CapOverflow.js_name() {
        CallKind::SysrootDiverge { reads_args: false }
    } else if name == ShimHelper::JsUnwindDepth.js_name() {
        CallKind::SysrootRead
    } else {
        CallKind::Opaque
    }
}

/// Pure, non-unwinding scalar intrinsics verified against native lowerings in
/// `crate::lower::js::intrinsics`: none read/write memory, throw, or fall through to fallback/zombie.
fn is_pure_scalar_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_shl"
            | "unchecked_shr"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
            | "minimum_number_nsz_f32"
            | "maximum_number_nsz_f32"
            | "minimum_number_nsz_f64"
            | "maximum_number_nsz_f64"
            | "fabsf32"
            | "fabsf64"
            | "copysignf32"
            | "copysignf64"
            | "sqrtf32"
            | "sqrtf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "sinf32"
            | "sinf64"
            | "cosf32"
            | "cosf64"
            | "expf32"
            | "expf64"
            | "exp2f32"
            | "exp2f64"
            | "logf32"
            | "logf64"
            | "log2f32"
            | "log2f64"
            | "log10f32"
            | "log10f64"
            | "powf32"
            | "powf64"
            | "powif32"
            | "powif64"
            | "fmaf32"
            | "fmaf64"
            | "fmuladdf32"
            | "fmuladdf64"
            | "fadd_fast"
            | "fsub_fast"
            | "fmul_fast"
            | "fdiv_fast"
            | "frem_fast"
            | "fadd_algebraic"
            | "fsub_algebraic"
            | "fmul_algebraic"
            | "fdiv_algebraic"
            | "frem_algebraic"
            | "float_to_int_unchecked"
            | "select_unpredictable"
            | "likely"
            | "unlikely"
            | "assume"
            | "cold_path"
            | "black_box"
    )
}

fn registry_drop_may_unwind(
    operation: StandardOperation,
    types: Option<&TypeTable>,
    func: &Func,
    args: &[ValueId],
) -> bool {
    if !matches!(
        operation,
        StandardOperation::VecClear
            | StandardOperation::VecTruncate
            | StandardOperation::VecDrop
            | StandardOperation::BoxDrop
            | StandardOperation::BTreeMapClear
            | StandardOperation::BTreeMapDrop
            | StandardOperation::BTreeMapIntoIterDrop
    ) {
        return false;
    }
    let Some(types) = types else { return true };
    let Some(arg0) = args.first() else {
        return true;
    };
    let Some(arg_ty) = func.ty(*arg0) else {
        return true;
    };
    let pointee = match types.get(types.peeled(arg_ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => arg_ty,
    };
    let Some(desc) = types.get(types.peeled(pointee)) else {
        return true;
    };
    if matches!(
        desc.allocator(),
        AllocatorIdentity::Custom | AllocatorIdentity::Unknown
    ) {
        return true;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return true;
    };
    let arg_may_drop = |ty: TypeId| types.get(ty).is_none_or(|d| d.layout.needs_drop());
    if matches!(
        operation,
        StandardOperation::BTreeMapClear
            | StandardOperation::BTreeMapDrop
            | StandardOperation::BTreeMapIntoIterDrop
    ) {
        if args.len() < 2 {
            return true;
        }
        args.iter().copied().any(arg_may_drop)
    } else {
        if args.is_empty() {
            return true;
        }
        args.iter().copied().any(arg_may_drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{
        JsOp, MemberRoot, NonEmptySlotFacts, ObservationFact, ReturnKind, Slot as DSlot,
    };
    use crate::jir::interns::StrId;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{FuncBuilder, OpKind, RCallee, RTerm};
    use crate::jir::semantic::{
        AbiSignature, CastKind, ConstTree, DefinitionId, DirectItemRef, GlobalReference, Signature,
        StandardOperation, TypeId,
    };
    use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};
    use crate::jir::SigId;

    const O: OriginId = OriginId(0);
    const TY: TypeId = TypeId(1);

    fn id(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn sig(arguments: usize) -> Signature {
        Signature {
            arguments: vec![TY; arguments],
            result: TY,
            abi: AbiSignature::default(),
        }
    }

    fn call(callee: StrId, semantic: CallSemantic, args: Vec<crate::jir::repr::ValueId>) -> OpKind {
        OpKind::Call {
            callee: RCallee::Direct {
                item: id(0),
                link_name: callee,
            },
            args,
            track_caller: CallerLocation::None,
            semantic,
        }
    }

    /// A program under one shared interns table, summarized.
    struct Prog {
        interns: Interns,
        funcs: BTreeMap<JsName, Result<Func, Decline>>,
    }

    impl Prog {
        fn new() -> Prog {
            Prog {
                interns: Interns::new(),
                funcs: BTreeMap::new(),
            }
        }

        fn add(&mut self, name: &str, func: Func) {
            self.funcs.insert(JsName::new(name.to_owned()), Ok(func));
        }

        /// Interns `name` so a call op can resolve it as a callee link name.
        fn intern(&mut self, name: &str) -> StrId {
            self.interns.intern_str(name)
        }

        fn summary(summaries: &Summaries, name: &str) -> Option<Summary> {
            summaries.usable(&JsName::new(name.to_owned())).cloned()
        }

        fn graph(&self) -> Callgraph {
            let interns: BTreeMap<JsName, &Interns> = self
                .funcs
                .keys()
                .map(|name| (name.clone(), &self.interns))
                .collect();
            callgraph::build(&self.funcs, &interns)
        }

        fn compute(&self) -> Summaries {
            let interns: BTreeMap<JsName, &Interns> = self
                .funcs
                .keys()
                .map(|name| (name.clone(), &self.interns))
                .collect();
            compute(&self.funcs, &interns, &self.graph())
        }
    }

    /// `fn f(p) { return p; }`
    fn identity(item: ItemId) -> Func {
        let mut b = FuncBuilder::new(item, sig(1));
        let p = b.param(TY, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        b.finish()
    }

    /// `fn f(p) { *p = (); return c; }`
    fn writes_param(item: ItemId) -> Func {
        let mut b = FuncBuilder::new(item, sig(1));
        let p = b.param(TY, O);
        let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr: p, v: c }, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        b.finish()
    }

    /// `fn f(p) { g(p); return c; }`
    fn calls(item: ItemId, callee: StrId) -> Func {
        let mut b = FuncBuilder::new(item, sig(1));
        let p = b.param(TY, O);
        let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        b.effect(
            FuncBuilder::ENTRY,
            call(callee, CallSemantic::Ordinary, vec![p]),
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        b.finish()
    }

    // -- joins --------------------------------------------------------------------------------

    #[test]
    fn purity_join_is_max_over_the_chain() {
        use Purity::*;
        for (a, b, lub) in [
            (Const, Const, Const),
            (Const, Read, Read),
            (Const, Effect, Effect),
            (Read, Read, Read),
            (Read, Effect, Effect),
            (Effect, Effect, Effect),
        ] {
            assert_eq!(a.max(b), lub);
            assert_eq!(b.max(a), lub);
        }
    }

    #[test]
    fn summary_join_is_monotone_and_bounded_by_top() {
        let mut chain = Summary::bottom();
        for step in [
            |s: &mut Summary| s.purity = Purity::Read,
            |s: &mut Summary| s.may_abort = true,
            |s: &mut Summary| s.may_unwind = true,
            |s: &mut Summary| s.purity = Purity::Effect,
        ] {
            let mut next = chain;
            step(&mut next);
            let previous = chain;
            chain.join(&next);
            assert!(previous.le(&chain));
            assert!(next.le(&chain));
        }
        assert_eq!(chain, Summary::top());
        assert!(chain.is_top());
        assert!(Summary::bottom().le(&Summary::top()));
        assert!(!Summary::top().le(&Summary::bottom()));
    }

    #[test]
    fn basic_transfers_purity_and_unwind() {
        let mut prog = Prog::new();
        prog.add("id", identity(id(1)));
        prog.add("w", writes_param(id(2)));
        let missing = prog.intern("nowhere");
        prog.add("miss", calls(id(3), missing));
        let g = prog.intern("id");
        prog.add("call_id", calls(id(4), g));
        let summaries = prog.compute();

        let s_id = Prog::summary(&summaries, "id").expect("summarized");
        assert_eq!(s_id.purity, Purity::Const);
        assert!(!s_id.may_unwind);

        let s_w = Prog::summary(&summaries, "w").expect("summarized");
        assert_eq!(s_w.purity, Purity::Effect);
        assert!(!s_w.may_unwind);

        assert!(Prog::summary(&summaries, "miss").is_none());
        let s_miss = summaries.get(&JsName::new("miss".to_owned())).unwrap();
        assert!(s_miss.is_top());

        let s_call = Prog::summary(&summaries, "call_id").expect("summarized");
        assert_eq!(s_call.purity, Purity::Const);
        assert!(!s_call.may_unwind);
    }

    #[test]
    fn local_store_and_param_deref_purity() {
        let mut b = FuncBuilder::new(id(1), sig(1));
        let p = b.param(TY, O);
        let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        let w = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: TY,
                variant: 0,
                active_field: None,
                fields: vec![c],
            },
            TY,
            O,
        );
        let ptr = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(w),
                path: vec![],
                mutable: true,
            },
            TY,
            O,
        );
        b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v: p }, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(w)));

        let mut b2 = FuncBuilder::new(id(2), sig(1));
        let p2 = b2.param(TY, O);
        let v2 = b2.op(FuncBuilder::ENTRY, OpKind::Deref(p2), TY, O);
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v2)));

        let mut prog = Prog::new();
        prog.add("local_store", b.finish());
        prog.add("param_deref", b2.finish());
        let summaries = prog.compute();
        assert_eq!(
            Prog::summary(&summaries, "local_store").unwrap().purity,
            Purity::Const
        );
        assert_eq!(
            Prog::summary(&summaries, "param_deref").unwrap().purity,
            Purity::Read
        );
    }

    #[test]
    fn registry_and_host_descriptor_facts() {
        let mut b = FuncBuilder::new(id(1), sig(1));
        let p = b.param(TY, O);
        let v = b.op(
            FuncBuilder::ENTRY,
            call(
                StrId(0),
                CallSemantic::Standard(StandardOperation::VecLen),
                vec![p],
            ),
            TY,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        let mut prog = Prog::new();
        prog.add("len", b.finish());
        let s = Prog::summary(&prog.compute(), "len").unwrap();
        assert_eq!(s.purity, Purity::Read);
        assert!(!s.may_unwind);

        let mut b = FuncBuilder::new(id(1), sig(2));
        let vec = b.param(TY, O);
        let el = b.param(TY, O);
        b.effect(
            FuncBuilder::ENTRY,
            call(
                StrId(0),
                CallSemantic::Standard(StandardOperation::VecPush),
                vec![vec, el],
            ),
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let mut prog = Prog::new();
        prog.add("push", b.finish());
        let s = prog
            .compute()
            .get(&JsName::new("push".to_owned()))
            .unwrap()
            .as_summary();
        assert_eq!(s.purity, Purity::Effect);
        assert!(s.may_unwind);

        for (slots, expects_unwind) in [
            (BTreeMap::new(), false),
            (
                BTreeMap::from([(
                    DSlot::Parameter(0),
                    NonEmptySlotFacts::from_observation(ObservationFact::Throws),
                )]),
                true,
            ),
        ] {
            let mut prog = Prog::new();
            let desc = Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "write".to_owned(),
                slots,
            };
            let encoded = desc.encode();
            let body = encoded.strip_prefix(crate::descriptor::PREFIX).unwrap();
            let bytes = prog.interns.intern_bytes(body.as_bytes());
            let mut b = FuncBuilder::new(id(1), sig(1));
            let p = b.param(TY, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id(60),
                        link_name: StrId(0),
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.add("f", b.finish());
            let s = prog
                .compute()
                .get(&JsName::new("f".to_owned()))
                .unwrap()
                .as_summary();
            assert_eq!(s.purity, Purity::Effect);
            assert_eq!(s.may_unwind, expects_unwind);
        }
    }

    #[test]
    fn clone_ops_use_callee_effects_for_non_primitive_elements() {
        use crate::jir::types::{
            AdtKind, HeapAllocator, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
            StructCandidate, StructMeta, TypeDescriptor,
        };
        use mires_object::index_vec::IndexVec;
        let make_ty = |id: TypeId, kind: TypeKind| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(id),
        };
        let elem_u32 = TypeId(20);
        let elem_spy = TypeId(21);
        let vec_u32 = TypeId(22);
        let vec_spy = TypeId(23);
        let slice_u32 = TypeId(24);
        let slice_spy = TypeId(25);
        let ref_slice_u32 = TypeId(26);
        let ref_slice_spy = TypeId(27);
        let vec_meta = StructMeta {
            candidate: StructCandidate::Vec(HeapAllocator::Global),
            ..StructMeta::default()
        };

        let run = |op: StandardOperation, arg_ty: TypeId, ret_ty: TypeId| {
            let mut prog = Prog::new();
            prog.interns.types.insert(make_ty(
                elem_u32,
                TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
            ));
            prog.interns.types.insert(make_ty(
                elem_spy,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 60,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
            ));
            prog.interns.types.insert(make_ty(
                vec_u32,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 61,
                    },
                    args: vec![elem_u32],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: vec_meta,
                    },
                },
            ));
            prog.interns.types.insert(make_ty(
                vec_spy,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 62,
                    },
                    args: vec![elem_spy],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: vec_meta,
                    },
                },
            ));
            prog.interns
                .types
                .insert(make_ty(slice_u32, TypeKind::Slice(elem_u32)));
            prog.interns
                .types
                .insert(make_ty(slice_spy, TypeKind::Slice(elem_spy)));
            prog.interns.types.insert(make_ty(
                ref_slice_u32,
                TypeKind::Reference {
                    pointee: slice_u32,
                    mutable: false,
                },
            ));
            prog.interns.types.insert(make_ty(
                ref_slice_spy,
                TypeKind::Reference {
                    pointee: slice_spy,
                    mutable: false,
                },
            ));

            // Callee performs an observable host effect (simulating user `Clone::clone`).
            let callee_name = prog.intern("to_vec_impl");
            let mut callee_b = FuncBuilder::new(
                id(2),
                Signature {
                    arguments: vec![arg_ty],
                    result: ret_ty,
                    abi: AbiSignature::default(),
                },
            );
            let _c_arg = callee_b.param(arg_ty, O);
            callee_b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id(3),
                        link_name: callee_name,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Block(crate::jir::interns::BytesId(
                        0,
                    ))),
                },
                O,
            );
            let c_ret = callee_b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                ret_ty,
                O,
            );
            callee_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_ret)));
            prog.add("to_vec_impl", callee_b.finish());

            let mut caller_b = FuncBuilder::new(
                id(1),
                Signature {
                    arguments: vec![arg_ty],
                    result: ret_ty,
                    abi: AbiSignature::default(),
                },
            );
            let p0 = caller_b.param(arg_ty, O);
            let res = caller_b.op(
                FuncBuilder::ENTRY,
                call(callee_name, CallSemantic::Standard(op), vec![p0]),
                ret_ty,
                O,
            );
            caller_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            prog.add("caller", caller_b.finish());

            let summaries = prog.compute();
            summaries
                .get(&JsName::new("caller".to_owned()))
                .expect("caller summarized")
                .as_summary()
        };

        let prim = run(StandardOperation::SliceToVec, ref_slice_u32, vec_u32);
        assert_eq!(prim.purity, Purity::Read);
        assert!(!prim.may_unwind);

        let user = run(StandardOperation::SliceToVec, ref_slice_spy, vec_spy);
        assert_eq!(user.purity, Purity::Effect);
        assert!(user.may_unwind);
    }

    #[test]
    fn registry_drop_marks_may_unwind_when_element_needs_drop() {
        use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};
        let make_ty = |id: TypeId, kind: TypeKind, needs_drop: bool| {
            let mut layout = LayoutFacts::sized(4, std::num::NonZeroU64::MIN);
            if needs_drop {
                layout.drop = mires_object::jir::types::DropKind::Structural;
            }
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js: JsFacts::plain(id),
            }
        };
        let elem_plain = TypeId(10);
        let elem_drop = TypeId(11);
        let vec_plain = TypeId(12);
        let vec_drop = TypeId(13);
        let ref_plain = TypeId(14);
        let ref_drop = TypeId(15);

        let run = |ref_ty: TypeId| {
            let mut prog = Prog::new();
            prog.interns.types.insert(make_ty(
                elem_plain,
                TypeKind::Integer {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                false,
            ));
            prog.interns.types.insert(make_ty(
                elem_drop,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 50,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                true,
            ));
            prog.interns.types.insert(make_ty(
                vec_plain,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 51,
                    },
                    args: vec![elem_plain],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                true,
            ));
            prog.interns.types.insert(make_ty(
                vec_drop,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 51,
                    },
                    args: vec![elem_drop],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                true,
            ));
            prog.interns.types.insert(make_ty(
                ref_plain,
                TypeKind::Reference {
                    pointee: vec_plain,
                    mutable: true,
                },
                false,
            ));
            prog.interns.types.insert(make_ty(
                ref_drop,
                TypeKind::Reference {
                    pointee: vec_drop,
                    mutable: true,
                },
                false,
            ));
            let mut b = FuncBuilder::new(
                id(1),
                Signature {
                    arguments: vec![ref_ty],
                    result: TY,
                    abi: AbiSignature::default(),
                },
            );
            let p = b.param(ref_ty, O);
            b.effect(
                FuncBuilder::ENTRY,
                call(
                    StrId(0),
                    CallSemantic::Standard(StandardOperation::VecDrop),
                    vec![p],
                ),
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.add("f", b.finish());
            let summaries = prog.compute();
            summaries
                .get(&JsName::new("f".to_owned()))
                .expect("summarized")
                .as_summary()
                .may_unwind
        };

        assert!(!run(ref_plain), "Vec<i32> drop cannot unwind");
        assert!(run(ref_drop), "Vec<DropGuard> drop may unwind");
    }

    #[test]
    fn indirect_call_with_unclosed_fn_ptrs_marks_may_unwind() {
        use crate::jir::interns::SigId;
        use crate::jir::semantic::{CastKind, DirectItemRef};
        use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};
        let fn_def_ty = TypeId(20);
        let fn_ptr_ty = TypeId(21);
        let make_ty = |id: TypeId, kind: TypeKind| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(id),
        };
        let mut prog = Prog::new();
        let target_name = prog.intern("pure_fn");
        prog.interns
            .types
            .insert(make_ty(TY, TypeKind::Tuple(Vec::new())));
        prog.interns.types.insert(make_ty(
            fn_def_ty,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: id(2),
                    link_name: target_name,
                }),
            },
        ));
        prog.interns
            .types
            .insert(make_ty(fn_ptr_ty, TypeKind::FnPtr { sig: SigId(0) }));

        let mut pure = FuncBuilder::new(id(2), sig(0));
        pure.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("pure_fn", pure.finish());

        // Caller takes an external `fn()` parameter and also reifies `pure_fn` so
        // `fn_pointer_targets` is non-empty, yet external fn pointers can still arrive.
        let mut caller = FuncBuilder::new(
            id(1),
            Signature {
                arguments: vec![fn_ptr_ty],
                result: TY,
                abi: AbiSignature::default(),
            },
        );
        let fp = caller.param(fn_ptr_ty, O);
        let c_def = caller.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            fn_def_ty,
            O,
        );
        let _reified = caller.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: c_def,
                from: fn_def_ty,
                to: fn_ptr_ty,
            },
            fn_ptr_ty,
            O,
        );
        caller.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fp,
                    signature: fn_ptr_ty,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        caller.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("caller", caller.finish());

        let summaries = prog.compute();
        let caller_summary = summaries
            .get(&JsName::new("caller".to_owned()))
            .expect("summarized")
            .as_summary();
        assert!(caller_summary.may_unwind);
    }

    #[test]
    fn static_fn_ptr_marks_indirect_call_may_unwind() {
        let fn_def_ty = TypeId(40);
        let fn_ptr_ty = TypeId(41);
        let mut prog = Prog::new();
        let target_name = prog.intern("pure_fn");
        let static_name = prog.intern("HOOK_FN");
        let make_ty = |id, kind| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(id),
        };
        prog.interns
            .types
            .insert(make_ty(TY, TypeKind::Tuple(Vec::new())));
        prog.interns.types.insert(make_ty(
            fn_def_ty,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: id(2),
                    link_name: target_name,
                }),
            },
        ));
        prog.interns
            .types
            .insert(make_ty(fn_ptr_ty, TypeKind::FnPtr { sig: SigId(0) }));

        let mut pure = FuncBuilder::new(id(2), sig(0));
        pure.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("pure_fn", pure.finish());

        // Even with a benign ReifyFnPointer closing `fn_ptr_ty`, reading a static containing a
        // fn pointer leaves indirect calls unclosed (`may_unwind = true`).
        let mut caller = FuncBuilder::new(id(1), sig(0));
        let c_def = caller.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            fn_def_ty,
            O,
        );
        let _reified = caller.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: c_def,
                from: fn_def_ty,
                to: fn_ptr_ty,
            },
            fn_ptr_ty,
            O,
        );
        let from_static = caller.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    link_name: static_name,
                }),
                offset: 0,
            }),
            fn_ptr_ty,
            O,
        );
        caller.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: from_static,
                    signature: fn_ptr_ty,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        caller.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("caller", caller.finish());

        let summaries = prog.compute();
        assert!(
            summaries
                .get(&JsName::new("caller".to_owned()))
                .expect("summarized")
                .as_summary()
                .may_unwind
        );
    }

    #[test]
    fn fn_ptr_cast_and_composite_transmute_mark_indirect_call_may_unwind() {
        let fn_def_ty = TypeId(40);
        let fn_ptr_a = TypeId(41);
        let fn_ptr_b = TypeId(42);
        let opt_fn_ty = TypeId(43);
        let make_ty = |id, kind| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(id),
        };
        let check_cast = |from_ty: TypeId, to_ty: TypeId| {
            let mut prog = Prog::new();
            let target_name = prog.intern("pure_fn");
            prog.interns
                .types
                .insert(make_ty(TY, TypeKind::Tuple(Vec::new())));
            prog.interns.types.insert(make_ty(
                fn_def_ty,
                TypeKind::FnDef {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 2,
                    },
                    sig: SigId(0),
                    instance: Some(DirectItemRef {
                        item: id(2),
                        link_name: target_name,
                    }),
                },
            ));
            prog.interns
                .types
                .insert(make_ty(fn_ptr_a, TypeKind::FnPtr { sig: SigId(0) }));
            prog.interns
                .types
                .insert(make_ty(fn_ptr_b, TypeKind::FnPtr { sig: SigId(1) }));
            prog.interns
                .types
                .insert(make_ty(opt_fn_ty, TypeKind::Tuple(vec![fn_ptr_b])));

            let mut pure = FuncBuilder::new(id(2), sig(0));
            pure.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.add("pure_fn", pure.finish());

            let mut caller = FuncBuilder::new(id(1), sig(0));
            let c_def = caller.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                fn_def_ty,
                O,
            );
            let reified = caller.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: c_def,
                    from: fn_def_ty,
                    to: fn_ptr_a,
                },
                fn_ptr_a,
                O,
            );
            let _casted = caller.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: reified,
                    from: from_ty,
                    to: to_ty,
                },
                to_ty,
                O,
            );
            caller.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: reified,
                        signature: fn_ptr_a,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            caller.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.add("caller", caller.finish());
            prog.compute()
                .get(&JsName::new("caller".to_owned()))
                .expect("summarized")
                .as_summary()
                .may_unwind
        };

        assert!(
            check_cast(fn_ptr_a, fn_ptr_b),
            "FnPtr->FnPtr cast must mark indirect calls unclosed"
        );
        assert!(
            check_cast(fn_ptr_a, opt_fn_ty),
            "Transmute to composite containing FnPtr must mark indirect calls unclosed"
        );
    }

    #[test]
    fn custom_allocator_marks_registry_vec_drop_may_unwind() {
        let vec_plain = TypeId(30);
        let ref_plain = TypeId(31);
        let mut prog = Prog::new();
        let make_ty = |id, kind| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(id),
        };
        prog.interns
            .types
            .insert(make_ty(TY, TypeKind::Tuple(Vec::new())));
        prog.interns.types.insert(make_ty(
            vec_plain,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                args: vec![TY],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
        ));
        prog.interns.types.insert(make_ty(
            ref_plain,
            TypeKind::Reference {
                pointee: vec_plain,
                mutable: true,
            },
        ));
        let mut b = FuncBuilder::new(
            id(1),
            Signature {
                arguments: vec![ref_plain],
                result: TY,
                abi: AbiSignature::default(),
            },
        );
        let p = b.param(ref_plain, O);
        b.effect(
            FuncBuilder::ENTRY,
            call(
                StrId(0),
                CallSemantic::Standard(StandardOperation::VecDrop),
                vec![p],
            ),
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("f", b.finish());

        let default_summaries = prog.compute();
        assert!(
            !default_summaries
                .get(&JsName::new("f".to_owned()))
                .expect("summarized")
                .as_summary()
                .may_unwind
        );

        let interns: BTreeMap<JsName, &Interns> = prog
            .funcs
            .keys()
            .map(|name| (name.clone(), &prog.interns))
            .collect();
        let graph = crate::analysis::callgraph::build(&prog.funcs, &interns);
        let custom_summaries = compute_with_allocator(&prog.funcs, &interns, &graph, true);
        assert!(
            custom_summaries
                .get(&JsName::new("f".to_owned()))
                .expect("summarized")
                .as_summary()
                .may_unwind
        );
    }

    #[test]
    fn native_map_capacity_effects_agree_with_invoke_pruning() {
        use crate::jir::repr::{NativeMapAction, NativeMapMeta, NativeMapOp, NativeMapStorage};
        use crate::opt::prune_invoke::{classify_op_throw, DirectThrowReason, OpThrow};

        let mut prog = Prog::new();
        for (name, checks_hash_capacity) in [("new", true), ("reserve", true), ("safe", false)] {
            let mut b = FuncBuilder::new(id(1), sig(2));
            let map = b.param(TY, O);
            let cap = b.param(TY, O);
            let meta = NativeMapMeta {
                map_ty: TY,
                key_ty: TY,
                storage: NativeMapStorage::JsSet,
                checks_hash_capacity,
            };
            let result = if name == "reserve" {
                let action = NativeMapAction::Reserve {
                    map,
                    additional: cap,
                };
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::NativeMap(Box::new(NativeMapOp { meta, action })),
                    O,
                );
                None
            } else {
                let action = NativeMapAction::WithCapacity { cap };
                Some(b.op(
                    FuncBuilder::ENTRY,
                    OpKind::NativeMap(Box::new(NativeMapOp { meta, action })),
                    TY,
                    O,
                ))
            };
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(result));
            prog.add(name, b.finish());
        }
        let interns = prog
            .funcs
            .keys()
            .map(|name| (name.clone(), &prog.interns))
            .collect();
        let graph = prog.graph();
        for has_unwinding_panic in [true, false] {
            let summaries = compute_with_options(
                &prog.funcs,
                &interns,
                &graph,
                EffectsOptions {
                    has_custom_allocator: false,
                    has_unwinding_panic,
                },
            );
            for (name, func) in &prog.funcs {
                let checked = name.as_str() != "safe";
                let summary = summaries.get(name).unwrap().as_summary();
                assert_eq!(summary.may_unwind, checked && has_unwinding_panic);
                assert_eq!(summary.may_abort, checked && !has_unwinding_panic);
                let func = func.as_ref().unwrap();
                let op = &func.blocks[FuncBuilder::ENTRY].plain_ops[0];
                let throw = classify_op_throw(func, op, &prog.interns, || has_unwinding_panic);
                assert_eq!(
                    throw,
                    if summary.may_unwind {
                        OpThrow::DirectThrow(DirectThrowReason::CapacityOverflow)
                    } else {
                        OpThrow::CannotThrow
                    }
                );
            }
        }
    }

    #[test]
    fn assert_may_unwind_respects_has_unwinding_panic_option() {
        let mut prog = Prog::new();
        let mut b = FuncBuilder::new(id(1), sig(1));
        let cond = b.param(TY, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Assert {
                cond,
                expected: true,
                msg: mires_object::jir::semantic::AssertMessage::OverflowNeg(cond),
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("checked", b.finish());

        let interns: BTreeMap<JsName, &Interns> = prog
            .funcs
            .keys()
            .map(|name| (name.clone(), &prog.interns))
            .collect();
        let graph = crate::analysis::callgraph::build(&prog.funcs, &interns);

        let unwind_summaries = compute_with_options(
            &prog.funcs,
            &interns,
            &graph,
            EffectsOptions {
                has_custom_allocator: false,
                has_unwinding_panic: true,
            },
        );
        let unwind_s = Prog::summary(&unwind_summaries, "checked").expect("summarized");
        assert_eq!(unwind_s.purity, Purity::Const);
        assert!(unwind_s.may_unwind);
        assert!(!unwind_s.is_deletable_when_unused());

        let abort_summaries = compute_with_options(
            &prog.funcs,
            &interns,
            &graph,
            EffectsOptions {
                has_custom_allocator: false,
                has_unwinding_panic: false,
            },
        );
        let abort_s = Prog::summary(&abort_summaries, "checked").expect("summarized");
        assert_eq!(abort_s.purity, Purity::Const);
        assert!(!abort_s.may_unwind);
        assert!(abort_s.may_abort);
        assert!(
            !abort_s.is_deletable_when_unused(),
            "aborting Assert must not be deleted by summary-driven pure-call DCE"
        );
    }

    #[test]
    fn pure_scalar_intrinsics_are_const_and_non_unwinding_while_impure_stay_opaque() {
        let pure_names = [
            "ctlz",
            "ctlz_nonzero",
            "cttz",
            "cttz_nonzero",
            "ctpop",
            "bswap",
            "bitreverse",
            "rotate_left",
            "rotate_right",
            "wrapping_add",
            "wrapping_sub",
            "wrapping_mul",
            "saturating_add",
            "saturating_sub",
            "integer_min",
            "integer_max",
            "unchecked_add",
            "unchecked_sub",
            "unchecked_mul",
            "unchecked_shl",
            "unchecked_shr",
            "add_with_overflow",
            "sub_with_overflow",
            "mul_with_overflow",
            "minimumf32",
            "maximumf64",
            "fabsf64",
            "copysignf32",
            "sqrtf64",
            "floorf64",
            "ceilf32",
            "truncf64",
            "roundf64",
            "round_ties_even_f64",
            "sinf64",
            "cosf64",
            "expf64",
            "exp2f64",
            "logf64",
            "log2f64",
            "log10f64",
            "powf64",
            "powif64",
            "fmaf64",
            "float_to_int_unchecked",
            "select_unpredictable",
            "likely",
            "unlikely",
            "assume",
            "black_box",
        ];
        for (idx, name) in pure_names.iter().enumerate() {
            let mut prog = Prog::new();
            let sym = prog.intern(name);
            let mut b = FuncBuilder::new(id(idx as u64 + 1), sig(1));
            let arg = b.param(TY, O);
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: sym,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![arg],
                    track_caller: CallerLocation::None,
                },
                TY,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            prog.add("f", b.finish());
            let summaries = prog.compute();
            let s = Prog::summary(&summaries, "f")
                .unwrap_or_else(|| panic!("pure intrinsic `{name}` must not be top"));
            assert_eq!(s.purity, Purity::Const, "intrinsic `{name}`");
            assert!(!s.may_unwind, "intrinsic `{name}`");
            assert!(!s.may_abort, "intrinsic `{name}`");
        }

        let opaque_names = [
            "copy_nonoverlapping",
            "write_via_move",
            "read_via_copy",
            "catch_unwind",
            "unchecked_div",
            "unchecked_rem",
            "exact_div",
            "unreachable",
            "minnumf64",
            "carrying_mul_add",
        ];
        for (idx, name) in opaque_names.iter().enumerate() {
            let mut prog = Prog::new();
            let sym = prog.intern(name);
            let mut b = FuncBuilder::new(id(idx as u64 + 100), sig(1));
            let arg = b.param(TY, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: sym,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![arg],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.add("f", b.finish());
            let summaries = prog.compute();
            assert!(
                summaries
                    .get(&JsName::new("f".to_owned()))
                    .is_some_and(|state| state.is_top()),
                "non-pure/unsupported intrinsic `{name}` must remain opaque top"
            );
        }
    }

    // -- components and the fixpoint ----------------------------------------------------------

    #[test]
    fn mutual_recursion_converges_below_top() {
        let mut prog = Prog::new();
        let f = prog.intern("f");
        let g = prog.intern("g");
        prog.add("f", calls(id(1), g));
        prog.add("g", calls(id(2), f));
        let summaries = prog.compute();
        for name in ["f", "g"] {
            let summary = Prog::summary(&summaries, name).expect("summarized, not top");
            assert_eq!(summary.purity, Purity::Const);
            assert!(!summary.may_unwind);
        }
        assert!(prog.graph().recursive(&JsName::new("f".to_owned())));
    }

    #[test]
    fn effects_reach_the_whole_component_when_flow_matches_the_sweep() {
        // f0 writes through its param and calls f9; f_k calls f_{k-1}: info at low names flows
        // to high names within one sweep. All ten members must be Effect, none top.
        let mut prog = Prog::new();
        let names: Vec<StrId> = (0..10u64).map(|n| prog.intern(&format!("f{n}"))).collect();
        for n in 1..10u64 {
            prog.add(&format!("f{n}"), calls(id(n), names[(n - 1) as usize]));
        }
        let mut b = FuncBuilder::new(id(0), sig(1));
        let p = b.param(TY, O);
        let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr: p, v: c }, O);
        b.effect(
            FuncBuilder::ENTRY,
            call(names[9], CallSemantic::Ordinary, vec![p]),
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("f0", b.finish());
        let summaries = prog.compute();
        for n in 0..10u64 {
            let summary = Prog::summary(&summaries, &format!("f{n}")).expect("converged below top");
            assert_eq!(summary.purity, Purity::Effect, "member {n}");
        }
    }

    #[test]
    fn a_component_needing_more_rounds_than_the_cap_goes_to_top() {
        // The effect source sits at the HIGHEST id and every call points upward, so each sweep
        // in ItemId order moves the fact only one member: a 12-cycle cannot settle within
        // SCC_ROUNDS and every member must go to top rather than keep a half-propagated claim.
        let members = 12u64;
        let mut prog = Prog::new();
        let names: Vec<StrId> = (0..members)
            .map(|n| prog.intern(&format!("f{n:02}")))
            .collect();
        for n in 0..members - 1 {
            prog.add(&format!("f{n:02}"), calls(id(n), names[(n + 1) as usize]));
        }
        let mut b = FuncBuilder::new(id(members - 1), sig(1));
        let p = b.param(TY, O);
        let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr: p, v: c }, O);
        b.effect(
            FuncBuilder::ENTRY,
            call(names[0], CallSemantic::Ordinary, vec![p]),
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add(&format!("f{:02}", members - 1), b.finish());
        let summaries = prog.compute();
        for n in 0..members {
            let name = JsName::new(format!("f{n:02}"));
            assert!(
                summaries.usable(&name).is_none(),
                "member {n} is top after the round cap"
            );
            assert!(summaries.get(&name).is_some_and(|s| s.is_top()));
        }
    }

    #[test]
    fn computation_is_deterministic() {
        let mut prog = Prog::new();
        let w = prog.intern("w");
        let f = prog.intern("f");
        let r1 = prog.intern("r1");
        let r2 = prog.intern("r2");
        prog.add("w", writes_param(id(0)));
        prog.add("i", identity(id(1)));
        prog.add("f", calls(id(2), w));
        prog.add("g", calls(id(3), f));
        prog.add("r1", calls(id(4), r2));
        prog.add("r2", calls(id(5), r1));
        assert_eq!(prog.compute().dump(), prog.compute().dump());
        assert!(!prog.compute().dump().is_empty());
    }

    #[test]
    fn str_byte_at_and_slice_unchecked_are_read_only_and_non_unwinding() {
        for op in [
            StandardOperation::StrByteAt,
            StandardOperation::StrSliceUnchecked,
        ] {
            let mut prog = Prog::new();
            let callee = prog.intern("mires_str_helper");
            let mut b = FuncBuilder::new(id(1), sig(1));
            let p = b.param(TY, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                call(callee, CallSemantic::Standard(op), vec![p]),
                TY,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            prog.add("caller", b.finish());

            let interns: BTreeMap<JsName, &Interns> = prog
                .funcs
                .keys()
                .map(|name| (name.clone(), &prog.interns))
                .collect();
            let graph = prog.graph();
            for custom_alloc in [false, true] {
                let summaries = compute_with_allocator(&prog.funcs, &interns, &graph, custom_alloc);
                let summary = Prog::summary(&summaries, "caller")
                    .expect("str byte/slice helper must summarize");
                assert_eq!(
                    summary,
                    Summary {
                        purity: Purity::Read,
                        may_unwind: false,
                        may_abort: false,
                    },
                    "op={op:?} custom_alloc={custom_alloc}"
                );
            }
        }
    }

    #[test]
    fn native_rc_new_get_mut_unchecked_and_from_raw_summaries() {
        use mires_jir_ssa::repr::{NativeRcMeta, NativeRcPointeeShape, NativeRcTier};

        let mk_fn = |item_n: u64,
                     tier: NativeRcTier,
                     pointee: NativeRcPointeeShape,
                     action_fn: fn(ValueId) -> NativeRcAction| {
            let mut b = FuncBuilder::new(id(item_n), sig(1));
            let p = b.param(TY, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta: NativeRcMeta {
                        handle_ty: Some(TY),
                        pointee_ty: TY,
                        tier,
                        pointee,
                        drop_is_noop: true,
                        ephemeral_weak: false,
                    },
                    action: action_fn(p),
                })),
                TY,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        let plain = NativeRcTier::Counted {
            count_observed: true,
            needs_raw_map: false,
        };
        let raw_map = NativeRcTier::Counted {
            count_observed: true,
            needs_raw_map: true,
        };
        let intrusive = NativeRcTier::Intrusive {
            count_observed: true,
            needs_raw_map: false,
        };

        let mut prog = Prog::new();
        prog.add(
            "new_plain",
            mk_fn(1, plain, NativeRcPointeeShape::Sized, |v| {
                NativeRcAction::New { val: v }
            }),
        );
        prog.add(
            "new_raw_map",
            mk_fn(2, raw_map, NativeRcPointeeShape::Sized, |v| {
                NativeRcAction::New { val: v }
            }),
        );
        prog.add(
            "new_intrusive",
            mk_fn(3, intrusive, NativeRcPointeeShape::Sized, |v| {
                NativeRcAction::New { val: v }
            }),
        );
        prog.add(
            "gmu_sized",
            mk_fn(4, plain, NativeRcPointeeShape::Sized, |v| {
                NativeRcAction::GetMutUnchecked { recv: v }
            }),
        );
        prog.add(
            "gmu_str",
            mk_fn(5, plain, NativeRcPointeeShape::Str, |v| {
                NativeRcAction::GetMutUnchecked { recv: v }
            }),
        );
        prog.add(
            "from_raw",
            mk_fn(6, raw_map, NativeRcPointeeShape::Sized, |v| {
                NativeRcAction::FromRaw { ptr: v }
            }),
        );
        prog.add(
            "weak_from_raw",
            mk_fn(7, raw_map, NativeRcPointeeShape::Sized, |v| {
                NativeRcAction::WeakFromRaw { ptr: v }
            }),
        );

        let summaries = prog.compute();
        assert_eq!(
            Prog::summary(&summaries, "new_plain"),
            Some(Summary {
                purity: Purity::Const,
                may_unwind: false,
                may_abort: false,
            })
        );
        assert_eq!(
            Prog::summary(&summaries, "new_raw_map"),
            Some(Summary {
                purity: Purity::Effect,
                may_unwind: false,
                may_abort: false,
            })
        );
        assert_eq!(
            Prog::summary(&summaries, "new_intrusive"),
            Some(Summary {
                purity: Purity::Effect,
                may_unwind: false,
                may_abort: false,
            })
        );
        assert_eq!(
            Prog::summary(&summaries, "gmu_sized"),
            Some(Summary {
                purity: Purity::Read,
                may_unwind: false,
                may_abort: false,
            })
        );
        assert_eq!(
            Prog::summary(&summaries, "gmu_str"),
            Some(Summary {
                purity: Purity::Effect,
                may_unwind: false,
                may_abort: false,
            })
        );
        for name in ["from_raw", "weak_from_raw"] {
            assert_eq!(
                Prog::summary(&summaries, name),
                Some(Summary {
                    purity: Purity::Read,
                    may_unwind: false,
                    may_abort: true,
                }),
                "{name} must record may_abort=true"
            );
        }
    }

    #[test]
    fn format_args_to_string_requires_fmt_kernel_carrier_for_purity() {
        let mut prog = Prog::new();
        let sym = prog.intern("alloc_fmt_format");

        // Non-FmtKernel `FormatArgsToString` can invoke arbitrary user Display/Debug formatters
        // (mutable Cell/RefCell or panics) and MUST be opaque (`Effect`, `may_unwind = true`).
        let mut b_plain = FuncBuilder::new(id(1), sig(1));
        let arg_plain = b_plain.param(TY, O);
        let res_plain = b_plain.op(
            FuncBuilder::ENTRY,
            call(
                sym,
                CallSemantic::Standard(StandardOperation::FormatArgsToString),
                vec![arg_plain],
            ),
            TY,
            O,
        );
        b_plain.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res_plain)));
        prog.add("plain_fmt", b_plain.finish());

        // Committed `Carrier::FmtKernel` `FormatArgsToString` lowers to infallible JS concat.
        let mut b_kernel = FuncBuilder::new(id(2), sig(1));
        let arg_kernel = b_kernel.param(TY, O);
        let res_kernel = b_kernel.op(
            FuncBuilder::ENTRY,
            call(
                sym,
                CallSemantic::Standard(StandardOperation::FormatArgsToString),
                vec![arg_kernel],
            ),
            TY,
            O,
        );
        b_kernel.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res_kernel)));
        let mut f_kernel = b_kernel.finish();
        f_kernel.values[arg_kernel].carrier = crate::jir::repr::Carrier::FmtKernel;
        prog.add("kernel_fmt", f_kernel);

        let summaries = prog.compute();
        assert_eq!(
            summaries
                .get(&JsName::new("plain_fmt".to_owned()))
                .expect("summarized")
                .as_summary(),
            Summary::top(),
            "non-FmtKernel FormatArgsToString must be opaque"
        );
        assert_eq!(
            Prog::summary(&summaries, "kernel_fmt").expect("usable"),
            Summary {
                purity: Purity::Read,
                may_unwind: false,
                may_abort: false,
            }
        );
    }

    #[test]
    fn set_discriminant_and_set_field_distinguish_local_from_escaping_storage() {
        // 1. `*r = Variant` via `BorrowView { root: Value(r), path: [Deref] }` + `Deref` + `SetDiscriminant`.
        let mut b_disc = FuncBuilder::new(id(1), sig(1));
        let r = b_disc.param(TY, O);
        let view = b_disc.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(r),
                path: vec![Proj::Deref],
                mutable: true,
            },
            TY,
            O,
        );
        let base = b_disc.op(FuncBuilder::ENTRY, OpKind::Deref(view), TY, O);
        b_disc.effect(
            FuncBuilder::ENTRY,
            OpKind::SetDiscriminant { base, variant: 1 },
            O,
        );
        b_disc.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // 2. `(*r).f = v` via `Deref(r)` + `SetField`.
        let mut b_field = FuncBuilder::new(id(2), sig(2));
        let r2 = b_field.param(TY, O);
        let v2 = b_field.param(TY, O);
        let base2 = b_field.op(FuncBuilder::ENTRY, OpKind::Deref(r2), TY, O);
        b_field.effect(
            FuncBuilder::ENTRY,
            OpKind::SetField {
                base: base2,
                variant: None,
                field: 0,
                v: v2,
            },
            O,
        );
        b_field.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // 3. Pure local aggregate assembly (`Aggregate` + `SetField` + `SetDiscriminant`).
        let mut b_local = FuncBuilder::new(id(3), sig(1));
        let p3 = b_local.param(TY, O);
        let c3 = b_local.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        let agg = b_local.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: TY,
                variant: 0,
                active_field: None,
                fields: vec![c3],
            },
            TY,
            O,
        );
        b_local.effect(
            FuncBuilder::ENTRY,
            OpKind::SetField {
                base: agg,
                variant: None,
                field: 0,
                v: p3,
            },
            O,
        );
        b_local.effect(
            FuncBuilder::ENTRY,
            OpKind::SetDiscriminant {
                base: agg,
                variant: 1,
            },
            O,
        );
        b_local.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg)));

        let mut prog = Prog::new();
        prog.add("mut_enum_ref", b_disc.finish());
        prog.add("mut_struct_ref", b_field.finish());
        prog.add("local_assembly", b_local.finish());
        let summaries = prog.compute();
        assert_eq!(
            Prog::summary(&summaries, "mut_enum_ref")
                .expect("summarized")
                .purity,
            Purity::Effect
        );
        assert_eq!(
            Prog::summary(&summaries, "mut_struct_ref")
                .expect("summarized")
                .purity,
            Purity::Effect
        );
        assert_eq!(
            Prog::summary(&summaries, "local_assembly")
                .expect("summarized")
                .purity,
            Purity::Const
        );
    }

    #[test]
    fn btreemap_drop_checks_key_value_and_allocator_for_unwind() {
        let make_ty = |id: TypeId, kind: TypeKind, needs_drop: bool| {
            let mut layout = LayoutFacts::sized(4, std::num::NonZeroU64::MIN);
            if needs_drop {
                layout.drop = mires_object::jir::types::DropKind::Structural;
            }
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js: JsFacts::plain(id),
            }
        };
        let plain = TypeId(20);
        let drop_ty = TypeId(21);
        let map_ty = TypeId(22);
        let ref_ty = TypeId(23);

        let run = |op: StandardOperation, args: Vec<TypeId>, custom_alloc: bool| {
            let mut prog = Prog::new();
            prog.interns.types.insert(make_ty(
                plain,
                TypeKind::Integer {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                false,
            ));
            prog.interns.types.insert(make_ty(
                drop_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 60,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                true,
            ));
            let mut meta = mires_object::jir::types::StructMeta::default();
            if custom_alloc {
                meta.candidate = mires_object::jir::types::StructCandidate::BTreeMap(
                    mires_object::jir::types::HeapAllocator::Custom,
                );
            }
            prog.interns.types.insert(make_ty(
                map_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 61,
                    },
                    args,
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta,
                    },
                },
                true,
            ));
            prog.interns.types.insert(make_ty(
                ref_ty,
                TypeKind::Reference {
                    pointee: map_ty,
                    mutable: true,
                },
                false,
            ));
            let mut b = FuncBuilder::new(
                id(1),
                Signature {
                    arguments: vec![ref_ty],
                    result: TY,
                    abi: AbiSignature::default(),
                },
            );
            let p = b.param(ref_ty, O);
            b.effect(
                FuncBuilder::ENTRY,
                call(StrId(0), CallSemantic::Standard(op), vec![p]),
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.add("f", b.finish());
            let summaries = prog.compute();
            summaries
                .get(&JsName::new("f".to_owned()))
                .expect("summarized")
                .as_summary()
                .may_unwind
        };

        for op in [
            StandardOperation::BTreeMapClear,
            StandardOperation::BTreeMapDrop,
            StandardOperation::BTreeMapIntoIterDrop,
        ] {
            assert!(
                !run(op, vec![plain, plain], false),
                "{op:?} on BTreeMap<i32, i32> cannot unwind"
            );
            assert!(
                run(op, vec![drop_ty, plain], false),
                "{op:?} on BTreeMap<DropKey, i32> may unwind"
            );
            assert!(
                run(op, vec![plain, drop_ty], false),
                "{op:?} on BTreeMap<i32, DropVal> may unwind"
            );
            assert!(
                run(op, vec![plain, plain, drop_ty], false),
                "{op:?} with Drop allocator arg may unwind"
            );
            assert!(
                run(op, vec![plain, plain], true),
                "{op:?} with Custom allocator metadata may unwind"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers positive sysroot diverging/read helpers and fail-closed non-sysroot, unknown, mutating, and helper-bearing cases"
    )]
    fn sysroot_diverging_panic_helpers_preserve_read_purity_and_trap_flags() {
        let mut prog = Prog::new();
        let js_abort = prog.intern(ShimHelper::JsAbort.js_name());
        let js_panic_err = prog.intern(ShimHelper::JsPanicError.js_name());
        let cap_overflow = prog.intern(ShimHelper::CapOverflow.js_name());
        let unwind_depth = prog.intern(ShimHelper::JsUnwindDepth.js_name());
        let alloc_err = prog.intern("alloc_error");
        let intr_abort = prog.intern("abort");
        let intr_abort_imm = prog.intern("abort_immediate");
        let host_abort_sec = prog.intern(HostIntrinsic::Abort.section_name());
        let panic_bounds_name = prog.intern("panic_bounds_check");
        let user_write_diverge_name = prog.intern("user_write_diverge");

        // 1. `panic_bounds_check(idx)` calling `RCallee::Runtime { member: "js_abort", sysroot: true }`
        let mut pbc = FuncBuilder::new(id(10), sig(1));
        let p0 = pbc.param(TY, O);
        pbc.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: js_abort,
                    sysroot: true,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        pbc.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("panic_bounds_check", pbc.finish());

        // 2. Read-only comparator indexing param `&[T]` and calling `panic_bounds_check`
        let mut cmp = FuncBuilder::new(id(11), sig(1));
        let cp0 = cmp.param(TY, O);
        let loaded = cmp.op(FuncBuilder::ENTRY, OpKind::Deref(cp0), TY, O);
        cmp.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id(10),
                    link_name: panic_bounds_name,
                },
                args: vec![loaded],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        cmp.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
        prog.add("readonly_cmp_with_bounds_check", cmp.finish());

        // 3. `js_panic_error` (0 args -> Const + may_unwind + may_abort), `_cap_overflow`, `js_unwind_depth`
        let mut pe = FuncBuilder::new(id(12), sig(0));
        pe.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: js_panic_err,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        pe.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("sysroot_panic_err_no_args", pe.finish());

        let mut co = FuncBuilder::new(id(13), sig(0));
        co.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: cap_overflow,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        co.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("sysroot_cap_overflow", co.finish());

        let mut ud = FuncBuilder::new(id(14), sig(0));
        let udr = ud.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: unwind_depth,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TY,
            O,
        );
        ud.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(udr)));
        prog.add("sysroot_unwind_depth", ud.finish());

        // 4. `abort` / `abort_immediate` intrinsics and `HostIntrinsic::Abort`
        let mut ia = FuncBuilder::new(id(15), sig(0));
        ia.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: intr_abort,
                types: vec![],
                args: vec![],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            O,
        );
        ia.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("intrinsic_abort", ia.finish());

        let mut iai = FuncBuilder::new(id(16), sig(0));
        iai.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: intr_abort_imm,
                types: vec![],
                args: vec![],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            O,
        );
        iai.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("intrinsic_abort_immediate", iai.finish());

        let mut ha = FuncBuilder::new(id(17), sig(0));
        ha.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: host_abort_sec,
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 17,
                    },
                    helpers: vec![],
                },
                args: vec![],
            },
            O,
        );
        ha.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("host_intrinsic_abort", ha.finish());

        // 5. FAIL-CLOSED: non-sysroot `RCallee::Runtime { member: "js_abort", sysroot: false }` -> Effect
        let mut ns = FuncBuilder::new(id(18), sig(0));
        ns.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: js_abort,
                    sysroot: false,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        ns.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("non_sysroot_runtime_abort", ns.finish());

        // 6. FAIL-CLOSED: unknown sysroot runtime member (`alloc_error`) -> Effect
        let mut unk = FuncBuilder::new(id(19), sig(0));
        unk.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: alloc_err,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        unk.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("unknown_sysroot_runtime", unk.finish());

        // 7. FAIL-CLOSED: user diverging function that mutates caller memory before panicking -> Effect
        let mut uwd = FuncBuilder::new(id(20), sig(1));
        let up0 = uwd.param(TY, O);
        let zero = uwd.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), TY, O);
        uwd.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: up0, v: zero },
            O,
        );
        uwd.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: js_abort,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        uwd.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("user_write_diverge", uwd.finish());

        let mut call_uwd = FuncBuilder::new(id(21), sig(1));
        let cup0 = call_uwd.param(TY, O);
        call_uwd.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id(20),
                    link_name: user_write_diverge_name,
                },
                args: vec![cup0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        call_uwd.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.add("caller_of_user_write_diverge", call_uwd.finish());

        // 8. FAIL-CLOSED: `HostIntrinsic::Abort` with non-empty `helpers` -> Effect
        let mut ha_helpers = FuncBuilder::new(id(22), sig(0));
        ha_helpers.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: host_abort_sec,
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 22,
                    },
                    helpers: vec![(
                        js_abort,
                        DirectItemRef {
                            item: id(99),
                            link_name: js_abort,
                        },
                    )],
                },
                args: vec![],
            },
            O,
        );
        ha_helpers.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        prog.add("host_abort_with_helpers", ha_helpers.finish());

        let summaries = prog.compute();

        // Positive checks: read-only purity preserved, BOTH `may_unwind` and `may_abort` set!
        let s_pbc = Prog::summary(&summaries, "panic_bounds_check").unwrap();
        assert_eq!(s_pbc.purity, Purity::Read);
        assert!(s_pbc.may_unwind && s_pbc.may_abort);

        let s_cmp = Prog::summary(&summaries, "readonly_cmp_with_bounds_check").unwrap();
        assert_eq!(s_cmp.purity, Purity::Read);
        assert!(s_cmp.may_unwind && s_cmp.may_abort);

        for name in [
            "sysroot_panic_err_no_args",
            "sysroot_cap_overflow",
            "intrinsic_abort",
            "intrinsic_abort_immediate",
            "host_intrinsic_abort",
        ] {
            let s = Prog::summary(&summaries, name).unwrap();
            assert_eq!(s.purity, Purity::Const, "{name} should stay Purity::Const");
            assert!(
                s.may_unwind && s.may_abort,
                "{name} MUST set both may_unwind and may_abort for LICM/DCE/copy-back soundness"
            );
        }

        let s_ud = Prog::summary(&summaries, "sysroot_unwind_depth").unwrap();
        assert_eq!(s_ud.purity, Purity::Read);
        assert!(!s_ud.may_unwind && !s_ud.may_abort);

        // Fail-closed checks: MUST remain Purity::Effect (or SummaryState::Top)!
        for name in [
            "non_sysroot_runtime_abort",
            "unknown_sysroot_runtime",
            "user_write_diverge",
            "caller_of_user_write_diverge",
            "host_abort_with_helpers",
        ] {
            let s = summaries
                .get(&JsName::new(name.to_owned()))
                .expect("summary present")
                .as_summary();
            assert_eq!(
                s.purity,
                Purity::Effect,
                "SOUNDNESS: {name} MUST fail closed to Purity::Effect"
            );
            assert!(s.may_unwind);
        }
    }
}

/// The summary fuzzer: every function of the fixture corpus (`build/**/*.o`, and
/// the sysroots' `libcore` under `MIRES_SSA_FIXTURES=core`) is summarized, revalidated with the
/// independent checker, and run on generated arguments by the JIR-R interpreter -- and every
/// observed behavior must be admitted by the published summary: a `Const`/`Read` function
/// never writes through a pointer argument on return or an admitted throw/assertion,
/// an unclaimed unwind never happens, a
/// `Fresh` return aliases no argument, a `Param(i)` return is argument `i`'s value, and an
/// `Escape::No` parameter never aliases the return value. A construct the interpreter does not
/// model is skipped, not counted.
#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-item effect-analysis fixtures inline"
)]
mod corpus {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};

    use mires_object::object;

    use super::{compute, Purity, Summary};
    use crate::analysis::callgraph;
    use crate::item::JsName;
    use crate::jir::interns::{Interns, StrId};
    use crate::jir::repr::Func;
    use crate::jir::semantic::DirectItemRef;
    use crate::jir::types::{TypeKind, TypeTable};
    use crate::lower::ssa;
    use mires_interp::{Heap, HeapId, Hooks, Location, ReprInterpreter, Trap, Value};

    /// Argument vectors per function and interpreter steps per run: the run itself is cheap,
    /// but summaries are computed per object on top.
    const SETS: usize = 4;
    const STEPS: u64 = 4_000;
    /// How many objects double-compute their summaries to prove determinism.
    const DETERMINISM_OBJECTS: usize = 25;

    #[derive(Default)]
    struct Counts {
        objects: usize,
        summarized: usize,
        fuzzed: usize,
        observations: usize,
        skipped: usize,
        prefix_write_checks: usize,
        prefix_writes: usize,
        validate_failures: Vec<String>,
        violations: Vec<String>,
    }

    #[test]
    fn summaries_admit_every_interpreted_behavior() {
        // A deep body recurses through its merge points on the way up.
        std::thread::Builder::new()
            .stack_size(512 << 20)
            .spawn(run_corpus)
            .expect("spawn")
            .join()
            .expect("fixture thread");
    }

    fn run_corpus() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
        let core =
            crate::env::read_test_var("MIRES_SSA_FIXTURES").is_some_and(|value| value == "core");
        let mut paths = Vec::new();
        walk(&root, &mut paths, core);
        let mut counts = Counts::default();
        let mut seen: BTreeSet<u128> = BTreeSet::new();
        for path in &paths {
            for (label, bytes) in members(path) {
                check_object(&label, &bytes, &mut counts, &mut seen);
            }
        }
        eprintln!(
            "summary fuzzer: {} objects, {} items summarized, {} functions fuzzed, \
             {} observations checked, {} runs skipped, {} validate failures, {} violations",
            counts.objects,
            counts.summarized,
            counts.fuzzed,
            counts.observations,
            counts.skipped,
            counts.validate_failures.len(),
            counts.violations.len(),
        );
        eprintln!(
            "summary prefixes: {} negative write claims checked, {} observed write contradictions; incomplete runs remain skipped",
            counts.prefix_write_checks, counts.prefix_writes,
        );
        for failure in counts.validate_failures.iter().take(10) {
            eprintln!("  VALIDATE  {failure}");
        }
        for violation in counts.violations.iter().take(10) {
            eprintln!("  VIOLATION {violation}");
        }
        ssa::check::require_fixtures(counts.fuzzed, "summary fuzzer");
        if core && counts.fuzzed > 0 {
            assert!(
                counts.fuzzed >= 300,
                "the core corpus fuzzes at least 300 bodies, got {}",
                counts.fuzzed
            );
        }
        assert!(
            counts.validate_failures.is_empty(),
            "{} published summaries failed the independent recompute",
            counts.validate_failures.len()
        );
        assert!(
            counts.violations.is_empty(),
            "{} interpreted behaviors were not admitted by their summary",
            counts.violations.len()
        );
    }

    fn walk(dir: &Path, out: &mut Vec<PathBuf>, core: bool) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        entries.sort();
        for path in entries {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            if path.is_dir() {
                if matches!(
                    name.as_deref(),
                    Some("hostmacro-discover" | "sysroot-cache" | "target")
                ) || (name.as_deref() == Some("sysroots") && !core)
                {
                    continue;
                }
                walk(&path, out, core);
            } else if path.extension().is_some_and(|ext| ext == "o")
                || (core
                    && name
                        .as_deref()
                        .is_some_and(|n| n.starts_with("libcore-") && n.ends_with(".rlib")))
            {
                out.push(path);
            }
        }
    }

    fn members(path: &Path) -> Vec<(String, Vec<u8>)> {
        let Ok(bytes) = std::fs::read(path) else {
            return Vec::new();
        };
        if !bytes.starts_with(b"!<arch>\n") {
            return vec![(path.display().to_string(), bytes)];
        }
        let Ok(archive) = ::object::read::archive::ArchiveFile::parse(&*bytes) else {
            return Vec::new();
        };
        archive
            .members()
            .flatten()
            .filter_map(|member| {
                let data = member.data(&*bytes).ok()?;
                Some((
                    format!(
                        "{}({})",
                        path.display(),
                        String::from_utf8_lossy(member.name())
                    ),
                    data.to_vec(),
                ))
            })
            .collect()
    }

    fn check_object(label: &str, bytes: &[u8], counts: &mut Counts, seen: &mut BTreeSet<u128>) {
        if !object::is_object(bytes) {
            return;
        }
        let Ok(Some(object)) = object::read(bytes) else {
            return;
        };
        let interns = object.interns().expect("object interns should decode");
        let table = &interns.types;
        let mut bodies = Vec::new();

        for record in &object.records {
            let item = &record.summary;
            let Ok(Some((body, origins))) = object.decode_verified(item) else {
                continue;
            };
            if !body.is_function() {
                continue;
            }
            bodies.push((item.key.link_name.clone(), body, origins));
        }
        if bodies.is_empty() {
            return;
        }
        counts.objects += 1;

        // The object as one program: summaries over its funcs, calls out of it unresolved.
        let mut funcs: BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        for (name, body, origins) in &bodies {
            let Ok(func) = ssa::build(body, Some(origins), table, interns) else {
                continue;
            };
            funcs.entry(name.clone()).or_insert(Ok(func.into_inner()));
        }
        let callees: BTreeMap<StrId, &Func> = interns
            .strings
            .iter()
            .enumerate()
            .filter_map(|(index, name)| {
                funcs
                    .get(name.as_str())
                    .and_then(|func| func.as_ref().ok())
                    .map(|func| (StrId(index as u32), func))
            })
            .collect();
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let summaries = compute(&funcs, &interns_map, &graph);
        counts.summarized += summaries.len();
        if counts.objects <= DETERMINISM_OBJECTS {
            let again = compute(&funcs, &interns_map, &graph);
            assert_eq!(
                summaries.dump(),
                again.dump(),
                "{label}: two computations disagree"
            );
        }
        for (name, body, _) in &bodies {
            let js_name = name.clone();
            let Some(Ok(func)) = funcs.get(&js_name) else {
                continue;
            };
            let Some(state) = summaries.get(&js_name) else {
                continue;
            };
            let summary = state.as_summary();
            let Some(fn_body) = body.as_fn() else {
                continue;
            };
            if fn_body.signature.abi.spread.is_some() || fn_body.signature.abi.caller_location {
                // The JS parameter positions shift against the Rust arguments; the per-param
                // checks would compare the wrong slots.
                continue;
            }
            let key = crate::jir::summary::semantic_hash(body, interns);
            let key = u128::from(key.lo) ^ (u128::from(key.hi) << 64);
            if !seen.insert(key) {
                continue;
            }
            let Some(sets) = ssa::check::argument_sets(&fn_body.signature.arguments, table) else {
                continue;
            };
            let fuzz_env = FuzzEnv {
                label,
                table,
                interns,
                callees: &callees,
            };
            counts.fuzzed += 1;
            for set in sets.iter().take(SETS) {
                fuzz_one(&fuzz_env, name.as_str(), func, &summary, set, counts);
            }
        }
    }

    struct FuzzEnv<'a> {
        label: &'a str,
        table: &'a TypeTable,
        interns: &'a Interns,
        callees: &'a BTreeMap<StrId, &'a Func>,
    }

    fn fuzz_one(
        env: &FuzzEnv<'_>,
        name: &str,
        func: &Func,
        summary: &Summary,
        set: &[(Value, Option<Value>)],
        counts: &mut Counts,
    ) {
        let FuzzEnv {
            label,
            table,
            interns,
            callees,
        } = *env;
        let hook = |_: &DirectItemRef, _: Vec<Value>| -> Result<Value, Trap> {
            Err(Trap::Hook("callee body unavailable".to_owned()))
        };
        let mut hooks = Hooks::new(&hook);
        hooks.step_limit = STEPS;

        let mut heap = Heap::new();
        let args = materialize(set, &mut heap, table);
        // What each argument lets the callee reach, before the run.
        let mut arg_ids: Vec<BTreeSet<HeapId>> = Vec::new();
        for arg in &args {
            let mut ids = BTreeSet::new();
            collect_ids(arg, &mut ids);
            arg_ids.push(ids);
        }
        let outcome = {
            let mut interpreter =
                ReprInterpreter::new(func, table, interns, &hooks, &mut heap).with_callees(callees);
            interpreter.run(args)
        };
        let mut violate = |what: String| {
            counts
                .violations
                .push(format!("{label} {name}: {what} (summary {summary:?})"));
        };
        let (returned, incomplete) = match outcome {
            Err(Trap::Assert(_) | Trap::Unwind) => {
                counts.observations += 1;
                if !summary.may_unwind {
                    violate("unwound without a may_unwind claim".to_owned());
                }
                (None, false)
            }
            Err(Trap::Unsupported(_) | Trap::Hook(_) | Trap::Steps) => {
                counts.skipped += 1;
                (None, true)
            }
            Err(_) => {
                counts.skipped += 1;
                return;
            }
            Ok(ret) => (Some(ret), false),
        };
        // Writes remain observable to the summary check even if they store the same value
        // or are undone before normal or exceptional completion.
        for (param, ids) in arg_ids.iter().enumerate() {
            let claimed_unwritten = summary.purity <= Purity::Read;
            if !claimed_unwritten || ids.is_empty() {
                continue;
            }
            let written = ids.iter().any(|id| heap.was_written(*id));
            if incomplete {
                counts.prefix_write_checks += 1;
                // A completed prefix can disprove a no-write claim. Absence of a write
                // proves nothing about the unsupported suffix and is not agreement.
                if !written {
                    continue;
                }
                counts.prefix_writes += 1;
            }
            counts.observations += 1;
            if written {
                violate(format!("param {param} pointee was written"));
            }
        }
        let _ = returned;
    }

    fn materialize(
        set: &[(Value, Option<Value>)],
        heap: &mut Heap,
        table: &TypeTable,
    ) -> Vec<Value> {
        set.iter()
            .map(|(value, pointee)| match pointee {
                None => value.clone(),
                Some(pointee) => {
                    let id = heap.alloc(pointee.clone());
                    match pointee {
                        Value::Aggregate { fields, ty, .. }
                            if matches!(
                                table.get(*ty).map(|d| &d.kind),
                                Some(TypeKind::Slice(_))
                            ) =>
                        {
                            Value::Slice {
                                buf: Location::root(id),
                                off: 0,
                                len: fields.len() as u64,
                            }
                        }
                        _ => Value::Ptr(Location::root(id)),
                    }
                }
            })
            .collect()
    }

    fn collect_ids(value: &Value, out: &mut BTreeSet<HeapId>) {
        match value {
            Value::Ptr(location) => {
                out.insert(location.heap);
            }
            Value::Slice { buf, .. } => {
                out.insert(buf.heap);
            }
            Value::Aggregate { fields, .. } => {
                for field in fields {
                    collect_ids(field, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn direct_call_results_are_independent_of_checked_summaries() {
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{
            BlockTarget, FuncBuilder, Op, OpKind, RAssertMessage, RCallee, RTerm,
        };
        use crate::jir::semantic::{
            AbiSignature, CallSemantic, DefinitionId, InlineHint, ItemId, Signature,
        };
        use crate::jir::types::{JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId};

        let ty = TypeId(1);
        let origin = OriginId(0);
        let mut interns = Interns::new();
        interns.types.insert(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(ty),
        });
        let name = interns.intern_str("identity");
        let missing = interns.intern_str("unavailable");
        let signature = |arguments| Signature {
            arguments: vec![ty; arguments],
            result: ty,
            abi: AbiSignature {
                parameters: arguments as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let item = |local_hash| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(item(1), signature(1));
        let arg = b.param(ty, origin);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arg)));
        let callee = b.finish();
        let mut b = FuncBuilder::new(item(2), signature(2));
        b.param(ty, origin);
        let arg = b.param(ty, origin);
        let result = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee.item,
                    link_name: name,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ty,
            origin,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(result)));
        let caller = b.finish();
        caller.verify(&interns.types).unwrap();
        callee.verify(&interns.types).unwrap();
        let _ = (&caller, &callee);

        let pointer_ty = TypeId(2);
        let mut pointer = interns.types.get(ty).unwrap().clone();
        pointer.id = pointer_ty;
        pointer.kind = TypeKind::Reference {
            pointee: ty,
            mutable: true,
        };
        pointer.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        pointer.js.peeled = pointer_ty;
        pointer.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(pointer);
        let mut sig = signature(2);
        sig.arguments[0] = pointer_ty;
        let mut b = FuncBuilder::new(item(3), sig.clone());
        let pointer = b.param(pointer_ty, origin);
        let value = b.param(ty, origin);
        let saved = b.op(FuncBuilder::ENTRY, OpKind::Deref(pointer), ty, origin);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: pointer,
                v: value,
            },
            origin,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(value)));
        let writing_callee = b.finish();
        let mut b = FuncBuilder::new(item(4), sig);
        let pointer = b.param(pointer_ty, origin);
        let value = b.param(ty, origin);
        let result = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: writing_callee.item,
                    link_name: name,
                },
                args: vec![pointer, value],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ty,
            origin,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(result)));
        let caller = b.finish();
        caller.verify(&interns.types).unwrap();
        let set = [
            (Value::Undef, Some(Value::Bool(false))),
            (Value::Bool(true), None),
        ];
        for write in ["none", "store", "same", "restore"] {
            let writes = write != "none";
            for exit in [
                "return",
                "throw",
                "assert",
                "unsupported",
                "hook",
                "steps",
                "unsupported-before-write",
            ] {
                let mut callee = writing_callee.clone();
                let entry = FuncBuilder::ENTRY;
                if !writes {
                    callee.blocks[entry].plain_ops.clear();
                    callee.values.pop();
                }
                if write == "same" {
                    let p0 = callee.params()[0];
                    callee.blocks[entry].plain_ops[1].kind =
                        OpKind::StoreThrough { ptr: p0, v: saved };
                } else if write == "restore" {
                    let p0 = callee.params()[0];
                    callee.blocks[entry].plain_ops.push(Op {
                        result: None,
                        origin,
                        kind: OpKind::StoreThrough { ptr: p0, v: saved },
                    });
                }
                if exit == "throw" {
                    callee.blocks[entry].term = RTerm::Throw(None);
                } else if exit == "assert" {
                    let p1 = callee.params()[1];
                    callee.blocks[entry].plain_ops.push(Op {
                        result: None,
                        origin,
                        kind: OpKind::Assert {
                            cond: p1,
                            expected: false,
                            msg: RAssertMessage::NullPointer,
                            track_caller: CallerLocation::None,
                        },
                    });
                } else if exit == "unsupported" {
                    let p1 = callee.params()[1];
                    callee.blocks[entry].plain_ops.push(Op {
                        result: None,
                        origin,
                        kind: OpKind::SpillWrite {
                            index: crate::jir::repr::SpillSlot::new(1).unwrap(),
                            v: p1,
                        },
                    });
                } else if exit == "unsupported-before-write" {
                    let p1 = callee.params()[1];
                    callee.blocks[entry].plain_ops.insert(
                        0,
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::SpillWrite {
                                index: crate::jir::repr::SpillSlot::new(1).unwrap(),
                                v: p1,
                            },
                        },
                    );
                } else if exit == "hook" {
                    callee.blocks[entry].plain_ops.push(Op {
                        result: None,
                        origin,
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(99),
                                link_name: missing,
                            },
                            args: vec![],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    });
                } else if exit == "steps" {
                    let params = callee.params().to_vec();
                    callee.blocks[entry].term =
                        RTerm::Goto(BlockTarget::new(FuncBuilder::ENTRY, params));
                }
                callee.verify(&interns.types).unwrap();
                let callees = BTreeMap::from([(name, &callee)]);
                let summary = Summary::top();
                let mut pure = summary;
                pure.purity = Purity::Const;
                let mut read = summary;
                read.purity = Purity::Read;
                let mut no_unwind = summary;
                no_unwind.may_unwind = false;
                let observed_write = writes && exit != "unsupported-before-write";
                let incomplete = matches!(
                    exit,
                    "unsupported" | "hook" | "steps" | "unsupported-before-write"
                );
                let fuzz_env = FuzzEnv {
                    label: "direct call control",
                    table: &interns.types,
                    interns: &interns,
                    callees: &callees,
                };
                for (claim, summary, violations) in [
                    ("unknown effects", summary, false),
                    ("pure", pure, observed_write),
                    ("read only", read, observed_write),
                    ("no unwind", no_unwind, matches!(exit, "throw" | "assert")),
                ] {
                    let mut counts = Counts::default();
                    fuzz_one(&fuzz_env, claim, &caller, &summary, &set, &mut counts);
                    assert_eq!(counts.skipped, usize::from(incomplete));
                    let checks_write = matches!(claim, "pure" | "read only");
                    assert_eq!(
                        counts.prefix_write_checks,
                        usize::from(incomplete && checks_write),
                        "prefix checks: {claim}, write={write}, exit={exit}"
                    );
                    assert_eq!(
                        counts.prefix_writes,
                        usize::from(incomplete && checks_write && observed_write),
                        "prefix writes: {claim}, write={write}, exit={exit}"
                    );
                    if incomplete {
                        assert_eq!(
                            counts.observations,
                            usize::from(violations),
                            "prefix observations: {claim}, write={write}, exit={exit}"
                        );
                    }
                    assert_eq!(
                        counts.violations.len(),
                        usize::from(violations),
                        "{claim}: write={write}, exit={exit}"
                    );
                }
            }
        }
    }
}
