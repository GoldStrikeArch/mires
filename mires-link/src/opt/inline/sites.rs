//! Call-site discovery and eligibility filtering inside one caller [`Func`].

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::host_str_region::HostStrTypeMemo;
use crate::fast_hash::LookupMap;
use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    Func, OpKind, Proj, RAssertMessage, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{CallSemantic, StandardOperation};
use crate::jir::types::{TypeId, TypeTable};
use crate::ptr_key::InternsKey;

use super::cost::CostPolicy;
use super::driver::{CallSiteAbi, InternsResolver, SiteLookup};
use super::eligibility::{
    callee_has_call_free_fast_path, callee_has_fast_exit_closure_path, callee_has_host_boundary,
    callee_has_loop, callee_has_only_noop_invokes, callee_invoke_safe, callee_is_closure,
    callee_is_inline_leaf, callee_is_tiny_for_recursive_caller, callee_is_tiny_sole_mutual_helper,
    callee_retargets_collide, callee_takes_closure_param, callee_total_ops, count_direct_sites,
    count_item_refs, directly_calls_self, has_non_baseline_carrier,
    has_origin_sensitive_slice_align_cast, is_const_char_arg, is_core_encode_utf8_const_link_name,
    is_direct_alloc_call, is_host_boundary_op, is_intercepted_native_vec_method_call,
    is_intercepted_native_vec_method_site, is_post_repr_dropping_elem_vec_drop_glue,
    is_protected_core_slice_standard_op, is_ta_vec_resize_receiver, is_u16_utf16_str_op_site,
    location_param_fields, unused_caller_location,
};
use super::remap::{InternsView, MetaRef, TypeTableLen};
use super::{is_pre_repr_protected_map_callee, InlineConfig, InlineDecline, InlineStats, Site};

/// Cached local `host_str_region` booleans for one unchanged function IR.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct HostStrFnFacts {
    pub(super) locally_requires_bytes: Option<bool>,
    pub(super) has_host_win_or_non_bridgeable: Option<bool>,
}

/// Reusable cache for `host_str_region` type-predicate memos and per-function booleans across
/// site collection and dependency-edge scanning.
///
/// `type_memos` is keyed by lifetime-branded `(InternsKey<'m>, TypeTableLen)` so freed `Interns`
/// addresses can never alias and grown tables never reuse stale entries. `fn_cache` stores facts
/// for non-overlaid functions and is invalidated per mutated caller in `commit_caller_result`.
pub(super) struct HostStrSiteCache<'a, 'm> {
    pub(super) type_memos: &'a mut LookupMap<(InternsKey<'m>, TypeTableLen), HostStrTypeMemo>,
    pub(super) seed_fn_cache: Option<&'a LookupMap<JsName, HostStrFnFacts>>,
    pub(super) fn_cache: &'a mut LookupMap<JsName, HostStrFnFacts>,
}

impl<'m> HostStrSiteCache<'_, 'm> {
    fn get_fn_facts(&self, name: &JsName) -> HostStrFnFacts {
        if let Some(&facts) = self.fn_cache.get(name) {
            return facts;
        }
        self.seed_fn_cache
            .and_then(|seed| seed.get(name).copied())
            .unwrap_or_default()
    }

    fn set_requires_bytes(&mut self, name: &JsName, val: bool) {
        let mut facts = self.get_fn_facts(name);
        facts.locally_requires_bytes = Some(val);
        self.fn_cache.insert(name.clone(), facts);
    }

    fn set_has_host_win(&mut self, name: &JsName, val: bool) {
        let mut facts = self.get_fn_facts(name);
        facts.has_host_win_or_non_bridgeable = Some(val);
        self.fn_cache.insert(name.clone(), facts);
    }

    fn with_type_memo<R>(
        &mut self,
        universe_key: Option<InternsKey<'m>>,
        interns: &Interns,
        f: impl FnOnce(&mut HostStrTypeMemo) -> R,
    ) -> R {
        if let Some(uk) = universe_key {
            let key = (uk, TypeTableLen::of(interns));
            let memo = self.type_memos.entry(key).or_default();
            f(memo)
        } else {
            let mut local = HostStrTypeMemo::default();
            f(&mut local)
        }
    }

    pub(super) fn func_locally_requires_bytes(
        &mut self,
        name: &JsName,
        func: &Func,
        interns: &Interns,
        universe_key: Option<InternsKey<'m>>,
        use_fn_cache: bool,
    ) -> bool {
        if use_fn_cache {
            if let Some(cached) = self.get_fn_facts(name).locally_requires_bytes {
                return cached;
            }
        }
        let ans = self.with_type_memo(universe_key, interns, |memo| {
            crate::analysis::host_str_region::func_locally_requires_bytes_with_memo(
                func, interns, memo,
            )
        });
        if use_fn_cache {
            self.set_requires_bytes(name, ans);
        }
        ans
    }

    pub(super) fn func_has_host_win_or_non_bridgeable(
        &mut self,
        name: &JsName,
        func: &Func,
        interns: &Interns,
        universe_key: Option<InternsKey<'m>>,
        use_fn_cache: bool,
    ) -> bool {
        if use_fn_cache {
            if let Some(cached) = self.get_fn_facts(name).has_host_win_or_non_bridgeable {
                return cached;
            }
        }
        let ans = self.with_type_memo(universe_key, interns, |memo| {
            crate::analysis::host_str_region::func_has_host_win_or_non_bridgeable_str_sig_with_memo(
                func, interns, memo,
            )
        });
        if use_fn_cache {
            self.set_has_host_win(name, ans);
        }
        ans
    }

    pub(super) fn is_sig_h2b_bridgeable(
        &mut self,
        sig: &mires_object::jir::semantic::Signature,
        interns: &Interns,
        universe_key: Option<InternsKey<'m>>,
    ) -> bool {
        self.with_type_memo(universe_key, interns, |memo| {
            crate::analysis::host_str_region::is_sig_h2b_bridgeable_with_memo(
                sig,
                &interns.types,
                memo,
            )
        })
    }
}

fn cacheable_universe_key<'m>(
    lookup: SiteLookup<'_, 'm>,
    name: &JsName,
    meta: MetaRef<'_>,
) -> Option<InternsKey<'m>> {
    meta.interns_is_borrowed
        .then(|| lookup.universe_key(name))
        .flatten()
}

/// Read-only site-collection context shared by [`InlineCx`] (serial pre-step) and
/// [`CallerWorker`] (silent re-collection for multi-site sole-caller batching).
pub(super) struct SiteCollector<'a> {
    pub(super) config: &'a InlineConfig<'a>,
    pub(super) policy: CostPolicy,
    pub(super) resolver: InternsResolver<'a>,
    pub(super) recursive: &'a HashSet<JsName>,
    pub(super) base_mutual_callees: &'a BTreeSet<JsName>,
    pub(super) local_mutual_callees: &'a [JsName],
}

impl SiteCollector<'_> {
    pub(super) const fn is_speed(&self) -> bool {
        self.policy.is_speed()
    }

    pub(super) fn is_mutual_callee_inlined(&self, callee: &JsName) -> bool {
        self.base_mutual_callees.contains(callee) || self.local_mutual_callees.contains(callee)
    }

    /// The candidate call sites of one caller, in block-and-op order.
    pub(super) fn collect_sites<'m>(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: MetaRef<'_>,
        lookup: SiteLookup<'_, 'm>,
        stats: Option<&mut InlineStats>,
    ) -> Vec<Site> {
        let mut local_type_memos = LookupMap::new();
        let mut local_fn_cache = LookupMap::new();
        let mut cache = HostStrSiteCache {
            type_memos: &mut local_type_memos,
            seed_fn_cache: None,
            fn_cache: &mut local_fn_cache,
        };
        self.collect_sites_cached(caller, func, caller_metadata, lookup, stats, &mut cache)
    }

    /// The candidate call sites of one caller, reusing `host_str_cache` across callers and sites.
    pub(super) fn collect_sites_cached<'m>(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: MetaRef<'_>,
        lookup: SiteLookup<'_, 'm>,
        mut stats: Option<&mut InlineStats>,
        host_str_cache: &mut HostStrSiteCache<'_, 'm>,
    ) -> Vec<Site> {
        let caller_interns = self.resolver.caller_interns(caller_metadata);
        let caller_has_c0_anchor = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                let Some(size_v) = crate::opt::memo_slots::is_memo_cache_alloc(op, caller_interns)
                else {
                    return false;
                };
                blk.all_ops().any(|def_op| {
                    def_op.result == Some(size_v)
                        && matches!(
                            def_op.kind,
                            OpKind::Const(crate::jir::semantic::ConstTree::Scalar { bits: 0, .. })
                        )
                })
            })
        });
        let caller_can_cache = !lookup.is_overlaid(caller)
            && lookup
                .funcs
                .get(caller)
                .and_then(|res| res.as_ref().ok())
                .is_some_and(|base| std::ptr::eq(base.as_func(), func));
        let caller_universe_key = cacheable_universe_key(lookup, caller, caller_metadata);
        let caller_has_native_vec_slice_call = self.config.allow_std_post_repr
            && self.is_speed()
            && func.blocks.iter().any(|blk| {
                blk.all_ops().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Call {
                            semantic: CallSemantic::Standard(
                                StandardOperation::NativeVecAsSlice
                                    | StandardOperation::NativeVecAsMutSlice
                            ),
                            ..
                        }
                    )
                })
            });
        let non_native_vec = if caller_has_native_vec_slice_call {
            Some(NonNativeVecFacts::analyze(
                lookup,
                self.config.items,
                &self.resolver,
            ))
        } else {
            None
        };
        let cx = CollectSiteCx {
            caller,
            func,
            caller_metadata,
            caller_interns,
            lookup,
            caller_retargets: self.config.call_retargets.and_then(|map| map.get(caller)),
            direct_site_counts: if self.is_speed() {
                count_direct_sites(func, caller_interns)
            } else {
                BTreeMap::new()
            },
            caller_has_c0_anchor,
            caller_can_cache,
            caller_universe_key,
            lazy_caller_locally_requires_bytes: OnceCell::new(),
            lazy_caller_preserve_host_str: OnceCell::new(),
            non_native_vec,
            lazy_looping: OnceCell::new(),
        };
        let mut sites = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            for op_index in 0..block.op_count() {
                match self.evaluate_call_site(&cx, block_id, op_index, host_str_cache) {
                    Some(Ok(site)) => sites.push(site),
                    Some(Err(reason)) => {
                        if let Some(stats) = stats.as_deref_mut() {
                            stats.decline(reason);
                        }
                    }
                    None => {}
                }
            }
        }
        sites
    }

    /// Evaluates one op in `cx.func` as a candidate inline call site.
    ///
    /// Returns `None` for non-direct-call ops (or unresolved link names) that do not record an
    /// inline decline, `Some(Err(reason))` for declined direct call sites, and `Some(Ok(site))`
    /// for accepted candidates.
    pub(super) fn evaluate_call_site<'m>(
        &self,
        cx: &CollectSiteCx<'_, 'm>,
        block_id: RBlockId,
        op_index: usize,
        host_str_cache: &mut HostStrSiteCache<'_, 'm>,
    ) -> Option<Result<Site, InlineDecline>> {
        let speed = self.is_speed();
        let block = &cx.func.blocks[block_id];
        let op = block.op(op_index)?;
        let OpKind::Call {
            callee: RCallee::Direct { item, link_name },
            args,
            track_caller,
            semantic,
        } = &op.kind
        else {
            return None;
        };
        if cx
            .caller_retargets
            .is_some_and(|retargets| retargets.contains_key(item))
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        let is_invoke = block.is_invoke_op(op_index);
        if is_invoke {
            let unwind_uses_result = matches!(
                &block.term,
                RTerm::Invoke { unwind, .. }
                    if op.result.is_some_and(|r| unwind.args.contains(&r))
            );
            if !(speed || self.config.allow_std_post_repr) || unwind_uses_result {
                return Some(Err(InlineDecline::ExceptionalControlFlow));
            }
        }
        let is_non_native_vec_as_slice_site = matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::NativeVecAsSlice | StandardOperation::NativeVecAsMutSlice
            )
        ) && cx.non_native_vec.as_ref().is_some_and(
            |facts| facts.is_non_native_vec_slice_call(cx.func, cx.caller_interns, args),
        );
        if !is_non_native_vec_as_slice_site
            && (!self.call_semantic_allowed_with_result(
                cx.func,
                cx.caller_interns,
                semantic,
                args,
                op.result,
                || cx.caller_requires_bytes(self.config, host_str_cache),
            ) || semantic.is_host())
        {
            return Some(Err(InlineDecline::SemanticBoundary));
        }
        let name = cx.caller_interns.str(*link_name)?;
        if self
            .config
            .call_retargets
            .and_then(|map| map.get(name))
            .is_some_and(|retargets| !retargets.is_empty())
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        if name == cx.caller.as_str() {
            return Some(Err(InlineDecline::RecursiveBudget));
        }
        let callee = JsName::new(name.to_owned());
        if self.recursive.contains(&callee)
            && !self.can_inline_recursive_callee(cx, block_id, &callee, name)
        {
            return Some(Err(InlineDecline::RecursiveBudget));
        }
        // An item with recorded zombies owes the link step its compile-time diagnostic chain;
        // splicing its body would drop the item and silence the errors.
        if !(self.config.zombie_free)(&callee) {
            return Some(Err(InlineDecline::Zombie));
        }
        let Some(callee_metadata) = cx.lookup.metadata(&callee) else {
            return Some(Err(InlineDecline::MetadataUnavailable));
        };
        if !cx.caller_metadata.compatible(callee_metadata) {
            return Some(Err(InlineDecline::ObjectIncompatible));
        }
        let Some(callee_func) = cx.lookup.func(&callee) else {
            return Some(Err(InlineDecline::BodyUnavailable));
        };
        let callee_interns = self
            .resolver
            .callee_view(callee_metadata, cx.lookup.delta(&callee));
        let allow_non_native_vec_as_slice = is_non_native_vec_as_slice_site
            && callee_is_trivial_vec_as_slice_wrapper(callee_func, callee_interns);
        if is_non_native_vec_as_slice_site && !allow_non_native_vec_as_slice {
            return Some(Err(InlineDecline::SemanticBoundary));
        }
        if is_invoke && !callee_invoke_safe(callee_func, callee_interns) {
            return Some(Err(InlineDecline::ExceptionalControlFlow));
        }
        if cx
            .caller_retargets
            .is_some_and(|retargets| callee_retargets_collide(callee_func, retargets))
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        if callee_func.sig.abi.inline.is_never() && !allow_non_native_vec_as_slice {
            return Some(Err(InlineDecline::Never));
        }
        if cx.caller_preserve_host_str(self.config.fat_str, host_str_cache) {
            let callee_base = callee_interns.base_interns();
            let callee_uk = cacheable_universe_key(cx.lookup, &callee, callee_metadata);
            let callee_can_cache = !cx.lookup.is_overlaid(&callee);
            if host_str_cache.is_sig_h2b_bridgeable(&callee_func.sig, callee_base, callee_uk)
                && host_str_cache.func_locally_requires_bytes(
                    &callee,
                    callee_func,
                    callee_base,
                    callee_uk,
                    callee_can_cache,
                )
            {
                return Some(Err(InlineDecline::SemanticBoundary));
            }
        }
        let is_sole_caller = (self.config.sole_referrer)(&callee, cx.caller);
        if (!allow_non_native_vec_as_slice
            && self.is_protected_callee(
                &callee,
                callee_func,
                callee_interns,
                callee_metadata.origins.is_none(),
                || cx.caller_requires_bytes(self.config, host_str_cache),
                semantic,
                is_sole_caller,
            ))
            || self.is_protected_const_encode_utf8_site(
                cx.func,
                block_id,
                callee.as_str(),
                callee_func,
                args,
            )
            || (cx.caller_has_c0_anchor
                && self.is_c0_memoizable_derived_helper(callee_func, callee_interns))
            || self.is_looping_react_element_builder(cx, callee_func, callee_interns)
        {
            return Some(Err(InlineDecline::SemanticBoundary));
        }
        let allow_host_boundary =
            is_sole_caller && count_item_refs(cx.func, cx.caller_interns, callee.as_str()) == 1;
        let site_abi = CallSiteAbi {
            args_len: args.len(),
            caller_caller_location: cx.func.sig.abi.caller_location,
            track_caller: *track_caller,
        };
        if let Some(reason) = Self::body_decline(
            self.config,
            speed,
            callee_func,
            callee_interns,
            cx.caller_interns,
            site_abi,
            allow_host_boundary,
        ) {
            return Some(Err(reason));
        }
        if has_non_baseline_carrier(cx.func, callee_func, args, op.result) {
            return Some(Err(InlineDecline::CarrierConversionUnsupported));
        }
        Some(Ok(Site {
            block: block_id,
            op: op_index,
            callee,
            has_track_caller: track_caller.is_tracked()
                || (callee_func.sig.abi.caller_location && unused_caller_location(callee_func)),
            host_boundary: callee_has_host_boundary(
                callee_func,
                callee_interns,
                speed || self.config.allow_std_post_repr,
            ),
        }))
    }

    /// Whether a direct call's [`CallSemantic`] is eligible for inlining in this phase.
    pub(super) fn call_semantic_allowed(
        &self,
        func: &Func,
        caller_interns: &Interns,
        semantic: &CallSemantic,
        args: &[ValueId],
        caller_requires_bytes: impl FnOnce() -> bool,
    ) -> bool {
        self.call_semantic_allowed_with_result(
            func,
            caller_interns,
            semantic,
            args,
            None,
            caller_requires_bytes,
        )
    }

    fn call_semantic_allowed_with_result(
        &self,
        func: &Func,
        caller_interns: &Interns,
        semantic: &CallSemantic,
        args: &[ValueId],
        result: Option<ValueId>,
        caller_requires_bytes: impl FnOnce() -> bool,
    ) -> bool {
        let speed = self.is_speed();
        match semantic {
            CallSemantic::Ordinary => true,
            CallSemantic::Standard(std_op)
                if std_op.is_type_id_cmp()
                    || matches!(
                        std_op,
                        crate::jir::semantic::StandardOperation::SliceAlignTo
                            | crate::jir::semantic::StandardOperation::SliceCmp
                    ) =>
            {
                true
            }
            CallSemantic::RawParts if self.config.allow_std_post_repr => true,
            // Inlining would erase the identity needed for native string or direct slice lowering.
            CallSemantic::Standard(std_op)
                if (!self.config.fat_str
                    && (std_op.is_str()
                        || std_op.is_native_string()
                        || std_op.is_fast_str_op()))
                    || matches!(
                        std_op,
                        crate::jir::semantic::StandardOperation::SliceContainsU8
                            | crate::jir::semantic::StandardOperation::SliceReverse
                            | crate::jir::semantic::StandardOperation::SliceRevSwap
                            | crate::jir::semantic::StandardOperation::PtrSwapNonOverlapping
                            | crate::jir::semantic::StandardOperation::CellSwap
                    )
                    || std_op.is_typed_heap()
                    || std_op.is_native_vec() =>
            {
                false
            }
            CallSemantic::Standard(std_op) if self.config.allow_std_post_repr => {
                !crate::lower::semantic_ops::fmt_kernel::is_format_machinery(*std_op)
                    && !matches!(
                        std_op,
                        crate::jir::semantic::StandardOperation::F64FromStr
                            | crate::jir::semantic::StandardOperation::F32FromStr
                            | crate::jir::semantic::StandardOperation::SliceSort
                            | crate::jir::semantic::StandardOperation::SliceSortCmp
                    )
                    && !(!self.config.fat_str
                        && matches!(
                            std_op,
                            crate::jir::semantic::StandardOperation::StringAsStr
                                | crate::jir::semantic::StandardOperation::StrToLowercase
                                | crate::jir::semantic::StandardOperation::StrToUppercase
                                | crate::jir::semantic::StandardOperation::IntToString
                                | crate::jir::semantic::StandardOperation::BoolToString
                                | crate::jir::semantic::StandardOperation::CharToString
                                | crate::jir::semantic::StandardOperation::F64SpecToString
                                | crate::jir::semantic::StandardOperation::StrFromUtf16
                                | crate::jir::semantic::StandardOperation::StrFromUtf16Lossy
                                | crate::jir::semantic::StandardOperation::StrEncodeUtf16
                                | crate::jir::semantic::StandardOperation::EncodeUtf16Next
                                | crate::jir::semantic::StandardOperation::EncodeUtf16SizeHint
                                | crate::jir::semantic::StandardOperation::EncodeUtf16Count
                                | crate::jir::semantic::StandardOperation::VecFromEncodeUtf16
                                | crate::jir::semantic::StandardOperation::VecExtendEncodeUtf16
                        ))
                    && !(!self.config.fat_str
                        && *std_op == crate::jir::semantic::StandardOperation::SliceCopyFromSlice
                        && args.first().is_some_and(|&v| {
                            let types = &caller_interns.types;
                            types
                                .pointee(func.values[v].ty)
                                .and_then(|pt| match types.get(types.peeled(pt)).map(|d| &d.kind) {
                                    Some(crate::jir::types::TypeKind::Slice(el)) => Some(*el),
                                    _ => None,
                                })
                                .is_some_and(|el| crate::lower::js::value::is_u8(types, el))
                        }))
                    && !(!self.config.fat_str
                        && matches!(
                            std_op,
                            crate::jir::semantic::StandardOperation::StrReplace
                                | crate::jir::semantic::StandardOperation::StrReplacen
                                | crate::jir::semantic::StandardOperation::StrChars
                                | crate::jir::semantic::StandardOperation::CharsNext
                                | crate::jir::semantic::StandardOperation::CharsNextBack
                                | crate::jir::semantic::StandardOperation::CharsCount
                                | crate::jir::semantic::StandardOperation::CharsAsStr
                                | crate::jir::semantic::StandardOperation::CharsSizeHint
                        )
                        && !caller_requires_bytes())
                    && !(speed
                        && *std_op == crate::jir::semantic::StandardOperation::VecResize
                        && args.first().is_some_and(|&recv| {
                            is_ta_vec_resize_receiver(caller_interns, func.values[recv].ty)
                        }))
                    && !is_intercepted_native_vec_method_call(
                        caller_interns,
                        *std_op,
                        func,
                        args,
                        result,
                    )
                    && !(!self.config.fat_str
                        && is_u16_utf16_str_op_site(
                            caller_interns,
                            *std_op,
                            args.first().map(|&v| func.values[v].ty),
                        ))
            }
            _ => false,
        }
    }

    /// Under `ReleaseSpeed`, allows inlining a non-self-recursive callee belonging to a mutual
    /// recursion SCC in three bounded, cycle-free cases:
    ///
    /// 1. **Intra-SCC sole-caller flattening:** `callee` is bounded in size/ops and called from
    ///    its sole referrer (1 site, or 2 loop sites for small acyclic helpers), turning mutual
    ///    recursion into direct self-recursion or shrinking the SCC without bloating a recursive
    ///    caller with large variant handlers.
    /// 2. **Intra-SCC acyclic-rank small helper unfolding:** `callee` is a small, loop-free helper
    ///    (`<= SPEED_INTRA_SCC_SMALL_FOOTPRINT`, `<= SPEED_INTRA_SCC_SMALL_MAX_OPS`) in the same
    ///    SCC whose round-start rank `(callee_bytes, callee)` is strictly smaller than
    ///    `(caller_bytes, caller)` while `caller_bytes <= SPEED_RECURSIVE_CALLER_CAP`. Because
    ///    strictly descending rank is a DAG order, cycles are impossible.
    /// 3. **External (non-SCC) wrapper / fast-path accessor unfolding:** `caller` sits strictly
    ///    outside `callee`'s SCC (`scc(caller) != scc(callee)`), unfolding one wrapper or
    ///    call-free fast-path accessor step at the SCC entry boundary without creating a cycle.
    pub(super) fn can_inline_recursive_callee(
        &self,
        cx: &CollectSiteCx<'_, '_>,
        block_id: RBlockId,
        callee: &JsName,
        name: &str,
    ) -> bool {
        if !self.is_speed() {
            return false;
        }
        let Some(cf) = cx.lookup.func(callee) else {
            return false;
        };
        let Some(cm) = cx.lookup.metadata(callee) else {
            return false;
        };
        let view = self.resolver.callee_view(cm, cx.lookup.delta(callee));
        if directly_calls_self(cf, view, callee) {
            return false;
        }
        let callee_bytes = self.config.sizes.get(callee).copied().unwrap_or(u64::MAX);
        let direct_sites = cx.direct_site_counts.get(name).copied().unwrap_or(0);
        let fast_exit_closure = !callee_has_loop(cf)
            && callee_takes_closure_param(cf, view.base_types())
            && callee_has_fast_exit_closure_path(cf);
        if (self.config.sole_referrer)(callee, cx.caller) && !self.is_mutual_callee_inlined(callee)
        {
            let max_sole = if fast_exit_closure {
                super::SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT
            } else if (cx.is_looping(block_id) && !callee_has_loop(cf))
                || cf.sig.abi.inline.wants_inline()
                || callee_is_closure(cf, view.base_types())
            {
                super::SPEED_RECURSIVE_HINT_CALLEE_CAP
                    .max(super::SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT)
            } else {
                super::SPEED_RECURSIVE_CALLEE_CAP
            };
            if direct_sites == 1
                && (callee_is_tiny_for_recursive_caller(cf)
                    || callee_is_tiny_sole_mutual_helper(cf)
                    || callee_bytes <= max_sole)
            {
                return true;
            }
            if direct_sites == 2
                && cx.is_looping(block_id)
                && !callee_has_loop(cf)
                && callee_bytes <= super::SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT
            {
                return true;
            }
        }
        if in_same_scc(self.config.graph, cx.caller, callee) {
            let in_loop = cx.is_looping(block_id);
            let caller_bytes = self
                .config
                .sizes
                .get(cx.caller)
                .copied()
                .unwrap_or(u64::MAX);
            let max_bytes = if in_loop {
                super::SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT
            } else if fast_exit_closure {
                super::SPEED_FAST_EXIT_CLOSURE_HELPER_FOOTPRINT
            } else {
                super::SPEED_INTRA_SCC_SMALL_FOOTPRINT
            };
            let max_ops = if in_loop {
                super::SPEED_INTRA_SCC_LOOP_MAX_OPS
            } else if fast_exit_closure {
                super::SPEED_FAST_EXIT_CLOSURE_INTRA_SCC_MAX_OPS
            } else {
                super::SPEED_INTRA_SCC_SMALL_MAX_OPS
            };
            let max_caller = if in_loop || fast_exit_closure {
                super::SPEED_RECURSIVE_LOOP_CALLER_CAP
            } else {
                super::SPEED_RECURSIVE_CALLER_CAP
            };
            let small_in_loop_leaf = in_loop
                && !callee_has_loop(cf)
                && callee_bytes <= super::SPEED_SMALL_IN_LOOP_LEAF_FOOTPRINT
                && callee_is_inline_leaf(cf);
            return !callee_has_loop(cf)
                && callee_bytes <= max_bytes
                && callee_total_ops(cf) <= max_ops
                && (small_in_loop_leaf || caller_bytes <= max_caller)
                && (caller_bytes, cx.caller.as_str()) > (callee_bytes, callee.as_str());
        }
        let in_loop = cx.is_looping(block_id);
        let fast_path = callee_has_call_free_fast_path(cf);
        let wrapper_limit = if in_loop && fast_path {
            super::SPEED_FAST_PATH_SCC_LOOP_FOOTPRINT
        } else if in_loop {
            super::SPEED_LOOP_SCC_WRAPPER_FOOTPRINT
        } else if fast_exit_closure {
            super::SPEED_FAST_EXIT_CLOSURE_HELPER_FOOTPRINT
        } else if cf.sig.abi.inline.is_always() {
            super::SPEED_INLINE_ALWAYS_FOOTPRINT
        } else if cf.sig.abi.inline.is_hint() {
            super::SPEED_INLINE_HINT_FOOTPRINT
        } else if fast_path {
            super::SPEED_FAST_PATH_ACCESSOR_FOOTPRINT
        } else {
            super::SPEED_SHARED_CALLEE_FOOTPRINT
        };
        callee_bytes <= wrapper_limit
    }

    /// Whether `callee` is a protected container drop glue or standard operation whose identity
    /// must remain intact as a direct call boundary.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal protection predicate threading callee metadata and sole-referrer fact"
    )]
    pub(super) fn is_protected_callee(
        &self,
        callee: &JsName,
        callee_func: &Func,
        callee_interns: InternsView<'_>,
        origins_omitted: bool,
        caller_requires_bytes: impl FnOnce() -> bool,
        call_semantic: &CallSemantic,
        is_sole_referrer: bool,
    ) -> bool {
        let speed = self.is_speed();
        let is_nonempty_drop_glue = speed
            && callee.as_str().starts_with("core$ptr$drop_glue$")
            && callee_func.sig.arguments.len() == 1
            && !(callee_func.blocks.len() == 1
                && callee_func.blocks[RBlockId(0)].plain_ops.is_empty()
                && matches!(
                    callee_func.blocks[RBlockId(0)].term,
                    mires_jir_ssa::repr::RTerm::Return(None)
                ));
        let base_types = callee_interns.base_types();
        let is_protected_drop_glue = is_nonempty_drop_glue
            && callee_func
                .sig
                .arguments
                .first()
                .and_then(|&arg_ty| base_types.pointee(arg_ty))
                .and_then(|pt| base_types.get(pt).map(|d| (pt, d)))
                .is_some_and(|(pt, d)| {
                    (!self.config.fat_str
                        && d.candidate()
                            == mires_object::jir::types::RepresentationCandidate::String)
                        || (d.candidate() == mires_object::jir::types::RepresentationCandidate::Vec
                            && d.allocator() == mires_object::jir::types::AllocatorIdentity::Global
                            && !(self.config.allow_std_post_repr
                                && is_sole_referrer
                                && is_post_repr_dropping_elem_vec_drop_glue(
                                    callee_func,
                                    callee_interns,
                                    pt,
                                )))
                });
        let callee_standard = self
            .config
            .items
            .get(&callee_func.item)
            .and_then(|e| e.standard);
        let call_standard = match call_semantic {
            CallSemantic::Standard(op) => Some(*op),
            _ => None,
        };
        let effective_standard = call_standard.or(callee_standard);
        let is_pre_repr_map_callee = !self.config.allow_std_post_repr
            && is_pre_repr_protected_map_callee(
                callee,
                callee_func,
                callee_interns.base_interns(),
                callee_standard,
            );
        let is_origin_sensitive_align_to = origins_omitted
            && (effective_standard == Some(crate::jir::semantic::StandardOperation::SliceAlignTo)
                || has_origin_sensitive_slice_align_cast(callee_func, callee_interns));
        let is_protected_core_is_ascii = !callee_func.sig.abi.caller_location
            && self
                .config
                .items
                .get(&callee_func.item)
                .is_some_and(|e| e.is_core)
            && crate::lower::js::call::str_ops::is_core_slice_is_ascii_link_name(callee.as_str());
        is_protected_drop_glue
            || is_pre_repr_map_callee
            || is_origin_sensitive_align_to
            || is_protected_core_is_ascii
            || self.is_static_protected_standard_callee(
                callee_func,
                callee_interns,
                caller_requires_bytes,
            )
            || is_protected_core_slice_standard_op(
                callee_func,
                callee_interns.base_types(),
                effective_standard,
            )
    }

    /// Keeping the constant-char call intact lets lowering remove the scratch buffer.
    pub(super) fn is_protected_const_encode_utf8_site(
        &self,
        caller_func: &Func,
        block_id: RBlockId,
        callee_name: &str,
        callee_func: &Func,
        args: &[ValueId],
    ) -> bool {
        if self.config.fat_str
            || callee_func.sig.abi.caller_location
            || !self
                .config
                .items
                .get(&callee_func.item)
                .is_some_and(|e| e.is_core)
            || !is_core_encode_utf8_const_link_name(callee_name)
        {
            return false;
        }
        args.first()
            .is_some_and(|&ch| is_const_char_arg(caller_func, block_id, ch))
    }

    pub(super) fn is_static_protected_standard_callee(
        &self,
        callee_func: &Func,
        callee_interns: InternsView<'_>,
        caller_requires_bytes: impl FnOnce() -> bool,
    ) -> bool {
        let speed = self.is_speed();
        self.config
            .items
            .get(&callee_func.item)
            .and_then(|entry| entry.standard)
            .is_some_and(|op| {
                crate::lower::semantic_ops::fmt_kernel::is_format_machinery(op)
                    || crate::lower::semantic_ops::num::is_float_from_str(op)
                    || matches!(
                        op,
                        crate::jir::semantic::StandardOperation::SliceSort
                            | crate::jir::semantic::StandardOperation::SliceSortCmp
                            | crate::jir::semantic::StandardOperation::SliceContainsU8
                            | crate::jir::semantic::StandardOperation::CellSwap
                    )
                    || op.is_typed_heap()
                    || (!self.config.fat_str && op.is_native_string())
                    || op.is_native_vec()
                    || (!self.config.fat_str && op.is_fast_str_op())
                    || (!self.config.fat_str
                        && matches!(
                            op,
                            crate::jir::semantic::StandardOperation::StrToLowercase
                                | crate::jir::semantic::StandardOperation::StrToUppercase
                                | crate::jir::semantic::StandardOperation::IntToString
                                | crate::jir::semantic::StandardOperation::BoolToString
                                | crate::jir::semantic::StandardOperation::CharToString
                                | crate::jir::semantic::StandardOperation::F64SpecToString
                                | crate::jir::semantic::StandardOperation::StrFromUtf16
                                | crate::jir::semantic::StandardOperation::StrFromUtf16Lossy
                                | crate::jir::semantic::StandardOperation::StrEncodeUtf16
                                | crate::jir::semantic::StandardOperation::EncodeUtf16Next
                                | crate::jir::semantic::StandardOperation::EncodeUtf16SizeHint
                                | crate::jir::semantic::StandardOperation::EncodeUtf16Count
                                | crate::jir::semantic::StandardOperation::VecFromEncodeUtf16
                                | crate::jir::semantic::StandardOperation::VecExtendEncodeUtf16
                        ))
                    || (!self.config.fat_str
                        && op == crate::jir::semantic::StandardOperation::SliceCopyFromSlice
                        && callee_func
                            .sig
                            .arguments
                            .first()
                            .copied()
                            .is_some_and(|ty| {
                                let types = &callee_interns.base_interns().types;
                                types
                                    .pointee(ty)
                                    .and_then(|pt| {
                                        match types.get(types.peeled(pt)).map(|d| &d.kind) {
                                            Some(crate::jir::types::TypeKind::Slice(el)) => {
                                                Some(*el)
                                            }
                                            _ => None,
                                        }
                                    })
                                    .is_some_and(|el| crate::lower::js::value::is_u8(types, el))
                            }))
                    || (!self.config.fat_str
                        && matches!(
                            op,
                            crate::jir::semantic::StandardOperation::StrReplace
                                | crate::jir::semantic::StandardOperation::StrReplacen
                                | crate::jir::semantic::StandardOperation::StrChars
                                | crate::jir::semantic::StandardOperation::CharsNext
                                | crate::jir::semantic::StandardOperation::CharsNextBack
                                | crate::jir::semantic::StandardOperation::CharsCount
                                | crate::jir::semantic::StandardOperation::CharsAsStr
                                | crate::jir::semantic::StandardOperation::CharsSizeHint
                        )
                        && !caller_requires_bytes())
                    || (speed
                        && op == crate::jir::semantic::StandardOperation::VecResize
                        && callee_func.sig.arguments.first().is_some_and(|&arg_ty| {
                            is_ta_vec_resize_receiver(callee_interns.base_interns(), arg_ty)
                        }))
                    || {
                        let sig_args = if callee_func.sig.abi.caller_location {
                            callee_func
                                .sig
                                .arguments
                                .split_last()
                                .map_or(callee_func.sig.arguments.as_slice(), |(_, init)| init)
                        } else {
                            callee_func.sig.arguments.as_slice()
                        };
                        is_intercepted_native_vec_method_site(
                            callee_interns.base_interns(),
                            op,
                            sig_args,
                            Some(callee_func.sig.result),
                        )
                    }
                    || (!self.config.fat_str
                        && is_u16_utf16_str_op_site(
                            callee_interns.base_interns(),
                            op,
                            callee_func.sig.arguments.first().copied(),
                        ))
            })
    }

    /// The semantic boundary preventing a callee body from being spliced at this site.
    pub(super) fn body_decline(
        config: &InlineConfig<'_>,
        speed: bool,
        callee: &Func,
        interns: InternsView<'_>,
        caller_interns: &Interns,
        site_abi: CallSiteAbi,
        allow_host_boundary: bool,
    ) -> Option<InlineDecline> {
        let items = config.items;
        let args = site_abi.args_len;
        let caller_caller_location = site_abi.caller_caller_location;
        let site_track_caller = site_abi.track_caller;

        let site_concrete = site_track_caller.site();
        let site_forwards = site_track_caller.is_forward()
            || (caller_caller_location && site_track_caller.is_none());
        let site_is_not_tracked = site_track_caller.is_not_tracked();

        if callee.has_invoke()
            && !((speed || config.allow_std_post_repr) && callee_has_only_noop_invokes(callee))
        {
            return Some(InlineDecline::ExceptionalControlFlow);
        }
        let expected_params = if callee.sig.abi.caller_location {
            if site_is_not_tracked {
                return Some(InlineDecline::TrackCallerUnavailable);
            }
            let can_bind_used_loc = site_concrete.is_some_and(|fact| {
                caller_interns.source_fact(fact).is_some()
                    && callee
                        .params()
                        .last()
                        .and_then(|p| {
                            location_param_fields(interns.base_types(), callee.values[*p].ty)
                        })
                        .is_some()
            });
            if callee.params().len() == args + 1
                && (unused_caller_location(callee) || can_bind_used_loc)
            {
                args + 1
            } else {
                return Some(InlineDecline::TrackCallerUnavailable);
            }
        } else if site_track_caller.is_tracked() {
            return Some(InlineDecline::TrackCallerUnavailable);
        } else {
            args
        };
        if (!speed && callee.sig.abi.spread.is_some())
            || callee.blocks.is_empty()
            || callee.params().len() != expected_params
        {
            return Some(InlineDecline::AbiUnsupported);
        }
        let forwards_caller_location = site_forwards;
        callee
            .blocks
            .iter()
            .flat_map(|block| block.all_ops())
            .find_map(|op| match &op.kind {
                // Resume assertions identify coroutine bodies until JIR-R carries a dedicated flag.
                OpKind::Assert {
                    msg:
                        RAssertMessage::ResumedAfterReturn(_)
                        | RAssertMessage::ResumedAfterPanic(_)
                        | RAssertMessage::ResumedAfterDrop(_),
                    ..
                } => Some(InlineDecline::CoroutineUnsupported),
                OpKind::Assert { .. }
                    if callee.sig.abi.caller_location
                        && !forwards_caller_location
                        && site_concrete.is_none() =>
                {
                    Some(InlineDecline::TrackCallerUnavailable)
                }
                OpKind::Intrinsic {
                    name,
                    track_caller: inner_tc,
                    ..
                } if interns.str(*name) == Some("caller_location") => {
                    let ok = speed
                        && (inner_tc.site().is_some()
                            || (callee.sig.abi.caller_location
                                && (site_concrete.is_some() || forwards_caller_location)));
                    (!ok).then_some(InlineDecline::TrackCallerUnavailable)
                }
                // Host and template lowering may own item-local bindings and observable ordering.
                _ if !allow_host_boundary
                    && is_host_boundary_op(
                        &op.kind,
                        interns,
                        speed || config.allow_std_post_repr,
                    ) =>
                {
                    Some(InlineDecline::HostBoundary)
                }
                // Do not inline bodies that call the raw global allocator directly: splicing a
                // stdlib allocator call into a non-stdlib user function triggers `byte_views`'s
                // conservative `direct_alloc` fallback and forces the ES6 Proxy byte-view shim
                // across the whole program.
                OpKind::Call {
                    callee: inner_callee,
                    ..
                } if is_direct_alloc_call(inner_callee, interns) => {
                    Some(InlineDecline::SemanticBoundary)
                }
                OpKind::Call {
                    track_caller: CallerLocation::NotTracked,
                    ..
                } => None,
                OpKind::Call {
                    track_caller: CallerLocation::Forward,
                    ..
                } if callee.sig.abi.caller_location => (site_concrete.is_none()
                    && !forwards_caller_location)
                    .then_some(InlineDecline::TrackCallerUnavailable),
                OpKind::Call {
                    callee: inner_callee,
                    args: inner_args,
                    track_caller: CallerLocation::None,
                    ..
                } if callee.sig.abi.caller_location => match inner_callee {
                    RCallee::Direct { item, .. } => {
                        let Some(entry) = items.get(item) else {
                            return Some(InlineDecline::TrackCallerUnavailable);
                        };
                        if entry.params
                            != Some(inner_args.len() + usize::from(entry.caller_location))
                            || (entry.caller_location
                                && site_concrete.is_none()
                                && !forwards_caller_location)
                        {
                            Some(InlineDecline::TrackCallerUnavailable)
                        } else {
                            None
                        }
                    }
                    RCallee::Foreign { .. }
                    | RCallee::Runtime { .. }
                    | RCallee::Indirect { .. } => None,
                    _ => Some(InlineDecline::TrackCallerUnavailable),
                },
                _ => None,
            })
    }
    /// Preserves non-`#[inline(always)]` multi-block user derived helpers (e.g. ranking/filtering
    /// helpers returning collections or summaries) as explicit call boundaries inside `c(0)`
    /// React components so `opt::react_memo` can wrap them in reactive memo scopes with
    /// value-equality retention before lowering.
    fn is_c0_memoizable_derived_helper(
        &self,
        callee_func: &Func,
        callee_interns: InternsView<'_>,
    ) -> bool {
        if callee_func.sig.abi.inline.is_always() || callee_func.blocks.len() <= 2 {
            return false;
        }
        if self
            .config
            .items
            .get(&callee_func.item)
            .is_some_and(|e| e.is_core)
        {
            return false;
        }
        let types = &callee_interns.base_interns().types;
        if types.is_zst(callee_func.sig.result) {
            return false;
        }
        // Keep closures (`with_ref$closure_0`, iterator adapters) inlineable.
        if callee_is_closure(callee_func, types) {
            return false;
        }
        // Keep JSX-producing / hook-calling / `c(N)` child components inlineable for flattening.
        let base_interns = callee_interns.base_interns();
        let mut has_nontrivial_call = false;
        for blk in &callee_func.blocks {
            for op in blk.all_ops() {
                if crate::opt::memo_slots::is_memo_cache_alloc(op, base_interns).is_some() {
                    return false;
                }
                if matches!(
                    crate::opt::memo_slots::call_host_intrinsic(op, base_interns),
                    Some(mires_marker_abi::host::HostIntrinsic::ObjLit)
                ) {
                    return false;
                }
                if let OpKind::Call { semantic, .. } = &op.kind {
                    if let Some(crate::jir::semantic::HostPayload::Extern(desc_id)) =
                        semantic.host_payload()
                    {
                        if let Some(text) = base_interns
                            .bytes(*desc_id)
                            .and_then(|b| std::str::from_utf8(b).ok())
                        {
                            if let Ok(desc) = mires_marker_abi::descriptor::Descriptor::decode(text)
                            {
                                let is_react = matches!(
                                    &desc.op,
                                    mires_marker_abi::descriptor::JsOp::Call {
                                        root: mires_marker_abi::descriptor::BindingRoot::Module(
                                            spec
                                        ),
                                        ..
                                    } if spec.as_str() == "react"
                                        || spec.as_str() == "react/jsx-runtime"
                                );
                                if is_react {
                                    return false;
                                }
                            }
                        }
                    } else if matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
                    {
                        has_nontrivial_call = true;
                    }
                }
            }
        }
        has_nontrivial_call
    }

    /// Preserves non-`#[inline(always)]` looping functions that build a React `Element`
    /// (`HostHandle`-like return type + natural loop + element construction) as explicit call
    /// boundaries so `opt::react_memo::keyed` can memoize each outer loop iteration cleanly
    /// without splicing inner loops into the caller's list loop.
    fn is_looping_react_element_builder(
        &self,
        cx: &CollectSiteCx<'_, '_>,
        callee_func: &Func,
        callee_interns: InternsView<'_>,
    ) -> bool {
        if callee_func.sig.abi.inline.is_always() || callee_func.blocks.is_empty() {
            return false;
        }
        if self
            .config
            .items
            .get(&callee_func.item)
            .is_some_and(|e| e.is_core)
        {
            return false;
        }
        let base_interns = callee_interns.base_interns();
        let types = &base_interns.types;
        // Require a `HostHandle`-like return type (`Element` / `JsValue` transparent wrapper over
        // `u32` handle slot).
        let res_ty = callee_func.sig.result;
        let is_host_ret = types.get(res_ty).is_some_and(|desc| {
            desc.layout.is_sized()
                && !desc.layout.is_zst()
                && !desc.layout.needs_drop()
                && !desc.js.needs_clone
                && !desc.js.is_indirect
                && desc.js.pointer_form().is_none()
                && !matches!(
                    desc.kind,
                    crate::jir::types::TypeKind::Bool
                        | crate::jir::types::TypeKind::Char
                        | crate::jir::types::TypeKind::Integer { .. }
                        | crate::jir::types::TypeKind::Float(_)
                )
                && {
                    let peeled = types.peeled(res_ty);
                    peeled != res_ty
                        && matches!(
                            types.get(peeled).map(|d| &d.kind),
                            Some(crate::jir::types::TypeKind::Integer {
                                signed: false,
                                width: mires_object::jir::types::IntWidth::W32,
                            })
                        )
                }
        });
        if !is_host_ret {
            return false;
        }
        // Keep closures (iterator adapters, `BoxRef` closures) inlineable.
        if callee_is_closure(callee_func, types) {
            return false;
        }
        // Protect non-`#[inline(always)]`, non-core, non-closure functions returning a `HostHandle`
        // (`Element`, etc.) that contain a loop directly OR transitively invoke a looping direct
        // callee within 2 hops (such as `Vec::from_iter` -> `spec_extend` before inlining splices
        // `Frame` / `Group` into the outer list loop). Non-looping leaf components (`Row`,
        // `TradingRow`) and straight-line builders (`direct_element`, `rect`) have no loops and
        // remain inlineable for zero-overhead flattening.
        let func_has_loop = |f: &Func| -> bool {
            f.blocks.len() > 2
                && crate::opt::cfg::Cfg::of(f)
                    .looping_blocks()
                    .iter()
                    .any(|&in_loop| in_loop)
        };
        if func_has_loop(callee_func) {
            return true;
        }
        let mut work: Vec<(u8, JsName)> = Vec::new();
        let mut seen: BTreeSet<JsName> = BTreeSet::new();
        for blk in &callee_func.blocks {
            for op in blk.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if let Some(cname) = base_interns.str(*link_name) {
                        let jn = JsName::new(cname.to_owned());
                        if seen.insert(jn.clone()) {
                            work.push((1, jn));
                        }
                    }
                }
            }
        }
        while let Some((depth, jn)) = work.pop() {
            let Some(inner) = cx.lookup.func(&jn) else {
                continue;
            };
            if func_has_loop(inner) {
                return true;
            }
            if depth >= 6 || seen.len() >= 48 {
                continue;
            }
            let Some(inner_meta) = cx.lookup.metadata(&jn) else {
                continue;
            };
            let inner_interns = self
                .resolver
                .callee_view(inner_meta, cx.lookup.delta(&jn))
                .base_interns();
            for blk in &inner.blocks {
                for op in blk.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } = &op.kind
                    {
                        if let Some(cname) = inner_interns.str(*link_name) {
                            let next = JsName::new(cname.to_owned());
                            if seen.insert(next.clone()) {
                                work.push((depth + 1, next));
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

/// Whether `block` lies inside a natural loop of `func` without dominating all backedge latches
/// of any enclosing natural loop (i.e. sits in a conditional branch inside a loop).
///
/// Blocks outside all loops or in irreducible cycles return `false` conservatively.
pub(super) fn is_conditional_loop_block(func: &Func, block: RBlockId) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }
    let cfg = crate::opt::cfg::Cfg::of(func);
    let mut in_natural_loop = false;
    for &header in &cfg.doms.rpo {
        let mut latches = Vec::new();
        for pred in cfg.reachable_preds(header) {
            if cfg.doms.dominates(header, pred) {
                latches.push(pred);
            }
        }
        if latches.is_empty() {
            continue;
        }
        let nat = cfg.natural_loop(header);
        if !nat.contains(&block) {
            continue;
        }
        in_natural_loop = true;
        if latches
            .iter()
            .all(|&latch| cfg.doms.dominates(block, latch))
        {
            return false;
        }
    }
    in_natural_loop
}

/// Whether `a` and `b` belong to the same strongly connected component of `graph`.
pub(super) fn in_same_scc(
    graph: &crate::analysis::callgraph::Callgraph,
    a: &JsName,
    b: &JsName,
) -> bool {
    a == b
        || graph
            .sccs
            .iter()
            .any(|scc| scc.len() > 1 && scc.contains(a) && scc.contains(b))
}

/// Shared caller-level inputs for [`InlineCx::collect_sites`] and its helper checks.
pub(super) struct CollectSiteCx<'a, 'm> {
    pub(super) caller: &'a JsName,
    pub(super) func: &'a Func,
    pub(super) caller_metadata: MetaRef<'a>,
    pub(super) caller_interns: &'a Interns,
    pub(super) lookup: SiteLookup<'a, 'm>,
    pub(super) caller_retargets: Option<&'a crate::lower::CallRetargets>,
    pub(super) direct_site_counts: BTreeMap<&'a str, usize>,
    pub(super) caller_has_c0_anchor: bool,
    pub(super) caller_can_cache: bool,
    pub(super) caller_universe_key: Option<InternsKey<'m>>,
    pub(super) lazy_caller_locally_requires_bytes: OnceCell<bool>,
    pub(super) lazy_caller_preserve_host_str: OnceCell<bool>,
    pub(super) non_native_vec: Option<NonNativeVecFacts>,
    pub(super) lazy_looping: OnceCell<IndexVec<RBlockId, bool>>,
}

impl<'m> CollectSiteCx<'_, 'm> {
    pub(super) fn is_looping(&self, block: RBlockId) -> bool {
        let looping = self
            .lazy_looping
            .get_or_init(|| IndexVec::from(crate::opt::cfg::Cfg::of(self.func).looping_blocks()));
        looping.get(block).copied().unwrap_or(false)
    }

    fn caller_locally_requires_bytes(
        &self,
        fat_str: bool,
        cache: &mut HostStrSiteCache<'_, 'm>,
    ) -> bool {
        if fat_str {
            return false;
        }
        *self.lazy_caller_locally_requires_bytes.get_or_init(|| {
            cache.func_locally_requires_bytes(
                self.caller,
                self.func,
                self.caller_interns,
                self.caller_universe_key,
                self.caller_can_cache,
            )
        })
    }

    pub(super) fn caller_requires_bytes(
        &self,
        config: &InlineConfig<'_>,
        cache: &mut HostStrSiteCache<'_, 'm>,
    ) -> bool {
        config.allow_std_post_repr && self.caller_locally_requires_bytes(config.fat_str, cache)
    }

    pub(super) fn caller_preserve_host_str(
        &self,
        fat_str: bool,
        cache: &mut HostStrSiteCache<'_, 'm>,
    ) -> bool {
        *self.lazy_caller_preserve_host_str.get_or_init(|| {
            if fat_str || !crate::analysis::host_str_region::env_enabled() {
                return false;
            }
            // Check `has_host_win_or_non_bridgeable` first so functions without a host win or
            // non-bridgeable string signature skip `func_locally_requires_bytes` completely.
            let has_win = cache.func_has_host_win_or_non_bridgeable(
                self.caller,
                self.func,
                self.caller_interns,
                self.caller_universe_key,
                self.caller_can_cache,
            );
            has_win && !self.caller_locally_requires_bytes(fat_str, cache)
        })
    }
}

/// Sound sufficient facts proving that `NativeVec` lowering is already disabled (globally or for
/// specific `Vec<T, Global>` types), so inlining the tiny pure `mires_vec_as_slice` /
/// `mires_vec_as_mut_slice` wrapper cannot disqualify any active `NativeVec` while exposing
/// `aggregate_raw_ptr(v.buf.inner.ptr, v.len)` directly to `slice_forward`/`slice_sink`/SROA.
pub(super) struct NonNativeVecFacts {
    all_native_vec_disabled: bool,
    disqualified_vec_tys: BTreeSet<TypeId>,
}

impl NonNativeVecFacts {
    fn analyze(
        lookup: SiteLookup<'_, '_>,
        items: &crate::lower::js::host::ItemIndex,
        resolver: &InternsResolver<'_>,
    ) -> Self {
        use crate::analysis::heap::{global_vec_elem_ty, is_global_vec_ty, native_vec_ta_kind};
        use crate::lower::js::value;
        use mires_object::jir::types::TypeWalk;

        let mut has_fallback_fn = false;
        let mut has_non_rc_raw_alloc = false;
        for (name, res) in lookup.funcs {
            let Ok(func) = res else {
                has_fallback_fn = true;
                continue;
            };
            if has_non_rc_raw_alloc {
                continue;
            }
            let s = name.as_str();
            if s.starts_with("alloc$rc$") || s.starts_with("alloc$sync$") {
                continue;
            }
            if items
                .get(&func.item)
                .and_then(|e| e.standard)
                .is_some_and(StandardOperation::is_typed_heap)
            {
                continue;
            }
            let Some(meta) = lookup.metadata(name) else {
                continue;
            };
            let interns = resolver.callee_view(meta, lookup.delta(name));
            let base_interns = interns.base_interns();
            let calls_raw_alloc = func.blocks.iter().any(|blk| {
                blk.all_ops().any(|op| match &op.kind {
                    OpKind::Call { callee, .. } => is_direct_alloc_call(callee, base_interns),
                    _ => false,
                })
            });
            if calls_raw_alloc {
                has_non_rc_raw_alloc = true;
            }
        }

        // Proof 1: `fallback_fn_with_non_rc_raw_alloc` (mirrors `isolation/mod.rs`) forces
        // `eff_non_rc_raw_alloc = true`, unconditionally disabling `native_vec_enabled()`.
        if has_fallback_fn && has_non_rc_raw_alloc {
            return Self {
                all_native_vec_disabled: true,
                disqualified_vec_tys: BTreeSet::new(),
            };
        }

        let mut disqualified_vec_tys: BTreeSet<TypeId> = BTreeSet::new();

        // Proof 2 & 3: collect per-type disqualified `Vec<T, Global>` types that are ALREADY
        // internally accessed outside `NativeVec` hooks/drop-glues, OR produced by a
        // `NativeVecFromRawParts` call whose pointer traces locally to a non-local `Deref`
        // alongside non-RC raw allocations (mirrors `vec_from_raw.rs` `"deref of non-local pointer"`).
        for (name, res) in lookup.funcs {
            let Ok(func) = res else {
                continue;
            };
            let Some(meta) = lookup.metadata(name) else {
                continue;
            };
            let interns = resolver.callee_view(meta, lookup.delta(name));
            let base_interns = interns.base_interns();
            let table = &base_interns.types;

            let is_vec_hook = items
                .get(&func.item)
                .and_then(|e| e.standard)
                .is_some_and(StandardOperation::is_native_vec);
            let is_drop = name.as_str().starts_with("core$ptr$drop_glue$");

            if !is_vec_hook && !is_drop {
                collect_direct_vec_internal_tys(
                    func,
                    table,
                    base_interns,
                    &mut disqualified_vec_tys,
                );
            }

            if has_non_rc_raw_alloc {
                collect_non_local_deref_vec_from_raw_tys(func, table, &mut disqualified_vec_tys);
            }
        }

        if disqualified_vec_tys.is_empty() {
            return Self {
                all_native_vec_disabled: false,
                disqualified_vec_tys,
            };
        }

        // Mirror `analysis/heap/mod.rs::unowned_vec_conflict`: if any already-disqualified
        // `Vec<T, Global>` crosses an unowned global `native_vec_enabled` consumer (`Const`,
        // `Host`, `NativeMap`, or TypedArray `NativeVecAsMut*`), `analyze_heap` fails closed on
        // global `native_vec_enabled() = false`.
        let mut all_native_vec_disabled = false;
        let check_by_val = |table: &TypeTable, ty: TypeId, disq: &BTreeSet<TypeId>| -> bool {
            let mut hit = false;
            table.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
                let p = table.peeled(cur);
                if !hit && is_global_vec_ty(table, p) && disq.contains(&p) {
                    hit = true;
                }
            });
            hit
        };

        'outer: for (name, res) in lookup.funcs {
            let Ok(func) = res else {
                continue;
            };
            let Some(meta) = lookup.metadata(name) else {
                continue;
            };
            let interns = resolver.callee_view(meta, lookup.delta(name));
            let base_interns = interns.base_interns();
            let table = &base_interns.types;

            for block in &func.blocks {
                for op in block.all_ops() {
                    let hit = match &op.kind {
                        OpKind::Const(_) | OpKind::NativeMap(_) => op
                            .result
                            .and_then(|r| func.ty(r))
                            .is_some_and(|ty| check_by_val(table, ty, &disqualified_vec_tys)),
                        OpKind::NativeRc(rc) => {
                            let mut arg_hit = false;
                            rc.for_each_use(|a| {
                                if !arg_hit
                                    && func.ty(a).is_some_and(|ty| {
                                        check_by_val(table, ty, &disqualified_vec_tys)
                                    })
                                {
                                    arg_hit = true;
                                }
                            });
                            arg_hit
                                || op.result.and_then(|r| func.ty(r)).is_some_and(|ty| {
                                    check_by_val(table, ty, &disqualified_vec_tys)
                                })
                        }
                        OpKind::Host { args, .. }
                        | OpKind::Call {
                            semantic: CallSemantic::Host(_),
                            args,
                            ..
                        } => {
                            args.iter().any(|&a| {
                                func.ty(a).is_some_and(|ty| {
                                    check_by_val(table, ty, &disqualified_vec_tys)
                                })
                            }) || op
                                .result
                                .and_then(|r| func.ty(r))
                                .is_some_and(|ty| check_by_val(table, ty, &disqualified_vec_tys))
                        }
                        OpKind::NativeVec(nv) => {
                            let ta_mut_hit = match nv.action {
                                mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec }
                                | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { vec } => {
                                    func.ty(vec).is_some_and(|ty| {
                                        let cand = value::pointee_of(table, table.peeled(ty))
                                            .unwrap_or(ty);
                                        let peeled = table.peeled(cand);
                                        disqualified_vec_tys.contains(&peeled)
                                            && global_vec_elem_ty(table, cand).is_some_and(|elem| {
                                                native_vec_ta_kind(table, base_interns, elem)
                                                    .is_some()
                                            })
                                    })
                                }
                                _ => false,
                            };
                            let mut arg_hit = false;
                            nv.action.for_each_use(|a| {
                                if !arg_hit
                                    && func.ty(a).is_some_and(|ty| {
                                        check_by_val(table, ty, &disqualified_vec_tys)
                                    })
                                {
                                    arg_hit = true;
                                }
                            });
                            ta_mut_hit
                                || arg_hit
                                || op.result.and_then(|r| func.ty(r)).is_some_and(|ty| {
                                    check_by_val(table, ty, &disqualified_vec_tys)
                                })
                        }
                        OpKind::SoaVec(soa) => {
                            let mut arg_hit = false;
                            soa.action.for_each_use(|a| {
                                if !arg_hit
                                    && func.ty(a).is_some_and(|ty| {
                                        check_by_val(table, ty, &disqualified_vec_tys)
                                    })
                                {
                                    arg_hit = true;
                                }
                            });
                            arg_hit
                                || op.result.and_then(|r| func.ty(r)).is_some_and(|ty| {
                                    check_by_val(table, ty, &disqualified_vec_tys)
                                })
                        }
                        OpKind::Call {
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::NativeVecAsMutSlice
                                    | StandardOperation::NativeVecAsMutPtr,
                                ),
                            args,
                            ..
                        } => args.first().and_then(|&a0| func.ty(a0)).is_some_and(|ty| {
                            let cand = value::pointee_of(table, table.peeled(ty)).unwrap_or(ty);
                            let peeled = table.peeled(cand);
                            disqualified_vec_tys.contains(&peeled)
                                && global_vec_elem_ty(table, cand).is_some_and(|elem| {
                                    native_vec_ta_kind(table, base_interns, elem).is_some()
                                })
                        }),
                        _ => false,
                    };
                    if hit {
                        all_native_vec_disabled = true;
                        break 'outer;
                    }
                }
            }
        }

        Self {
            all_native_vec_disabled,
            disqualified_vec_tys,
        }
    }

    fn is_non_native_vec_slice_call(
        &self,
        caller: &Func,
        caller_interns: &Interns,
        args: &[ValueId],
    ) -> bool {
        if self.all_native_vec_disabled {
            return true;
        }
        if self.disqualified_vec_tys.is_empty() {
            return false;
        }
        let Some(&recv) = args.first() else {
            return false;
        };
        let Some(recv_ty) = caller.ty(recv) else {
            return false;
        };
        let table = &caller_interns.types;
        let Some(pointee) = crate::lower::js::value::pointee_of(table, table.peeled(recv_ty))
        else {
            return false;
        };
        let peeled = table.peeled(pointee);
        crate::analysis::heap::is_global_vec_ty(table, peeled)
            && self.disqualified_vec_tys.contains(&peeled)
    }
}

fn collect_direct_vec_internal_tys(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    out: &mut BTreeSet<TypeId>,
) {
    use crate::analysis::heap::{is_direct_global_vec_ty, is_vec_len_field};
    use crate::lower::js::value;
    use mires_object::jir::types::TypeKind;

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field { base, field, .. } | OpKind::SetField { base, field, .. } => {
                    if let Some(ty) = func.ty(*base) {
                        if is_direct_global_vec_ty(table, ty)
                            && !is_vec_len_field(table, interns, ty, *field)
                        {
                            out.insert(table.peeled(ty));
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let Some(mut cur_ty) = func.root_ty(*root) else {
                        continue;
                    };
                    for proj in path {
                        match proj {
                            Proj::Deref => {
                                let Some(pt) = value::pointee_of(table, cur_ty) else {
                                    break;
                                };
                                cur_ty = pt;
                            }
                            Proj::Field { field, ty } => {
                                if is_direct_global_vec_ty(table, cur_ty)
                                    && !is_vec_len_field(table, interns, cur_ty, *field)
                                {
                                    out.insert(table.peeled(cur_ty));
                                }
                                cur_ty = *ty;
                            }
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                cur_ty = match value::kind(table, cur_ty) {
                                    Some(
                                        TypeKind::Array { element, .. } | TypeKind::Slice(element),
                                    ) => *element,
                                    _ => break,
                                };
                            }
                            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                        }
                    }
                }
                OpKind::Aggregate { ty, .. } if is_direct_global_vec_ty(table, *ty) => {
                    out.insert(table.peeled(*ty));
                }
                _ => {}
            }
        }
    }
}

/// Detects `NativeVecFromRawParts(ptr, ..)` sites whose pointer argument traces locally through
/// pure forwarding ops (`Copy`/`Move`/`Cast`/`Field`) to an `OpKind::Deref(p)` where `p` is NOT a
/// local `Cell`/`Value` borrow — guaranteeing `verify_vec_from_raw_parts_tier_a_only` disqualifies
/// the resulting `Vec<T, Global>` type when non-RC raw allocations are reachable.
fn collect_non_local_deref_vec_from_raw_tys(
    func: &Func,
    table: &TypeTable,
    out: &mut BTreeSet<TypeId>,
) {
    let has_from_raw = func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                    ..
                }
            )
        })
    });
    if !has_from_raw {
        return;
    }

    let n = func.values.len();
    let mut def_op: Vec<Option<&crate::jir::repr::Op>> = vec![None; n];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = def_op.get_mut(res.0 as usize) {
                    *slot = Some(op);
                }
            }
        }
    }

    let is_local_borrow = |mut p: ValueId| -> bool {
        for _ in 0..8 {
            let Some(op) = def_op.get(p.0 as usize).copied().flatten() else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => p = *s,
                OpKind::BorrowView {
                    root: Root::Cell(_) | Root::Value(_),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(_) | Root::Value(_),
                    path,
                    ..
                } if path.is_empty() => return true,
                _ => return false,
            }
        }
        false
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(&ptr_arg) = args.first() else {
                continue;
            };
            let Some(res_ty) = op.result.and_then(|r| func.ty(r)) else {
                continue;
            };
            let peeled = table.peeled(res_ty);
            if !crate::analysis::heap::is_global_vec_ty(table, peeled) {
                continue;
            }
            let mut cur = ptr_arg;
            let mut hits_non_local_deref = false;
            for _ in 0..16 {
                let Some(def) = def_op.get(cur.0 as usize).copied().flatten() else {
                    break;
                };
                match &def.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Field { base: s, .. } => cur = *s,
                    OpKind::Deref(p) => {
                        if !is_local_borrow(*p) {
                            hits_non_local_deref = true;
                        }
                        break;
                    }
                    _ => break,
                }
            }
            if hits_non_local_deref {
                out.insert(peeled);
            }
        }
    }
}

/// True iff `callee_func` is the tiny 1-block pure `mires_vec_as_slice` / `mires_vec_as_mut_slice`
/// body that projects `(v.buf.ptr(), v.len)` into `Intrinsic("aggregate_raw_ptr")`.
fn callee_is_trivial_vec_as_slice_wrapper(
    callee_func: &Func,
    callee_interns: InternsView<'_>,
) -> bool {
    if callee_func.blocks.len() != 1 || callee_func.has_invoke() {
        return false;
    }
    let block = &callee_func.blocks[RBlockId(0)];
    if block.plain_ops.len() > 16 || !matches!(block.term, RTerm::Return(Some(_))) {
        return false;
    }
    let mut has_agg_raw_ptr = false;
    for op in &block.plain_ops {
        match &op.kind {
            OpKind::Deref(_)
            | OpKind::Field { .. }
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. } => {}
            OpKind::Intrinsic { name, .. }
                if callee_interns.str(*name) == Some("aggregate_raw_ptr") =>
            {
                has_agg_raw_ptr = true;
            }
            _ => return false,
        }
    }
    has_agg_raw_ptr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::callgraph;
    use crate::jir::interns::Interns;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{BlockTarget, FuncBuilder, OpKind, PreAbi, RCallee, RTerm, SwitchCase};
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, InlineHint, ItemId, Signature, StandardOperation,
        TypeId,
    };
    use crate::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
    };
    use crate::lower::js::host::ItemIndex;
    use crate::opt::inline::{run_with_config, InlineConfig, Metadata};
    use std::borrow::Cow;
    use std::num::NonZeroU64;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end mutual-SCC wrapper inlining and SliceContainsU8 protection fixture"
    )]
    fn non_scc_caller_inlines_small_mutual_scc_wrapper_and_protects_slice_contains_u8() {
        const I32: TypeId = TypeId(1);
        const O: OriginId = OriginId(0);
        let item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(I32)
            },
        });
        let eval_sym = interns.intern_str("eval_core");
        let wrap_sym = interns.intern_str("eval_wrapper");
        let contains_sym = interns.intern_str("slice_contains_u8");

        let mk_sig = |hint: InlineHint| Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                inline: hint,
                ..AbiSignature::default()
            },
        };

        // `eval_wrapper` (small #[inline] non-self-recursive wrapper in SCC {eval_core, eval_wrapper})
        let mut wb = FuncBuilder::new(item(2), mk_sig(InlineHint::Hint));
        let wp = wb.param(I32, O);
        let wcall = wb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(1),
                    link_name: eval_sym,
                },
                args: vec![wp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wcall)));
        let wrap_func = wb.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        // `eval_core` calls `eval_wrapper` (completing mutual-recursion SCC)
        let mut eb = FuncBuilder::new(item(1), mk_sig(InlineHint::None));
        let ep = eb.param(I32, O);
        let b_base = eb.block();
        let b_rec = eb.block();
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: ep,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, b_base)],
                default: BlockTarget::bare(b_rec),
            },
        );
        eb.terminate(b_base, RTerm::Return(Some(ep)));
        let ecall = eb.op(
            b_rec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: wrap_sym,
                },
                args: vec![ep],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        eb.terminate(b_rec, RTerm::Return(Some(ecall)));
        let eval_func = eb.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        // `slice_contains_u8`: trivial callee tagged with `StandardOperation::SliceContainsU8`
        let mut sb = FuncBuilder::new(item(4), mk_sig(InlineHint::Hint));
        let sp = sb.param(I32, O);
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sp)));
        let contains_func = sb.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        // External non-SCC caller `cmp_closure` calls `eval_wrapper` twice AND calls `slice_contains_u8`
        let mut cb = FuncBuilder::new(item(3), mk_sig(InlineHint::None));
        let cp = cb.param(I32, O);
        let c1 = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: wrap_sym,
                },
                args: vec![cp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        let c2 = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: wrap_sym,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        let c3 = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(4),
                    link_name: contains_sym,
                },
                args: vec![c2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::SliceContainsU8),
            },
            I32,
            O,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c3)));
        let cmp_func = cb.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        let e_name = JsName::new("eval_core".to_owned());
        let w_name = JsName::new("eval_wrapper".to_owned());
        let c_name = JsName::new("cmp_closure".to_owned());
        let s_name = JsName::new("slice_contains_u8".to_owned());

        let mut funcs = BTreeMap::from([
            (e_name.clone(), Ok(eval_func)),
            (w_name.clone(), Ok(wrap_func)),
            (c_name.clone(), Ok(cmp_func)),
            (s_name.clone(), Ok(contains_func)),
        ]);
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        assert!(graph.recursive(&e_name) && graph.recursive(&w_name));
        assert!(!graph.recursive(&c_name));
        assert!(in_same_scc(&graph, &e_name, &w_name));
        assert!(!in_same_scc(&graph, &c_name, &w_name));

        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    Metadata {
                        universe: &interns,
                        interns: Cow::Borrowed(&interns),
                        origins: None,
                        header: None,
                        summary: None,
                    },
                )
            })
            .collect();
        // `eval_core` is large (2_400 B), `eval_wrapper` is small (120 B), `slice_contains_u8` is tiny (40 B).
        let sizes = BTreeMap::from([
            (e_name.clone(), 2_400),
            (w_name, 120),
            (c_name.clone(), 300),
            (s_name, 40),
        ]);
        let stats = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, _| {
                    let calls = func
                        .blocks
                        .iter()
                        .flat_map(|b| b.all_ops())
                        .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                        .count() as u64;
                    let base = if name == &e_name { 2_400 } else { 120 };
                    Some((base + calls * 32, BTreeSet::new()))
                },
                // Neither `eval_core` nor `eval_wrapper` has a sole referrer.
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 50_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: true,
            },
        );
        assert_eq!(
            stats.applied, 3,
            "external non-SCC caller should inline both wrapper calls and eval_core should collapse eval_wrapper into direct self-recursion (declined={:?})",
            stats.declined
        );
        let eval_after = funcs[&e_name].as_ref().unwrap();
        let eval_calls_wrapper = eval_after
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { item: id, .. },
                        ..
                    } if *id == item(2)
                )
            })
            .count();
        let eval_calls_self = eval_after
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { item: id, .. },
                        ..
                    } if *id == item(1)
                )
            })
            .count();
        assert_eq!(
            eval_calls_wrapper, 0,
            "eval_core should collapse small acyclic eval_wrapper"
        );
        assert_eq!(
            eval_calls_self, 1,
            "eval_core should become direct self-recursion after collapsing eval_wrapper"
        );
        let cmp_after = funcs[&c_name].as_ref().unwrap();
        let mut calls_wrapper = 0usize;
        let mut calls_eval = 0usize;
        let mut calls_contains = 0usize;
        for blk in &cmp_after.blocks {
            for op in blk.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item: id, .. },
                    ..
                } = &op.kind
                {
                    if *id == item(2) {
                        calls_wrapper += 1;
                    } else if *id == item(1) {
                        calls_eval += 1;
                    } else if *id == item(4) {
                        calls_contains += 1;
                    }
                }
            }
        }
        assert_eq!(
            calls_wrapper, 0,
            "eval_wrapper must be inlined into cmp_closure"
        );
        assert_eq!(
            calls_eval, 2,
            "cmp_closure must now call eval_core directly twice"
        );
        assert_eq!(
            calls_contains, 1,
            "SliceContainsU8 must stay protected even under fat_str=true"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained SSA fixture verifying NativeVecAsSlice inline gating across enabled and disabled NativeVec modes"
    )]
    fn inlines_mires_vec_as_slice_only_when_native_vec_provably_disabled() {
        use crate::jir::decline::Decline;
        use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey, PointerForm};
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::opt::inline::{run_with_config, InlineConfig, Metadata};
        use std::borrow::Cow;
        use std::num::NonZeroU64;

        const O: OriginId = OriginId(0);
        const U32: TypeId = TypeId(1);
        const VEC_U32: TypeId = TypeId(2);
        const REF_VEC_U32: TypeId = TypeId(3);
        const PTR_U32: TypeId = TypeId(4);
        const SLICE_U32: TypeId = TypeId(5);
        const REF_SLICE_U32: TypeId = TypeId(6);

        let item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: n,
            },
            instantiation: 0,
        };

        let mut interns = Interns::new();
        let f_buf = interns.intern_str("buf");
        let f_len = interns.intern_str("len");
        let s_agg_raw = interns.intern_str("aggregate_raw_ptr");
        let s_as_slice = interns.intern_str("alloc$vec$mires_vec_as_slice$h1");
        let s_raw_alloc = interns.intern_str("__rust_alloc");

        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(U32),
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(PTR_U32)
            },
        });
        let vec_name = interns.intern_str("Vec");
        interns.intern_type(TypeDescriptor {
            id: VEC_U32,
            name: Some(vec_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![U32],
                abi: crate::jir::types::NominalAbi::Rust,
                boundary: crate::jir::types::PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: vec_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_buf),
                            ty: PTR_U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_len),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: crate::jir::types::StructMeta {
                        candidate: crate::jir::types::StructCandidate::Vec(
                            crate::jir::types::HeapAllocator::Global,
                        ),
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(VEC_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_VEC_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(REF_VEC_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(SLICE_U32),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(REF_SLICE_U32)
            },
        });

        let as_slice_sig = Signature {
            arguments: vec![REF_VEC_U32],
            result: REF_SLICE_U32,
            abi: AbiSignature {
                parameters: 1,
                inline: InlineHint::Never,
                ..AbiSignature::default()
            },
        };
        let mut sb = FuncBuilder::new(item(1), as_slice_sig);
        let p_vec = sb.param(REF_VEC_U32, O);
        let deref_v = sb.op(FuncBuilder::ENTRY, OpKind::Deref(p_vec), VEC_U32, O);
        let ptr_f = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: deref_v,
                variant: None,
                field: 0,
            },
            PTR_U32,
            O,
        );
        let len_f = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: deref_v,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let agg_raw = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_agg_raw,
                types: vec![SLICE_U32],
                fallback: None,
                args: vec![ptr_f, len_f],
                track_caller: CallerLocation::None,
            },
            REF_SLICE_U32,
            O,
        );
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg_raw)));
        let as_slice_func = sb.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        let caller_sig = Signature {
            arguments: vec![REF_VEC_U32],
            result: REF_SLICE_U32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut cb = FuncBuilder::new(item(2), caller_sig);
        let cv = cb.param(REF_VEC_U32, O);
        let sl = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(1),
                    link_name: s_as_slice,
                },
                args: vec![cv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            REF_SLICE_U32,
            O,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl)));
        let caller_func = cb.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        let alloc_sig = Signature {
            arguments: vec![U32, U32],
            result: PTR_U32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut ab = FuncBuilder::new(item(3), alloc_sig);
        let a0 = ab.param(U32, O);
        let a1 = ab.param(U32, O);
        let p = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    symbol: s_raw_alloc,
                },
                args: vec![a0, a1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PTR_U32,
            O,
        );
        ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        let raw_alloc_func = ab.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        let mut items = ItemIndex::new();
        items.insert(
            item(1),
            ItemEntry {
                name: "alloc$vec$mires_vec_as_slice$h1".to_owned(),
                params: Some(1),
                result: Some(REF_SLICE_U32),
                arguments: vec![REF_VEC_U32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::NativeVecAsSlice),
            },
        );

        let c_name = JsName::new("caller".to_owned());
        let s_name = JsName::new("alloc$vec$mires_vec_as_slice$h1".to_owned());
        let a_name = JsName::new("hashbrown$raw_alloc".to_owned());
        let fb_name = JsName::new("fallback_fn".to_owned());

        let run_case = |with_non_native_proof: bool| {
            let mut funcs = BTreeMap::from([
                (c_name.clone(), Ok(caller_func.clone())),
                (s_name.clone(), Ok(as_slice_func.clone())),
            ]);
            if with_non_native_proof {
                funcs.insert(a_name.clone(), Ok(raw_alloc_func.clone()));
                funcs.insert(
                    fb_name.clone(),
                    Err(Decline::Proof(crate::decline::ProofDecline::Witness)),
                );
            }
            let interns_map: BTreeMap<JsName, &Interns> =
                funcs.keys().map(|name| (name.clone(), &interns)).collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|name| {
                    (
                        name.clone(),
                        Metadata {
                            universe: &interns,
                            interns: Cow::Borrowed(&interns),
                            origins: None,
                            header: None,
                            summary: None,
                        },
                    )
                })
                .collect();
            let sizes = BTreeMap::from([
                (c_name.clone(), 200),
                (s_name.clone(), 60),
                (a_name.clone(), 60),
            ]);
            let stats = run_with_config(
                &mut funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: &items,
                    measure: &|name, func, _| {
                        let calls = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                            .count() as u64;
                        let base = if name == &c_name { 180 } else { 60 };
                        Some((base + calls * 20, BTreeSet::new()))
                    },
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 20_000,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
            );
            (stats, funcs[&c_name].as_ref().unwrap().clone())
        };

        // Case 1 (NativeVec active): `mires_vec_as_slice` MUST stay protected at semantic boundary!
        let (stats_native, _) = run_case(false);
        assert_eq!(
            stats_native.applied, 0,
            "NativeVec-active program must NOT inline mires_vec_as_slice (declined={:?})",
            stats_native.declined
        );
        assert_eq!(
            stats_native
                .declined
                .get("inline.semantic-boundary")
                .copied()
                .unwrap_or(0),
            1
        );

        // Case 2 (NativeVec provably disabled via fallback_fn + non-RC raw alloc): MUST inline!
        let (stats_non_native, caller_after) = run_case(true);
        assert_eq!(
            stats_non_native.applied, 1,
            "provably non-NativeVec program must inline mires_vec_as_slice (declined={:?})",
            stats_non_native.declined
        );
        assert!(
            caller_after.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(op.kind, OpKind::Intrinsic { name, .. } if interns.str(name) == Some("aggregate_raw_ptr"))
                })
            }),
            "inlined caller must expose aggregate_raw_ptr directly"
        );
    }
}
