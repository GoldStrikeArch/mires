//! Call-site discovery and eligibility filtering inside one caller [`Func`].

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{Func, OpKind, RAssertMessage, RBlockId, RCallee, RTerm, ValueId};
use crate::jir::semantic::CallSemantic;

use super::cost::CostPolicy;
use super::driver::{CallSiteAbi, InternsResolver, SiteLookup};
use super::eligibility::{
    callee_has_host_boundary, callee_has_only_noop_invokes, callee_invoke_safe,
    callee_retargets_collide, count_direct_sites, count_item_refs, directly_calls_self,
    has_non_baseline_carrier, has_origin_sensitive_slice_align_cast, is_const_char_arg,
    is_core_encode_utf8_const_link_name, is_core_ptr_swap_nonoverlapping_link_name,
    is_core_slice_align_to_link_name, is_core_slice_cmp_link_name, is_core_slice_reverse_link_name,
    is_core_slice_revswap_link_name, is_direct_alloc_call, is_host_boundary_op,
    is_protected_primitive_slice_cmp, is_ta_vec_resize_receiver, is_u16_utf16_str_op_site,
    location_param_fields, unused_caller_location,
};
use super::remap::{InternsView, MetaRef};
use super::{is_pre_repr_protected_map_callee, InlineConfig, InlineDecline, InlineStats, Site};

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
    pub(super) fn collect_sites(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: MetaRef<'_>,
        lookup: SiteLookup<'_, '_>,
        mut stats: Option<&mut InlineStats>,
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
        let caller_locally_requires_bytes = !self.config.fat_str
            && crate::analysis::host_str_region::func_locally_requires_bytes(func, caller_interns);
        let caller_requires_bytes =
            self.config.allow_std_post_repr && caller_locally_requires_bytes;
        let caller_preserve_host_str = !self.config.fat_str
            && crate::analysis::host_str_region::env_enabled()
            && !caller_locally_requires_bytes
            && crate::analysis::host_str_region::func_has_host_win_or_non_bridgeable_str_sig(
                func,
                caller_interns,
            );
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
            caller_requires_bytes,
            caller_preserve_host_str,
        };
        let mut sites = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            for op_index in 0..block.op_count() {
                match self.evaluate_call_site(&cx, block_id, op_index) {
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
    pub(super) fn evaluate_call_site(
        &self,
        cx: &CollectSiteCx<'_, '_>,
        block_id: RBlockId,
        op_index: usize,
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
        if !self.call_semantic_allowed(
            cx.func,
            cx.caller_interns,
            semantic,
            args,
            cx.caller_requires_bytes,
        ) || semantic.is_host()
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
        if self.recursive.contains(&callee) && !self.can_inline_recursive_callee(cx, &callee, name)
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
        if is_invoke && !callee_invoke_safe(callee_func, callee_interns) {
            return Some(Err(InlineDecline::ExceptionalControlFlow));
        }
        if cx
            .caller_retargets
            .is_some_and(|retargets| callee_retargets_collide(callee_func, retargets))
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        if callee_func.sig.abi.inline.is_never() {
            return Some(Err(InlineDecline::Never));
        }
        if cx.caller_preserve_host_str {
            let callee_base = callee_interns.base_interns();
            if crate::analysis::host_str_region::is_sig_h2b_bridgeable(
                &callee_func.sig,
                &callee_base.types,
            ) && crate::analysis::host_str_region::func_locally_requires_bytes(
                callee_func,
                callee_base,
            ) {
                return Some(Err(InlineDecline::SemanticBoundary));
            }
        }
        if self.is_protected_callee(
            &callee,
            callee_func,
            callee_interns,
            callee_metadata.origins.is_none(),
            cx.caller_requires_bytes,
        ) || self.is_protected_const_encode_utf8_site(
            cx.func,
            block_id,
            callee.as_str(),
            callee_func,
            args,
        ) || (cx.caller_has_c0_anchor
            && self.is_c0_memoizable_derived_helper(callee_func, callee_interns))
            || self.is_looping_react_element_builder(cx, callee_func, callee_interns)
        {
            return Some(Err(InlineDecline::SemanticBoundary));
        }
        let is_sole_caller = (self.config.sole_referrer)(&callee, cx.caller);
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
            host_boundary: callee_has_host_boundary(callee_func, callee_interns, speed),
        }))
    }

    /// Whether a direct call's [`CallSemantic`] is eligible for inlining in this phase.
    pub(super) fn call_semantic_allowed(
        &self,
        func: &Func,
        caller_interns: &Interns,
        semantic: &CallSemantic,
        args: &[ValueId],
        caller_requires_bytes: bool,
    ) -> bool {
        let speed = self.is_speed();
        match semantic {
            CallSemantic::Ordinary => true,
            CallSemantic::Standard(std_op) if std_op.is_type_id_cmp() => true,
            CallSemantic::RawParts if self.config.allow_std_post_repr => true,
            // A `str` identity (`js-str=bytes` only) stays a call: `lower/js/call.rs` spells it as
            // the string operation it is, which inlining its body would take away.
            CallSemantic::Standard(std_op)
                if (!self.config.fat_str
                    && (std_op.is_str()
                        || std_op.is_native_string()
                        || std_op.is_fast_str_op()))
                    || matches!(
                        std_op,
                        crate::jir::semantic::StandardOperation::SliceContainsU8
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
                        && !caller_requires_bytes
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
                        ))
                    && !(speed
                        && *std_op == crate::jir::semantic::StandardOperation::VecResize
                        && args.first().is_some_and(|&recv| {
                            is_ta_vec_resize_receiver(caller_interns, func.values[recv].ty)
                        }))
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
    /// recursion SCC in two bounded, cycle-free cases:
    ///
    /// 1. **Intra-SCC sole-caller flattening:** `callee` is called once from its sole referrer,
    ///    turning mutual recursion into direct self-recursion on `caller` and eliminating `callee`.
    /// 2. **External (non-SCC) wrapper unfolding:** `caller` sits strictly outside `callee`'s SCC
    ///    (`scc(caller) != scc(callee)`), and `callee` fits the small/hinted wrapper footprint,
    ///    unfolding one wrapper step at the SCC entry boundary without creating a cycle.
    pub(super) fn can_inline_recursive_callee(
        &self,
        cx: &CollectSiteCx<'_, '_>,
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
        if (self.config.sole_referrer)(callee, cx.caller)
            && !self.is_mutual_callee_inlined(callee)
            && cx.direct_site_counts.get(name).copied().unwrap_or(0) == 1
        {
            return true;
        }
        if in_same_scc(self.config.graph, cx.caller, callee) {
            return false;
        }
        let callee_bytes = self.config.sizes.get(callee).copied().unwrap_or(u64::MAX);
        let wrapper_limit = if cf.sig.abi.inline.is_always() {
            super::SPEED_INLINE_ALWAYS_FOOTPRINT
        } else if cf.sig.abi.inline.is_hint() {
            super::SPEED_INLINE_HINT_FOOTPRINT
        } else {
            super::SPEED_SHARED_CALLEE_FOOTPRINT
        };
        callee_bytes <= wrapper_limit
    }

    /// Whether `callee` is a protected container drop glue or standard operation whose identity
    /// must remain intact as a direct call boundary.
    pub(super) fn is_protected_callee(
        &self,
        callee: &JsName,
        callee_func: &Func,
        callee_interns: InternsView<'_>,
        origins_omitted: bool,
        caller_requires_bytes: bool,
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
                .and_then(|pt| base_types.get(pt))
                .is_some_and(|d| {
                    (!self.config.fat_str
                        && d.candidate()
                            == mires_object::jir::types::RepresentationCandidate::String)
                        || (d.candidate() == mires_object::jir::types::RepresentationCandidate::Vec
                            && d.allocator() == mires_object::jir::types::AllocatorIdentity::Global)
                });
        let callee_standard = self
            .config
            .items
            .get(&callee_func.item)
            .and_then(|e| e.standard);
        let is_pre_repr_map_callee = !self.config.allow_std_post_repr
            && is_pre_repr_protected_map_callee(
                callee,
                callee_func,
                callee_interns.base_interns(),
                callee_standard,
            );
        let is_origin_sensitive_align_to = origins_omitted
            && ((self
                .config
                .items
                .get(&callee_func.item)
                .is_some_and(|e| e.is_core)
                && is_core_slice_align_to_link_name(callee.as_str()))
                || has_origin_sensitive_slice_align_cast(callee_func, callee_interns));
        is_protected_drop_glue
            || is_pre_repr_map_callee
            || is_origin_sensitive_align_to
            || self.is_static_protected_standard_callee(
                callee_func,
                callee_interns,
                caller_requires_bytes,
            )
            || self.is_protected_core_slice_op(callee.as_str(), callee_func, callee_interns)
    }

    /// Protects authenticated `core` slice/pointer operations lowered directly by `lower/js/call/slice_ops.rs`
    /// (`slice::reverse`, `slice::reverse::revswap`, `ptr::swap_nonoverlapping`, and non-`u8` primitive
    /// `slice::cmp` / `SliceOrd::compare`) so bottom-up inlining does not splice their slow generic bodies
    /// before direct lowering runs.
    pub(super) fn is_protected_core_slice_op(
        &self,
        callee_name: &str,
        callee_func: &Func,
        callee_interns: InternsView<'_>,
    ) -> bool {
        if callee_func.sig.abi.caller_location
            || !self
                .config
                .items
                .get(&callee_func.item)
                .is_some_and(|e| e.is_core)
        {
            return false;
        }
        is_core_slice_reverse_link_name(callee_name)
            || is_core_slice_revswap_link_name(callee_name)
            || is_core_ptr_swap_nonoverlapping_link_name(callee_name)
            || (is_core_slice_cmp_link_name(callee_name)
                && is_protected_primitive_slice_cmp(callee_func, callee_interns.base_types()))
    }

    /// Keeps constant-char `core::char::methods::{encode_utf8_raw,encode_utf8}` sites intact under
    /// `js-str=bytes` so `str_ops::try_lower_encode_utf8_raw` can fold and elide the `[0u8; 4]`
    /// scratch buffer, while still allowing dynamic-char sites to inline normally.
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
        caller_requires_bytes: bool,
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
                        && !caller_requires_bytes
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
                        ))
                    || (speed
                        && op == crate::jir::semantic::StandardOperation::VecResize
                        && callee_func.sig.arguments.first().is_some_and(|&arg_ty| {
                            is_ta_vec_resize_receiver(callee_interns.base_interns(), arg_ty)
                        }))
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

        if callee.has_invoke() && !(speed && callee_has_only_noop_invokes(callee)) {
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
                _ if !allow_host_boundary && is_host_boundary_op(&op.kind, interns, speed) => {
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
        if let Some(&p0) = callee_func.blocks[RBlockId(0)].params.first() {
            let mut ty = callee_func.values[p0].ty;
            for _ in 0..3 {
                let Some(desc) = types.get(types.peeled(ty)) else {
                    break;
                };
                match &desc.kind {
                    crate::jir::types::TypeKind::Closure { .. } => return false,
                    crate::jir::types::TypeKind::Reference { pointee, .. }
                    | crate::jir::types::TypeKind::RawPointer { pointee, .. } => ty = *pointee,
                    _ => break,
                }
            }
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
                && desc.js.pointer_form.is_none()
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
        if let Some(&p0) = callee_func.blocks[RBlockId(0)].params.first() {
            let mut ty = callee_func.values[p0].ty;
            for _ in 0..3 {
                let Some(desc) = types.get(types.peeled(ty)) else {
                    break;
                };
                match &desc.kind {
                    crate::jir::types::TypeKind::Closure { .. } => return false,
                    crate::jir::types::TypeKind::Reference { pointee, .. }
                    | crate::jir::types::TypeKind::RawPointer { pointee, .. } => ty = *pointee,
                    _ => break,
                }
            }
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
fn in_same_scc(graph: &crate::analysis::callgraph::Callgraph, a: &JsName, b: &JsName) -> bool {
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
    pub(super) caller_requires_bytes: bool,
    pub(super) caller_preserve_host_str: bool,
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
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::lower::js::host::ItemIndex;
    use crate::opt::inline::{run_with_config, InlineConfig, Metadata};
    use std::borrow::Cow;
    use std::num::NonZeroU64;

    #[test]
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
                int: Some(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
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
            stats.applied, 2,
            "external non-SCC caller should inline both calls to small mutual-SCC wrapper (declined={:?})",
            stats.declined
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
}
