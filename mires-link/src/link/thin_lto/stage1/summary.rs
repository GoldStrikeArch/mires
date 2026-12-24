//! Dense S2 `ThinSummary` scanning, global flag solving, sole-caller detection, and CHA digests.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, DefinitionId, HostPayload, StandardOperation, Terminator,
};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::partition_facts::{self as heap_partition_facts, PartitionHeapFacts};
use crate::analysis::heap::{HeapPlan, RawAllocReach, ThinSummaryHeapInput, TypedHeapMode};
use crate::analysis::str_provenance::StrProvenanceMode;
use crate::item::{JsName, LinkItem};
use crate::jir::summary::{
    ItemSummary, PhysicalSummary, ThinFlags, ThinSummary, PHYSICAL_SUMMARY_FORMAT,
};
use crate::link::compile::StrProvState;
use crate::link::partition;
use crate::lower::js::ptr::cast_partition_facts as ecast_partition_facts;
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opt::devirtualize::{ChaTargets, MAX_CHA_COLLECT_VTABLES};
use crate::opts::{Opts, Profile};
use crate::plan::enum_repr::partition_facts::{self, PartitionReprFacts};
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::buckets::FastStrMap;
use super::keys::{hash_opt_hash, hash_str};
use super::slices::SliceBuildCtx;

// -------------------------------------------------------------------------------------------
// Summary-only whole-program scan
// -------------------------------------------------------------------------------------------

pub(super) const NO_REFERRER: u32 = 0;
pub(super) const MULTI_REFERRER: u32 = u32::MAX;
pub(super) const NO_SOLE_CALLER: u32 = 0;

/// Compact per-callee referrer summary replacing whole-program `referrers` and
/// `direct_callees_by_caller` string maps with 8 bytes per reachable item.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CalleeRefInfo {
    /// `NO_REFERRER` = none, `1..=n` = unique live referrer `(idx + 1)`, `MULTI_REFERRER` = 2+.
    pub(super) unique_referrer: u32,
    /// Whether `unique_referrer` is an `ItemKind::Fn` with a direct `call_count > 0` edge.
    pub(super) unique_is_direct_fn: bool,
    /// Whether any live referrer belongs to a partition other than this callee's partition.
    pub(super) has_external_referrer: bool,
}

impl CalleeRefInfo {
    #[inline]
    fn record(&mut self, caller_idx: u32, same_partition: bool, is_direct_fn: bool) {
        if !same_partition {
            self.has_external_referrer = true;
        }
        let encoded = caller_idx + 1;
        if self.unique_referrer == NO_REFERRER {
            self.unique_referrer = encoded;
            self.unique_is_direct_fn = is_direct_fn;
        } else if self.unique_referrer == encoded {
            self.unique_is_direct_fn |= is_direct_fn;
        } else {
            self.unique_referrer = MULTI_REFERRER;
            self.unique_is_direct_fn = false;
        }
    }

    #[inline]
    pub(super) fn all_referrers_local(self) -> bool {
        self.unique_referrer != NO_REFERRER && !self.has_external_referrer
    }

    #[inline]
    fn sole_direct_fn_caller(self) -> Option<u32> {
        if self.unique_referrer != NO_REFERRER
            && self.unique_referrer != MULTI_REFERRER
            && self.unique_is_direct_fn
        {
            Some(self.unique_referrer - 1)
        } else {
            None
        }
    }
}

pub(super) enum ChaVtableAccum {
    Small(Vec<u32>),
    Overflow,
}

/// Bitset of boolean flags accumulated across Stage 1 summary chunks.
///
/// Every bit uses disjunction (`|=`): `ANY_MISSING_ABI` stores the negation of
/// `all_have_abi`, so [`SummaryFlags::default`] is zero-initialized and
/// [`SummaryFlags::merge`] is a single bitwise OR plus `total_type_id_fns` sum.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct SummaryBits(u32);

impl SummaryBits {
    pub(super) const ANY_MISSING_SUMMARY: Self = Self(1 << 0);
    pub(super) const ANY_MISSING_ABI: Self = Self(1 << 1);
    pub(super) const ANY_USES_JS_PANIC_ERROR: Self = Self(1 << 2);
    pub(super) const ANY_NON_STD_STR_PROV_SINK: Self = Self(1 << 3);
    pub(super) const ANY_TYPE_ID: Self = Self(1 << 4);
    pub(super) const HOOK_INSTALL_REACHABLE: Self = Self(1 << 5);
    pub(super) const ANY_RAW_BYTE_DEREF: Self = Self(1 << 6);
    pub(super) const ANY_HOST_OR_ZOMBIE: Self = Self(1 << 7);
    pub(super) const ANY_CHA_GLOBAL_INCOMPLETE: Self = Self(1 << 8);
    pub(super) const ANY_GLOBAL_ALLOC: Self = Self(1 << 9);
    pub(super) const ANY_NON_RC_ALLOC: Self = Self(1 << 10);
    pub(super) const ANY_BOX_OR_UNSIZE: Self = Self(1 << 11);
    pub(super) const ANY_INT_TO_PTR: Self = Self(1 << 12);
    pub(super) const ANY_TOUCHES_VEC_INTERNALS: Self = Self(1 << 13);
    pub(super) const ANY_TOUCHES_STRING_INTERNALS: Self = Self(1 << 14);
    pub(super) const ANY_VTABLE_MISSING_FACT: Self = Self(1 << 15);

    #[inline]
    pub(super) const fn contains(self, bit: Self) -> bool {
        (self.0 & bit.0) == bit.0
    }

    #[inline]
    pub(super) fn insert(&mut self, bit: Self) {
        self.0 |= bit.0;
    }

    #[inline]
    pub(super) fn set_if(&mut self, bit: Self, cond: bool) {
        if cond {
            self.0 |= bit.0;
        }
    }
}

/// Monoid of scalar flags and counters accumulated across Stage 1 summary chunks.
///
/// Shared by [`ChunkScan`] and [`SummaryScan`] so adding a new flag requires updating one bit
/// constant on [`SummaryBits`]; [`SummaryFlags::merge`] automatically combines all bits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct SummaryFlags {
    bits: SummaryBits,
    pub(super) total_type_id_fns: usize,
}

impl SummaryFlags {
    #[inline]
    pub(super) fn set(&mut self, bit: SummaryBits) {
        self.bits.insert(bit);
    }

    #[inline]
    pub(super) fn set_if(&mut self, bit: SummaryBits, cond: bool) {
        self.bits.set_if(bit, cond);
    }

    #[inline]
    pub(super) const fn contains(self, bit: SummaryBits) -> bool {
        self.bits.contains(bit)
    }

    #[inline]
    pub(super) const fn any_missing_summary(self) -> bool {
        self.contains(SummaryBits::ANY_MISSING_SUMMARY)
    }

    #[inline]
    pub(super) const fn all_have_abi(self) -> bool {
        !self.contains(SummaryBits::ANY_MISSING_ABI)
    }

    #[inline]
    pub(super) const fn any_uses_js_panic_error(self) -> bool {
        self.contains(SummaryBits::ANY_USES_JS_PANIC_ERROR)
    }

    #[inline]
    pub(super) const fn any_non_std_str_prov_sink(self) -> bool {
        self.contains(SummaryBits::ANY_NON_STD_STR_PROV_SINK)
    }

    #[inline]
    pub(super) const fn any_type_id(self) -> bool {
        self.contains(SummaryBits::ANY_TYPE_ID)
    }

    #[inline]
    pub(super) const fn hook_install_reachable(self) -> bool {
        self.contains(SummaryBits::HOOK_INSTALL_REACHABLE)
    }

    #[inline]
    pub(super) const fn any_raw_byte_deref(self) -> bool {
        self.contains(SummaryBits::ANY_RAW_BYTE_DEREF)
    }

    #[inline]
    pub(super) const fn any_host_or_zombie(self) -> bool {
        self.contains(SummaryBits::ANY_HOST_OR_ZOMBIE)
    }

    #[inline]
    pub(super) const fn any_cha_global_incomplete(self) -> bool {
        self.contains(SummaryBits::ANY_CHA_GLOBAL_INCOMPLETE)
    }

    #[inline]
    pub(super) const fn any_global_alloc(self) -> bool {
        self.contains(SummaryBits::ANY_GLOBAL_ALLOC)
    }

    #[inline]
    pub(super) const fn any_non_rc_alloc(self) -> bool {
        self.contains(SummaryBits::ANY_NON_RC_ALLOC)
    }

    #[inline]
    pub(super) const fn any_box_or_unsize(self) -> bool {
        self.contains(SummaryBits::ANY_BOX_OR_UNSIZE)
    }

    #[inline]
    pub(super) const fn any_int_to_ptr(self) -> bool {
        self.contains(SummaryBits::ANY_INT_TO_PTR)
    }

    #[inline]
    pub(super) const fn any_touches_vec_internals(self) -> bool {
        self.contains(SummaryBits::ANY_TOUCHES_VEC_INTERNALS)
    }

    #[inline]
    pub(super) const fn any_touches_string_internals(self) -> bool {
        self.contains(SummaryBits::ANY_TOUCHES_STRING_INTERNALS)
    }

    #[inline]
    pub(super) const fn any_vtable_missing_fact(self) -> bool {
        self.contains(SummaryBits::ANY_VTABLE_MISSING_FACT)
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.bits.0 |= other.bits.0;
        self.total_type_id_fns += other.total_type_id_fns;
    }
}

#[derive(Default)]
pub(super) struct SummaryScan {
    pub(super) flags: SummaryFlags,
    pub(super) str_prov_sink_candidates: Vec<u32>,
    pub(super) vtables_from_summary: BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    pub(super) drop_glue_from_summary: BTreeMap<TypeId, JsName>,
    pub(super) cha_slots: BTreeMap<DefinitionId, ChaVtableAccum>,
    pub(super) disqualified_traits: BTreeSet<DefinitionId>,
    pub(super) callee_refs: Vec<CalleeRefInfo>,
    pub(super) self_recursive: Vec<bool>,
}

#[derive(Default)]
pub(super) struct ChunkScan {
    pub(super) flags: SummaryFlags,
    pub(super) str_prov_sink_candidates: Vec<u32>,
    pub(super) self_rec: Vec<u32>,
    pub(super) ref_edges: Vec<(u32, u32, bool)>,
    pub(super) vtables: Vec<((TypeId, Option<DefinitionId>), u32)>,
    pub(super) drop_glues: Vec<(TypeId, u32)>,
    pub(super) cha_vtables: Vec<(DefinitionId, u32)>,
    pub(super) disqualified_traits: Vec<DefinitionId>,
}

/// Compact bitset of whole-program boolean decisions shared by [`GlobalDecisions`] and
/// [`super::ThinLtoPlan`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct GlobalDecisionFlags(u8);

impl GlobalDecisionFlags {
    pub(crate) const EMPTY: Self = Self(0);
    pub(crate) const TRACK_PANIC_UNWIND: Self = Self(1 << 0);
    pub(crate) const PLAIN_BOX_ONLY: Self = Self(1 << 1);
    pub(crate) const HAS_INT_TO_PTR: Self = Self(1 << 2);
    pub(crate) const ANY_MISSING_SUMMARY: Self = Self(1 << 3);

    #[inline]
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub(crate) fn set(&mut self, flag: Self, enabled: bool) {
        if enabled {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }

    #[inline]
    pub(crate) const fn track_panic_unwind(self) -> bool {
        self.contains(Self::TRACK_PANIC_UNWIND)
    }

    #[inline]
    pub(crate) const fn plain_box_only(self) -> bool {
        self.contains(Self::PLAIN_BOX_ONLY)
    }

    #[inline]
    pub(crate) const fn has_int_to_ptr(self) -> bool {
        self.contains(Self::HAS_INT_TO_PTR)
    }

    #[inline]
    pub(crate) const fn any_missing_summary(self) -> bool {
        self.contains(Self::ANY_MISSING_SUMMARY)
    }
}

pub(super) struct GlobalDecisions {
    pub(super) str_prov: StrProvState,
    pub(super) byte_views: ByteViewPlan,
    pub(super) heap: HeapPlan,
    pub(super) cha_targets: BTreeMap<DefinitionId, ChaTargets>,
    pub(super) flags: GlobalDecisionFlags,
}

impl GlobalDecisions {
    #[inline]
    pub(super) const fn fat_str(&self) -> bool {
        self.str_prov.is_fat()
    }

    #[inline]
    pub(super) const fn track_panic_unwind(&self) -> bool {
        self.flags.track_panic_unwind()
    }

    #[inline]
    pub(super) const fn plain_box_only(&self) -> bool {
        self.flags.plain_box_only()
    }

    #[inline]
    pub(super) const fn has_int_to_ptr(&self) -> bool {
        self.flags.has_int_to_ptr()
    }

    #[inline]
    pub(super) fn set_plain_box_only(&mut self, enabled: bool) {
        self.flags.set(GlobalDecisionFlags::PLAIN_BOX_ONLY, enabled);
    }

    #[inline]
    pub(super) fn set_has_int_to_ptr(&mut self, enabled: bool) {
        self.flags.set(GlobalDecisionFlags::HAS_INT_TO_PTR, enabled);
    }
}

pub(super) fn valid_thin(item: &LinkItem) -> Option<&ThinSummary> {
    item.jir.summary().and_then(ItemSummary::thin)
}

pub(super) fn valid_physical(summary: &ItemSummary) -> Option<&PhysicalSummary> {
    summary.physical().filter(|phys| {
        phys.format == PHYSICAL_SUMMARY_FORMAT
            && Some(phys.semantic_hash) == summary.semantic_hash()
    })
}

pub(super) fn item_has_virtual_call(item: &LinkItem) -> bool {
    let Some(summary) = item.jir.summary() else {
        return false;
    };
    if let Some(phys) = valid_physical(summary) {
        return phys.boundary.virtual_call;
    }
    valid_thin(item)
        .is_some_and(|thin| thin.flags.contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL))
}

pub(super) fn requires_thin_summary(item: &LinkItem) -> bool {
    if crate::link::emit::is_weak_getrandom_fallback(item) {
        return false;
    }
    item.jir.has_body()
        || matches!(
            item.kind,
            ItemKind::Fn | ItemKind::Static | ItemKind::Vtable
        )
}

/// Three-state inspection result for whether a function item contains an opaque `js!{}` host
/// block or unresolved host marker section.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HostBlockCheck {
    /// Decoded function body contains an opaque host block or unresolved host marker section.
    DecodedHasHostBlock,
    /// Decoded function body was inspected and contains no opaque host block.
    DecodedNoHostBlock,
    /// Body is undecoded or not a function body; callers must fail closed.
    UndecodedOrNotFn,
}

#[cfg(test)]
impl HostBlockCheck {
    pub(super) const fn may_have_host_block(self) -> bool {
        match self {
            Self::DecodedHasHostBlock | Self::UndecodedOrNotFn => true,
            Self::DecodedNoHostBlock => false,
        }
    }
}

pub(super) fn decoded_fn_has_host_block(item: &LinkItem) -> HostBlockCheck {
    let Some(fb) = item.jir.body().and_then(|body| body.as_fn()) else {
        return HostBlockCheck::UndecodedOrNotFn;
    };
    let interns = item.jir.interns();
    for block in &fb.blocks {
        if let Terminator::Call(call) = &block.terminator {
            if let CallSemantic::Host(payload) = &call.semantic {
                match payload {
                    HostPayload::Block(_) => return HostBlockCheck::DecodedHasHostBlock,
                    HostPayload::Marker { section, .. }
                        if interns.and_then(|i| i.str(*section)).is_none() =>
                    {
                        return HostBlockCheck::DecodedHasHostBlock;
                    }
                    _ => {}
                }
            }
        }
    }
    HostBlockCheck::DecodedNoHostBlock
}

pub(super) fn is_js_boundary_semantic(semantic: BodySemantic) -> bool {
    matches!(
        semantic,
        BodySemantic::JsExport
            | BodySemantic::JsExportUnchecked
            | BodySemantic::JsExportOut
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs
    )
}

pub(super) fn scan_summary_chunk(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    core_and_alloc_ids: &BTreeSet<u64>,
    range: std::ops::Range<usize>,
    str_prov_debug: bool,
) -> ChunkScan {
    let mut chunk = ChunkScan::default();
    let mut str_prov_debug_shown = 0usize;

    let start = range.start;
    for (offset, &(name, item)) in entries[range].iter().enumerate() {
        let idx_u32 = (start + offset) as u32;

        if item.kind == ItemKind::Import && item.name.as_str() != crate::link::SHIM_NAMESPACE {
            // Retain conservative `any_host_or_zombie` for byte_views/heap, but do NOT mark
            // `any_cha_global_incomplete`: an ESM import binding cannot synthesize Rust vtables.
            chunk.flags.set(SummaryBits::ANY_HOST_OR_ZOMBIE);
        }
        if !item.zombies.is_empty() {
            chunk.flags.set(SummaryBits::ANY_HOST_OR_ZOMBIE);
            chunk.flags.set(SummaryBits::ANY_CHA_GLOBAL_INCOMPLETE);
        }
        if item.kind == ItemKind::Fn
            && !item.jir.has_body()
            && !crate::link::emit::is_weak_getrandom_fallback(item)
        {
            chunk.flags.set(SummaryBits::ANY_CHA_GLOBAL_INCOMPLETE);
        }
        if item.kind == ItemKind::Static
            && (item.linkage.is_exported() || item.linkage.is_root() || item.dts.is_some())
        {
            chunk.flags.set(SummaryBits::ANY_CHA_GLOBAL_INCOMPLETE);
        }
        if item.kind == ItemKind::Fn
            && item.linkage.is_exported()
            && item.dts.is_some()
            && !item.jir.semantic().is_some_and(is_js_boundary_semantic)
        {
            chunk.flags.set(SummaryBits::ANY_CHA_GLOBAL_INCOMPLETE);
        }
        if item.jir.semantic() == Some(BodySemantic::Standard(StandardOperation::PanicHookInstall))
        {
            chunk.flags.set(SummaryBits::HOOK_INSTALL_REACHABLE);
        }
        if item.kind == ItemKind::Fn
            && item.jir.has_body()
            && item.jir.summary().and_then(ItemSummary::abi).is_none()
        {
            chunk.flags.set(SummaryBits::ANY_MISSING_ABI);
        }

        let mut is_self_rec = false;
        for dep in &item.refs {
            if dep == name {
                is_self_rec = true;
            } else if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                chunk.ref_edges.push((dep_idx, idx_u32, false));
            }
        }

        let thin = valid_thin(item);
        if requires_thin_summary(item) && thin.is_none() {
            chunk.flags.set(SummaryBits::ANY_MISSING_SUMMARY);
        }
        let Some(thin) = thin else {
            if is_self_rec {
                chunk.self_rec.push(idx_u32);
            }
            continue;
        };

        let flags = thin.flags;
        chunk.flags.set_if(
            SummaryBits::HOOK_INSTALL_REACHABLE,
            flags.contains(ThinFlags::IS_PANIC_HOOK_INSTALL),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_USES_JS_PANIC_ERROR,
            flags.contains(ThinFlags::USES_JS_PANIC_ERROR),
        );
        if !partition::is_core_or_alloc_item(item, core_and_alloc_ids) {
            let sink = flags.contains(ThinFlags::HAS_STR_PROV_SINK);
            if sink {
                if str_prov_debug && str_prov_debug_shown < 25 {
                    str_prov_debug_shown += 1;
                    let cid = item
                        .jir
                        .summary()
                        .and_then(|s| s.key.item)
                        .map(|id| id.definition.crate_id);
                    eprintln!(
                        "[thin-str-prov] sink #{str_prov_debug_shown}: crate={} cid={cid:?} name={} path={}",
                        item.crate_name,
                        name.as_str(),
                        item.debug_path
                    );
                }
                if item.kind == ItemKind::Fn {
                    chunk.str_prov_sink_candidates.push(idx_u32);
                }
            }
            chunk
                .flags
                .set_if(SummaryBits::ANY_NON_STD_STR_PROV_SINK, sink);
        }
        if flags.contains(ThinFlags::HAS_TYPE_ID) {
            chunk.flags.set(SummaryBits::ANY_TYPE_ID);
            if item.kind == ItemKind::Fn {
                chunk.flags.total_type_id_fns += 1;
            }
        }
        chunk.flags.set_if(
            SummaryBits::ANY_RAW_BYTE_DEREF,
            flags.contains(ThinFlags::HAS_RAW_BYTE_DEREF),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_HOST_OR_ZOMBIE,
            flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE),
        );
        if item.kind == ItemKind::Fn
            && (flags.contains(ThinFlags::HAS_HOST_BLOCK)
                || (flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
                    && matches!(
                        decoded_fn_has_host_block(item),
                        HostBlockCheck::DecodedHasHostBlock
                    )))
        {
            chunk.flags.set(SummaryBits::ANY_CHA_GLOBAL_INCOMPLETE);
        }
        chunk.flags.set_if(
            SummaryBits::ANY_GLOBAL_ALLOC,
            flags.contains(ThinFlags::HAS_GLOBAL_ALLOC),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_NON_RC_ALLOC,
            flags.contains(ThinFlags::HAS_NON_RC_ALLOC),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_BOX_OR_UNSIZE,
            flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_INT_TO_PTR,
            flags.contains(ThinFlags::HAS_INT_TO_PTR),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_TOUCHES_VEC_INTERNALS,
            flags.contains(ThinFlags::TOUCHES_VEC_INTERNALS),
        );
        chunk.flags.set_if(
            SummaryBits::ANY_TOUCHES_STRING_INTERNALS,
            flags.contains(ThinFlags::TOUCHES_STRING_INTERNALS),
        );

        let caller_is_fn = item.kind == ItemKind::Fn;
        for edge in thin.call_edges() {
            if &edge.callee == name {
                is_self_rec = true;
            } else if let Some(&callee_idx) = reach_index.get(edge.callee.as_str()) {
                chunk
                    .ref_edges
                    .push((callee_idx, idx_u32, caller_is_fn && edge.call_count > 0));
            }
        }

        if let Some(dropped_ty) = thin.drop_glue_ty() {
            chunk.drop_glues.push((dropped_ty, idx_u32));
        }

        chunk
            .disqualified_traits
            .extend(thin.dyn_disqualified_traits().iter().copied());

        if let Some(vtable) = thin.as_vtable() {
            chunk
                .vtables
                .push(((vtable.concrete, vtable.trait_ref), idx_u32));
            if let Some(principal) = vtable.trait_ref {
                chunk.cha_vtables.push((principal, idx_u32));
            }
            for method in vtable.methods.iter().flatten() {
                if method == name {
                    continue;
                }
                if let Some(&method_idx) = reach_index.get(method.as_str()) {
                    chunk.ref_edges.push((method_idx, idx_u32, false));
                }
            }
            // `VtableMethod::TraitVPtr` supertrait entries only observe the supertrait principal
            // when a reachable `CastKind::DynUpcast` (or opaque boundary) actually upcasts to it;
            // `thin.dyn_disqualified_traits()` already records every `DynUpcast` target principal.
            // Still verify every referenced vtable carries a valid vtable summary so malformed
            // supertrait entries fail closed.
            for dep in &item.refs {
                if dep == name {
                    continue;
                }
                let dep_item = reach_index
                    .get(dep.as_str())
                    .map(|&dep_idx| entries[dep_idx as usize].1)
                    .or_else(|| table.get(dep));
                if dep_item.is_some_and(|dep_item| {
                    dep_item.kind == ItemKind::Vtable
                        && valid_thin(dep_item)
                            .and_then(ThinSummary::as_vtable)
                            .is_none()
                }) {
                    chunk.flags.set(SummaryBits::ANY_VTABLE_MISSING_FACT);
                }
            }
        } else if item.kind == ItemKind::Vtable {
            chunk.flags.set(SummaryBits::ANY_VTABLE_MISSING_FACT);
        }

        if is_self_rec {
            chunk.self_rec.push(idx_u32);
        }
    }

    chunk
}

pub(super) fn scan_summaries_dense(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    core_and_alloc_ids: &BTreeSet<u64>,
    has_missing_table_item: bool,
) -> SummaryScan {
    let str_prov_debug = crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug);
    if str_prov_debug {
        eprintln!(
            "[thin-str-prov] stage1 core_and_alloc_ids={core_and_alloc_ids:?} reachable={}",
            entries.len()
        );
    }

    let n = entries.len();
    let n_threads = crate::par::num_threads();
    let chunks: Vec<ChunkScan> = if n >= 1024 && n_threads > 1 && !str_prov_debug {
        let n_chunks = (n_threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        crate::par::map(&ranges, |range| {
            scan_summary_chunk(
                table,
                entries,
                reach_index,
                core_and_alloc_ids,
                range.clone(),
                false,
            )
        })
    } else {
        vec![scan_summary_chunk(
            table,
            entries,
            reach_index,
            core_and_alloc_ids,
            0..n,
            str_prov_debug,
        )]
    };

    let mut initial_flags = SummaryFlags::default();
    if has_missing_table_item {
        initial_flags.set(SummaryBits::ANY_MISSING_SUMMARY);
        initial_flags.set(SummaryBits::ANY_MISSING_ABI);
    }
    let mut scan = SummaryScan {
        flags: initial_flags,
        callee_refs: vec![CalleeRefInfo::default(); n],
        self_recursive: vec![false; n],
        ..SummaryScan::default()
    };

    for chunk in chunks {
        scan.flags.merge(chunk.flags);
        scan.str_prov_sink_candidates
            .extend(chunk.str_prov_sink_candidates);

        for idx in chunk.self_rec {
            scan.self_recursive[idx as usize] = true;
        }
        for (callee_idx, caller_idx, is_direct_fn) in chunk.ref_edges {
            let same_partition = item_part[callee_idx as usize] == item_part[caller_idx as usize];
            scan.callee_refs[callee_idx as usize].record(caller_idx, same_partition, is_direct_fn);
        }
        for (key, idx) in chunk.vtables {
            scan.vtables_from_summary
                .entry(key)
                .or_insert_with(|| entries[idx as usize].0.clone());
        }
        for (ty, idx) in chunk.drop_glues {
            scan.drop_glue_from_summary
                .entry(ty)
                .or_insert_with(|| entries[idx as usize].0.clone());
        }
        for (principal, idx) in chunk.cha_vtables {
            match scan.cha_slots.get_mut(&principal) {
                None => {
                    scan.cha_slots
                        .insert(principal, ChaVtableAccum::Small(vec![idx]));
                }
                Some(ChaVtableAccum::Small(indices)) => {
                    if !indices.contains(&idx) {
                        indices.push(idx);
                        if indices.len() > MAX_CHA_COLLECT_VTABLES {
                            scan.cha_slots.insert(principal, ChaVtableAccum::Overflow);
                        }
                    }
                }
                Some(ChaVtableAccum::Overflow) => {}
            }
        }
        scan.disqualified_traits.extend(chunk.disqualified_traits);
    }

    scan
}

pub(super) fn solve_globals(
    _table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    opts: &Opts,
    scan: &SummaryScan,
    str_prov_mode: StrProvenanceMode,
    resolved_str_prov: Option<StrProvState>,
    allocator_provider: AllocatorProvider,
) -> GlobalDecisions {
    let f = scan.flags;
    let missing = f.any_missing_summary();

    let track_panic_unwind = missing || f.any_uses_js_panic_error();
    let str_prov = match str_prov_mode {
        StrProvenanceMode::Fat => StrProvState::FatObserved,
        StrProvenanceMode::Off => StrProvState::Primitive,
        StrProvenanceMode::Auto => {
            resolved_str_prov.unwrap_or(if missing || f.any_non_std_str_prov_sink() {
                StrProvState::FatObserved
            } else {
                StrProvState::Primitive
            })
        }
    };
    let fat_str = str_prov.is_fat();
    let byte_views = if missing || f.any_raw_byte_deref() || f.any_host_or_zombie() {
        ByteViewPlan::RawByteDerefs
    } else {
        ByteViewPlan::DirectInline
    };

    let default_opt = opts.is_optimized() && allocator_provider == AllocatorProvider::Default;

    let non_rc_raw_alloc_reachable = missing || f.any_non_rc_alloc();
    let raw_alloc_reachable = missing || f.any_global_alloc() || non_rc_raw_alloc_reachable;
    let any_boxed = missing || f.any_box_or_unsize() || f.any_host_or_zombie();

    let typed_heap_enabled = default_opt
        && !missing
        && !f.any_raw_byte_deref()
        && !f.any_host_or_zombie()
        && !f.any_int_to_ptr()
        && !non_rc_raw_alloc_reachable;
    let native_vec_enabled = typed_heap_enabled && !f.any_touches_vec_internals();
    let native_string_enabled = default_opt
        && !missing
        && (!fat_str || !str_prov.string_observed())
        && !f.any_touches_string_internals()
        && (typed_heap_enabled || !f.any_host_or_zombie());
    let has_int_to_ptr = missing || f.any_int_to_ptr() || !typed_heap_enabled;

    let raw_alloc_reach = if non_rc_raw_alloc_reachable {
        RawAllocReach::General
    } else if raw_alloc_reachable {
        RawAllocReach::RcSyncOnly
    } else {
        RawAllocReach::None
    };

    let heap = HeapPlan::from_thin_summary(ThinSummaryHeapInput {
        typed_heap_mode: if typed_heap_enabled {
            TypedHeapMode::Unregistered
        } else {
            TypedHeapMode::Off
        },
        native_vec_enabled,
        native_string_enabled,
        raw_alloc_reach,
        any_boxed,
        fat_str,
    });

    let ssa_pic = matches!(opts.profile(), Some(Profile::ReleaseSpeed));
    let cha_targets = if missing || f.any_vtable_missing_fact() {
        BTreeMap::new()
    } else {
        scan.cha_slots
            .iter()
            .filter_map(|(&def, slot)| {
                let ChaVtableAccum::Small(indices) = slot else {
                    return None;
                };
                if indices.is_empty() {
                    return None;
                }
                let complete =
                    !f.any_cha_global_incomplete() && !scan.disqualified_traits.contains(&def);
                if !ssa_pic && !(complete && indices.len() == 1) {
                    return None;
                }
                let mut vtables: Vec<JsName> = indices
                    .iter()
                    .map(|&idx| entries[idx as usize].0.clone())
                    .collect();
                vtables.sort();
                vtables.dedup();
                Some((def, ChaTargets::Small { vtables, complete }))
            })
            .collect()
    };

    let mut flags = GlobalDecisionFlags::EMPTY;
    flags.set(GlobalDecisionFlags::TRACK_PANIC_UNWIND, track_panic_unwind);
    flags.set(GlobalDecisionFlags::HAS_INT_TO_PTR, has_int_to_ptr);
    flags.set(GlobalDecisionFlags::ANY_MISSING_SUMMARY, missing);
    GlobalDecisions {
        str_prov,
        byte_views,
        heap,
        cha_targets,
        flags,
    }
}

pub(super) fn is_externally_pinned(
    name: &JsName,
    item: &LinkItem,
    extra_roots: &BTreeSet<&str>,
) -> bool {
    !item.linkage.is_internal() || item.dts.is_some() || extra_roots.contains(name.as_str())
}

pub(super) fn compute_sole_callers_dense(
    entries: &[(&JsName, &LinkItem)],
    extra_roots: &BTreeSet<&str>,
    scan: &SummaryScan,
) -> Vec<u32> {
    let mut sole_caller_of = vec![NO_SOLE_CALLER; entries.len()];
    for (idx, &(callee, callee_item)) in entries.iter().enumerate() {
        if callee_item.kind != ItemKind::Fn
            || is_externally_pinned(callee, callee_item, extra_roots)
            || scan.self_recursive[idx]
        {
            continue;
        }
        if let Some(caller_idx) = scan.callee_refs[idx].sole_direct_fn_caller() {
            sole_caller_of[idx] = caller_idx + 1;
        }
    }
    sole_caller_of
}

#[cfg(test)]
pub(super) fn build_sole_callers_map(
    entries: &[(&JsName, &LinkItem)],
    sole_caller_of: &[u32],
) -> BTreeMap<JsName, JsName> {
    let mut out = BTreeMap::new();
    for (callee_idx, &encoded) in sole_caller_of.iter().enumerate() {
        if encoded != NO_SOLE_CALLER {
            let caller_idx = (encoded - 1) as usize;
            out.insert(entries[callee_idx].0.clone(), entries[caller_idx].0.clone());
        }
    }
    out
}

pub(super) fn collect_cha_parts(
    cha_targets: &BTreeMap<DefinitionId, ChaTargets>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    drop_glue_from_summary: &BTreeMap<TypeId, JsName>,
) -> BTreeSet<u32> {
    let mut cha_parts: BTreeSet<u32> = BTreeSet::new();
    for target in cha_targets.values() {
        let Some((vtables, _)) = target.vtables() else {
            continue;
        };
        for vtable_name in vtables {
            let Some(&vt_idx) = reach_index.get(vtable_name.as_str()) else {
                continue;
            };
            cha_parts.insert(item_part[vt_idx as usize]);
            if let Some(vfact) =
                valid_thin(entries[vt_idx as usize].1).and_then(ThinSummary::as_vtable)
            {
                for method in vfact.methods.iter().flatten() {
                    if let Some(&m_idx) = reach_index.get(method.as_str()) {
                        cha_parts.insert(item_part[m_idx as usize]);
                    }
                }
                if let Some(dg) = drop_glue_from_summary.get(&vfact.concrete) {
                    if let Some(&dg_idx) = reach_index.get(dg.as_str()) {
                        cha_parts.insert(item_part[dg_idx as usize]);
                    }
                }
            }
        }
    }
    cha_parts
}

pub(super) fn compute_cha_digest(
    cha_targets: &BTreeMap<DefinitionId, ChaTargets>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    table: &BTreeMap<JsName, LinkItem>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(&(cha_targets.len() as u64).to_le_bytes());
    for (def_id, target) in cha_targets {
        hasher.write(&def_id.crate_id.to_le_bytes());
        hasher.write(&def_id.local_hash.to_le_bytes());
        match target {
            ChaTargets::Overflow => hasher.write(&[0]),
            ChaTargets::Small { vtables, complete } => {
                hasher.write(&[1, u8::from(*complete)]);
                hasher.write(&(vtables.len() as u64).to_le_bytes());
                for vtable_name in vtables {
                    hash_str(&mut hasher, vtable_name.as_str());
                    let item = reach_index
                        .get(vtable_name.as_str())
                        .map(|&idx| entries[idx as usize].1)
                        .or_else(|| table.get(vtable_name));
                    let vtable_sem_hash = item
                        .and_then(|it| it.jir.summary())
                        .and_then(ItemSummary::semantic_hash);
                    hash_opt_hash(&mut hasher, vtable_sem_hash);
                }
            }
        }
    }
    hasher.finish()
}

pub(super) fn compute_cha_repr_digest(
    cha_parts: &BTreeSet<u32>,
    part_facts: &[PartitionReprFacts],
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.cha_repr.v1\0");
    hasher.write(&(cha_parts.len() as u64).to_le_bytes());
    for &part_idx in cha_parts {
        partition_facts::hash_partition_repr_slice(
            &mut hasher,
            &part_facts[part_idx as usize],
            enum_repr,
            pod_flat,
        );
    }
    hasher.finish()
}

pub(super) fn compute_cha_heap_digest(
    cha_parts: &BTreeSet<u32>,
    part_heap_facts: &[PartitionHeapFacts],
    globals: &GlobalDecisions,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.cha_heap.v1\0");
    hasher.write(&(cha_parts.len() as u64).to_le_bytes());
    for &part_idx in cha_parts {
        heap_partition_facts::hash_partition_heap_slice(
            &mut hasher,
            &part_heap_facts[part_idx as usize],
            &globals.heap,
            globals.byte_views,
            globals.plain_box_only(),
            globals.has_int_to_ptr(),
        );
    }
    hasher.finish()
}

pub(super) struct ChaDigestInput<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) entries: &'a [(&'a JsName, &'a LinkItem)],
    pub(super) reach_index: &'a FastStrMap<'a, u32>,
    pub(super) item_part: &'a [u32],
    pub(super) globals: &'a GlobalDecisions,
    pub(super) drop_glue_from_summary: &'a BTreeMap<TypeId, JsName>,
    pub(super) enum_repr: &'a EnumReprPlan,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) erased_cast_facts: Option<&'a ErasedCastFacts>,
    pub(super) part_facts: Option<&'a [PartitionReprFacts]>,
    pub(super) part_heap_facts: Option<&'a [PartitionHeapFacts]>,
}

pub(super) fn compute_all_cha_digests(
    input: ChaDigestInput<'_>,
) -> (Hash128, Hash128, Hash128, Hash128) {
    let ChaDigestInput {
        table,
        entries,
        reach_index,
        item_part,
        globals,
        drop_glue_from_summary,
        enum_repr,
        pod_flat,
        erased_cast_facts,
        part_facts,
        part_heap_facts,
    } = input;
    let cha_digest = compute_cha_digest(&globals.cha_targets, entries, reach_index, table);
    let cha_parts = collect_cha_parts(
        &globals.cha_targets,
        entries,
        reach_index,
        item_part,
        drop_glue_from_summary,
    );
    let cha_repr_digest = part_facts
        .map(|facts| compute_cha_repr_digest(&cha_parts, facts, enum_repr, pod_flat))
        .unwrap_or_else(|| Hash128::of(b"mires.thin_lto.cha_repr.empty\0"));
    let cha_heap_digest = part_heap_facts
        .map(|facts| compute_cha_heap_digest(&cha_parts, facts, globals))
        .unwrap_or_else(|| Hash128::of(b"mires.thin_lto.cha_heap.empty\0"));
    let cha_erased_cast_digest = part_facts
        .map(|facts| compute_cha_erased_cast_digest(&cha_parts, facts, erased_cast_facts))
        .unwrap_or_else(|| Hash128::of(b"mires.thin_lto.cha_ecast.empty\0"));
    (
        cha_digest,
        cha_repr_digest,
        cha_heap_digest,
        cha_erased_cast_digest,
    )
}

pub(super) fn compute_cha_erased_cast_digest(
    cha_parts: &BTreeSet<u32>,
    part_facts: &[PartitionReprFacts],
    erased_cast_facts: Option<&ErasedCastFacts>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.cha_ecast.v1\0");
    hasher.write(&(cha_parts.len() as u64).to_le_bytes());
    for &part_idx in cha_parts {
        ecast_partition_facts::hash_partition_erased_cast_slice(
            &mut hasher,
            &part_facts[part_idx as usize],
            erased_cast_facts,
        );
    }
    hasher.finish()
}

pub(super) fn hash_full_erased_cast_facts(hasher: &mut Hasher128, facts: Option<&ErasedCastFacts>) {
    let Some(facts) = facts else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[1]);
    hasher.write(&(facts.erased_cast_targets.len() as u64).to_le_bytes());
    for ty in &facts.erased_cast_targets {
        hasher.write(&ty.0.to_le_bytes());
    }
    hasher.write(&(facts.non_arith_zst_erasers.len() as u64).to_le_bytes());
    for ty in &facts.non_arith_zst_erasers {
        hasher.write(&ty.0.to_le_bytes());
    }
    hasher.write(&(facts.safe_erased_adt_fields.len() as u64).to_le_bytes());
    for &(adt_ty, variant, ptr_fidx) in &facts.safe_erased_adt_fields {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
    }
    hasher.write(&(facts.safe_erased_adt_callees.len() as u64).to_le_bytes());
    for &((adt_ty, variant, ptr_fidx), item) in &facts.safe_erased_adt_callees {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
        hasher.write(&item.definition.crate_id.to_le_bytes());
        hasher.write(&item.definition.local_hash.to_le_bytes());
        hasher.write(&item.instantiation.to_le_bytes());
    }
    hasher.write(&(facts.adt_key_fn_fidx.len() as u64).to_le_bytes());
    for (&(adt_ty, variant, ptr_fidx), &fn_fidx) in &facts.adt_key_fn_fidx {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
        hasher.write(&fn_fidx.to_le_bytes());
    }
}

pub(super) fn hash_slice_erased_cast_facts(
    hasher: &mut Hasher128,
    ctx: &SliceBuildCtx<'_>,
    part_idx: u32,
    imp_parts: &[u32],
    has_relevant_cha: bool,
) {
    match ctx.part_facts {
        Some(all_facts) => {
            hasher.write(&[1]);
            ecast_partition_facts::hash_partition_erased_cast_slice(
                hasher,
                &all_facts[part_idx as usize],
                ctx.erased_cast_facts,
            );
            hasher.write(&(imp_parts.len() as u64).to_le_bytes());
            for &imp_part in imp_parts {
                ecast_partition_facts::hash_partition_erased_cast_slice(
                    hasher,
                    &all_facts[imp_part as usize],
                    ctx.erased_cast_facts,
                );
            }
            if has_relevant_cha {
                hasher.write(&[1]);
                hasher.write(&ctx.cha_erased_cast_digest.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        None => {
            hasher.write(&[0]);
            hash_full_erased_cast_facts(hasher, ctx.erased_cast_facts);
        }
    }
}
