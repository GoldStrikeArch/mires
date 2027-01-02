//! Postcard tuple wire codec for [`PartitionHeapFacts`] (schema v13, zero `serde` dependency).

use std::collections::BTreeMap;

use mires_object::item::AllocatorProvider;
use mires_object::jir::semantic::{DefinitionId, StandardOperation, TraitRefKey};
use mires_object::jir::types::{FloatWidth, IntWidth, TypeId};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{CallSiteHandling, RawAllocCarrier};
use crate::analysis::ptr_world::PtrWorldPartitionSummary;
use crate::fast_hash::LookupMap;
use crate::item::JsName;

use super::{
    try_map_vec, CompactBoxScanAcc, CompactBoxedSet, CompactTrackedZsts, HeapCalleeEdge,
    HeapCalleeGuard, ItemHeapFact, PartAddrFreeParamSummary, PartFieldRefCallDep,
    PartFieldRefParamSummary, PartNativeRcAudit, PartOffset0ParamSummary,
    PartPendingFieldSlotBorrow, PartRawAllocCallSite, PartRawAllocSummary, PartRcCallEdge,
    PartRcHookItem, PartRcHookTarget, PartitionHeapFacts, ALL_DROP_SKIP_BITS, ALL_VALID_FLAGS,
    PARTITION_HEAP_FACTS_SCHEMA,
};
use crate::analysis::heap::addr_free::AddrFreeUnsizeDep;
use crate::analysis::heap::boxes::{FieldSlotKey, SlotArgKey};
use crate::analysis::heap::containers::{DynDropFuncFacts, DynDropVtableFact, VtableDropDeps};
use crate::analysis::heap::native_rc::RcFamilyEntry;
use crate::analysis::heap::{NonAdtBoxKey, NonAdtElemKey, ZstKey};

// -------------------------------------------------------------------------------------------
// Postcard tuple wire codec (no direct `serde` dependency in `mires-link`)
// -------------------------------------------------------------------------------------------

type WireNonAdtElemKey = (u8, u32, u64);
type WireNonAdtBoxKey = (u8, u32, Vec<WireNonAdtElemKey>);
type WireZstKey = (u8, u32);
type WireSlotArgKey = (u8, u32, u32, u64);
type WireFieldSlotKey = (u8, u32, u64, Option<WireSlotArgKey>);
type WireBoxedSet = (
    Vec<u32>,
    Vec<WireNonAdtBoxKey>,
    Vec<WireNonAdtElemKey>,
    bool,
    bool,
    bool,
);
type WireTrackedZsts = (bool, Vec<WireZstKey>);
type WireBoxScanAccPart1 = (
    WireBoxedSet,
    WireBoxedSet,
    WireBoxedSet,
    WireBoxedSet,
    WireTrackedZsts,
    bool,
    Vec<(WireZstKey, WireBoxedSet)>,
    Vec<(WireZstKey, WireZstKey)>,
    Vec<WireZstKey>,
);
type WireBoxScanAccPart2 = (
    Vec<(WireZstKey, WireBoxedSet)>,
    Vec<WireZstKey>,
    Vec<(WireFieldSlotKey, WireBoxedSet)>,
    Vec<(WireFieldSlotKey, WireFieldSlotKey)>,
    Vec<(WireFieldSlotKey, WireZstKey)>,
    Vec<WireFieldSlotKey>,
    Vec<WireFieldSlotKey>,
    Vec<u32>,
    WireBoxedSet,
);
type WireBoxScanAccPart3 = (
    Vec<(u32, WireBoxedSet)>,
    Vec<(u32, WireTrackedZsts)>,
    Vec<u32>,
    Vec<(u32, u32)>,
    bool,
    WireBoxedSet,
    Vec<u32>,
    WireBoxedSet,
    Vec<(u32, Vec<u32>)>,
    Vec<u32>,
    bool,
);
type WireBoxScanAcc = (
    WireBoxScanAccPart1,
    WireBoxScanAccPart2,
    WireBoxScanAccPart3,
);
type WireFieldRefCallDep = (u32, u8, bool);
type WireFieldRefParamSummary = (
    u8,
    Vec<WireFieldRefCallDep>,
    Option<Vec<WireFieldRefCallDep>>,
);
type WireAddrFreeUnsizeDep = (u32, u32, u32, bool);
type WireAddrFreeParamSummary = (
    u8,
    Vec<WireFieldRefCallDep>,
    Option<Vec<WireFieldRefCallDep>>,
    Vec<WireAddrFreeUnsizeDep>,
    Option<Vec<WireAddrFreeUnsizeDep>>,
);
type WirePendingFieldSlotBorrow = (WireFieldSlotKey, WireBoxedSet, Vec<WireFieldRefCallDep>);
type WireRawAllocCarrier = (u8, u32, u32);
type WireCallSiteHandling = (u8, u32, u32);
type WireRawAllocCallSite = (
    u32,
    WireCallSiteHandling,
    Vec<(u32, u32, WireCallSiteHandling)>,
);
type WireRawAllocSummary = (
    Option<WireRawAllocCarrier>,
    bool,
    Vec<WireRawAllocCallSite>,
    Vec<u32>,
    Option<u64>,
    Vec<(u32, u64)>,
);
type WireCalleeEdge = (u32, u8, Option<StandardOperation>, u8);
type WireTraitRefKey = (u32, u128);
type WireItemCore = (
    u32,
    ItemKind,
    u64,
    Option<StandardOperation>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<(u32, Option<WireTraitRefKey>)>,
);
type WireItemExtra = (
    Vec<WireCalleeEdge>,
    Vec<u32>,
    Vec<u32>,
    Option<WireBoxScanAcc>,
    Vec<WireFieldRefParamSummary>,
    Vec<WireAddrFreeParamSummary>,
    Vec<WirePendingFieldSlotBorrow>,
    Option<WireRawAllocSummary>,
);
type WireItemHeapFact = (WireItemCore, WireItemExtra);
type WirePools = (Vec<JsName>, Vec<DefinitionId>, Vec<TypeId>);
type WireVtable = (u32, Option<WireTraitRefKey>, u32);
type WireRefs = (
    Vec<u32>,
    Vec<u32>,
    Vec<WireNonAdtBoxKey>,
    Vec<WireZstKey>,
    Vec<u32>,
);
pub(super) type WirePartitionHeapFacts = (
    u32,
    AllocatorProvider,
    bool,
    WirePools,
    Vec<WireItemHeapFact>,
    Vec<WireVtable>,
    WireRefs,
    Vec<u8>,
);

type WireItemCoreRef<'a> = (
    u32,
    ItemKind,
    u64,
    Option<StandardOperation>,
    &'a [u32],
    &'a [u32],
    &'a [u32],
    Vec<(u32, Option<WireTraitRefKey>)>,
);
type WireItemHeapFactRef<'a> = (WireItemCoreRef<'a>, WireItemExtra);
type WirePoolsRef<'a> = (&'a [JsName], Vec<DefinitionId>, Vec<TypeId>);
type WirePartitionHeapFactsRef<'a> = (
    u32,
    AllocatorProvider,
    bool,
    WirePoolsRef<'a>,
    Vec<WireItemHeapFactRef<'a>>,
    Vec<WireVtable>,
    WireRefs,
    Vec<u8>,
);

#[derive(Default)]
struct WirePoolsBuilder {
    def_index: LookupMap<DefinitionId, u32>,
    defs: Vec<DefinitionId>,
    type_index: LookupMap<TypeId, u32>,
    types: Vec<TypeId>,
}

impl WirePoolsBuilder {
    #[inline]
    fn intern_def(&mut self, def: DefinitionId) -> u32 {
        if let Some(&idx) = self.def_index.get(&def) {
            return idx;
        }
        let idx = self.defs.len() as u32;
        self.defs.push(def);
        self.def_index.insert(def, idx);
        idx
    }

    #[inline]
    fn intern_type(&mut self, ty: TypeId) -> u32 {
        if let Some(&idx) = self.type_index.get(&ty) {
            return idx;
        }
        let idx = self.types.len() as u32;
        self.types.push(ty);
        self.type_index.insert(ty, idx);
        idx
    }
}

struct WirePoolsResolver<'a> {
    str_len: usize,
    defs: &'a [DefinitionId],
    types: &'a [TypeId],
}

impl WirePoolsResolver<'_> {
    #[inline]
    fn check_str(&self, idx: u32) -> Option<u32> {
        ((idx as usize) < self.str_len).then_some(idx)
    }

    #[inline]
    fn check_strs(&self, indices: &[u32]) -> bool {
        indices.iter().all(|&idx| (idx as usize) < self.str_len)
    }

    #[inline]
    fn def(&self, idx: u32) -> Option<DefinitionId> {
        self.defs.get(idx as usize).copied()
    }

    #[inline]
    fn ty(&self, idx: u32) -> Option<TypeId> {
        self.types.get(idx as usize).copied()
    }
}

pub(super) const fn encode_int_width(w: IntWidth) -> u32 {
    match w {
        IntWidth::W8 => 0,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    }
}

const fn decode_int_width(code: u32) -> Option<IntWidth> {
    match code {
        0 => Some(IntWidth::W8),
        1 => Some(IntWidth::W16),
        2 => Some(IntWidth::W32),
        3 => Some(IntWidth::W64),
        4 => Some(IntWidth::W128),
        _ => None,
    }
}

pub(super) const fn encode_float_width(w: FloatWidth) -> u32 {
    match w {
        FloatWidth::F16 => 0,
        FloatWidth::F32 => 1,
        FloatWidth::F64 => 2,
        FloatWidth::F128 => 3,
    }
}

const fn decode_float_width(code: u32) -> Option<FloatWidth> {
    match code {
        0 => Some(FloatWidth::F16),
        1 => Some(FloatWidth::F32),
        2 => Some(FloatWidth::F64),
        3 => Some(FloatWidth::F128),
        _ => None,
    }
}

fn encode_non_adt_elem(elem: &NonAdtElemKey, pools: &mut WirePoolsBuilder) -> WireNonAdtElemKey {
    match elem {
        NonAdtElemKey::Adt(d) => (0, pools.intern_def(*d), 0),
        NonAdtElemKey::Int(false, w) => (1, encode_int_width(*w), 0),
        NonAdtElemKey::Int(true, w) => (2, encode_int_width(*w), 0),
        NonAdtElemKey::Float(w) => (3, encode_float_width(*w), 0),
        NonAdtElemKey::Bool => (4, 0, 0),
        NonAdtElemKey::Char => (5, 0, 0),
        NonAdtElemKey::Str => (6, 0, 0),
        NonAdtElemKey::Ref => (7, 0, 0),
        NonAdtElemKey::Raw => (8, 0, 0),
        NonAdtElemKey::Array(len) => (9, 0, *len),
        NonAdtElemKey::Slice => (10, 0, 0),
        NonAdtElemKey::Tuple(n) => (11, 0, *n as u64),
        NonAdtElemKey::Closure(d) => (12, pools.intern_def(*d), 0),
        NonAdtElemKey::Coroutine(d) => (13, pools.intern_def(*d), 0),
        NonAdtElemKey::CoroutineClosure(d) => (14, pools.intern_def(*d), 0),
        NonAdtElemKey::Other => (15, 0, 0),
    }
}

fn decode_non_adt_elem(
    raw: WireNonAdtElemKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<NonAdtElemKey> {
    let (tag, a, b) = raw;
    match tag {
        0 => Some(NonAdtElemKey::Adt(resolver.def(a)?)),
        1 => Some(NonAdtElemKey::Int(false, decode_int_width(a)?)),
        2 => Some(NonAdtElemKey::Int(true, decode_int_width(a)?)),
        3 => Some(NonAdtElemKey::Float(decode_float_width(a)?)),
        4 => Some(NonAdtElemKey::Bool),
        5 => Some(NonAdtElemKey::Char),
        6 => Some(NonAdtElemKey::Str),
        7 => Some(NonAdtElemKey::Ref),
        8 => Some(NonAdtElemKey::Raw),
        9 => Some(NonAdtElemKey::Array(b)),
        10 => Some(NonAdtElemKey::Slice),
        11 => Some(NonAdtElemKey::Tuple(usize::try_from(b).ok()?)),
        12 => Some(NonAdtElemKey::Closure(resolver.def(a)?)),
        13 => Some(NonAdtElemKey::Coroutine(resolver.def(a)?)),
        14 => Some(NonAdtElemKey::CoroutineClosure(resolver.def(a)?)),
        15 => Some(NonAdtElemKey::Other),
        _ => None,
    }
}

fn encode_non_adt_box_key(key: &NonAdtBoxKey, pools: &mut WirePoolsBuilder) -> WireNonAdtBoxKey {
    match key {
        NonAdtBoxKey::Tuple(elems) => (
            0,
            0,
            elems
                .iter()
                .map(|e| encode_non_adt_elem(e, pools))
                .collect(),
        ),
        NonAdtBoxKey::Closure(d) => (1, pools.intern_def(*d), Vec::new()),
        NonAdtBoxKey::Coroutine(d) => (2, pools.intern_def(*d), Vec::new()),
        NonAdtBoxKey::CoroutineClosure(d) => (3, pools.intern_def(*d), Vec::new()),
        NonAdtBoxKey::Other => (4, 0, Vec::new()),
    }
}

fn decode_non_adt_box_key(
    raw: WireNonAdtBoxKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<NonAdtBoxKey> {
    let (tag, d, elems) = raw;
    match tag {
        0 => Some(NonAdtBoxKey::Tuple(try_map_vec(elems, |e| {
            decode_non_adt_elem(e, resolver)
        })?)),
        1 => Some(NonAdtBoxKey::Closure(resolver.def(d)?)),
        2 => Some(NonAdtBoxKey::Coroutine(resolver.def(d)?)),
        3 => Some(NonAdtBoxKey::CoroutineClosure(resolver.def(d)?)),
        4 => Some(NonAdtBoxKey::Other),
        _ => None,
    }
}

fn encode_zst_key(key: ZstKey, pools: &mut WirePoolsBuilder) -> WireZstKey {
    match key {
        ZstKey::Unit => (0, 0),
        ZstKey::Adt(d) => (1, pools.intern_def(d)),
        ZstKey::Array0 => (2, 0),
        ZstKey::Other => (3, 0),
    }
}

fn decode_zst_key(raw: WireZstKey, resolver: &WirePoolsResolver<'_>) -> Option<ZstKey> {
    match raw {
        (0, 0) => Some(ZstKey::Unit),
        (1, d) => Some(ZstKey::Adt(resolver.def(d)?)),
        (2, 0) => Some(ZstKey::Array0),
        (3, 0) => Some(ZstKey::Other),
        _ => None,
    }
}

fn encode_slot_arg_key(arg: SlotArgKey, pools: &mut WirePoolsBuilder) -> WireSlotArgKey {
    match arg {
        SlotArgKey::None => (0, 0, 0, 0),
        SlotArgKey::Int(w, false) => (1, encode_int_width(w), 0, 0),
        SlotArgKey::Int(w, true) => (2, encode_int_width(w), 0, 0),
        SlotArgKey::Float(w) => (3, encode_float_width(w), 0, 0),
        SlotArgKey::Bool => (4, 0, 0, 0),
        SlotArgKey::Char => (5, 0, 0, 0),
        SlotArgKey::Str => (6, 0, 0, 0),
        SlotArgKey::Slice => (7, 0, 0, 0),
        SlotArgKey::Dyn(None) => (8, 0, 0, 0),
        SlotArgKey::Dyn(Some(d)) => (9, pools.intern_def(d), 0, 0),
        SlotArgKey::Adt(d, None) => (10, pools.intern_def(d), 0, 0),
        SlotArgKey::Adt(d, Some(inner)) => (11, pools.intern_def(d), pools.intern_def(inner), 0),
        SlotArgKey::Ptr => (12, 0, 0, 0),
        SlotArgKey::Fn => (13, 0, 0, 0),
        SlotArgKey::Tuple(n) => (14, 0, 0, n as u64),
        SlotArgKey::Array(len) => (15, 0, 0, len),
        SlotArgKey::Closure(d) => (16, pools.intern_def(d), 0, 0),
        SlotArgKey::Foreign(d) => (17, pools.intern_def(d), 0, 0),
        SlotArgKey::Opaque => (18, 0, 0, 0),
    }
}

fn decode_slot_arg_key(
    raw: WireSlotArgKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<SlotArgKey> {
    let (tag, a, b, c) = raw;
    match tag {
        0 => Some(SlotArgKey::None),
        1 => Some(SlotArgKey::Int(decode_int_width(a)?, false)),
        2 => Some(SlotArgKey::Int(decode_int_width(a)?, true)),
        3 => Some(SlotArgKey::Float(decode_float_width(a)?)),
        4 => Some(SlotArgKey::Bool),
        5 => Some(SlotArgKey::Char),
        6 => Some(SlotArgKey::Str),
        7 => Some(SlotArgKey::Slice),
        8 => Some(SlotArgKey::Dyn(None)),
        9 => Some(SlotArgKey::Dyn(Some(resolver.def(a)?))),
        10 => Some(SlotArgKey::Adt(resolver.def(a)?, None)),
        11 => Some(SlotArgKey::Adt(resolver.def(a)?, Some(resolver.def(b)?))),
        12 => Some(SlotArgKey::Ptr),
        13 => Some(SlotArgKey::Fn),
        14 => Some(SlotArgKey::Tuple(usize::try_from(c).ok()?)),
        15 => Some(SlotArgKey::Array(c)),
        16 => Some(SlotArgKey::Closure(resolver.def(a)?)),
        17 => Some(SlotArgKey::Foreign(resolver.def(a)?)),
        18 => Some(SlotArgKey::Opaque),
        _ => None,
    }
}

fn encode_field_slot_key(key: FieldSlotKey, pools: &mut WirePoolsBuilder) -> WireFieldSlotKey {
    match key {
        FieldSlotKey::Int(w, false) => (0, encode_int_width(w), 0, None),
        FieldSlotKey::Int(w, true) => (1, encode_int_width(w), 0, None),
        FieldSlotKey::Float(w) => (2, encode_float_width(w), 0, None),
        FieldSlotKey::Bool => (3, 0, 0, None),
        FieldSlotKey::Char => (4, 0, 0, None),
        FieldSlotKey::Adt(d, arg) => (
            5,
            pools.intern_def(d),
            0,
            Some(encode_slot_arg_key(arg, pools)),
        ),
        FieldSlotKey::PtrStr => (6, 0, 0, None),
        FieldSlotKey::PtrSlice => (7, 0, 0, None),
        FieldSlotKey::PtrDyn => (8, 0, 0, None),
        FieldSlotKey::PtrAdt(d, arg) => (
            9,
            pools.intern_def(d),
            0,
            Some(encode_slot_arg_key(arg, pools)),
        ),
        FieldSlotKey::FnPtr => (10, 0, 0, None),
        FieldSlotKey::Tuple(n) => (11, 0, n as u64, None),
        FieldSlotKey::Array(len) => (12, 0, len, None),
        FieldSlotKey::Other => (13, 0, 0, None),
        FieldSlotKey::PtrInt(w, false) => (14, encode_int_width(w), 0, None),
        FieldSlotKey::PtrInt(w, true) => (15, encode_int_width(w), 0, None),
        FieldSlotKey::PtrFloat(w) => (16, encode_float_width(w), 0, None),
        FieldSlotKey::PtrBool => (17, 0, 0, None),
        FieldSlotKey::PtrChar => (18, 0, 0, None),
        FieldSlotKey::PtrFn => (19, 0, 0, None),
        FieldSlotKey::PtrTuple(n) => (20, 0, n as u64, None),
        FieldSlotKey::PtrArray(len) => (21, 0, len, None),
        FieldSlotKey::PtrPtr => (22, 0, 0, None),
        FieldSlotKey::PtrClosure(d) => (23, pools.intern_def(d), 0, None),
        FieldSlotKey::PtrForeign(d) => (24, pools.intern_def(d), 0, None),
        FieldSlotKey::PtrOpaque => (25, 0, 0, None),
    }
}

fn decode_field_slot_key(
    raw: WireFieldSlotKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<FieldSlotKey> {
    let (tag, a, b, arg) = raw;
    match tag {
        0 => Some(FieldSlotKey::Int(decode_int_width(a)?, false)),
        1 => Some(FieldSlotKey::Int(decode_int_width(a)?, true)),
        2 => Some(FieldSlotKey::Float(decode_float_width(a)?)),
        3 => Some(FieldSlotKey::Bool),
        4 => Some(FieldSlotKey::Char),
        5 => Some(FieldSlotKey::Adt(
            resolver.def(a)?,
            decode_slot_arg_key(arg?, resolver)?,
        )),
        6 => Some(FieldSlotKey::PtrStr),
        7 => Some(FieldSlotKey::PtrSlice),
        8 => Some(FieldSlotKey::PtrDyn),
        9 => Some(FieldSlotKey::PtrAdt(
            resolver.def(a)?,
            decode_slot_arg_key(arg?, resolver)?,
        )),
        10 => Some(FieldSlotKey::FnPtr),
        11 => Some(FieldSlotKey::Tuple(usize::try_from(b).ok()?)),
        12 => Some(FieldSlotKey::Array(b)),
        13 => Some(FieldSlotKey::Other),
        14 => Some(FieldSlotKey::PtrInt(decode_int_width(a)?, false)),
        15 => Some(FieldSlotKey::PtrInt(decode_int_width(a)?, true)),
        16 => Some(FieldSlotKey::PtrFloat(decode_float_width(a)?)),
        17 => Some(FieldSlotKey::PtrBool),
        18 => Some(FieldSlotKey::PtrChar),
        19 => Some(FieldSlotKey::PtrFn),
        20 => Some(FieldSlotKey::PtrTuple(usize::try_from(b).ok()?)),
        21 => Some(FieldSlotKey::PtrArray(b)),
        22 => Some(FieldSlotKey::PtrPtr),
        23 => Some(FieldSlotKey::PtrClosure(resolver.def(a)?)),
        24 => Some(FieldSlotKey::PtrForeign(resolver.def(a)?)),
        25 => Some(FieldSlotKey::PtrOpaque),
        _ => None,
    }
}

fn encode_boxed_set(set: &CompactBoxedSet, pools: &mut WirePoolsBuilder) -> WireBoxedSet {
    (
        set.boxed_defs
            .iter()
            .map(|&d| pools.intern_def(d))
            .collect(),
        set.boxed_non_adt_keys
            .iter()
            .map(|k| encode_non_adt_box_key(k, pools))
            .collect(),
        set.boxed_array_elems
            .iter()
            .map(|e| encode_non_adt_elem(e, pools))
            .collect(),
        set.all_arrays_boxed,
        set.all_non_adt_boxed,
        set.all_adts_boxed,
    )
}

fn decode_boxed_set(
    raw: WireBoxedSet,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CompactBoxedSet> {
    let (defs, keys, arr_elems, all_arrays_boxed, all_non_adt_boxed, all_adts_boxed) = raw;
    let boxed_defs = try_map_vec(defs, |d| resolver.def(d))?;
    let boxed_non_adt_keys = try_map_vec(keys, |k| decode_non_adt_box_key(k, resolver))?;
    let boxed_array_elems = try_map_vec(arr_elems, |e| decode_non_adt_elem(e, resolver))?;
    Some(CompactBoxedSet {
        boxed_defs,
        boxed_non_adt_keys,
        boxed_array_elems,
        all_arrays_boxed,
        all_non_adt_boxed,
        all_adts_boxed,
    })
}

fn encode_tracked_zsts(zsts: &CompactTrackedZsts, pools: &mut WirePoolsBuilder) -> WireTrackedZsts {
    match zsts {
        CompactTrackedZsts::All => (true, Vec::new()),
        CompactTrackedZsts::Specific(set) => (
            false,
            set.iter().map(|&z| encode_zst_key(z, pools)).collect(),
        ),
    }
}

fn decode_tracked_zsts(
    raw: WireTrackedZsts,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CompactTrackedZsts> {
    let (all, vec) = raw;
    if all {
        Some(CompactTrackedZsts::All)
    } else {
        Some(CompactTrackedZsts::Specific(try_map_vec(vec, |z| {
            decode_zst_key(z, resolver)
        })?))
    }
}

fn encode_box_acc(acc: &CompactBoxScanAcc, pools: &mut WirePoolsBuilder) -> WireBoxScanAcc {
    let dyn_zsts = encode_tracked_zsts(&acc.dyn_unsized_zsts, pools);
    let part1: WireBoxScanAccPart1 = (
        encode_boxed_set(&acc.boxed, pools),
        encode_boxed_set(&acc.copy_one_boxed, pools),
        encode_boxed_set(&acc.tail_adts, pools),
        encode_boxed_set(&acc.dyn_unsized, pools),
        dyn_zsts,
        acc.any_opaque_dyn_unref,
        acc.zst_erased_refs
            .iter()
            .map(|(k, v)| (encode_zst_key(*k, pools), encode_boxed_set(v, pools)))
            .collect(),
        acc.zst_ptr_edges
            .iter()
            .map(|&(a, b)| (encode_zst_key(a, pools), encode_zst_key(b, pools)))
            .collect(),
        acc.observed_zst_ptrs
            .iter()
            .map(|&z| encode_zst_key(z, pools))
            .collect(),
    );
    let part2: WireBoxScanAccPart2 = (
        acc.zst_field_containers
            .iter()
            .map(|(k, v)| (encode_zst_key(*k, pools), encode_boxed_set(v, pools)))
            .collect(),
        acc.ref_to_raw_zst_ptrs
            .iter()
            .map(|&z| encode_zst_key(z, pools))
            .collect(),
        acc.field_slot_containers
            .iter()
            .map(|(k, v)| (encode_field_slot_key(*k, pools), encode_boxed_set(v, pools)))
            .collect(),
        acc.slot_ptr_edges
            .iter()
            .map(|&(a, b)| {
                (
                    encode_field_slot_key(a, pools),
                    encode_field_slot_key(b, pools),
                )
            })
            .collect(),
        acc.slot_to_zst_edges
            .iter()
            .map(|&(f, z)| (encode_field_slot_key(f, pools), encode_zst_key(z, pools)))
            .collect(),
        acc.observed_slot_ptrs
            .iter()
            .map(|&f| encode_field_slot_key(f, pools))
            .collect(),
        acc.ref_to_raw_slot_ptrs
            .iter()
            .map(|&f| encode_field_slot_key(f, pools))
            .collect(),
        acc.needs_weakmap_box
            .iter()
            .map(|&d| pools.intern_def(d))
            .collect(),
        encode_boxed_set(&acc.raw_field_projected, pools),
    );
    let part3: WireBoxScanAccPart3 = (
        acc.dyn_unsized_by_principal
            .iter()
            .map(|(p, v)| (pools.intern_type(*p), encode_boxed_set(v, pools)))
            .collect(),
        acc.dyn_unsized_zsts_by_principal
            .iter()
            .map(|(p, z)| (pools.intern_type(*p), encode_tracked_zsts(z, pools)))
            .collect(),
        acc.dyn_unref_principals
            .iter()
            .map(|&p| pools.intern_type(p))
            .collect(),
        acc.dyn_upcast_edges
            .iter()
            .map(|&(a, b)| (pools.intern_type(a), pools.intern_type(b)))
            .collect(),
        acc.has_identity_only_raw_ptrs,
        encode_boxed_set(&acc.identity_map_key_ptrs, pools),
        acc.identity_eq_ptrs
            .iter()
            .map(|&d| pools.intern_def(d))
            .collect(),
        encode_boxed_set(&acc.slot_mutated, pools),
        acc.adt_inline_embeds_known
            .iter()
            .map(|(d, s)| {
                (
                    pools.intern_def(*d),
                    s.iter().map(|&e| pools.intern_def(e)).collect(),
                )
            })
            .collect(),
        acc.adt_inline_embeds_opaque
            .iter()
            .map(|&d| pools.intern_def(d))
            .collect(),
        acc.has_prefix_or_field_raw_ptrs,
    );
    (part1, part2, part3)
}

fn decode_box_acc(
    raw: WireBoxScanAcc,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CompactBoxScanAcc> {
    let (
        (
            boxed_raw,
            copy_one_raw,
            tail_raw,
            dyn_raw,
            dyn_zst_raw,
            any_opaque_dyn_unref,
            zst_erased_raw,
            zst_edges_raw,
            obs_zst_raw,
        ),
        (
            zst_field_raw,
            ref_raw_zst_raw,
            field_slot_raw,
            slot_edges_raw,
            slot_to_zst_raw,
            obs_slot_raw,
            ref_raw_slot_raw,
            weakmap_raw,
            raw_field_proj_raw,
        ),
        (
            dyn_by_p_raw,
            dyn_zsts_by_p_raw,
            dyn_unref_p_raw,
            dyn_upcast_raw,
            has_identity_only_raw_ptrs,
            identity_map_key_raw,
            identity_eq_raw,
            slot_mutated_raw,
            embeds_known_raw,
            embeds_opaque_raw,
            has_prefix_or_field_raw_ptrs,
        ),
    ) = raw;
    Some(CompactBoxScanAcc {
        boxed: decode_boxed_set(boxed_raw, resolver)?,
        copy_one_boxed: decode_boxed_set(copy_one_raw, resolver)?,
        tail_adts: decode_boxed_set(tail_raw, resolver)?,
        dyn_unsized: decode_boxed_set(dyn_raw, resolver)?,
        dyn_unsized_zsts: decode_tracked_zsts(dyn_zst_raw, resolver)?,
        dyn_unsized_by_principal: try_map_vec(dyn_by_p_raw, |(p, v)| {
            Some((resolver.ty(p)?, decode_boxed_set(v, resolver)?))
        })?,
        dyn_unsized_zsts_by_principal: try_map_vec(dyn_zsts_by_p_raw, |(p, z)| {
            Some((resolver.ty(p)?, decode_tracked_zsts(z, resolver)?))
        })?,
        dyn_unref_principals: try_map_vec(dyn_unref_p_raw, |p| resolver.ty(p))?,
        dyn_upcast_edges: try_map_vec(dyn_upcast_raw, |(a, b)| {
            Some((resolver.ty(a)?, resolver.ty(b)?))
        })?,
        any_opaque_dyn_unref,
        has_identity_only_raw_ptrs,
        identity_map_key_ptrs: decode_boxed_set(identity_map_key_raw, resolver)?,
        identity_eq_ptrs: try_map_vec(identity_eq_raw, |d| resolver.def(d))?,
        slot_mutated: decode_boxed_set(slot_mutated_raw, resolver)?,
        zst_erased_refs: try_map_vec(zst_erased_raw, |(k, v)| {
            Some((decode_zst_key(k, resolver)?, decode_boxed_set(v, resolver)?))
        })?,
        zst_ptr_edges: try_map_vec(zst_edges_raw, |(a, b)| {
            Some((decode_zst_key(a, resolver)?, decode_zst_key(b, resolver)?))
        })?,
        observed_zst_ptrs: try_map_vec(obs_zst_raw, |z| decode_zst_key(z, resolver))?,
        zst_field_containers: try_map_vec(zst_field_raw, |(k, v)| {
            Some((decode_zst_key(k, resolver)?, decode_boxed_set(v, resolver)?))
        })?,
        ref_to_raw_zst_ptrs: try_map_vec(ref_raw_zst_raw, |z| decode_zst_key(z, resolver))?,
        field_slot_containers: try_map_vec(field_slot_raw, |(k, v)| {
            Some((
                decode_field_slot_key(k, resolver)?,
                decode_boxed_set(v, resolver)?,
            ))
        })?,
        slot_ptr_edges: try_map_vec(slot_edges_raw, |(a, b)| {
            Some((
                decode_field_slot_key(a, resolver)?,
                decode_field_slot_key(b, resolver)?,
            ))
        })?,
        slot_to_zst_edges: try_map_vec(slot_to_zst_raw, |(f, z)| {
            Some((
                decode_field_slot_key(f, resolver)?,
                decode_zst_key(z, resolver)?,
            ))
        })?,
        observed_slot_ptrs: try_map_vec(obs_slot_raw, |f| decode_field_slot_key(f, resolver))?,
        ref_to_raw_slot_ptrs: try_map_vec(ref_raw_slot_raw, |f| {
            decode_field_slot_key(f, resolver)
        })?,
        needs_weakmap_box: try_map_vec(weakmap_raw, |d| resolver.def(d))?,
        raw_field_projected: decode_boxed_set(raw_field_proj_raw, resolver)?,
        has_prefix_or_field_raw_ptrs,
        adt_inline_embeds_known: try_map_vec(embeds_known_raw, |(d, s)| {
            Some((resolver.def(d)?, try_map_vec(s, |e| resolver.def(e))?))
        })?,
        adt_inline_embeds_opaque: try_map_vec(embeds_opaque_raw, |d| resolver.def(d))?,
    })
}

#[inline]
const fn encode_field_ref_dep(dep: PartFieldRefCallDep) -> WireFieldRefCallDep {
    (dep.callee, dep.arg_idx, dep.needs_no_ret)
}

#[inline]
fn decode_field_ref_dep(
    raw: WireFieldRefCallDep,
    resolver: &WirePoolsResolver<'_>,
) -> Option<PartFieldRefCallDep> {
    let (callee_idx, arg_idx, needs_no_ret) = raw;
    if arg_idx >= 64 {
        return None;
    }
    Some(PartFieldRefCallDep {
        callee: resolver.check_str(callee_idx)?,
        arg_idx,
        needs_no_ret,
    })
}

fn encode_param_summaries(params: &[PartFieldRefParamSummary]) -> Vec<WireFieldRefParamSummary> {
    params
        .iter()
        .map(|p| {
            (
                p.param_idx,
                p.deps_may_ret
                    .iter()
                    .map(|&d| encode_field_ref_dep(d))
                    .collect(),
                p.deps_no_ret
                    .as_ref()
                    .map(|deps| deps.iter().map(|&d| encode_field_ref_dep(d)).collect()),
            )
        })
        .collect()
}

fn decode_param_summaries(
    raw: Vec<WireFieldRefParamSummary>,
    resolver: &WirePoolsResolver<'_>,
) -> Option<Vec<PartFieldRefParamSummary>> {
    try_map_vec(raw, |(param_idx, may_raw, no_raw)| {
        if param_idx >= 64 {
            return None;
        }
        let deps_may_ret = try_map_vec(may_raw, |d| decode_field_ref_dep(d, resolver))?;
        let deps_no_ret = match no_raw {
            Some(v) => Some(try_map_vec(v, |d| decode_field_ref_dep(d, resolver))?),
            None => None,
        };
        Some(PartFieldRefParamSummary {
            param_idx,
            deps_may_ret,
            deps_no_ret,
        })
    })
}

fn encode_addr_free_unsize_dep(
    dep: AddrFreeUnsizeDep,
    pools: &mut WirePoolsBuilder,
) -> WireAddrFreeUnsizeDep {
    (
        pools.intern_type(dep.concrete),
        pools.intern_type(dep.peeled),
        pools.intern_def(dep.principal),
        dep.is_deep,
    )
}

fn decode_addr_free_unsize_dep(
    raw: WireAddrFreeUnsizeDep,
    resolver: &WirePoolsResolver<'_>,
) -> Option<AddrFreeUnsizeDep> {
    let (concrete_idx, peeled_idx, principal_idx, is_deep) = raw;
    Some(AddrFreeUnsizeDep {
        concrete: resolver.ty(concrete_idx)?,
        peeled: resolver.ty(peeled_idx)?,
        principal: resolver.def(principal_idx)?,
        is_deep,
    })
}

fn encode_addr_free_param_summaries(
    params: &[PartAddrFreeParamSummary],
    pools: &mut WirePoolsBuilder,
) -> Vec<WireAddrFreeParamSummary> {
    params
        .iter()
        .map(|p| {
            (
                p.param_idx,
                p.deps_may_ret
                    .iter()
                    .map(|&d| encode_field_ref_dep(d))
                    .collect(),
                p.deps_no_ret
                    .as_ref()
                    .map(|deps| deps.iter().map(|&d| encode_field_ref_dep(d)).collect()),
                p.unsize_deps_may_ret
                    .iter()
                    .map(|&u| encode_addr_free_unsize_dep(u, pools))
                    .collect(),
                p.unsize_deps_no_ret.as_ref().map(|us| {
                    us.iter()
                        .map(|&u| encode_addr_free_unsize_dep(u, pools))
                        .collect()
                }),
            )
        })
        .collect()
}

fn decode_addr_free_param_summaries(
    raw: Vec<WireAddrFreeParamSummary>,
    resolver: &WirePoolsResolver<'_>,
) -> Option<Vec<PartAddrFreeParamSummary>> {
    try_map_vec(raw, |(param_idx, may_raw, no_raw, umay_raw, uno_raw)| {
        if param_idx >= 64 {
            return None;
        }
        let deps_may_ret = try_map_vec(may_raw, |d| decode_field_ref_dep(d, resolver))?;
        let deps_no_ret = match no_raw {
            Some(v) => Some(try_map_vec(v, |d| decode_field_ref_dep(d, resolver))?),
            None => None,
        };
        let unsize_deps_may_ret =
            try_map_vec(umay_raw, |u| decode_addr_free_unsize_dep(u, resolver))?;
        let unsize_deps_no_ret = match uno_raw {
            Some(v) => Some(try_map_vec(v, |u| {
                decode_addr_free_unsize_dep(u, resolver)
            })?),
            None => None,
        };
        Some(PartAddrFreeParamSummary {
            param_idx,
            deps_may_ret,
            deps_no_ret,
            unsize_deps_may_ret,
            unsize_deps_no_ret,
        })
    })
}

impl PartitionHeapFacts {
    /// Serializes these partition heap/byte-view facts into a compact, deterministic postcard byte
    /// vector.
    #[expect(
        clippy::too_many_lines,
        reason = "single flat postcard wire serialization table mirroring from_wire_bytes"
    )]
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut pools = WirePoolsBuilder::default();
        let items: Vec<WireItemHeapFactRef<'_>> = self
            .items
            .iter()
            .map(|item| {
                let core: WireItemCoreRef<'_> = (
                    item.name,
                    item.kind,
                    item.flags,
                    item.std_op,
                    item.item_refs.as_slice(),
                    item.dead_intrinsic_fallbacks.as_slice(),
                    item.bv_direct_refs.as_slice(),
                    item.unsize_vtable_queries
                        .iter()
                        .map(|&(ty, key)| {
                            (
                                pools.intern_type(ty),
                                key.map(|k| (pools.intern_def(k.def), k.args_hash)),
                            )
                        })
                        .collect(),
                );
                let extra: WireItemExtra = (
                    item.jir_callees
                        .iter()
                        .map(|&edge| match edge.guard {
                            HeapCalleeGuard::Always => (edge.callee, 0, None, 0),
                            HeapCalleeGuard::StandardCall(op) => (edge.callee, 1, Some(op), 0),
                            HeapCalleeGuard::VecResizeTa => (edge.callee, 2, None, 0),
                            HeapCalleeGuard::DropMask(mask) => (edge.callee, 3, None, mask),
                        })
                        .collect(),
                    item.packed_arr_candidates
                        .iter()
                        .map(|&t| pools.intern_type(t))
                        .collect(),
                    item.packed_arr_disqualified
                        .iter()
                        .map(|&t| pools.intern_type(t))
                        .collect(),
                    item.box_acc
                        .as_deref()
                        .map(|acc| encode_box_acc(acc, &mut pools)),
                    encode_param_summaries(&item.field_ref_params),
                    encode_addr_free_param_summaries(&item.addr_free_ref_params, &mut pools),
                    item.pending_field_slot_borrows
                        .iter()
                        .map(|b| {
                            (
                                encode_field_slot_key(b.key, &mut pools),
                                encode_boxed_set(&b.containers, &mut pools),
                                b.deps.iter().map(|&d| encode_field_ref_dep(d)).collect(),
                            )
                        })
                        .collect(),
                    item.raw_alloc
                        .as_deref()
                        .map(|s| encode_raw_alloc_summary(s, &mut pools)),
                );
                (core, extra)
            })
            .collect();

        let vtables: Vec<WireVtable> = self
            .vtables
            .iter()
            .map(|&(concrete, principal, name_idx)| {
                (
                    pools.intern_type(concrete),
                    principal.map(|k| (pools.intern_def(k.def), k.args_hash)),
                    name_idx,
                )
            })
            .collect();

        let refs: WireRefs = (
            self.referenced_adt_defs
                .iter()
                .map(|&d| pools.intern_def(d))
                .collect(),
            self.referenced_adt_types
                .iter()
                .map(|&t| pools.intern_type(t))
                .collect(),
            self.referenced_non_adt_keys
                .iter()
                .map(|k| encode_non_adt_box_key(k, &mut pools))
                .collect(),
            self.referenced_zst_keys
                .iter()
                .map(|&z| encode_zst_key(z, &mut pools))
                .collect(),
            self.referenced_arr_vec_types
                .iter()
                .map(|&t| pools.intern_type(t))
                .collect(),
        );

        let v9_extra_wire = (
            self.ptr_world_items
                .iter()
                .map(|(&idx, pw)| (idx, pw.to_wire_bytes()))
                .collect::<Vec<_>>(),
            self.vec_int_types
                .iter()
                .map(|(&idx, (tys, all))| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                        *all,
                    )
                })
                .collect::<Vec<_>>(),
            self.rc_retype_types
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.unowned_vec_consumers
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.item_vec_tys
                .iter()
                .map(|(&idx, &t)| (idx, pools.intern_type(t)))
                .collect::<Vec<_>>(),
            self.item_rc_slice_tys
                .iter()
                .map(|(&idx, &(rc_in, tail))| {
                    (
                        idx,
                        pools.intern_type(rc_in),
                        tail.map(|t| pools.intern_type(t)),
                    )
                })
                .collect::<Vec<_>>(),
            self.offset0_only_params
                .iter()
                .map(|(&idx, ps)| {
                    (
                        idx,
                        ps.iter()
                            .map(|p| (p.param_idx, p.writes, p.deps.clone()))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.std_crate_ids.as_slice(),
            self.referenced_smi_vec_types
                .iter()
                .map(|&t| pools.intern_type(t))
                .collect::<Vec<_>>(),
            self.smi_arr_adt_contained
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.smi_arr_cloned
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.smi_arr_disqualified
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.referenced_unboxed_box_types
                .iter()
                .map(|&t| pools.intern_type(t))
                .collect::<Vec<_>>(),
            self.unboxed_box_candidates
                .iter()
                .map(|(&idx, entries)| {
                    (
                        idx,
                        entries
                            .iter()
                            .map(|(box_ty, meta)| {
                                (
                                    pools.intern_type(*box_ty),
                                    pools.intern_def(meta.pointee_def),
                                    meta.inner_boxes
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.unboxed_box_disqualified
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            (
                self.bare_arr_disqualified
                    .iter()
                    .map(|(&idx, tys)| {
                        (
                            idx,
                            tys.iter()
                                .map(|&t| pools.intern_type(t))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>(),
                (
                    self.drop_glues
                        .iter()
                        .map(|&(ty, name_idx)| (pools.intern_type(ty), name_idx))
                        .collect::<Vec<_>>(),
                    self.rc_tables
                        .iter()
                        .map(|entries| {
                            entries
                                .iter()
                                .map(|e| {
                                    (
                                        pools.intern_type(e.handle_ty),
                                        pools.intern_type(e.pointee_ty),
                                        pools.intern_type(e.peeled_pointee_ty),
                                        e.inner_ty.map(|t| pools.intern_type(t)),
                                        e.elig_non_fat,
                                        e.elig_fat,
                                        e.is_dyn_pointee,
                                        e.intrusive_payload_elig,
                                        e.pointee_has_own_drop,
                                    )
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>(),
                    self.item_rc_table
                        .iter()
                        .map(|(&idx, &tbl_idx)| (idx, tbl_idx))
                        .collect::<Vec<_>>(),
                    self.item_rc_hooks
                        .iter()
                        .map(|(&idx, h)| {
                            (
                                idx,
                                encode_rc_hook_target(h.target, &mut pools),
                                h.drop_tys
                                    .iter()
                                    .map(|&t| pools.intern_type(t))
                                    .collect::<Vec<_>>(),
                                h.is_dyn_pointee,
                            )
                        })
                        .collect::<Vec<_>>(),
                    self.item_rc_call_edges
                        .iter()
                        .map(|(&idx, edges)| {
                            (
                                idx,
                                edges
                                    .iter()
                                    .map(|e| {
                                        (
                                            e.callee,
                                            encode_rc_hook_target(e.target, &mut pools),
                                            e.drop_tys
                                                .iter()
                                                .map(|&t| pools.intern_type(t))
                                                .collect::<Vec<_>>(),
                                        )
                                    })
                                    .collect::<Vec<_>>(),
                            )
                        })
                        .collect::<Vec<_>>(),
                    self.native_rc_audit
                        .iter()
                        .map(|(&idx, a)| {
                            (
                                idx,
                                a.all,
                                a.handles
                                    .iter()
                                    .map(|&t| pools.intern_type(t))
                                    .collect::<Vec<_>>(),
                                a.inners
                                    .iter()
                                    .map(|&t| pools.intern_type(t))
                                    .collect::<Vec<_>>(),
                                a.equiv_edges
                                    .iter()
                                    .map(|&(x, y)| (pools.intern_type(x), pools.intern_type(y)))
                                    .collect::<Vec<_>>(),
                                a.from_vec_deps
                                    .iter()
                                    .map(|&(v, r)| {
                                        (v.map(|t| pools.intern_type(t)), pools.intern_type(r))
                                    })
                                    .collect::<Vec<_>>(),
                                a.from_string_deps
                                    .iter()
                                    .map(|&t| pools.intern_type(t))
                                    .collect::<Vec<_>>(),
                                (
                                    a.raw_map_all,
                                    a.raw_map_handles
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                    a.raw_map_pointees
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                    a.raw_ptr_cast_edges
                                        .iter()
                                        .map(|&(x, y)| (pools.intern_type(x), pools.intern_type(y)))
                                        .collect::<Vec<_>>(),
                                    a.raw_int_to_ptr_pointees
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                    a.count_obs_all,
                                    a.count_obs_handles
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                    a.count_obs_pointees
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                    (
                                        a.intrusive_disq_all,
                                        a.intrusive_disq_handles
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                        a.intrusive_disq_pointees
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                        a.intrusive_raw_ptr_pointees
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                        a.whole_struct_mutated_pointees
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                        a.non_zst_raw_ptr_cast_pointees
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                    ),
                                ),
                            )
                        })
                        .collect::<Vec<_>>(),
                    (
                        self.referenced_dyn_principals
                            .iter()
                            .map(|&d| pools.intern_def(d))
                            .collect::<Vec<_>>(),
                        self.referenced_dyn_tys
                            .iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                        self.dyn_drop_funcs
                            .iter()
                            .map(|(&idx, f)| {
                                (
                                    idx,
                                    f.fail_closed_all,
                                    f.disqualified
                                        .iter()
                                        .map(|&d| pools.intern_def(d))
                                        .collect::<Vec<_>>(),
                                    f.upcast_edges
                                        .iter()
                                        .map(|&(a, b)| (pools.intern_def(a), pools.intern_def(b)))
                                        .collect::<Vec<_>>(),
                                    f.disqualified_dyn_tys
                                        .iter()
                                        .map(|&t| pools.intern_type(t))
                                        .collect::<Vec<_>>(),
                                    f.unsize_edges
                                        .iter()
                                        .map(|&(dt, d, c)| {
                                            (
                                                pools.intern_type(dt),
                                                pools.intern_def(d),
                                                pools.intern_type(c),
                                            )
                                        })
                                        .collect::<Vec<_>>(),
                                    f.dyn_ty_upcast_edges
                                        .iter()
                                        .map(|&((ft, fd), (tt, td))| {
                                            (
                                                pools.intern_type(ft),
                                                pools.intern_def(fd),
                                                pools.intern_type(tt),
                                                pools.intern_def(td),
                                            )
                                        })
                                        .collect::<Vec<_>>(),
                                    f.opaque_unsize_principals
                                        .iter()
                                        .map(|&d| pools.intern_def(d))
                                        .collect::<Vec<_>>(),
                                )
                            })
                            .collect::<Vec<_>>(),
                        self.dyn_drop_vtables
                            .iter()
                            .map(|(&idx, vt)| {
                                (
                                    idx,
                                    vt.concrete.map(|t| pools.intern_type(t)),
                                    vt.trait_ref.map(|d| pools.intern_def(d)),
                                    vt.opaque,
                                    (
                                        vt.drop_deps.always_needs_drop,
                                        vt.drop_deps.needs_native_string,
                                        vt.drop_deps.needs_unregistered_box,
                                        vt.drop_deps.needs_non_fat_rc,
                                        vt.drop_deps
                                            .req_native_vecs
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                        vt.drop_deps
                                            .req_unobserved_native_rcs
                                            .iter()
                                            .map(|&t| pools.intern_type(t))
                                            .collect::<Vec<_>>(),
                                        vt.drop_deps
                                            .req_noop_dyn_principals
                                            .iter()
                                            .map(|&d| pools.intern_def(d))
                                            .collect::<Vec<_>>(),
                                        vt.drop_deps
                                            .req_noop_dyn_tys
                                            .iter()
                                            .map(|&(t, d)| {
                                                (pools.intern_type(t), pools.intern_def(d))
                                            })
                                            .collect::<Vec<_>>(),
                                    ),
                                    vt.super_vtables.clone(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    ),
                    self.id_free_array_params
                        .iter()
                        .map(|(&idx, ps)| (idx, encode_param_summaries(ps)))
                        .collect::<Vec<_>>(),
                ),
            ),
        );
        let v9_extra_bytes = postcard::to_allocvec(&v9_extra_wire)
            .expect("invariant: PartitionHeapFacts v9 extra serialization is infallible");

        let wire: WirePartitionHeapFactsRef<'_> = (
            PARTITION_HEAP_FACTS_SCHEMA,
            self.allocator_provider,
            self.has_native_type_candidate,
            (self.str_pool.as_slice(), pools.defs, pools.types),
            items,
            vtables,
            refs,
            v9_extra_bytes,
        );
        postcard::to_allocvec(&wire)
            .expect("invariant: PartitionHeapFacts postcard serialization is infallible")
    }

    /// Decodes a [`PartitionHeapFacts`] blob, failing closed (`None`) on any schema mismatch,
    /// trailing bytes, corrupt enum tag, invalid bitflag, or out-of-bounds pool index.
    pub fn from_wire_bytes(bytes: &[u8]) -> Option<Self> {
        crate::profile::time("heap_facts.decode", || Self::from_wire_bytes_inner(bytes))
    }

    fn from_wire_bytes_inner(bytes: &[u8]) -> Option<Self> {
        let (
            (
                schema,
                allocator_provider,
                has_native_type_candidate,
                (strs, defs, types),
                items_raw,
                vtables_raw,
                (ref_defs_raw, ref_adt_tys_raw, ref_non_adt_raw, ref_zst_raw, ref_arr_vec_raw),
                v9_extra_bytes,
            ),
            rest,
        ) = postcard::take_from_bytes::<WirePartitionHeapFacts>(bytes).ok()?;
        if !rest.is_empty() || schema != PARTITION_HEAP_FACTS_SCHEMA {
            return None;
        }
        let resolver = WirePoolsResolver {
            str_len: strs.len(),
            defs: &defs,
            types: &types,
        };

        let items = try_map_vec(items_raw, |(core, extra)| {
            decode_item_heap_fact(core, extra, &resolver)
        })?;

        let vtables = try_map_vec(vtables_raw, |(ty_idx, key_raw, name_idx)| {
            let concrete = resolver.ty(ty_idx)?;
            let principal = match key_raw {
                Some((def_idx, args_hash)) => {
                    Some(TraitRefKey::new(resolver.def(def_idx)?, args_hash))
                }
                None => None,
            };
            let name = resolver.check_str(name_idx)?;
            Some((concrete, principal, name))
        })?;

        let referenced_adt_defs = try_map_vec(ref_defs_raw, |d| resolver.def(d))?;
        let referenced_adt_types = try_map_vec(ref_adt_tys_raw, |t| resolver.ty(t))?;
        let referenced_non_adt_keys =
            try_map_vec(ref_non_adt_raw, |k| decode_non_adt_box_key(k, &resolver))?;
        let referenced_zst_keys = try_map_vec(ref_zst_raw, |z| decode_zst_key(z, &resolver))?;
        let referenced_arr_vec_types = try_map_vec(ref_arr_vec_raw, |t| resolver.ty(t))?;

        type WireOffset0Raw = Vec<(u32, Vec<(u8, bool, Vec<(u32, u8)>)>)>;
        type WireUnboxedBoxCandRaw = Vec<(u32, Vec<(u32, u32, Vec<u32>)>)>;
        type WireV9Extra = (
            Vec<(u32, Vec<u8>)>,
            Vec<(u32, Vec<u32>, bool)>,
            Vec<(u32, Vec<u32>)>,
            Vec<(u32, Vec<u32>)>,
            Vec<(u32, u32)>,
            Vec<(u32, u32, Option<u32>)>,
            WireOffset0Raw,
            Vec<u64>,
            Vec<u32>,
            Vec<(u32, Vec<u32>)>,
            Vec<(u32, Vec<u32>)>,
            Vec<(u32, Vec<u32>)>,
            Vec<u32>,
            WireUnboxedBoxCandRaw,
            Vec<(u32, Vec<u32>)>,
            (Vec<(u32, Vec<u32>)>, WireNativeRcExtra),
        );
        let (
            (
                pw_items_raw,
                vec_int_raw,
                rc_retype_raw,
                unowned_vec_raw,
                item_vec_raw,
                item_rc_raw,
                offset0_raw,
                std_crate_ids,
                ref_smi_vec_raw,
                smi_adt_raw,
                smi_cloned_raw,
                smi_disq_raw,
                ref_unboxed_box_raw,
                unboxed_box_cand_raw,
                unboxed_box_disq_raw,
                (bare_arr_disq_raw, native_rc_extra_raw),
            ),
            v9_rest,
        ) = postcard::take_from_bytes::<WireV9Extra>(&v9_extra_bytes).ok()?;
        if !v9_rest.is_empty() {
            return None;
        }
        let mut ptr_world_items = BTreeMap::new();
        for (idx, pw_bytes) in pw_items_raw {
            ptr_world_items.insert(idx, PtrWorldPartitionSummary::from_wire_bytes(&pw_bytes)?);
        }
        let mut vec_int_types = BTreeMap::new();
        for (idx, tys, all) in vec_int_raw {
            vec_int_types.insert(idx, (try_map_vec(tys, |t| resolver.ty(t))?, all));
        }
        let mut rc_retype_types = BTreeMap::new();
        for (idx, tys) in rc_retype_raw {
            rc_retype_types.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut unowned_vec_consumers = BTreeMap::new();
        for (idx, tys) in unowned_vec_raw {
            unowned_vec_consumers.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut item_vec_tys = BTreeMap::new();
        for (idx, t) in item_vec_raw {
            item_vec_tys.insert(idx, resolver.ty(t)?);
        }
        let mut item_rc_slice_tys = BTreeMap::new();
        for (idx, rc_in, tail) in item_rc_raw {
            let tail_ty = match tail {
                Some(t) => Some(resolver.ty(t)?),
                None => None,
            };
            item_rc_slice_tys.insert(idx, (resolver.ty(rc_in)?, tail_ty));
        }
        let mut offset0_only_params = BTreeMap::new();
        for (idx, ps_raw) in offset0_raw {
            let mut ps = Vec::with_capacity(ps_raw.len());
            for (param_idx, writes, deps_raw) in ps_raw {
                let mut deps = Vec::with_capacity(deps_raw.len());
                for (callee_idx, arg_idx) in deps_raw {
                    deps.push((resolver.check_str(callee_idx)?, arg_idx));
                }
                ps.push(PartOffset0ParamSummary {
                    param_idx,
                    writes,
                    deps,
                });
            }
            offset0_only_params.insert(idx, ps);
        }

        let referenced_smi_vec_types = try_map_vec(ref_smi_vec_raw, |t| resolver.ty(t))?;
        let mut smi_arr_adt_contained = BTreeMap::new();
        for (idx, tys) in smi_adt_raw {
            smi_arr_adt_contained.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut smi_arr_cloned = BTreeMap::new();
        for (idx, tys) in smi_cloned_raw {
            smi_arr_cloned.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut smi_arr_disqualified = BTreeMap::new();
        for (idx, tys) in smi_disq_raw {
            smi_arr_disqualified.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let referenced_unboxed_box_types = try_map_vec(ref_unboxed_box_raw, |t| resolver.ty(t))?;
        let mut unboxed_box_candidates = BTreeMap::new();
        for (idx, entries) in unboxed_box_cand_raw {
            let mut decoded = Vec::with_capacity(entries.len());
            for (box_ty_idx, def_idx, inner_raw) in entries {
                decoded.push((
                    resolver.ty(box_ty_idx)?,
                    super::UnboxedBoxMeta {
                        pointee_def: resolver.def(def_idx)?,
                        inner_boxes: try_map_vec(inner_raw, |t| resolver.ty(t))?,
                    },
                ));
            }
            unboxed_box_candidates.insert(idx, decoded);
        }
        let mut unboxed_box_disqualified = BTreeMap::new();
        for (idx, tys) in unboxed_box_disq_raw {
            unboxed_box_disqualified.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut bare_arr_disqualified = BTreeMap::new();
        for (idx, tys) in bare_arr_disq_raw {
            bare_arr_disqualified.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }

        let DecodedNativeRcExtra {
            drop_glues,
            rc_tables,
            item_rc_table,
            item_rc_hooks,
            item_rc_call_edges,
            native_rc_audit,
            referenced_dyn_principals,
            referenced_dyn_tys,
            dyn_drop_funcs,
            dyn_drop_vtables,
            id_free_array_params,
        } = decode_native_rc_wire_extra(native_rc_extra_raw, items.len(), &resolver)?;

        Some(Self {
            allocator_provider,
            has_native_type_candidate,
            str_pool: strs,
            items,
            vtables,
            referenced_adt_defs,
            referenced_adt_types,
            referenced_non_adt_keys,
            referenced_zst_keys,
            referenced_arr_vec_types,
            referenced_smi_vec_types,
            referenced_unboxed_box_types,
            vec_int_types,
            rc_retype_types,
            unowned_vec_consumers,
            item_vec_tys,
            item_rc_slice_tys,
            ptr_world_items,
            offset0_only_params,
            std_crate_ids,
            smi_arr_adt_contained,
            smi_arr_cloned,
            smi_arr_disqualified,
            unboxed_box_candidates,
            unboxed_box_disqualified,
            bare_arr_disqualified,
            drop_glues,
            rc_tables,
            item_rc_table,
            item_rc_hooks,
            item_rc_call_edges,
            native_rc_audit,
            referenced_dyn_principals,
            referenced_dyn_tys,
            dyn_drop_funcs,
            dyn_drop_vtables,
            id_free_array_params,
        })
    }
}

type WireRcHookTarget = (u8, u32, u32, bool, bool);
type WireRcTableRaw = Vec<Vec<(u32, u32, u32, Option<u32>, bool, bool, bool, bool, bool)>>;
type WireRcHooksRaw = Vec<(u32, WireRcHookTarget, Vec<u32>, bool)>;
type WireRcCallEdgesRaw = Vec<(u32, Vec<(u32, WireRcHookTarget, Vec<u32>)>)>;
type WireIntrusiveRcAuditRaw = (bool, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);
type WireNativeRcPlanAuditRaw = (
    bool,
    Vec<u32>,
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<u32>,
    bool,
    Vec<u32>,
    Vec<u32>,
    WireIntrusiveRcAuditRaw,
);
type WireNativeRcAuditRaw = Vec<(
    u32,
    bool,
    Vec<u32>,
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(Option<u32>, u32)>,
    Vec<u32>,
    WireNativeRcPlanAuditRaw,
)>;
type WireDynDropDepsRaw = (
    bool,
    bool,
    bool,
    bool,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<(u32, u32)>,
);
type WireDynDropFuncsRaw = Vec<(
    u32,
    bool,
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<u32>,
    Vec<(u32, u32, u32)>,
    Vec<(u32, u32, u32, u32)>,
    Vec<u32>,
)>;
type WireDynDropVtablesRaw = Vec<(
    u32,
    Option<u32>,
    Option<u32>,
    bool,
    WireDynDropDepsRaw,
    Vec<u32>,
)>;
type WireDynDropExtra = (
    Vec<u32>,
    Vec<u32>,
    WireDynDropFuncsRaw,
    WireDynDropVtablesRaw,
);
type WireNativeRcExtra = (
    Vec<(u32, u32)>,
    WireRcTableRaw,
    Vec<(u32, u32)>,
    WireRcHooksRaw,
    WireRcCallEdgesRaw,
    WireNativeRcAuditRaw,
    WireDynDropExtra,
    Vec<(u32, Vec<WireFieldRefParamSummary>)>,
);

struct DecodedNativeRcExtra {
    drop_glues: Vec<(TypeId, u32)>,
    rc_tables: Vec<Vec<RcFamilyEntry>>,
    item_rc_table: BTreeMap<u32, u32>,
    item_rc_hooks: BTreeMap<u32, PartRcHookItem>,
    item_rc_call_edges: BTreeMap<u32, Vec<PartRcCallEdge>>,
    native_rc_audit: BTreeMap<u32, PartNativeRcAudit>,
    referenced_dyn_principals: Vec<DefinitionId>,
    referenced_dyn_tys: Vec<TypeId>,
    dyn_drop_funcs: BTreeMap<u32, DynDropFuncFacts>,
    dyn_drop_vtables: BTreeMap<u32, DynDropVtableFact<u32>>,
    id_free_array_params: BTreeMap<u32, Vec<PartFieldRefParamSummary>>,
}

#[expect(
    clippy::too_many_lines,
    reason = "decodes and validates every wire side-table in WireNativeRcExtra into DecodedNativeRcExtra"
)]
fn decode_native_rc_wire_extra(
    raw: WireNativeRcExtra,
    item_count: usize,
    resolver: &WirePoolsResolver<'_>,
) -> Option<DecodedNativeRcExtra> {
    let (
        drop_glues_raw,
        rc_tables_raw,
        item_rc_table_raw,
        item_rc_hooks_raw,
        item_rc_call_edges_raw,
        native_rc_audit_raw,
        (ref_dyn_raw, ref_dyn_tys_raw, dyn_funcs_raw, dyn_vtables_raw),
        id_free_raw,
    ) = raw;
    let drop_glues = try_map_vec(drop_glues_raw, |(ty_idx, name_idx)| {
        Some((resolver.ty(ty_idx)?, resolver.check_str(name_idx)?))
    })?;
    let rc_tables = try_map_vec(rc_tables_raw, |entries_raw| {
        try_map_vec(
            entries_raw,
            |(
                h_idx,
                pt_idx,
                peeled_pt_idx,
                inner_opt,
                elig_non_fat,
                elig_fat,
                is_dyn_pointee,
                intrusive_payload_elig,
                pointee_has_own_drop,
            )| {
                let inner_ty = match inner_opt {
                    Some(t) => Some(resolver.ty(t)?),
                    None => None,
                };
                Some(RcFamilyEntry {
                    handle_ty: resolver.ty(h_idx)?,
                    pointee_ty: resolver.ty(pt_idx)?,
                    peeled_pointee_ty: resolver.ty(peeled_pt_idx)?,
                    inner_ty,
                    elig_non_fat,
                    elig_fat,
                    is_dyn_pointee,
                    intrusive_payload_elig,
                    pointee_has_own_drop,
                })
            },
        )
    })?;
    let mut item_rc_table = BTreeMap::new();
    for (idx, tbl_idx) in item_rc_table_raw {
        if (idx as usize) >= item_count || (tbl_idx as usize) >= rc_tables.len() {
            return None;
        }
        item_rc_table.insert(idx, tbl_idx);
    }
    let mut item_rc_hooks = BTreeMap::new();
    for (idx, target_raw, drop_tys_raw, is_dyn_pointee) in item_rc_hooks_raw {
        if (idx as usize) >= item_count {
            return None;
        }
        item_rc_hooks.insert(
            idx,
            PartRcHookItem {
                target: decode_rc_hook_target(target_raw, resolver)?,
                drop_tys: try_map_vec(drop_tys_raw, |t| resolver.ty(t))?,
                is_dyn_pointee,
            },
        );
    }
    let mut item_rc_call_edges = BTreeMap::new();
    for (idx, edges_raw) in item_rc_call_edges_raw {
        if (idx as usize) >= item_count {
            return None;
        }
        let edges = try_map_vec(edges_raw, |(callee_idx, target_raw, drop_tys_raw)| {
            Some(PartRcCallEdge {
                callee: resolver.check_str(callee_idx)?,
                target: decode_rc_hook_target(target_raw, resolver)?,
                drop_tys: try_map_vec(drop_tys_raw, |t| resolver.ty(t))?,
            })
        })?;
        item_rc_call_edges.insert(idx, edges);
    }
    let mut native_rc_audit = BTreeMap::new();
    for (
        idx,
        all,
        handles_raw,
        inners_raw,
        equiv_raw,
        from_vec_raw,
        from_str_raw,
        (
            raw_map_all,
            raw_map_handles_raw,
            raw_map_pointees_raw,
            raw_ptr_cast_raw,
            raw_int_to_ptr_raw,
            count_obs_all,
            count_obs_handles_raw,
            count_obs_pointees_raw,
            (
                intrusive_disq_all,
                intrusive_disq_handles_raw,
                intrusive_disq_pointees_raw,
                intrusive_raw_ptr_raw,
                whole_struct_mut_raw,
                non_zst_raw_cast_raw,
            ),
        ),
    ) in native_rc_audit_raw
    {
        if (idx as usize) >= item_count {
            return None;
        }
        let handles = try_map_vec(handles_raw, |t| resolver.ty(t))?;
        let inners = try_map_vec(inners_raw, |t| resolver.ty(t))?;
        let equiv_edges =
            try_map_vec(equiv_raw, |(a, b)| Some((resolver.ty(a)?, resolver.ty(b)?)))?;
        let from_vec_deps = try_map_vec(from_vec_raw, |(v_opt, r)| {
            let v = match v_opt {
                Some(t) => Some(resolver.ty(t)?),
                None => None,
            };
            Some((v, resolver.ty(r)?))
        })?;
        let from_string_deps = try_map_vec(from_str_raw, |t| resolver.ty(t))?;
        let raw_map_handles = try_map_vec(raw_map_handles_raw, |t| resolver.ty(t))?;
        let raw_map_pointees = try_map_vec(raw_map_pointees_raw, |t| resolver.ty(t))?;
        let raw_ptr_cast_edges = try_map_vec(raw_ptr_cast_raw, |(a, b)| {
            Some((resolver.ty(a)?, resolver.ty(b)?))
        })?;
        let raw_int_to_ptr_pointees = try_map_vec(raw_int_to_ptr_raw, |t| resolver.ty(t))?;
        let count_obs_handles = try_map_vec(count_obs_handles_raw, |t| resolver.ty(t))?;
        let count_obs_pointees = try_map_vec(count_obs_pointees_raw, |t| resolver.ty(t))?;
        let intrusive_disq_handles = try_map_vec(intrusive_disq_handles_raw, |t| resolver.ty(t))?;
        let intrusive_disq_pointees = try_map_vec(intrusive_disq_pointees_raw, |t| resolver.ty(t))?;
        let intrusive_raw_ptr_pointees = try_map_vec(intrusive_raw_ptr_raw, |t| resolver.ty(t))?;
        let whole_struct_mutated_pointees = try_map_vec(whole_struct_mut_raw, |t| resolver.ty(t))?;
        let non_zst_raw_ptr_cast_pointees = try_map_vec(non_zst_raw_cast_raw, |t| resolver.ty(t))?;
        native_rc_audit.insert(
            idx,
            PartNativeRcAudit {
                all,
                handles,
                inners,
                equiv_edges,
                from_vec_deps,
                from_string_deps,
                raw_map_all,
                raw_map_handles,
                raw_map_pointees,
                raw_ptr_cast_edges,
                raw_int_to_ptr_pointees,
                count_obs_all,
                count_obs_handles,
                count_obs_pointees,
                intrusive_disq_all,
                intrusive_disq_handles,
                intrusive_disq_pointees,
                intrusive_raw_ptr_pointees,
                whole_struct_mutated_pointees,
                non_zst_raw_ptr_cast_pointees,
            },
        );
    }
    let referenced_dyn_principals = try_map_vec(ref_dyn_raw, |d| resolver.def(d))?;
    let referenced_dyn_tys = try_map_vec(ref_dyn_tys_raw, |t| resolver.ty(t))?;
    let mut dyn_drop_funcs = BTreeMap::new();
    for (
        idx,
        fail_closed_all,
        disq_raw,
        edges_raw,
        disq_tys_raw,
        unsize_raw,
        dyn_ty_upcast_raw,
        opaque_unsize_raw,
    ) in dyn_funcs_raw
    {
        if (idx as usize) >= item_count {
            return None;
        }
        let disqualified = try_map_vec(disq_raw, |d| resolver.def(d))?;
        let upcast_edges = try_map_vec(edges_raw, |(a, b)| {
            Some((resolver.def(a)?, resolver.def(b)?))
        })?;
        let disqualified_dyn_tys = try_map_vec(disq_tys_raw, |t| resolver.ty(t))?;
        let unsize_edges = try_map_vec(unsize_raw, |(dt, d, c)| {
            Some((resolver.ty(dt)?, resolver.def(d)?, resolver.ty(c)?))
        })?;
        let dyn_ty_upcast_edges = try_map_vec(dyn_ty_upcast_raw, |(ft, fd, tt, td)| {
            Some((
                (resolver.ty(ft)?, resolver.def(fd)?),
                (resolver.ty(tt)?, resolver.def(td)?),
            ))
        })?;
        let opaque_unsize_principals = try_map_vec(opaque_unsize_raw, |d| resolver.def(d))?;
        dyn_drop_funcs.insert(
            idx,
            DynDropFuncFacts {
                fail_closed_all,
                disqualified,
                upcast_edges,
                disqualified_dyn_tys,
                unsize_edges,
                dyn_ty_upcast_edges,
                opaque_unsize_principals,
            },
        );
    }
    let mut dyn_drop_vtables = BTreeMap::new();
    for (
        idx,
        concrete_raw,
        trait_ref_raw,
        opaque,
        (
            always_needs_drop,
            needs_native_string,
            needs_unregistered_box,
            needs_non_fat_rc,
            req_vecs_raw,
            req_rcs_raw,
            req_dyns_raw,
            req_dyn_tys_raw,
        ),
        super_vtables_raw,
    ) in dyn_vtables_raw
    {
        if (idx as usize) >= item_count || !resolver.check_strs(&super_vtables_raw) {
            return None;
        }
        let concrete = match concrete_raw {
            Some(t) => Some(resolver.ty(t)?),
            None => None,
        };
        let trait_ref = match trait_ref_raw {
            Some(d) => Some(resolver.def(d)?),
            None => None,
        };
        let req_native_vecs = try_map_vec(req_vecs_raw, |t| resolver.ty(t))?;
        let req_unobserved_native_rcs = try_map_vec(req_rcs_raw, |t| resolver.ty(t))?;
        let req_noop_dyn_principals = try_map_vec(req_dyns_raw, |d| resolver.def(d))?;
        let req_noop_dyn_tys = try_map_vec(req_dyn_tys_raw, |(t, d)| {
            Some((resolver.ty(t)?, resolver.def(d)?))
        })?;
        dyn_drop_vtables.insert(
            idx,
            DynDropVtableFact {
                concrete,
                trait_ref,
                opaque,
                drop_deps: VtableDropDeps {
                    always_needs_drop,
                    needs_native_string,
                    needs_unregistered_box,
                    needs_non_fat_rc,
                    req_native_vecs,
                    req_unobserved_native_rcs,
                    req_noop_dyn_principals,
                    req_noop_dyn_tys,
                },
                super_vtables: super_vtables_raw,
            },
        );
    }
    let mut id_free_array_params = BTreeMap::new();
    for (idx, ps_raw) in id_free_raw {
        if (idx as usize) >= item_count {
            return None;
        }
        id_free_array_params.insert(idx, decode_param_summaries(ps_raw, resolver)?);
    }
    Some(DecodedNativeRcExtra {
        drop_glues,
        rc_tables,
        item_rc_table,
        item_rc_hooks,
        item_rc_call_edges,
        native_rc_audit,
        referenced_dyn_principals,
        referenced_dyn_tys,
        dyn_drop_funcs,
        dyn_drop_vtables,
        id_free_array_params,
    })
}

fn encode_rc_hook_target(
    target: PartRcHookTarget,
    pools: &mut WirePoolsBuilder,
) -> WireRcHookTarget {
    match target {
        PartRcHookTarget::Handle(h) => (0, pools.intern_type(h), 0, false, false),
        PartRcHookTarget::Pointee {
            pointee_ty,
            peeled_pointee_ty,
            elig_non_fat,
            elig_fat,
        } => (
            1,
            pools.intern_type(pointee_ty),
            pools.intern_type(peeled_pointee_ty),
            elig_non_fat,
            elig_fat,
        ),
    }
}

fn decode_rc_hook_target(
    raw: WireRcHookTarget,
    resolver: &WirePoolsResolver<'_>,
) -> Option<PartRcHookTarget> {
    match raw {
        (0, h_idx, 0, false, false) => Some(PartRcHookTarget::Handle(resolver.ty(h_idx)?)),
        (1, pt_idx, peeled_pt_idx, elig_non_fat, elig_fat) => Some(PartRcHookTarget::Pointee {
            pointee_ty: resolver.ty(pt_idx)?,
            peeled_pointee_ty: resolver.ty(peeled_pt_idx)?,
            elig_non_fat,
            elig_fat,
        }),
        _ => None,
    }
}

fn decode_item_heap_fact(
    core: WireItemCore,
    extra: WireItemExtra,
    resolver: &WirePoolsResolver<'_>,
) -> Option<ItemHeapFact> {
    let (
        name_idx,
        kind,
        flags,
        std_op,
        item_refs,
        dead_intrinsic_fallbacks,
        bv_direct_refs,
        vtable_queries_raw,
    ) = core;
    if (flags & !ALL_VALID_FLAGS) != 0 {
        return None;
    }
    let name = resolver.check_str(name_idx)?;
    if !resolver.check_strs(&item_refs)
        || !resolver.check_strs(&dead_intrinsic_fallbacks)
        || !resolver.check_strs(&bv_direct_refs)
    {
        return None;
    }

    let (
        callees_raw,
        packed_cand_raw,
        packed_disq_raw,
        box_acc_raw,
        field_params_raw,
        addr_free_params_raw,
        pending_borrows_raw,
        raw_alloc_raw,
    ) = extra;

    let unsize_vtable_queries = try_map_vec(vtable_queries_raw, |(ty_idx, key_raw)| {
        let ty = resolver.ty(ty_idx)?;
        let key = match key_raw {
            Some((def_idx, args_hash)) => Some(TraitRefKey::new(resolver.def(def_idx)?, args_hash)),
            None => None,
        };
        Some((ty, key))
    })?;

    let jir_callees = try_map_vec(callees_raw, |(callee_idx, tag, op_opt, mask)| {
        let callee = resolver.check_str(callee_idx)?;
        let guard = match (tag, op_opt, mask) {
            (0, None, 0) => HeapCalleeGuard::Always,
            (1, Some(op), 0) => HeapCalleeGuard::StandardCall(op),
            (2, None, 0) => HeapCalleeGuard::VecResizeTa,
            (3, None, m) if m != 0 && (m & !ALL_DROP_SKIP_BITS) == 0 => {
                HeapCalleeGuard::DropMask(m)
            }
            _ => return None,
        };
        Some(HeapCalleeEdge { callee, guard })
    })?;

    let packed_arr_candidates = try_map_vec(packed_cand_raw, |i| resolver.ty(i))?;
    let packed_arr_disqualified = try_map_vec(packed_disq_raw, |i| resolver.ty(i))?;
    let box_acc = match box_acc_raw {
        Some(raw) => Some(Box::new(decode_box_acc(raw, resolver)?)),
        None => None,
    };
    let field_ref_params = decode_param_summaries(field_params_raw, resolver)?;
    let addr_free_ref_params = decode_addr_free_param_summaries(addr_free_params_raw, resolver)?;
    let pending_field_slot_borrows =
        try_map_vec(pending_borrows_raw, |(key_raw, cont_raw, deps_raw)| {
            let key = decode_field_slot_key(key_raw, resolver)?;
            let containers = decode_boxed_set(cont_raw, resolver)?;
            let deps = try_map_vec(deps_raw, |d| decode_field_ref_dep(d, resolver))?;
            Some(PartPendingFieldSlotBorrow {
                key,
                containers,
                deps,
            })
        })?;

    let raw_alloc = match raw_alloc_raw {
        Some(raw) => Some(Box::new(decode_raw_alloc_summary(raw, resolver)?)),
        None => None,
    };

    Some(ItemHeapFact {
        name,
        kind,
        flags,
        std_op,
        item_refs,
        dead_intrinsic_fallbacks,
        bv_direct_refs,
        unsize_vtable_queries,
        jir_callees,
        packed_arr_candidates,
        packed_arr_disqualified,
        box_acc,
        field_ref_params,
        addr_free_ref_params,
        pending_field_slot_borrows,
        raw_alloc,
    })
}

fn encode_raw_alloc_carrier(
    carrier: RawAllocCarrier,
    pools: &mut WirePoolsBuilder,
) -> WireRawAllocCarrier {
    match carrier {
        RawAllocCarrier::DirectPtr => (0, 0, 0),
        RawAllocCarrier::StructField { adt_def, field_idx } => {
            (1, pools.intern_def(adt_def), field_idx)
        }
    }
}

fn decode_raw_alloc_carrier(
    raw: WireRawAllocCarrier,
    resolver: &WirePoolsResolver<'_>,
) -> Option<RawAllocCarrier> {
    match raw {
        (0, 0, 0) => Some(RawAllocCarrier::DirectPtr),
        (1, def_idx, field_idx) => Some(RawAllocCarrier::StructField {
            adt_def: resolver.def(def_idx)?,
            field_idx,
        }),
        _ => None,
    }
}

fn encode_call_site_handling(
    h: CallSiteHandling,
    pools: &mut WirePoolsBuilder,
) -> WireCallSiteHandling {
    match h {
        CallSiteHandling::ByteInitialized => (0, 0, 0),
        CallSiteHandling::Forwards(RawAllocCarrier::DirectPtr) => (1, 0, 0),
        CallSiteHandling::Forwards(RawAllocCarrier::StructField { adt_def, field_idx }) => {
            (2, pools.intern_def(adt_def), field_idx)
        }
        CallSiteHandling::EscapesUninitialized => (3, 0, 0),
    }
}

fn decode_call_site_handling(
    raw: WireCallSiteHandling,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CallSiteHandling> {
    match raw {
        (0, 0, 0) => Some(CallSiteHandling::ByteInitialized),
        (1, 0, 0) => Some(CallSiteHandling::Forwards(RawAllocCarrier::DirectPtr)),
        (2, def_idx, field_idx) => Some(CallSiteHandling::Forwards(RawAllocCarrier::StructField {
            adt_def: resolver.def(def_idx)?,
            field_idx,
        })),
        (3, 0, 0) => Some(CallSiteHandling::EscapesUninitialized),
        _ => None,
    }
}

fn encode_raw_alloc_summary(
    summary: &PartRawAllocSummary,
    pools: &mut WirePoolsBuilder,
) -> WireRawAllocSummary {
    (
        summary
            .direct_return_carrier
            .map(|c| encode_raw_alloc_carrier(c, pools)),
        summary.has_locally_initialized_alloc,
        summary
            .call_sites
            .iter()
            .map(|site| {
                (
                    site.callee,
                    encode_call_site_handling(site.if_direct_ptr, pools),
                    site.if_struct_fields
                        .iter()
                        .map(|&(d, f, h)| {
                            (pools.intern_def(d), f, encode_call_site_handling(h, pools))
                        })
                        .collect(),
                )
            })
            .collect(),
        summary.addr_taken_callees.clone(),
        summary.param0_non_scalar_unscale_size,
        summary.catch_unwind_checks.clone(),
    )
}

fn decode_raw_alloc_summary(
    raw: WireRawAllocSummary,
    resolver: &WirePoolsResolver<'_>,
) -> Option<PartRawAllocSummary> {
    let (direct_raw, has_local, sites_raw, addr_taken, param0_unscale, catch_checks) = raw;
    if !resolver.check_strs(&addr_taken) {
        return None;
    }
    for &(callee_idx, _) in &catch_checks {
        resolver.check_str(callee_idx)?;
    }
    let direct_return_carrier = match direct_raw {
        Some(c) => Some(decode_raw_alloc_carrier(c, resolver)?),
        None => None,
    };
    let call_sites = try_map_vec(sites_raw, |(callee_idx, direct_h, fields_raw)| {
        let callee = resolver.check_str(callee_idx)?;
        let if_direct_ptr = decode_call_site_handling(direct_h, resolver)?;
        let if_struct_fields = try_map_vec(fields_raw, |(def_idx, field_idx, h_raw)| {
            Some((
                resolver.def(def_idx)?,
                field_idx,
                decode_call_site_handling(h_raw, resolver)?,
            ))
        })?;
        Some(PartRawAllocCallSite {
            callee,
            if_direct_ptr,
            if_struct_fields,
        })
    })?;
    Some(PartRawAllocSummary {
        direct_return_carrier,
        has_locally_initialized_alloc: has_local,
        call_sites,
        addr_taken_callees: addr_taken,
        param0_non_scalar_unscale_size: param0_unscale,
        catch_unwind_checks: catch_checks,
    })
}
