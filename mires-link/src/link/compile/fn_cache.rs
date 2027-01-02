//! Daemon-RAM per-function cache keys, canonical IR/AST hashing, transient `TypeTable` memoization,
//! and fail-closed hit validation for [`OptFuncMemCache`], [`FnLowerMemCache`], and
//! [`PrepareApplyMemCache`].
//!
//! All persisted cache keys are 128-bit content digests ([`Hash128`]). Lifetime-branded
//! [`InternsKey<'a>`] keys live strictly inside transient per-phase [`TypeTableHashCache<'a>`]
//! instances and are dropped before the link returns (zero ABA risk).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use mires_jir_ssa::repr::{
    AbiRewritten, BlockTarget, Carrier, CarrierPolicy, Func, Op, OpKind, Proj, RCallee, RTerm,
    Root, VerifiedFunc,
};
use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, ImportSpecifiers, PropKey,
    Stmt, SwitchCase, UnOp,
};
use mires_object::dts::{Dts, DtsParam, DtsTypeDecl};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::{BytesId, Interns, SigId, StrId};
use mires_object::jir::origin::{CallerLocation, OriginKind, OriginTable, SourceFactId};
use mires_object::jir::semantic::{
    AbiSignature, AssertMessage, BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree,
    CoroutineDesugaring, CoroutineKind, CoroutineSource, DefinitionId, DirectItemRef, DropGlue,
    DropGlueLoop, GlobalReference, HostPayload, InlineHint, ItemId, Signature, SpreadArgument,
    StandardOperation, StaticStep, UnaryOp,
};
use mires_object::jir::summary::{SemanticKey, ThinFlags, ThinSummary};
use mires_object::jir::types::{
    AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey,
    HeapAllocator, IntWidth, IteratorIdentity, JsFacts, JsShape, LayoutFacts, LayoutShape, Niche,
    NominalAbi, PinnedBoundary, PointerForm, SigAbi, SpecializedEnumRepr, StructBoundaryKind,
    StructCandidate, StructMeta, TypeId, TypeKind, TypeTable, WellKnownAdt, WireEnumRepr,
};
use mires_object::object::{ItemKind, Linkage, Object, SectionId};

use crate::analysis::arena::{
    ArenaFieldKind, ArenaInvariant, ParamArenaIndex, ParamSliceEqLen, ProgramBoundsFacts,
    ReturnArenaIndex, ReturnVecElemBound, ReturnVecLen,
};
use crate::analysis::ascii::FuncAsciiFacts;
use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::effects::{Purity as EffectsPurity, Summaries as EffectsSummaries};
use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, VecResizeEffect};
use crate::analysis::heap::native_rc::NativeRcPlan;
use crate::analysis::heap::{
    HeapFacadeKey, HeapPlan, HeapPlanExt, NonAdtBoxKey, NonAdtElemKey, TrackedSet, TypedHeapMode,
    ZstKey,
};
use crate::analysis::ptr_world::{
    ComponentSummary, IndirectSlot, PtrNode, PtrWorldKind, PtrWorldPlan,
};
use crate::daemon::{
    CachedLoweredBody, CachedPrepareApply, FnLowerKey, OptFuncKey, PrepareApplyKey,
};
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem};
use crate::link::partition::cache::{exe_fingerprint, ItemLexFacts};
use crate::link::partition::needs_origins;
use crate::lower::bstr::{FatStrFnRole, FatStrOptCtx};
use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::lower::js::unsize::{VtableIndex, VtablePicIndex};
use crate::lower::js::verify_ast::VerifyConfig;
use crate::lower::semantic_ops::map::{
    EntryKeyEncoding, EntryValLayout, HashAuxOp, MapEntryMeta, MapInlineOp, PackedTupleSpec,
    Tier1IterNextMeta,
};
use crate::lower::{CallRetargets, StrWireRepr};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::abi_flat::{
    AbiPlan, ByteStrParam, ClosureNode, FlatParam, FlatParamKind, FlatResult, FlatResultKind,
    FlatSig, LaneComponent, NichePayloadShape, OptDirectRefShape, ParamAccess, ProductNode,
    RecursiveShape, ScalarRefAccess, SentinelOkPayload, TaggedLane, TaggedShape,
};
use crate::plan::flat_fields::{
    FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeaf, FlatLeafKind, FlatStep,
    FlatStructField, FlatStructLayout,
};
use crate::plan::flat_i64_array::FlatI64ArrayPlan;
use crate::plan::native_types::ReprOutcome;
use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
use crate::plan::rc_cell::{
    LockOkRepr, RcCellInlineOp, RcCountedDetail, RcMakeMutClone, RcOptionRepr, RcPayloadKind,
    RcResultRepr,
};
use crate::plan::soa_vec::{
    SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaField, SoaFieldKey, SoaLayout,
    SoaPlan,
};
use crate::ptr_key::InternsKey;

use super::commit::{ApplyCtx, PreparedApply};
use super::fat_region::InstalledStrRegion;
use super::phase_c::{Decl, LowerAllCx, LoweredBody, OptFuncCx};
use super::phase_c_cache::{
    CachedOptPostMeta, CachedPreOptScan, CachedRetainedAst, OwnedFuncScanRefs, OwnedTypeClosure,
    PhaseCAnalysesMemCache,
};

// -------------------------------------------------------------------------------------------
// Primitive hashing helpers
// -------------------------------------------------------------------------------------------

struct StdHasher128<'a>(&'a mut Hasher128);

impl std::hash::Hasher for StdHasher128<'_> {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }

    #[inline]
    fn finish(&self) -> u64 {
        0
    }
}

#[inline]
fn hash_std<T: std::hash::Hash>(hasher: &mut Hasher128, value: &T) {
    let mut adapter = StdHasher128(hasher);
    value.hash(&mut adapter);
}

#[inline]
fn hash_str_lp(hasher: &mut Hasher128, s: &str) {
    let bytes = s.as_bytes();
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

#[inline]
fn hash_bytes_lp(hasher: &mut Hasher128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

#[inline]
fn hash_opt_u32(hasher: &mut Hasher128, val: Option<u32>) {
    match val {
        Some(v) => {
            hasher.write(&[1]);
            hasher.write(&v.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

#[inline]
fn hash_def_id(hasher: &mut Hasher128, def: DefinitionId) {
    hasher.write(&def.crate_id.to_le_bytes());
    hasher.write(&def.local_hash.to_le_bytes());
}

#[inline]
fn hash_item_id(hasher: &mut Hasher128, id: ItemId) {
    hash_def_id(hasher, id.definition);
    hasher.write(&id.instantiation.to_le_bytes());
}

/// Controls whether interned CGU-local table indices (`StrId`, `BytesId`, `SourceFactId`, `SigId`)
/// are hashed solely by their resolved canonical content or also by their raw numeric slot IDs.
///
/// Caches that return JS AST (`FnLowerMemCache`) contain zero raw `Interns` indices and use
/// [`Self::Canonical`]. Caches that return [`VerifiedFunc`] (`OptFuncMemCache`) embed raw
/// `Interns` indices into the returned IR and MUST use [`Self::IncludeRawIds`] so a renumbered
/// `Interns` table fails closed instead of producing dangling or mismatched lookups.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InternsIdMode {
    Canonical,
    IncludeRawIds,
}

#[inline]
fn hash_resolved_str(hasher: &mut Hasher128, id: StrId, interns: &Interns, mode: InternsIdMode) {
    if mode == InternsIdMode::IncludeRawIds {
        hasher.write(&id.0.to_le_bytes());
    }
    match interns.str(id) {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => {
            hasher.write(&[0]);
            hasher.write(&id.0.to_le_bytes());
        }
    }
}

#[inline]
fn hash_resolved_bytes(
    hasher: &mut Hasher128,
    id: BytesId,
    interns: &Interns,
    mode: InternsIdMode,
) {
    if mode == InternsIdMode::IncludeRawIds {
        hasher.write(&id.0.to_le_bytes());
    }
    match interns.bytes(id) {
        Some(b) => {
            hasher.write(&[1]);
            hash_bytes_lp(hasher, b);
        }
        None => {
            hasher.write(&[0]);
            hasher.write(&id.0.to_le_bytes());
        }
    }
}

#[inline]
fn hash_source_fact_canonical_digest(fact_id: SourceFactId, interns: &Interns) -> Hash128 {
    let mut h = Hasher128::new();
    match interns.source_fact(fact_id) {
        Some(fact) => {
            h.write(&[1]);
            hash_resolved_str(&mut h, fact.file, interns, InternsIdMode::Canonical);
            h.write(&fact.line.to_le_bytes());
            h.write(&fact.col.to_le_bytes());
        }
        None => {
            h.write(&[0]);
            h.write(&fact_id.0.to_le_bytes());
        }
    }
    h.finish()
}

#[inline]
fn hash_source_fact_id(
    hasher: &mut Hasher128,
    fact_id: SourceFactId,
    interns: &Interns,
    mode: InternsIdMode,
    prehashed: Option<&PrehashedInterns>,
) {
    if mode == InternsIdMode::IncludeRawIds {
        hasher.write(&fact_id.0.to_le_bytes());
        if let Some(fact) = interns.source_fact(fact_id) {
            hasher.write(&[1]);
            hasher.write(&fact.file.0.to_le_bytes());
        } else {
            hasher.write(&[0]);
        }
    }
    let digest = match prehashed {
        Some(entry) => entry.source_fact_canonical_digest(fact_id, interns),
        None => hash_source_fact_canonical_digest(fact_id, interns),
    };
    hasher.write(&digest.to_bytes());
}

#[inline]
fn hash_resolved_str_dual(
    canon: &mut Hasher128,
    raw: Option<&mut Hasher128>,
    id: StrId,
    interns: &Interns,
) {
    if let Some(r) = raw {
        r.write(&id.0.to_le_bytes());
    }
    hash_resolved_str(canon, id, interns, InternsIdMode::Canonical);
}

#[inline]
fn hash_resolved_bytes_dual(
    canon: &mut Hasher128,
    raw: Option<&mut Hasher128>,
    id: BytesId,
    interns: &Interns,
) {
    if let Some(r) = raw {
        r.write(&id.0.to_le_bytes());
    }
    hash_resolved_bytes(canon, id, interns, InternsIdMode::Canonical);
}

#[inline]
fn hash_source_fact_id_dual(
    canon: &mut Hasher128,
    raw: Option<&mut Hasher128>,
    fact_id: SourceFactId,
    interns: &Interns,
    prehashed: Option<&PrehashedInterns>,
) {
    if let Some(r) = raw {
        r.write(&fact_id.0.to_le_bytes());
        if let Some(fact) = interns.source_fact(fact_id) {
            r.write(&[1]);
            r.write(&fact.file.0.to_le_bytes());
        } else {
            r.write(&[0]);
        }
    }
    hash_source_fact_id(canon, fact_id, interns, InternsIdMode::Canonical, prehashed);
}

#[inline]
fn hash_int_width(hasher: &mut Hasher128, width: IntWidth) {
    let tag = match width {
        IntWidth::W8 => 0u8,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    };
    hasher.write(&[tag]);
}

#[inline]
pub(crate) fn hash_pointer_form(hasher: &mut Hasher128, form: PointerForm) {
    let tag = match form {
        PointerForm::Thin => 0u8,
        PointerForm::Slot => 1,
        PointerForm::FatSlice => 2,
        PointerForm::FatDyn => 3,
        PointerForm::FatTail => 4,
        PointerForm::Str => 5,
    };
    hasher.write(&[tag]);
}

#[inline]
pub(crate) fn hash_wire_enum_repr(hasher: &mut Hasher128, repr: WireEnumRepr) {
    match repr {
        WireEnumRepr::Number { width, signed } => {
            hasher.write(&[0, u8::from(signed)]);
            hash_int_width(hasher, width);
        }
        WireEnumRepr::Tag { fieldless } => hasher.write(&[1, u8::from(fieldless)]),
        WireEnumRepr::State => hasher.write(&[2]),
    }
}

#[inline]
pub(crate) fn hash_nominal_abi(hasher: &mut Hasher128, abi: NominalAbi) {
    let tag = match abi {
        NominalAbi::Rust => 0u8,
        NominalAbi::C => 1,
        NominalAbi::Transparent => 2,
    };
    hasher.write(&[tag]);
}

#[inline]
pub(crate) fn hash_pinned_boundary(hasher: &mut Hasher128, boundary: PinnedBoundary) {
    let tag = match boundary {
        PinnedBoundary::None => 0u8,
        PinnedBoundary::Host => 1,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_heap_allocator(hasher: &mut Hasher128, alloc: HeapAllocator) {
    let tag = match alloc {
        HeapAllocator::Global => 0u8,
        HeapAllocator::Custom => 1,
        HeapAllocator::Unknown => 2,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_struct_candidate(hasher: &mut Hasher128, cand: StructCandidate) {
    match cand {
        StructCandidate::None => hasher.write(&[0]),
        StructCandidate::Box(a) => {
            hasher.write(&[1]);
            hash_heap_allocator(hasher, a);
        }
        StructCandidate::Vec(a) => {
            hasher.write(&[2]);
            hash_heap_allocator(hasher, a);
        }
        StructCandidate::String => hasher.write(&[3]),
        StructCandidate::BTreeMap(a) => {
            hasher.write(&[4]);
            hash_heap_allocator(hasher, a);
        }
        StructCandidate::Rc(a) => {
            hasher.write(&[5]);
            hash_heap_allocator(hasher, a);
        }
        StructCandidate::Arc(a) => {
            hasher.write(&[6]);
            hash_heap_allocator(hasher, a);
        }
        StructCandidate::RefCell => hasher.write(&[7]),
        StructCandidate::RefCellRef => hasher.write(&[8]),
        StructCandidate::RefCellRefMut => hasher.write(&[9]),
        StructCandidate::Mutex => hasher.write(&[10]),
        StructCandidate::MutexGuard => hasher.write(&[11]),
        StructCandidate::RwLock => hasher.write(&[12]),
        StructCandidate::RwLockReadGuard => hasher.write(&[13]),
        StructCandidate::RwLockWriteGuard => hasher.write(&[14]),
    }
}

#[inline]
fn hash_iterator_identity(hasher: &mut Hasher128, it: IteratorIdentity) {
    let tag = match it {
        IteratorIdentity::None => 0u8,
        IteratorIdentity::Slice => 1,
        IteratorIdentity::Enumerate => 2,
        IteratorIdentity::Take => 3,
        IteratorIdentity::Skip => 4,
        IteratorIdentity::SliceMut => 5,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_struct_boundary_kind(hasher: &mut Hasher128, kind: StructBoundaryKind) {
    match kind {
        StructBoundaryKind::None => hasher.write(&[0]),
        StructBoundaryKind::String => hasher.write(&[1]),
        StructBoundaryKind::Vec(a) => {
            hasher.write(&[2]);
            hash_heap_allocator(hasher, a);
        }
        StructBoundaryKind::Box(a) => {
            hasher.write(&[3]);
            hash_heap_allocator(hasher, a);
        }
        StructBoundaryKind::StdHashMap => hasher.write(&[4]),
        StructBoundaryKind::HostHashMap => hasher.write(&[5]),
        StructBoundaryKind::BTreeMap(a) => {
            hasher.write(&[6]);
            hash_heap_allocator(hasher, a);
        }
        StructBoundaryKind::StdHashSet => hasher.write(&[7]),
        StructBoundaryKind::HostHashSet => hasher.write(&[8]),
        StructBoundaryKind::BTreeSet => hasher.write(&[9]),
        StructBoundaryKind::JsMapEntries => hasher.write(&[10]),
        StructBoundaryKind::JsBTreeMapEntries => hasher.write(&[11]),
        StructBoundaryKind::JsSetEntries => hasher.write(&[12]),
        StructBoundaryKind::JsBTreeSetEntries => hasher.write(&[13]),
        StructBoundaryKind::HostAny => hasher.write(&[14]),
        StructBoundaryKind::JsString => hasher.write(&[15]),
        StructBoundaryKind::JsArray => hasher.write(&[16]),
        StructBoundaryKind::JsUint8Array => hasher.write(&[17]),
        StructBoundaryKind::JsFn => hasher.write(&[18]),
        StructBoundaryKind::Promise => hasher.write(&[19]),
        StructBoundaryKind::TypedPromise => hasher.write(&[20]),
        StructBoundaryKind::Opaque => hasher.write(&[21]),
        StructBoundaryKind::JsObject => hasher.write(&[22]),
        StructBoundaryKind::HostBox => hasher.write(&[23]),
        StructBoundaryKind::DisposableCallback => hasher.write(&[24]),
        StructBoundaryKind::JsCallback => hasher.write(&[25]),
    }
}

#[inline]
pub(crate) fn hash_struct_meta(hasher: &mut Hasher128, meta: &StructMeta) {
    let StructMeta {
        candidate,
        iterator,
        boundary_kind,
        well_known,
    } = *meta;
    hash_struct_candidate(hasher, candidate);
    hash_iterator_identity(hasher, iterator);
    hash_struct_boundary_kind(hasher, boundary_kind);
    let wk = match well_known {
        None => 0u8,
        Some(WellKnownAdt::PanicInfo) => 1,
        Some(WellKnownAdt::TwoWaySearcher) => 2,
        Some(WellKnownAdt::RawVec) => 3,
        Some(WellKnownAdt::RawVecInner) => 4,
    };
    hasher.write(&[wk]);
}

#[inline]
pub(crate) fn hash_enum_tag_layout(hasher: &mut Hasher128, layout: &EnumTagLayout) {
    match layout {
        EnumTagLayout::None => hasher.write(&[0]),
        EnumTagLayout::Direct(width) => {
            hasher.write(&[1]);
            hash_int_width(hasher, *width);
        }
        EnumTagLayout::Niche(Niche {
            untagged_variant,
            niche_field,
            niche_start,
            valid_range,
        }) => {
            hasher.write(&[2]);
            hasher.write(&untagged_variant.as_u32().to_le_bytes());
            hasher.write(&(niche_field.len() as u64).to_le_bytes());
            for f in niche_field {
                hasher.write(&f.as_u32().to_le_bytes());
            }
            hasher.write(&niche_start.to_le_bytes());
            hasher.write(&valid_range.0.to_le_bytes());
            hasher.write(&valid_range.1.to_le_bytes());
        }
    }
}

#[inline]
pub(crate) fn hash_enum_meta(hasher: &mut Hasher128, meta: &EnumMeta) {
    let EnumMeta {
        structural_eq,
        boundary_kind,
    } = *meta;
    let bk = match boundary_kind {
        EnumBoundaryKind::None => 0u8,
        EnumBoundaryKind::Option => 1,
        EnumBoundaryKind::Result => 2,
        EnumBoundaryKind::Opaque => 3,
    };
    hasher.write(&[u8::from(structural_eq), bk]);
}

#[inline]
pub(crate) fn hash_layout_facts(hasher: &mut Hasher128, layout: LayoutFacts) {
    let LayoutFacts { shape, drop } = layout;
    let drop_tag = match drop {
        DropKind::None => 0u8,
        DropKind::Structural => 1,
        DropKind::Own => 2,
    };
    match shape {
        LayoutShape::Sized { size, align } => {
            let mut buf = [0u8; 18];
            buf[0] = 0;
            buf[1] = drop_tag;
            buf[2..10].copy_from_slice(&size.to_le_bytes());
            buf[10..18].copy_from_slice(&align.get().to_le_bytes());
            hasher.write(&buf);
        }
        LayoutShape::Unsized { prefix_size, align } => {
            let mut buf = [0u8; 18];
            buf[0] = 1;
            buf[1] = drop_tag;
            buf[2..10].copy_from_slice(&prefix_size.to_le_bytes());
            buf[10..18].copy_from_slice(&align.get().to_le_bytes());
            hasher.write(&buf);
        }
        LayoutShape::Unknown { sized } => {
            hasher.write(&[2, drop_tag, u8::from(sized)]);
        }
    }
}

#[inline]
fn hash_binary_op(hasher: &mut Hasher128, op: BinaryOp) {
    let tag = match op {
        BinaryOp::Add => 0u8,
        BinaryOp::AddUnchecked => 1,
        BinaryOp::AddWithOverflow => 2,
        BinaryOp::Sub => 3,
        BinaryOp::SubUnchecked => 4,
        BinaryOp::SubWithOverflow => 5,
        BinaryOp::Mul => 6,
        BinaryOp::MulUnchecked => 7,
        BinaryOp::MulWithOverflow => 8,
        BinaryOp::Div => 9,
        BinaryOp::Rem => 10,
        BinaryOp::BitXor => 11,
        BinaryOp::BitAnd => 12,
        BinaryOp::BitOr => 13,
        BinaryOp::Shl => 14,
        BinaryOp::ShlUnchecked => 15,
        BinaryOp::Shr => 16,
        BinaryOp::ShrUnchecked => 17,
        BinaryOp::Eq => 18,
        BinaryOp::Lt => 19,
        BinaryOp::Le => 20,
        BinaryOp::Ne => 21,
        BinaryOp::Ge => 22,
        BinaryOp::Gt => 23,
        BinaryOp::Cmp => 24,
        BinaryOp::Offset => 25,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_unary_op(hasher: &mut Hasher128, op: UnaryOp) {
    let tag = match op {
        UnaryOp::Not => 0u8,
        UnaryOp::Neg => 1,
        UnaryOp::PtrMetadata => 2,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_cast_kind(hasher: &mut Hasher128, kind: CastKind) {
    match kind {
        CastKind::PointerExposeProvenance => hasher.write(&[0]),
        CastKind::PointerWithExposedProvenance => hasher.write(&[1]),
        CastKind::PointerCoercion => hasher.write(&[2]),
        CastKind::IntToInt => hasher.write(&[3]),
        CastKind::FloatToInt => hasher.write(&[4]),
        CastKind::FloatToFloat => hasher.write(&[5]),
        CastKind::IntToFloat => hasher.write(&[6]),
        CastKind::PtrToPtr => hasher.write(&[7]),
        CastKind::FnPtrToPtr => hasher.write(&[8]),
        CastKind::Transmute => hasher.write(&[9]),
        CastKind::Subtype => hasher.write(&[10]),
        CastKind::DynUpcast { slot } => {
            hasher.write(&[11]);
            hash_opt_u32(hasher, slot);
        }
    }
}

#[inline]
fn hash_coroutine_kind(hasher: &mut Hasher128, kind: CoroutineKind) {
    match kind {
        CoroutineKind::Desugared { kind, source } => {
            let k = match kind {
                CoroutineDesugaring::Async => 0u8,
                CoroutineDesugaring::Gen => 1,
                CoroutineDesugaring::AsyncGen => 2,
            };
            let s = match source {
                CoroutineSource::Block => 0u8,
                CoroutineSource::Closure => 1,
                CoroutineSource::Function => 2,
            };
            hasher.write(&[0, k, s]);
        }
        CoroutineKind::Coroutine { movable } => hasher.write(&[1, u8::from(movable)]),
    }
}

#[inline]
fn hash_abi_signature(hasher: &mut Hasher128, abi: AbiSignature) {
    let AbiSignature {
        parameters,
        spread,
        caller_location,
        inline,
    } = abi;
    let inline_tag = match inline {
        InlineHint::None => 0u8,
        InlineHint::Never => 1,
        InlineHint::Hint => 2,
        InlineHint::Always => 3,
    };
    let mut buf = [0u8; 11];
    buf[0..2].copy_from_slice(&parameters.to_le_bytes());
    buf[2] = u8::from(caller_location);
    buf[3] = inline_tag;
    match spread {
        None => {
            buf[4] = 0;
            hasher.write(&buf[..5]);
        }
        Some(SpreadArgument { local, arity }) => {
            buf[4] = 1;
            buf[5..9].copy_from_slice(&local.0.to_le_bytes());
            buf[9..11].copy_from_slice(&arity.to_le_bytes());
            hasher.write(&buf);
        }
    }
}

#[inline]
fn hash_item_kind(hasher: &mut Hasher128, kind: ItemKind) {
    let tag = match kind {
        ItemKind::Fn => 0u8,
        ItemKind::Static => 1,
        ItemKind::Vtable => 2,
        ItemKind::Alloc => 3,
        ItemKind::Const => 4,
        ItemKind::Import => 5,
    };
    hasher.write(&[tag]);
}

#[inline]
fn hash_linkage(hasher: &mut Hasher128, linkage: &Linkage) {
    match linkage {
        Linkage::Internal => hasher.write(&[0]),
        Linkage::Fixed { name } => {
            hasher.write(&[1]);
            hash_str_lp(hasher, name.as_str());
        }
        Linkage::Rooted { name } => {
            hasher.write(&[2]);
            hash_str_lp(hasher, name.as_str());
        }
        Linkage::Exported { name, chunk } => {
            hasher.write(&[3]);
            hash_str_lp(hasher, name.as_str());
            match chunk {
                Some(c) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, c);
                }
                None => hasher.write(&[0]),
            }
        }
    }
}

#[inline]
fn hash_semantic_key(hasher: &mut Hasher128, key: &SemanticKey) {
    let SemanticKey { link_name, item } = key;
    hash_str_lp(hasher, link_name.as_str());
    match item {
        Some(id) => {
            hasher.write(&[1]);
            hash_item_id(hasher, *id);
        }
        None => hasher.write(&[0]),
    }
}

#[inline]
fn hash_body_semantic(hasher: &mut Hasher128, sem: BodySemantic) {
    match sem {
        BodySemantic::Ordinary => hasher.write(&[0]),
        BodySemantic::Standard(op) => {
            hasher.write(&[1]);
            hash_std(hasher, &op);
        }
        BodySemantic::DropGlue { ty, loop_bound } => {
            let lb = match loop_bound {
                DropGlueLoop::General => 0u8,
                DropGlueLoop::BoundedStd => 1,
            };
            hasher.write(&[2, lb]);
            hasher.write(&ty.0.to_le_bytes());
        }
        BodySemantic::PanicImpl => hasher.write(&[3]),
        BodySemantic::JsExport => hasher.write(&[4]),
        BodySemantic::JsExportOut => hasher.write(&[5]),
        BodySemantic::JsMarshalToJs => hasher.write(&[6]),
        BodySemantic::JsMarshalFromJs => hasher.write(&[7]),
        BodySemantic::JsCodecToJs => hasher.write(&[8]),
        BodySemantic::JsCodecFromJs => hasher.write(&[9]),
        BodySemantic::StdContainerDrop => hasher.write(&[10]),
        BodySemantic::JsExportUnchecked => hasher.write(&[11]),
    }
}

fn hash_dts(hasher: &mut Hasher128, dts: &Dts) {
    let Dts {
        params,
        ret,
        types,
        type_imports,
        rust,
        throws,
        docs,
    } = dts;
    hasher.write(&(params.len() as u64).to_le_bytes());
    for DtsParam { name, ty, optional } in params {
        hash_str_lp(hasher, name);
        hash_str_lp(hasher, ty);
        hasher.write(&[u8::from(*optional)]);
    }
    hash_str_lp(hasher, ret);
    hasher.write(&(types.len() as u64).to_le_bytes());
    for (alias, DtsTypeDecl { exported, body }) in types {
        hash_str_lp(hasher, alias);
        hasher.write(&[u8::from(*exported)]);
        hash_str_lp(hasher, body);
    }
    hasher.write(&(type_imports.len() as u64).to_le_bytes());
    for imp in type_imports {
        hash_str_lp(hasher, imp);
    }
    hash_str_lp(hasher, rust);
    match throws {
        Some(t) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, t);
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&(docs.len() as u64).to_le_bytes());
    for line in docs {
        hash_str_lp(hasher, line);
    }
}

fn hash_carrier_policy(hasher: &mut Hasher128, policy: CarrierPolicy) {
    let check = |c: Carrier| {
        match c {
            Carrier::Baseline
            | Carrier::FmtKernel
            | Carrier::NativeBox
            | Carrier::NativeMap
            | Carrier::NativeRc
            | Carrier::NativeVec
            | Carrier::SoaVec => {}
        }
        u8::from(policy.allows(c))
    };
    hasher.write(&[
        check(Carrier::Baseline),
        check(Carrier::FmtKernel),
        check(Carrier::NativeBox),
        check(Carrier::NativeMap),
        check(Carrier::NativeRc),
        check(Carrier::NativeVec),
        check(Carrier::SoaVec),
    ]);
}

fn hash_specialized_enum_repr(hasher: &mut Hasher128, spec: SpecializedEnumRepr) {
    match spec {
        SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        } => {
            hasher.write(&[1]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::IntTag { fieldless } => {
            hasher.write(&[2, u8::from(fieldless)]);
        }
        SpecializedEnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            some_field,
        } => {
            hasher.write(&[3]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
            hasher.write(&some_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::ErrBox {
            ok_variant,
            ok_field,
            err_variant,
            err_field,
        } => {
            hasher.write(&[4]);
            hasher.write(&ok_variant.as_u32().to_le_bytes());
            hasher.write(&ok_field.as_u32().to_le_bytes());
            hasher.write(&err_variant.as_u32().to_le_bytes());
            hasher.write(&err_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::TypeofUnion(tu) => {
            hasher.write(&[5, tu.len() as u8]);
            for tv in tu.variants() {
                hasher.write(&[tv.tag.to_u8()]);
                hasher.write(&tv.raw_field().to_le_bytes());
            }
        }
        SpecializedEnumRepr::ZeroNicheU32 {
            none_variant,
            some_variant,
            some_field,
        } => {
            hasher.write(&[6]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
            hasher.write(&some_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::TaggedInt(ti) => {
            hasher.write(&[7, ti.len() as u8, u8::from(ti.is_wide32())]);
            for tv in ti.variants() {
                hasher.write(&[tv.kind.to_u8()]);
                hasher.write(&tv.raw_field().to_le_bytes());
            }
        }
    }
}

fn object_section_checksum(object: &Object, section: SectionId) -> Option<Hash128> {
    let target_id = section as u16;
    object
        .sections
        .iter()
        .find(|entry| entry.id == target_id)
        .map(|entry| entry.checksum)
}

// -------------------------------------------------------------------------------------------
// Transient per-link `TypeTableHashCache` (lifetime-branded via `InternsKey<'a>`)
// -------------------------------------------------------------------------------------------

/// Deterministic zero-cost hasher for pre-hashed [`TypeId`] (`u128`) keys in private per-link
/// lookup maps (never iterated for observable emission or digests).
#[derive(Clone, Copy, Default)]
struct BuildTypeIdHasher;

#[derive(Default)]
struct TypeIdHasher(u64);

impl Hasher for TypeIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            acc ^= u64::from_le_bytes(buf);
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 ^= (i as u64) ^ ((i >> 64) as u64);
    }
}

impl BuildHasher for BuildTypeIdHasher {
    type Hasher = TypeIdHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        TypeIdHasher(0)
    }
}

#[derive(Clone, Copy)]
enum ChildType {
    Slot(u32),
    Missing(TypeId),
}

struct CachedTypeNode {
    ty: TypeId,
    digest: Hash128,
    raw_ids_digest: Hash128,
    children: Vec<ChildType>,
    peeled: TypeId,
    adt_def: Option<DefinitionId>,
    dyn_principal: Option<Option<crate::jir::TraitRefKey>>,
    closure_or_fndef_item: Option<ItemId>,
    is_rc_or_arc: bool,
    struct_field_count: u32,
    extra_fn_refs: Vec<(ItemId, StrId)>,
}

/// Reusable per-worker scratch buffers for [`PrehashedInterns::walk_closure_dual_with_scratch`]
/// and [`hash_func_and_scan_dual_into`], avoiding per-function `visited_bits` and `root_tys`
/// heap allocations across `pre_opt_scans` and `post_dce_post_meta` key computation.
pub(super) struct TypeWalkScratch {
    visited_bits: Vec<u64>,
    dirty_words: Vec<usize>,
    missing_visited: Vec<TypeId>,
    queue: VecDeque<ChildType>,
    root_tys: Vec<TypeId>,
}

impl TypeWalkScratch {
    pub(super) fn new() -> Self {
        Self {
            visited_bits: Vec::new(),
            dirty_words: Vec::with_capacity(64),
            missing_visited: Vec::new(),
            queue: VecDeque::with_capacity(64),
            root_tys: Vec::with_capacity(128),
        }
    }
}

static NEXT_PREHASHED_INTERNS_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct PrehashedInterns {
    instance_id: u64,
    header_hash: Hash128,
    type_slots: HashMap<TypeId, u32, BuildTypeIdHasher>,
    slot_tys: Vec<TypeId>,
    nodes: Vec<OnceLock<CachedTypeNode>>,
    single_closure_digests: OnceLock<Vec<OnceLock<Hash128>>>,
    missing_single_closure_digests: RwLock<LookupMap<TypeId, Hash128>>,
    source_fact_digests: Vec<OnceLock<Hash128>>,
    origin_full_hashes: RwLock<LookupMap<Hash128, Hash128>>,
    missing_nodes: RwLock<BTreeMap<TypeId, Arc<CachedTypeNode>>>,
}

impl std::fmt::Debug for PrehashedInterns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrehashedInterns")
            .field("types", &self.slot_tys.len())
            .field("source_facts", &self.source_fact_digests.len())
            .finish()
    }
}

impl PrehashedInterns {
    pub(crate) fn new(interns: &Interns) -> Self {
        let num_types = interns.types.len();
        let mut type_slots = HashMap::with_capacity_and_hasher(num_types, BuildTypeIdHasher);
        let mut slot_tys = Vec::with_capacity(num_types);
        let mut u32_ty = None;
        for desc in interns.types.iter() {
            let slot = slot_tys.len() as u32;
            type_slots.insert(desc.id, slot);
            slot_tys.push(desc.id);
            if u32_ty.is_none()
                && matches!(
                    desc.kind,
                    TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    }
                )
            {
                u32_ty = Some(desc.id);
            }
        }
        let mut h = Hasher128::new();
        h.write(b"mires.fn_cache.type_table_hdr.v1\0");
        match interns.types.sentinel_none() {
            Some(s) => {
                h.write(&[1]);
                hash_str_lp(&mut h, s);
            }
            None => h.write(&[0]),
        }
        match interns.types.err_box_ctor() {
            Some(s) => {
                h.write(&[1]);
                hash_str_lp(&mut h, s);
            }
            None => h.write(&[0]),
        }
        match u32_ty {
            Some(ty) => {
                h.write(&[1]);
                h.write(&ty.0.to_le_bytes());
            }
            None => h.write(&[0]),
        }
        let mut nodes = Vec::with_capacity(slot_tys.len());
        nodes.resize_with(slot_tys.len(), OnceLock::new);
        let sf_len = interns.source_facts.len();
        let mut source_fact_digests = Vec::with_capacity(sf_len);
        source_fact_digests.resize_with(sf_len, OnceLock::new);
        Self {
            instance_id: NEXT_PREHASHED_INTERNS_ID.fetch_add(1, Ordering::Relaxed),
            header_hash: h.finish(),
            type_slots,
            slot_tys,
            nodes,
            single_closure_digests: OnceLock::new(),
            missing_single_closure_digests: RwLock::new(LookupMap::new()),
            source_fact_digests,
            origin_full_hashes: RwLock::new(LookupMap::new()),
            missing_nodes: RwLock::new(BTreeMap::new()),
        }
    }

    #[inline]
    pub(super) fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Computes a fast raw-ID digest of `origins` (zero `SourceFact`/`StrId` string resolution)
    /// and resolves its exact [`ThinSummary::compute_origin_full_hash`] through this immutable
    /// [`PrehashedInterns`]'s per-`Interns` cache.
    fn cached_origin_full_hash(&self, origins: &OriginTable, interns: &Interns) -> Hash128 {
        let raw_key = raw_origin_table_hash(origins);
        {
            let guard = self
                .origin_full_hashes
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&digest) = guard.get(&raw_key) {
                return digest;
            }
        }
        let digest = ThinSummary::compute_origin_full_hash(Some(origins), interns);
        let mut guard = self
            .origin_full_hashes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard.entry(raw_key).or_insert(digest)
    }

    pub(crate) fn estimate_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.slot_tys
                    .len()
                    .saturating_mul(std::mem::size_of::<CachedTypeNode>() + 64),
            )
            .saturating_add(self.source_fact_digests.len().saturating_mul(24))
            .max(128)
    }

    #[inline]
    fn get_or_compute_slot(&self, slot: u32, interns: &Interns) -> &CachedTypeNode {
        let idx = slot as usize;
        self.nodes[idx]
            .get_or_init(|| compute_type_node(self.slot_tys[idx], interns, &self.type_slots))
    }

    fn get_or_compute_missing(&self, ty: TypeId, interns: &Interns) -> Arc<CachedTypeNode> {
        {
            let guard = self
                .missing_nodes
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(node) = guard.get(&ty) {
                return Arc::clone(node);
            }
        }
        let computed = Arc::new(compute_type_node(ty, interns, &self.type_slots));
        let mut guard = self
            .missing_nodes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(guard.entry(ty).or_insert(computed))
    }

    #[inline]
    fn source_fact_canonical_digest(&self, fact_id: SourceFactId, interns: &Interns) -> Hash128 {
        match self.source_fact_digests.get(fact_id.0 as usize) {
            Some(slot) => *slot.get_or_init(|| hash_source_fact_canonical_digest(fact_id, interns)),
            None => hash_source_fact_canonical_digest(fact_id, interns),
        }
    }

    #[inline]
    fn single_closure_digest(&self, ty: TypeId, interns: &Interns) -> Hash128 {
        if let Some(&slot) = self.type_slots.get(&ty) {
            let slots = self.single_closure_digests.get_or_init(|| {
                let mut v = Vec::with_capacity(self.slot_tys.len());
                v.resize_with(self.slot_tys.len(), OnceLock::new);
                v
            });
            return *slots[slot as usize].get_or_init(|| {
                let mut h = Hasher128::new();
                self.walk_closure_with(&mut h, &[ty], interns, InternsIdMode::Canonical, |_| {});
                h.finish()
            });
        }
        {
            let guard = self
                .missing_single_closure_digests
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&digest) = guard.get(&ty) {
                return digest;
            }
        }
        let mut h = Hasher128::new();
        self.walk_closure_with(&mut h, &[ty], interns, InternsIdMode::Canonical, |_| {});
        let digest = h.finish();
        let mut guard = self
            .missing_single_closure_digests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard.entry(ty).or_insert(digest)
    }

    fn walk_closure_dual_with_scratch<'c>(
        &'c self,
        canon: &mut Hasher128,
        mut raw: Option<&mut Hasher128>,
        roots: &[TypeId],
        interns: &Interns,
        scratch: &mut TypeWalkScratch,
        mut on_present_node: impl FnMut(&'c CachedTypeNode),
    ) {
        canon.write(&self.header_hash.to_bytes());
        let needed_words = self.nodes.len().div_ceil(64);
        if scratch.visited_bits.len() < needed_words {
            scratch.visited_bits.resize(needed_words, 0);
        }
        scratch.dirty_words.clear();
        scratch.missing_visited.clear();
        scratch.queue.clear();
        for &root in roots {
            if let Some(&slot) = self.type_slots.get(&root) {
                let word = (slot as usize) >> 6;
                let mask = 1u64 << (slot & 63);
                let prev = scratch.visited_bits[word];
                if (prev & mask) == 0 {
                    if prev == 0 {
                        scratch.dirty_words.push(word);
                    }
                    scratch.visited_bits[word] = prev | mask;
                    scratch.queue.push_back(ChildType::Slot(slot));
                }
            } else if !scratch.missing_visited.contains(&root) {
                scratch.missing_visited.push(root);
                scratch.queue.push_back(ChildType::Missing(root));
            }
        }
        while let Some(item) = scratch.queue.pop_front() {
            match item {
                ChildType::Slot(slot) => {
                    let node = self.get_or_compute_slot(slot, interns);
                    canon.write(&node.digest.to_bytes());
                    if let Some(r) = raw.as_deref_mut() {
                        r.write(&node.raw_ids_digest.to_bytes());
                    }
                    on_present_node(node);
                    for &child in &node.children {
                        match child {
                            ChildType::Slot(cslot) => {
                                let word = (cslot as usize) >> 6;
                                let mask = 1u64 << (cslot & 63);
                                let prev = scratch.visited_bits[word];
                                if (prev & mask) == 0 {
                                    if prev == 0 {
                                        scratch.dirty_words.push(word);
                                    }
                                    scratch.visited_bits[word] = prev | mask;
                                    scratch.queue.push_back(ChildType::Slot(cslot));
                                }
                            }
                            ChildType::Missing(cty) => {
                                if !scratch.missing_visited.contains(&cty) {
                                    scratch.missing_visited.push(cty);
                                    scratch.queue.push_back(ChildType::Missing(cty));
                                }
                            }
                        }
                    }
                }
                ChildType::Missing(ty) => {
                    let node = self.get_or_compute_missing(ty, interns);
                    canon.write(&node.digest.to_bytes());
                    if let Some(r) = raw.as_deref_mut() {
                        r.write(&node.raw_ids_digest.to_bytes());
                    }
                }
            }
        }
        for &word in &scratch.dirty_words {
            scratch.visited_bits[word] = 0;
        }
        scratch.dirty_words.clear();
    }

    fn walk_closure_with<'c>(
        &'c self,
        hasher: &mut Hasher128,
        roots: &[TypeId],
        interns: &Interns,
        mode: InternsIdMode,
        mut on_present_node: impl FnMut(&'c CachedTypeNode),
    ) {
        hasher.write(&self.header_hash.to_bytes());
        let mut visited_bits = vec![0u64; self.nodes.len().div_ceil(64)];
        let mut missing_visited: Vec<TypeId> = Vec::new();
        let mut queue: VecDeque<ChildType> = VecDeque::with_capacity(roots.len().max(16));
        for &root in roots {
            if let Some(&slot) = self.type_slots.get(&root) {
                let word = (slot as usize) >> 6;
                let mask = 1u64 << (slot & 63);
                if (visited_bits[word] & mask) == 0 {
                    visited_bits[word] |= mask;
                    queue.push_back(ChildType::Slot(slot));
                }
            } else if !missing_visited.contains(&root) {
                missing_visited.push(root);
                queue.push_back(ChildType::Missing(root));
            }
        }
        while let Some(item) = queue.pop_front() {
            match item {
                ChildType::Slot(slot) => {
                    let node = self.get_or_compute_slot(slot, interns);
                    hasher.write(&node.digest.to_bytes());
                    if mode == InternsIdMode::IncludeRawIds {
                        hasher.write(&node.raw_ids_digest.to_bytes());
                    }
                    on_present_node(node);
                    for &child in &node.children {
                        match child {
                            ChildType::Slot(cslot) => {
                                let word = (cslot as usize) >> 6;
                                let mask = 1u64 << (cslot & 63);
                                if (visited_bits[word] & mask) == 0 {
                                    visited_bits[word] |= mask;
                                    queue.push_back(ChildType::Slot(cslot));
                                }
                            }
                            ChildType::Missing(cty) => {
                                if !missing_visited.contains(&cty) {
                                    missing_visited.push(cty);
                                    queue.push_back(ChildType::Missing(cty));
                                }
                            }
                        }
                    }
                }
                ChildType::Missing(ty) => {
                    let node = self.get_or_compute_missing(ty, interns);
                    hasher.write(&node.digest.to_bytes());
                    if mode == InternsIdMode::IncludeRawIds {
                        hasher.write(&node.raw_ids_digest.to_bytes());
                    }
                }
            }
        }
    }
}

fn non_adt_elem_key_of(types: &TypeTable, ty: TypeId) -> NonAdtElemKey {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => NonAdtElemKey::Adt(*def),
        Some(TypeKind::Integer { signed, width }) => NonAdtElemKey::Int(*signed, *width),
        Some(TypeKind::Float(width)) => NonAdtElemKey::Float(*width),
        Some(TypeKind::Bool) => NonAdtElemKey::Bool,
        Some(TypeKind::Char) => NonAdtElemKey::Char,
        Some(TypeKind::Str) => NonAdtElemKey::Str,
        Some(TypeKind::Reference { .. }) => NonAdtElemKey::Ref,
        Some(TypeKind::RawPointer { .. }) => NonAdtElemKey::Raw,
        Some(TypeKind::Array { length, .. }) => NonAdtElemKey::Array(*length),
        Some(TypeKind::Slice(_)) => NonAdtElemKey::Slice,
        Some(TypeKind::Tuple(elems)) => NonAdtElemKey::Tuple(elems.len()),
        Some(TypeKind::Closure { def, .. }) => NonAdtElemKey::Closure(*def),
        Some(TypeKind::Coroutine(coro)) => NonAdtElemKey::Coroutine(coro.def),
        Some(TypeKind::CoroutineClosure { def, .. }) => NonAdtElemKey::CoroutineClosure(*def),
        _ => NonAdtElemKey::Other,
    }
}

fn non_adt_box_key_of(types: &TypeTable, peeled: TypeId) -> Option<NonAdtBoxKey> {
    match types.get(peeled).map(|d| &d.kind)? {
        TypeKind::Tuple(elems) => Some(NonAdtBoxKey::Tuple(
            elems
                .iter()
                .map(|e| non_adt_elem_key_of(types, *e))
                .collect(),
        )),
        TypeKind::Closure { def, .. } => Some(NonAdtBoxKey::Closure(*def)),
        TypeKind::Coroutine(coro) => Some(NonAdtBoxKey::Coroutine(coro.def)),
        TypeKind::CoroutineClosure { def, .. } => Some(NonAdtBoxKey::CoroutineClosure(*def)),
        TypeKind::Adt { .. } => None,
        _ => Some(NonAdtBoxKey::Other),
    }
}

fn zst_key_of(types: &TypeTable, ty: TypeId) -> Option<ZstKey> {
    let peeled = types.peeled(ty);
    let desc = types.get(peeled)?;
    if !desc.layout.is_zst() {
        return None;
    }
    Some(match &desc.kind {
        TypeKind::Tuple(elems) if elems.is_empty() => ZstKey::Unit,
        TypeKind::Adt { def, .. } => ZstKey::Adt(*def),
        TypeKind::Array { length: 0, .. } => ZstKey::Array0,
        _ => ZstKey::Other,
    })
}

fn hash_sig_id_children(
    hasher: &mut Hasher128,
    sig_id: SigId,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    match interns.sigs.get(sig_id) {
        Some(sig) => {
            hasher.write(&[1]);
            hasher.write(&(sig.inputs.len() as u64).to_le_bytes());
            for &ty in &sig.inputs {
                hasher.write(&ty.0.to_le_bytes());
                children.push(ty);
            }
            hasher.write(&sig.output.0.to_le_bytes());
            children.push(sig.output);
            match sig.abi {
                SigAbi::Rust => hasher.write(&[0]),
                SigAbi::RustCall { spread_arity } => {
                    hasher.write(&[1]);
                    match spread_arity {
                        Some(a) => {
                            hasher.write(&[1]);
                            hasher.write(&a.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                }
                SigAbi::C => hasher.write(&[2]),
                SigAbi::Other(s) => {
                    hasher.write(&[3]);
                    hash_resolved_str(hasher, s, interns, InternsIdMode::Canonical);
                }
            }
            hasher.write(&[u8::from(sig.track_caller), u8::from(sig.unwind)]);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_field_descriptors_children(
    hasher: &mut Hasher128,
    fields: &[FieldDescriptor],
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        match field.key {
            FieldKey::Name(s) => {
                hasher.write(&[0]);
                hash_resolved_str(hasher, s, interns, InternsIdMode::Canonical);
            }
            FieldKey::Index(i) => {
                hasher.write(&[1]);
                hasher.write(&i.to_le_bytes());
            }
            FieldKey::Transparent => hasher.write(&[2]),
        }
        hasher.write(&field.ty.0.to_le_bytes());
        hasher.write(&field.offset.to_le_bytes());
        children.push(field.ty);
    }
}

fn hash_js_shape_children(
    hasher: &mut Hasher128,
    shape: &JsShape,
    interns: &Interns,
    children: &mut Vec<TypeId>,
) {
    match shape {
        JsShape::Plain => hasher.write(&[0]),
        JsShape::Int(int) => {
            hasher.write(&[1, u8::from(int.signed)]);
            hash_int_width(hasher, int.width);
        }
        JsShape::Pointer(form) => {
            hasher.write(&[2]);
            hash_pointer_form(hasher, *form);
        }
        JsShape::Enum(repr) => {
            hasher.write(&[3]);
            hash_wire_enum_repr(hasher, *repr);
        }
        JsShape::UnsizedTail(tf) => {
            hasher.write(&[4]);
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
            children.push(tf.ty);
        }
        JsShape::PositionalFields(fields) => {
            hasher.write(&[5]);
            hash_field_descriptors_children(hasher, fields.as_slice(), interns, children);
        }
        JsShape::Coroutine { upvar_fields } => {
            hasher.write(&[6]);
            hash_field_descriptors_children(hasher, upvar_fields.as_slice(), interns, children);
        }
    }
}

fn hash_type_kind_children(
    hasher: &mut Hasher128,
    raw_ids: &mut Hasher128,
    kind: &TypeKind,
    interns: &Interns,
    children: &mut Vec<TypeId>,
    extra_fn_refs: &mut Vec<(ItemId, StrId)>,
) {
    match kind {
        TypeKind::Bool => hasher.write(&[0]),
        TypeKind::Char => hasher.write(&[1]),
        TypeKind::Integer { signed, width } => {
            hasher.write(&[2, u8::from(*signed)]);
            hash_std(hasher, width);
        }
        TypeKind::Float(w) => {
            hasher.write(&[3]);
            hash_std(hasher, w);
        }
        TypeKind::Str => hasher.write(&[4]),
        TypeKind::Never => hasher.write(&[5]),
        TypeKind::Tuple(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for &el in elems {
                hasher.write(&el.0.to_le_bytes());
                children.push(el);
            }
        }
        TypeKind::Array { element, length } => {
            hasher.write(&[7]);
            hasher.write(&element.0.to_le_bytes());
            hasher.write(&length.to_le_bytes());
            children.push(*element);
        }
        TypeKind::Slice(element) => {
            hasher.write(&[8]);
            hasher.write(&element.0.to_le_bytes());
            children.push(*element);
        }
        TypeKind::Reference { pointee, mutable } => {
            hasher.write(&[9, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
            children.push(*pointee);
        }
        TypeKind::RawPointer { pointee, mutable } => {
            hasher.write(&[10, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
            children.push(*pointee);
        }
        TypeKind::Adt {
            def,
            args,
            abi,
            boundary,
            kind,
        } => {
            hasher.write(&[11]);
            hash_def_id(hasher, *def);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for &arg in args {
                hasher.write(&arg.0.to_le_bytes());
                children.push(arg);
            }
            hash_nominal_abi(hasher, *abi);
            hash_pinned_boundary(hasher, *boundary);
            match kind {
                AdtKind::Struct { name, fields, meta } => {
                    hasher.write(&[0]);
                    hash_resolved_str(hasher, *name, interns, InternsIdMode::Canonical);
                    hash_field_descriptors_children(hasher, fields.as_slice(), interns, children);
                    hash_struct_meta(hasher, meta);
                }
                AdtKind::Union {
                    name,
                    fields,
                    opaque,
                } => {
                    hasher.write(&[1, u8::from(*opaque)]);
                    hash_resolved_str(hasher, *name, interns, InternsIdMode::Canonical);
                    hash_field_descriptors_children(hasher, fields.as_slice(), interns, children);
                }
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    result_ok_variant,
                    tag_key,
                    meta,
                } => {
                    hasher.write(&[2]);
                    hasher.write(&(variants.len() as u64).to_le_bytes());
                    for var in variants {
                        hash_resolved_str(hasher, var.name, interns, InternsIdMode::Canonical);
                        hasher.write(&var.logical_discr.to_le_bytes());
                        hash_field_descriptors_children(
                            hasher,
                            var.fields.as_slice(),
                            interns,
                            children,
                        );
                    }
                    hash_enum_tag_layout(hasher, tag_layout);
                    hash_opt_u32(hasher, result_ok_variant.map(|v| v.as_u32()));
                    hash_enum_meta(hasher, meta);
                    match tag_key {
                        Some(k) => {
                            hasher.write(&[1]);
                            hash_resolved_str(hasher, *k, interns, InternsIdMode::Canonical);
                        }
                        None => hasher.write(&[0]),
                    }
                }
                AdtKind::Opaque => hasher.write(&[3]),
            }
        }
        TypeKind::Pattern(inner) => {
            hasher.write(&[12]);
            hasher.write(&inner.0.to_le_bytes());
            children.push(*inner);
        }
        TypeKind::Opaque => hasher.write(&[13]),
        TypeKind::FnDef { def, sig, instance } => {
            hasher.write(&[14]);
            hash_def_id(hasher, *def);
            hash_sig_id_children(hasher, *sig, interns, children);
            match instance {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    // Only `extra_fn_refs` `StrId`s can be copied into rewritten `Func` ops.
                    raw_ids.write(&dir.link_name.0.to_le_bytes());
                    hash_resolved_str(hasher, dir.link_name, interns, InternsIdMode::Canonical);
                    extra_fn_refs.push((dir.item, dir.link_name));
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::FnPtr { sig } => {
            hasher.write(&[15]);
            hash_sig_id_children(hasher, *sig, interns, children);
        }
        TypeKind::Dynamic { principal, auto } => {
            hasher.write(&[16]);
            hash_std(hasher, principal);
            hasher.write(&(auto.len() as u64).to_le_bytes());
            for a in auto {
                hash_def_id(hasher, *a);
            }
        }
        TypeKind::Closure {
            def,
            upvars,
            fn_pointer_shim,
        } => {
            hasher.write(&[17]);
            hash_def_id(hasher, *def);
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
                children.push(u);
            }
            match fn_pointer_shim {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    // Only `extra_fn_refs` `StrId`s can be copied into rewritten `Func` ops.
                    raw_ids.write(&dir.link_name.0.to_le_bytes());
                    hash_resolved_str(hasher, dir.link_name, interns, InternsIdMode::Canonical);
                    extra_fn_refs.push((dir.item, dir.link_name));
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::Coroutine(coro) => {
            hasher.write(&[18]);
            hash_def_id(hasher, coro.def);
            hasher.write(&(coro.upvars.len() as u64).to_le_bytes());
            for &u in &coro.upvars {
                hasher.write(&u.0.to_le_bytes());
                children.push(u);
            }
            hasher.write(&(coro.saved_locals.len() as u64).to_le_bytes());
            for sl in &coro.saved_locals {
                hash_resolved_str(hasher, sl.key, interns, InternsIdMode::Canonical);
                hasher.write(&sl.ty.0.to_le_bytes());
                children.push(sl.ty);
            }
            hasher.write(&(coro.states.len() as u64).to_le_bytes());
            for st in &coro.states {
                hasher.write(&(st.len() as u64).to_le_bytes());
                for id in st {
                    hasher.write(&id.0.to_le_bytes());
                }
            }
        }
        TypeKind::CoroutineClosure { def, upvars } => {
            hasher.write(&[19]);
            hash_def_id(hasher, *def);
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
                children.push(u);
            }
        }
        TypeKind::Foreign(def) => {
            hasher.write(&[20]);
            hash_def_id(hasher, *def);
        }
    }
}

fn compute_type_node(
    ty: TypeId,
    interns: &Interns,
    type_slots: &HashMap<TypeId, u32, BuildTypeIdHasher>,
) -> CachedTypeNode {
    let types = &interns.types;
    let mut hasher = Hasher128::new();
    let mut raw_ids = Hasher128::new();
    let mut children = Vec::new();
    let mut extra_fn_refs = Vec::new();
    hasher.write(&ty.0.to_le_bytes());
    match types.specialized_enum_repr(ty) {
        Some(spec) => {
            hasher.write(&[1]);
            hash_specialized_enum_repr(&mut hasher, spec);
        }
        None => hasher.write(&[0]),
    }
    let Some(desc) = types.get(ty) else {
        hasher.write(&[0]);
        return CachedTypeNode {
            ty,
            digest: hasher.finish(),
            raw_ids_digest: raw_ids.finish(),
            children: Vec::new(),
            peeled: ty,
            adt_def: None,
            dyn_principal: None,
            closure_or_fndef_item: None,
            is_rc_or_arc: false,
            struct_field_count: 0,
            extra_fn_refs,
        };
    };
    hasher.write(&[1]);
    match desc.name {
        Some(n) => {
            hasher.write(&[1]);
            hash_resolved_str(&mut hasher, n, interns, InternsIdMode::Canonical);
        }
        None => hasher.write(&[0]),
    }
    hash_layout_facts(&mut hasher, desc.layout);
    let JsFacts {
        is_indirect,
        needs_clone,
        crosses_transparent_union,
        transparent,
        peeled: js_peeled,
        byte_element,
        shape,
        is_freeze,
    } = &desc.js;
    hasher.write(&[
        u8::from(*is_indirect),
        u8::from(*needs_clone),
        u8::from(*crosses_transparent_union),
        u8::from(*byte_element),
        u8::from(*is_freeze),
    ]);
    hasher.write(&js_peeled.0.to_le_bytes());
    children.push(*js_peeled);
    if let Some(tf) = transparent {
        hasher.write(&[1]);
        hasher.write(&tf.field.as_u32().to_le_bytes());
        hasher.write(&tf.ty.0.to_le_bytes());
        children.push(tf.ty);
    } else {
        hasher.write(&[0]);
    }
    hash_js_shape_children(&mut hasher, shape, interns, &mut children);
    hash_type_kind_children(
        &mut hasher,
        &mut raw_ids,
        &desc.kind,
        interns,
        &mut children,
        &mut extra_fn_refs,
    );

    let peeled = types.peeled(ty);
    let adt_def = match &desc.kind {
        TypeKind::Adt { def, .. } => Some(*def),
        _ => None,
    };
    let dyn_principal = match &desc.kind {
        TypeKind::Dynamic { principal, .. } => Some(*principal),
        _ => None,
    };
    let closure_or_fndef_item = match &desc.kind {
        TypeKind::Closure { def, .. } | TypeKind::FnDef { def, .. } => Some(ItemId {
            definition: *def,
            instantiation: peeled.0,
        }),
        _ => None,
    };
    let is_rc_or_arc = matches!(
        desc.candidate(),
        mires_object::jir::types::RepresentationCandidate::Rc
            | mires_object::jir::types::RepresentationCandidate::Arc
    );
    let struct_field_count = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.len() as u32,
        _ => 0,
    };
    children.sort_unstable();
    children.dedup();
    let child_slots = children
        .into_iter()
        .map(|c| match type_slots.get(&c) {
            Some(&slot) => ChildType::Slot(slot),
            None => ChildType::Missing(c),
        })
        .collect();
    CachedTypeNode {
        ty,
        digest: hasher.finish(),
        raw_ids_digest: raw_ids.finish(),
        children: child_slots,
        peeled,
        adt_def,
        dyn_principal,
        closure_or_fndef_item,
        is_rc_or_arc,
        struct_field_count,
        extra_fn_refs,
    }
}

/// Per-link wrapper pairing a daemon-reusable [`PrehashedInterns`] with link-local
/// `PtrWorldPlan` struct-field digest slots.
struct TypeTableEntry {
    shared: Arc<PrehashedInterns>,
    base_pw_struct_digests: OnceLock<Vec<OnceLock<Hash128>>>,
}

impl TypeTableEntry {
    fn new(shared: Arc<PrehashedInterns>) -> Self {
        Self {
            shared,
            base_pw_struct_digests: OnceLock::new(),
        }
    }

    #[inline]
    fn base_pw_struct_field_digest(
        &self,
        pty: TypeId,
        interns: &Interns,
        pw: &PtrWorldPlan,
    ) -> Option<Hash128> {
        let &slot = self.shared.type_slots.get(&pty)?;
        let node = self.shared.get_or_compute_slot(slot, interns);
        let field_count = node.struct_field_count;
        if field_count == 0 {
            return None;
        }
        let slots = self.base_pw_struct_digests.get_or_init(|| {
            let mut v = Vec::with_capacity(self.shared.slot_tys.len());
            v.resize_with(self.shared.slot_tys.len(), OnceLock::new);
            v
        });
        Some(
            *slots[slot as usize].get_or_init(|| {
                compute_struct_pw_fields_digest(pty, field_count, &interns.types, pw)
            }),
        )
    }
}

/// Lifetime-branded per-link cache of pre-hashed `TypeDescriptor` nodes keyed by
/// [`InternsKey<'a>`] (dropped before the link returns — zero ABA risk).
pub(crate) struct TypeTableHashCache<'a> {
    by_interns: LookupMap<InternsKey<'a>, TypeTableEntry>,
    all_interns: Vec<&'a Interns>,
}

impl<'a> TypeTableHashCache<'a> {
    /// Registers every unique `&'a Interns` in `interns_iter` upfront so parallel workers access
    /// the outer map read-only with zero contention.
    pub(crate) fn from_interns(interns_iter: impl IntoIterator<Item = &'a Interns>) -> Self {
        let mut unique: BTreeMap<InternsKey<'a>, &'a Interns> = BTreeMap::new();
        for interns in interns_iter {
            unique.entry(InternsKey::of(interns)).or_insert(interns);
        }
        let pairs: Vec<(InternsKey<'a>, &'a Interns)> = unique.into_iter().collect();
        let all_interns: Vec<&'a Interns> = pairs.iter().map(|&(_, i)| i).collect();
        let built = if pairs.len() > 1 && crate::par::num_threads() > 1 {
            crate::par::map_owned(pairs, |(k, interns)| {
                (
                    k,
                    TypeTableEntry::new(Arc::new(PrehashedInterns::new(interns))),
                )
            })
        } else {
            pairs
                .into_iter()
                .map(|(k, interns)| {
                    (
                        k,
                        TypeTableEntry::new(Arc::new(PrehashedInterns::new(interns))),
                    )
                })
                .collect()
        };
        let mut by_interns = LookupMap::with_capacity(built.len());
        for (k, v) in built {
            by_interns.insert(k, v);
        }
        Self {
            by_interns,
            all_interns,
        }
    }

    /// Registers every unique `&'a Interns` reachable from `names` in `table`, reusing ABA-safe
    /// cached [`PrehashedInterns`] instances from `phase_c_cache` across daemon builds.
    pub(crate) fn from_table_cached(
        table: &'a BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        phase_c_cache: &PhaseCAnalysesMemCache,
    ) -> Self {
        let mut unique: LookupMap<
            InternsKey<'a>,
            (&'a Interns, Option<mires_object::item::InternsSnapshot>),
        > = LookupMap::new();
        let mut ordered_keys: Vec<InternsKey<'a>> = Vec::new();
        for name in names {
            let Some(item) = table.get(name) else {
                continue;
            };
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            let key = InternsKey::of(interns);
            if !unique.contains_key(&key) {
                unique.insert(key, (interns, item.jir.snapshot_interns()));
                ordered_keys.push(key);
            }
        }
        let mut batch_inputs: Vec<(&'a Interns, Option<mires_object::item::InternsSnapshot>)> =
            Vec::with_capacity(ordered_keys.len());
        let mut all_interns: Vec<&'a Interns> = Vec::with_capacity(ordered_keys.len());
        for &key in &ordered_keys {
            let (interns, snap) = unique.remove(&key).expect("key collected above");
            all_interns.push(interns);
            batch_inputs.push((interns, snap));
        }
        let shared_list = phase_c_cache.get_or_build_prehashed_interns_batch(batch_inputs);
        let mut by_interns = LookupMap::with_capacity(ordered_keys.len());
        for (key, shared) in ordered_keys.into_iter().zip(shared_list) {
            by_interns.insert(key, TypeTableEntry::new(shared));
        }
        Self {
            by_interns,
            all_interns,
        }
    }

    #[inline]
    fn table_entry_for(&self, interns: &'a Interns) -> &TypeTableEntry {
        self.by_interns
            .get(&InternsKey::of(interns))
            .expect("invariant: TypeTableHashCache registered all batch Interns")
    }

    #[inline]
    fn entry_for(&self, interns: &'a Interns) -> &PrehashedInterns {
        &self.table_entry_for(interns).shared
    }

    fn resolve_pointee_across_tables(&self, arg: TypeId) -> Option<TypeId> {
        for &interns in &self.all_interns {
            if let Some(pointee) = crate::lower::js::value::pointee_of(&interns.types, arg) {
                return Some(pointee);
            }
        }
        None
    }

    /// Hashes the cached canonical closure digest of a single type `ty` (e.g. a vtable concrete
    /// type), computing each type's transitive closure at most once per link.
    #[inline]
    fn hash_single_closure_cached(&self, hasher: &mut Hasher128, ty: TypeId, interns: &'a Interns) {
        let entry = self.entry_for(interns);
        hasher.write(&entry.single_closure_digest(ty, interns).to_bytes());
    }

    fn hash_closure_full(
        &self,
        hasher: &mut Hasher128,
        roots: &[TypeId],
        interns: &'a Interns,
        mode: InternsIdMode,
    ) -> TypeClosure<'a> {
        let entry = self.entry_for(interns);
        let types = &interns.types;
        let mut closure = TypeClosure::default();
        entry.walk_closure_with(hasher, roots, interns, mode, |node| {
            closure.visited_tys.push(node.ty);
            closure.peeled_tys.push(node.peeled);
            if let Some(def) = node.adt_def {
                closure.adt_defs.push(def);
            }
            if let Some(principal) = node.dyn_principal {
                closure.dyn_principals.push(principal);
            }
            if let Some(id) = node.closure_or_fndef_item {
                closure.closure_item_ids.push(id);
            }
            if let Some(k) = non_adt_box_key_of(types, node.peeled) {
                closure.non_adt_box_keys.push(k);
            }
            if let Some(desc) = types.get(node.ty) {
                if let TypeKind::Array { element, .. } | TypeKind::Slice(element) = &desc.kind {
                    closure
                        .non_adt_elem_keys
                        .push(non_adt_elem_key_of(types, *element));
                }
            }
            if let Some(z) = zst_key_of(types, node.ty) {
                closure.zst_keys.push(z);
            }
            if node.is_rc_or_arc {
                closure.rc_arc_tys.push(node.ty);
                closure.rc_arc_tys.push(node.peeled);
            }
            for &(item_id, name_id) in &node.extra_fn_refs {
                closure.extra_item_ids.push(item_id);
                if let Some(n) = interns.str(name_id) {
                    closure.extra_fn_names.push(n);
                }
            }
        });
        closure.finalize();
        closure
    }

    fn hash_closure_field_effects(
        &self,
        hasher: &mut Hasher128,
        roots: &[TypeId],
        interns: &'a Interns,
        mode: InternsIdMode,
    ) -> (Vec<TypeId>, Vec<&'a str>) {
        let entry = self.entry_for(interns);
        let mut peeled_tys = Vec::with_capacity(roots.len());
        let mut extra_fn_names = Vec::new();
        entry.walk_closure_with(hasher, roots, interns, mode, |node| {
            peeled_tys.push(node.peeled);
            for &(_, name_id) in &node.extra_fn_refs {
                if let Some(n) = interns.str(name_id) {
                    extra_fn_names.push(n);
                }
            }
        });
        peeled_tys.sort_unstable();
        peeled_tys.dedup();
        (peeled_tys, extra_fn_names)
    }

    fn hash_closure_prepare_opt_dual_with_scratch(
        &self,
        canon: &mut Hasher128,
        raw: &mut Hasher128,
        roots: &[TypeId],
        interns: &'a Interns,
        scratch: &mut TypeWalkScratch,
    ) -> (Vec<DefinitionId>, Vec<ItemId>, Vec<&'a str>) {
        let entry = self.entry_for(interns);
        let mut adt_defs = Vec::new();
        let mut extra_item_ids = Vec::new();
        let mut extra_fn_names = Vec::new();
        entry.walk_closure_dual_with_scratch(canon, Some(raw), roots, interns, scratch, |node| {
            if let Some(def) = node.adt_def {
                adt_defs.push(def);
            }
            for &(item_id, name_id) in &node.extra_fn_refs {
                extra_item_ids.push(item_id);
                if let Some(n) = interns.str(name_id) {
                    extra_fn_names.push(n);
                }
            }
        });
        adt_defs.sort_unstable();
        adt_defs.dedup();
        (adt_defs, extra_item_ids, extra_fn_names)
    }
}

/// Transitive type-closure metadata collected alongside [`TypeTableHashCache::hash_closure_full`].
#[derive(Default)]
struct TypeClosure<'a> {
    visited_tys: Vec<TypeId>,
    peeled_tys: Vec<TypeId>,
    adt_defs: Vec<DefinitionId>,
    dyn_principals: Vec<Option<crate::jir::TraitRefKey>>,
    closure_item_ids: Vec<ItemId>,
    non_adt_box_keys: Vec<NonAdtBoxKey>,
    non_adt_elem_keys: Vec<NonAdtElemKey>,
    zst_keys: Vec<ZstKey>,
    rc_arc_tys: Vec<TypeId>,
    extra_item_ids: Vec<ItemId>,
    extra_fn_names: Vec<&'a str>,
}

impl TypeClosure<'_> {
    fn finalize(&mut self) {
        self.visited_tys.sort_unstable();
        self.visited_tys.dedup();
        self.peeled_tys.sort_unstable();
        self.peeled_tys.dedup();
        self.adt_defs.sort_unstable();
        self.adt_defs.dedup();
        self.dyn_principals.sort_unstable();
        self.dyn_principals.dedup();
        self.closure_item_ids.sort_unstable();
        self.closure_item_ids.dedup();
        self.non_adt_box_keys.sort_unstable();
        self.non_adt_box_keys.dedup();
        self.non_adt_elem_keys.sort_unstable();
        self.non_adt_elem_keys.dedup();
        self.zst_keys.sort_unstable();
        self.zst_keys.dedup();
        self.rc_arc_tys.sort_unstable();
        self.rc_arc_tys.dedup();
        self.extra_item_ids.sort_unstable();
        self.extra_item_ids.dedup();
        self.extra_fn_names.sort_unstable();
        self.extra_fn_names.dedup();
    }

    fn into_owned(self, closure_canon_hash: Hash128) -> OwnedTypeClosure {
        OwnedTypeClosure {
            closure_canon_hash,
            visited_tys: self.visited_tys,
            peeled_tys: self.peeled_tys,
            adt_defs: self.adt_defs,
            dyn_principals: self.dyn_principals,
            closure_item_ids: self.closure_item_ids,
            non_adt_box_keys: self.non_adt_box_keys,
            non_adt_elem_keys: self.non_adt_elem_keys,
            zst_keys: self.zst_keys,
            rc_arc_tys: self.rc_arc_tys,
            extra_item_ids: self.extra_item_ids,
            extra_fn_names: self
                .extra_fn_names
                .into_iter()
                .map(|s| JsName::new(s.to_owned()))
                .collect(),
        }
    }
}

/// Zero-clone read view over either a freshly computed [`TypeClosure`] or a cached
/// [`OwnedTypeClosure`].
#[derive(Clone, Copy)]
enum ClosureRef<'a, 'c> {
    Computed(&'a TypeClosure<'c>),
    Owned(&'a OwnedTypeClosure),
}

impl<'a> ClosureRef<'a, '_> {
    #[inline]
    fn visited_tys(&self) -> &'a [TypeId] {
        match self {
            Self::Computed(c) => &c.visited_tys,
            Self::Owned(c) => &c.visited_tys,
        }
    }

    #[inline]
    fn peeled_tys(&self) -> &'a [TypeId] {
        match self {
            Self::Computed(c) => &c.peeled_tys,
            Self::Owned(c) => &c.peeled_tys,
        }
    }

    #[inline]
    fn adt_defs(&self) -> &'a [DefinitionId] {
        match self {
            Self::Computed(c) => &c.adt_defs,
            Self::Owned(c) => &c.adt_defs,
        }
    }

    #[inline]
    fn dyn_principals(&self) -> &'a [Option<crate::jir::TraitRefKey>] {
        match self {
            Self::Computed(c) => &c.dyn_principals,
            Self::Owned(c) => &c.dyn_principals,
        }
    }

    #[inline]
    fn closure_item_ids(&self) -> &'a [ItemId] {
        match self {
            Self::Computed(c) => &c.closure_item_ids,
            Self::Owned(c) => &c.closure_item_ids,
        }
    }

    #[inline]
    fn non_adt_elem_keys(&self) -> &'a [NonAdtElemKey] {
        match self {
            Self::Computed(c) => &c.non_adt_elem_keys,
            Self::Owned(c) => &c.non_adt_elem_keys,
        }
    }

    #[inline]
    fn zst_keys(&self) -> &'a [ZstKey] {
        match self {
            Self::Computed(c) => &c.zst_keys,
            Self::Owned(c) => &c.zst_keys,
        }
    }

    #[inline]
    fn rc_arc_tys(&self) -> &'a [TypeId] {
        match self {
            Self::Computed(c) => &c.rc_arc_tys,
            Self::Owned(c) => &c.rc_arc_tys,
        }
    }

    #[inline]
    fn extra_item_ids(&self) -> &'a [ItemId] {
        match self {
            Self::Computed(c) => &c.extra_item_ids,
            Self::Owned(c) => &c.extra_item_ids,
        }
    }

    #[inline]
    fn for_each_non_adt_box_key(&self, mut f: impl FnMut(&NonAdtBoxKey)) {
        match self {
            Self::Computed(c) => {
                for k in &c.non_adt_box_keys {
                    f(k);
                }
            }
            Self::Owned(c) => {
                for k in &c.non_adt_box_keys {
                    f(k);
                }
            }
        }
    }

    #[inline]
    fn extra_fn_names_len(&self) -> usize {
        match self {
            Self::Computed(c) => c.extra_fn_names.len(),
            Self::Owned(c) => c.extra_fn_names.len(),
        }
    }

    #[inline]
    fn extend_extra_fn_names(&self, out: &mut Vec<&'a str>) {
        match self {
            Self::Computed(c) => out.extend(c.extra_fn_names.iter().copied()),
            Self::Owned(c) => out.extend(c.extra_fn_names.iter().map(JsName::as_str)),
        }
    }
}

/// Zero-clone read view over either a freshly computed [`FuncScanRefs`] or a cached
/// [`OwnedFuncScanRefs`].
#[derive(Clone, Copy)]
enum ScanRef<'a, 'b> {
    Computed(&'a FuncScanRefs<'a, 'b>),
    Owned(&'a OwnedFuncScanRefs),
}

impl<'a> ScanRef<'a, '_> {
    #[inline]
    fn direct_callees(&self) -> &'a [ItemId] {
        match self {
            Self::Computed(s) => &s.direct_callees,
            Self::Owned(s) => &s.direct_callees,
        }
    }

    #[inline]
    fn referenced_static_defs(&self) -> &'a [DefinitionId] {
        match self {
            Self::Computed(s) => &s.referenced_static_defs,
            Self::Owned(s) => &s.referenced_static_defs,
        }
    }

    #[inline]
    fn for_each_const_slot_static_hash(&self, types: &TypeTable, mut f: impl FnMut(u128)) {
        match self {
            Self::Computed(s) => {
                for &(ty, elements) in &s.const_slots {
                    if let Some(pointee) = crate::lower::js::value::pointee_of(types, ty) {
                        if let Some((slot_hash, _, _)) =
                            crate::analysis::ptr_world::const_slot_static_hash(
                                types, pointee, elements,
                            )
                        {
                            f(slot_hash);
                        }
                    }
                }
            }
            Self::Owned(s) => {
                for &slot_hash in &s.const_slot_static_hashes {
                    f(slot_hash);
                }
            }
        }
    }

    #[inline]
    fn referenced_fn_names_len(&self) -> usize {
        match self {
            Self::Computed(s) => s.referenced_fn_names.len(),
            Self::Owned(s) => s.referenced_fn_names.len(),
        }
    }

    #[inline]
    fn extend_referenced_fn_names(&self, out: &mut Vec<&'a str>) {
        match self {
            Self::Computed(s) => out.extend_from_slice(&s.referenced_fn_names),
            Self::Owned(s) => out.extend(s.referenced_fn_names.iter().map(JsName::as_str)),
        }
    }

    #[inline]
    fn for_each_referenced_static_name(&self, mut f: impl FnMut(&str)) {
        match self {
            Self::Computed(s) => {
                for &n in &s.referenced_static_names {
                    f(n);
                }
            }
            Self::Owned(s) => {
                for n in &s.referenced_static_names {
                    f(n.as_str());
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------
// Canonical `Func` + `OriginTable` hashing and single-pass dependency scanner
// -------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum FuncScanMode {
    #[default]
    Full,
    PrepareOpt,
    PostDceKey,
    HashOnly,
}

/// Dependency roots discovered during [`hash_func_canonical_and_scan`].
#[derive(Default)]
struct FuncScanRefs<'a, 'b> {
    mode: FuncScanMode,
    root_tys: Vec<TypeId>,
    direct_callees: Vec<ItemId>,
    referenced_fn_names: Vec<&'a str>,
    referenced_static_defs: Vec<DefinitionId>,
    referenced_static_names: Vec<&'a str>,
    const_slots: Vec<(TypeId, &'b [ConstTree])>,
    direct_call_drop_targets: Vec<(ItemId, Option<&'a str>)>,
}

impl<'a> FuncScanRefs<'a, '_> {
    #[inline]
    fn record_direct_ref(&mut self, dir: DirectItemRef, interns: &'a Interns) {
        if matches!(self.mode, FuncScanMode::PostDceKey | FuncScanMode::HashOnly) {
            return;
        }
        self.direct_callees.push(dir.item);
        if let Some(s) = interns.str(dir.link_name) {
            self.referenced_fn_names.push(s);
        }
    }

    #[inline]
    fn record_static_ref(&mut self, def: DefinitionId, link_name: StrId, interns: &'a Interns) {
        match self.mode {
            FuncScanMode::PostDceKey | FuncScanMode::HashOnly => {}
            FuncScanMode::PrepareOpt => {
                self.referenced_static_defs.push(def);
            }
            FuncScanMode::Full => {
                self.referenced_static_defs.push(def);
                if let Some(s) = interns.str(link_name) {
                    self.referenced_static_names.push(s);
                }
            }
        }
    }

    #[inline]
    fn record_direct_call_drop_target(
        &mut self,
        item: ItemId,
        link_name: StrId,
        interns: &'a Interns,
    ) {
        if self.mode == FuncScanMode::Full {
            self.direct_call_drop_targets
                .push((item, interns.str(link_name)));
        }
    }

    fn finalize(&mut self) {
        if matches!(self.mode, FuncScanMode::PostDceKey | FuncScanMode::HashOnly) {
            return;
        }
        self.root_tys.sort_unstable();
        self.root_tys.dedup();
        self.direct_callees.sort_unstable();
        self.direct_callees.dedup();
        self.referenced_fn_names.sort_unstable();
        self.referenced_fn_names.dedup();
        self.referenced_static_defs.sort_unstable();
        self.referenced_static_defs.dedup();
        if self.mode == FuncScanMode::Full {
            self.referenced_static_names.sort_unstable();
            self.referenced_static_names.dedup();
            self.direct_call_drop_targets.sort_unstable();
            self.direct_call_drop_targets.dedup();
        }
    }
}

fn hash_caller_location_dual(
    canon: &mut Hasher128,
    raw: Option<&mut Hasher128>,
    loc: CallerLocation,
    interns: &Interns,
    prehashed: Option<&PrehashedInterns>,
) {
    match loc {
        CallerLocation::None => canon.write(&[0]),
        CallerLocation::Forward => canon.write(&[1]),
        CallerLocation::Site(fact_id) => {
            canon.write(&[2]);
            hash_source_fact_id_dual(canon, raw, fact_id, interns, prehashed);
        }
        CallerLocation::NotTracked => canon.write(&[3]),
    }
}

fn hash_const_tree_scan_dual<'a, 'b>(
    canon: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    tree: &'b ConstTree,
    enclosing_ty: Option<TypeId>,
    interns: &'a Interns,
    refs: &mut FuncScanRefs<'a, 'b>,
) {
    match tree {
        ConstTree::Unit => canon.write(&[0]),
        ConstTree::Scalar { bits, width } => {
            canon.write(&[1]);
            canon.write(&bits.to_le_bytes());
            hash_std(canon, width);
        }
        ConstTree::Str(id) => {
            canon.write(&[2]);
            hash_resolved_str_dual(canon, raw, *id, interns);
        }
        ConstTree::Aggregate(fields) => {
            canon.write(&[3]);
            canon.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_const_tree_scan_dual(canon, raw.as_deref_mut(), f, None, interns, refs);
            }
        }
        ConstTree::Variant { variant, fields } => {
            canon.write(&[4]);
            canon.write(&variant.0.to_le_bytes());
            canon.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_const_tree_scan_dual(canon, raw.as_deref_mut(), f, None, interns, refs);
            }
        }
        ConstTree::Reference(inner) => {
            canon.write(&[5]);
            hash_const_tree_scan_dual(canon, raw, inner, None, interns, refs);
        }
        ConstTree::Slice(elems) => {
            canon.write(&[6]);
            canon.write(&(elems.len() as u64).to_le_bytes());
            for e in elems {
                hash_const_tree_scan_dual(canon, raw.as_deref_mut(), e, None, interns, refs);
            }
        }
        ConstTree::Global { target, offset } => {
            canon.write(&[7]);
            match *target {
                GlobalReference::Function(dir) => {
                    canon.write(&[0]);
                    hash_item_id(canon, dir.item);
                    hash_resolved_str_dual(canon, raw, dir.link_name, interns);
                    refs.record_direct_ref(dir, interns);
                }
                GlobalReference::Static(sref) => {
                    canon.write(&[1]);
                    hash_def_id(canon, sref.definition);
                    hash_resolved_str_dual(canon, raw, sref.link_name, interns);
                    refs.record_static_ref(sref.definition, sref.link_name, interns);
                }
                GlobalReference::Type(ty) => {
                    canon.write(&[2]);
                    canon.write(&ty.0.to_le_bytes());
                    refs.root_tys.push(ty);
                }
            }
            canon.write(&offset.to_le_bytes());
        }
        ConstTree::Address(addr) => {
            canon.write(&[8]);
            canon.write(&addr.to_le_bytes());
        }
        ConstTree::Dyn {
            data,
            concrete,
            vtable,
        } => {
            canon.write(&[9]);
            hash_const_tree_scan_dual(canon, raw.as_deref_mut(), data, None, interns, refs);
            canon.write(&concrete.0.to_le_bytes());
            refs.root_tys.push(*concrete);
            hash_resolved_str_dual(canon, raw, *vtable, interns);
        }
        ConstTree::SliceAddress { address, length } => {
            canon.write(&[10]);
            canon.write(&address.to_le_bytes());
            canon.write(&length.to_le_bytes());
        }
        ConstTree::StaticField { target, path } => {
            canon.write(&[11]);
            hash_def_id(canon, target.definition);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), target.link_name, interns);
            refs.record_static_ref(target.definition, target.link_name, interns);
            hash_static_path_dual(
                canon,
                raw,
                1 + path.rest.len(),
                std::iter::once(&path.first).chain(path.rest.iter()),
                interns,
            );
        }
        ConstTree::StaticSlice {
            target,
            path,
            start,
            length,
        } => {
            canon.write(&[12]);
            hash_def_id(canon, target.definition);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), target.link_name, interns);
            refs.record_static_ref(target.definition, target.link_name, interns);
            hash_static_path_dual(canon, raw, path.len(), path.iter(), interns);
            canon.write(&start.to_le_bytes());
            canon.write(&length.to_le_bytes());
        }
        ConstTree::ConstSlot { index, elements } => {
            canon.write(&[13]);
            canon.write(&index.to_le_bytes());
            canon.write(&(elements.len() as u64).to_le_bytes());
            if refs.mode == FuncScanMode::Full {
                if let Some(ty) = enclosing_ty {
                    refs.const_slots.push((ty, elements.as_slice()));
                }
            }
            for e in elements {
                hash_const_tree_scan_dual(canon, raw.as_deref_mut(), e, None, interns, refs);
            }
        }
    }
}

fn hash_static_path_dual<'a>(
    canon: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    len: usize,
    steps: impl IntoIterator<Item = &'a StaticStep>,
    interns: &Interns,
) {
    canon.write(&(len as u64).to_le_bytes());
    for step in steps {
        match *step {
            StaticStep::Field(s) => {
                canon.write(&[0]);
                hash_resolved_str_dual(canon, raw.as_deref_mut(), s, interns);
            }
            StaticStep::Index(i) => {
                canon.write(&[1]);
                canon.write(&i.to_le_bytes());
            }
        }
    }
}

fn hash_host_payload_scan_dual<'a>(
    canon: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    payload: &HostPayload,
    interns: &'a Interns,
    refs: &mut FuncScanRefs<'a, '_>,
) {
    match payload {
        HostPayload::Extern(id) => {
            canon.write(&[0]);
            hash_resolved_bytes_dual(canon, raw, *id, interns);
        }
        HostPayload::Block(id) => {
            canon.write(&[1]);
            hash_resolved_bytes_dual(canon, raw, *id, interns);
        }
        HostPayload::Marker {
            section,
            def,
            helpers,
        } => {
            canon.write(&[2]);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), *section, interns);
            hash_def_id(canon, *def);
            canon.write(&(helpers.len() as u64).to_le_bytes());
            for &(key, helper) in helpers {
                hash_resolved_str_dual(canon, raw.as_deref_mut(), key, interns);
                hash_item_id(canon, helper.item);
                hash_resolved_str_dual(canon, raw.as_deref_mut(), helper.link_name, interns);
                refs.record_direct_ref(helper, interns);
            }
        }
        HostPayload::Map { marker } => {
            canon.write(&[3]);
            hash_resolved_str_dual(canon, raw, *marker, interns);
        }
    }
}

fn hash_caller_location(
    hasher: &mut Hasher128,
    loc: CallerLocation,
    interns: &Interns,
    mode: InternsIdMode,
    prehashed: Option<&PrehashedInterns>,
) {
    match loc {
        CallerLocation::None => hasher.write(&[0]),
        CallerLocation::Forward => hasher.write(&[1]),
        CallerLocation::Site(fact_id) => {
            hasher.write(&[2]);
            hash_source_fact_id(hasher, fact_id, interns, mode, prehashed);
        }
        CallerLocation::NotTracked => hasher.write(&[3]),
    }
}

fn hash_const_tree_scan<'a, 'b>(
    hasher: &mut Hasher128,
    tree: &'b ConstTree,
    enclosing_ty: Option<TypeId>,
    interns: &'a Interns,
    mode: InternsIdMode,
    refs: &mut FuncScanRefs<'a, 'b>,
) {
    match tree {
        ConstTree::Unit => hasher.write(&[0]),
        ConstTree::Scalar { bits, width } => {
            hasher.write(&[1]);
            hasher.write(&bits.to_le_bytes());
            hash_std(hasher, width);
        }
        ConstTree::Str(id) => {
            hasher.write(&[2]);
            hash_resolved_str(hasher, *id, interns, mode);
        }
        ConstTree::Aggregate(fields) => {
            hasher.write(&[3]);
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_const_tree_scan(hasher, f, None, interns, mode, refs);
            }
        }
        ConstTree::Variant { variant, fields } => {
            hasher.write(&[4]);
            hasher.write(&variant.0.to_le_bytes());
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_const_tree_scan(hasher, f, None, interns, mode, refs);
            }
        }
        ConstTree::Reference(inner) => {
            hasher.write(&[5]);
            hash_const_tree_scan(hasher, inner, None, interns, mode, refs);
        }
        ConstTree::Slice(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for e in elems {
                hash_const_tree_scan(hasher, e, None, interns, mode, refs);
            }
        }
        ConstTree::Global { target, offset } => {
            hasher.write(&[7]);
            match *target {
                GlobalReference::Function(dir) => {
                    hasher.write(&[0]);
                    hash_item_id(hasher, dir.item);
                    hash_resolved_str(hasher, dir.link_name, interns, mode);
                    refs.record_direct_ref(dir, interns);
                }
                GlobalReference::Static(sref) => {
                    hasher.write(&[1]);
                    hash_def_id(hasher, sref.definition);
                    hash_resolved_str(hasher, sref.link_name, interns, mode);
                    refs.referenced_static_defs.push(sref.definition);
                    if let Some(s) = interns.str(sref.link_name) {
                        refs.referenced_static_names.push(s);
                    }
                }
                GlobalReference::Type(ty) => {
                    hasher.write(&[2]);
                    hasher.write(&ty.0.to_le_bytes());
                    refs.root_tys.push(ty);
                }
            }
            hasher.write(&offset.to_le_bytes());
        }
        ConstTree::Address(addr) => {
            hasher.write(&[8]);
            hasher.write(&addr.to_le_bytes());
        }
        ConstTree::Dyn {
            data,
            concrete,
            vtable,
        } => {
            hasher.write(&[9]);
            hash_const_tree_scan(hasher, data, None, interns, mode, refs);
            hasher.write(&concrete.0.to_le_bytes());
            refs.root_tys.push(*concrete);
            hash_resolved_str(hasher, *vtable, interns, mode);
        }
        ConstTree::SliceAddress { address, length } => {
            hasher.write(&[10]);
            hasher.write(&address.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        ConstTree::StaticField { target, path } => {
            hasher.write(&[11]);
            hash_def_id(hasher, target.definition);
            hash_resolved_str(hasher, target.link_name, interns, mode);
            refs.referenced_static_defs.push(target.definition);
            if let Some(s) = interns.str(target.link_name) {
                refs.referenced_static_names.push(s);
            }
            hash_static_path(
                hasher,
                1 + path.rest.len(),
                std::iter::once(&path.first).chain(path.rest.iter()),
                interns,
                mode,
            );
        }
        ConstTree::StaticSlice {
            target,
            path,
            start,
            length,
        } => {
            hasher.write(&[12]);
            hash_def_id(hasher, target.definition);
            hash_resolved_str(hasher, target.link_name, interns, mode);
            refs.referenced_static_defs.push(target.definition);
            if let Some(s) = interns.str(target.link_name) {
                refs.referenced_static_names.push(s);
            }
            hash_static_path(hasher, path.len(), path.iter(), interns, mode);
            hasher.write(&start.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        ConstTree::ConstSlot { index, elements } => {
            hasher.write(&[13]);
            hasher.write(&index.to_le_bytes());
            hasher.write(&(elements.len() as u64).to_le_bytes());
            if let Some(ty) = enclosing_ty {
                refs.const_slots.push((ty, elements.as_slice()));
            }
            for e in elements {
                hash_const_tree_scan(hasher, e, None, interns, mode, refs);
            }
        }
    }
}

fn hash_static_path<'a>(
    hasher: &mut Hasher128,
    len: usize,
    steps: impl IntoIterator<Item = &'a StaticStep>,
    interns: &Interns,
    mode: InternsIdMode,
) {
    hasher.write(&(len as u64).to_le_bytes());
    for step in steps {
        match *step {
            StaticStep::Field(s) => {
                hasher.write(&[0]);
                hash_resolved_str(hasher, s, interns, mode);
            }
            StaticStep::Index(i) => {
                hasher.write(&[1]);
                hasher.write(&i.to_le_bytes());
            }
        }
    }
}

fn hash_host_payload_scan<'a>(
    hasher: &mut Hasher128,
    payload: &HostPayload,
    interns: &'a Interns,
    mode: InternsIdMode,
    refs: &mut FuncScanRefs<'a, '_>,
) {
    match payload {
        HostPayload::Extern(id) => {
            hasher.write(&[0]);
            hash_resolved_bytes(hasher, *id, interns, mode);
        }
        HostPayload::Block(id) => {
            hasher.write(&[1]);
            hash_resolved_bytes(hasher, *id, interns, mode);
        }
        HostPayload::Marker {
            section,
            def,
            helpers,
        } => {
            hasher.write(&[2]);
            hash_resolved_str(hasher, *section, interns, mode);
            hash_def_id(hasher, *def);
            hasher.write(&(helpers.len() as u64).to_le_bytes());
            for &(key, helper) in helpers {
                hash_resolved_str(hasher, key, interns, mode);
                hash_item_id(hasher, helper.item);
                hash_resolved_str(hasher, helper.link_name, interns, mode);
                refs.record_direct_ref(helper, interns);
            }
        }
        HostPayload::Map { marker } => {
            hasher.write(&[3]);
            hash_resolved_str(hasher, *marker, interns, mode);
        }
    }
}

fn hash_root_and_path(hasher: &mut Hasher128, root: Root, path: &[Proj], tys: &mut Vec<TypeId>) {
    match root {
        Root::Value(v) => {
            hasher.write(&[0]);
            hasher.write(&v.0.to_le_bytes());
        }
        Root::Cell(c) => {
            hasher.write(&[1]);
            hasher.write(&c.0.to_le_bytes());
        }
    }
    hasher.write(&(path.len() as u64).to_le_bytes());
    for proj in path {
        match *proj {
            Proj::Deref => hasher.write(&[0]),
            Proj::Field { field, ty } => {
                hasher.write(&[1]);
                hasher.write(&field.to_le_bytes());
                hasher.write(&ty.0.to_le_bytes());
                tys.push(ty);
            }
            Proj::Index(v) => {
                hasher.write(&[2]);
                hasher.write(&v.0.to_le_bytes());
            }
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => {
                hasher.write(&[3]);
                hasher.write(&offset.to_le_bytes());
                hasher.write(&min_length.to_le_bytes());
                hasher.write(&[u8::from(from_end)]);
            }
            Proj::Subslice { from, to, from_end } => {
                hasher.write(&[4]);
                hasher.write(&from.to_le_bytes());
                hasher.write(&to.to_le_bytes());
                hasher.write(&[u8::from(from_end)]);
            }
            Proj::Downcast { variant } => {
                hasher.write(&[5]);
                hasher.write(&variant.to_le_bytes());
            }
        }
    }
}

fn hash_block_target(hasher: &mut Hasher128, target: &BlockTarget) {
    hasher.write(&target.block.0.to_le_bytes());
    hasher.write(&(target.args.len() as u64).to_le_bytes());
    for v in &target.args {
        hasher.write(&v.0.to_le_bytes());
    }
}

fn hash_assert_msg(hasher: &mut Hasher128, msg: &AssertMessage<mires_jir_ssa::repr::ValueId>) {
    match msg {
        AssertMessage::BoundsCheck { length, index } => {
            hasher.write(&[0]);
            hasher.write(&length.0.to_le_bytes());
            hasher.write(&index.0.to_le_bytes());
        }
        AssertMessage::Overflow { op, left, right } => {
            hasher.write(&[1]);
            hash_binary_op(hasher, *op);
            hasher.write(&left.0.to_le_bytes());
            hasher.write(&right.0.to_le_bytes());
        }
        AssertMessage::OverflowNeg(v) => {
            hasher.write(&[2]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::DivisionByZero(v) => {
            hasher.write(&[3]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::RemainderByZero(v) => {
            hasher.write(&[4]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::ResumedAfterReturn(k) => {
            hasher.write(&[5]);
            hash_coroutine_kind(hasher, *k);
        }
        AssertMessage::ResumedAfterPanic(k) => {
            hasher.write(&[6]);
            hash_coroutine_kind(hasher, *k);
        }
        AssertMessage::ResumedAfterDrop(k) => {
            hasher.write(&[7]);
            hash_coroutine_kind(hasher, *k);
        }
        AssertMessage::MisalignedPointer { required, found } => {
            hasher.write(&[8]);
            hasher.write(&required.0.to_le_bytes());
            hasher.write(&found.0.to_le_bytes());
        }
        AssertMessage::NullPointer => hasher.write(&[9]),
        AssertMessage::NullReference => hasher.write(&[10]),
        AssertMessage::InvalidEnum(v) => {
            hasher.write(&[11]);
            hasher.write(&v.0.to_le_bytes());
        }
    }
}

struct FuncDualHashCx<'a, 'b> {
    func: &'b Func,
    interns: &'a Interns,
    hash_origins: bool,
    prehashed: Option<&'b PrehashedInterns>,
}

fn hash_op_scan_dual<'a, 'b>(
    canon: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    op: &'b Op,
    cx: &FuncDualHashCx<'a, 'b>,
    refs: &mut FuncScanRefs<'a, 'b>,
) {
    let func = cx.func;
    let interns = cx.interns;
    hash_opt_u32(canon, op.result.map(|v| v.0));
    if cx.hash_origins {
        canon.write(&op.origin.0.to_le_bytes());
    }
    match &op.kind {
        OpKind::Const(tree) => {
            canon.write(&[0]);
            let ty = op.result.and_then(|v| func.ty(v));
            hash_const_tree_scan_dual(canon, raw, tree, ty, interns, refs);
        }
        OpKind::Copy(v) => {
            canon.write(&[1]);
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::Move(v) => {
            canon.write(&[2]);
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => {
            canon.write(&[3]);
            canon.write(&ty.0.to_le_bytes());
            refs.root_tys.push(*ty);
            canon.write(&variant.to_le_bytes());
            hash_opt_u32(canon, *active_field);
            canon.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                canon.write(&f.0.to_le_bytes());
            }
        }
        OpKind::Repeat { v, count } => {
            canon.write(&[4]);
            canon.write(&v.0.to_le_bytes());
            canon.write(&count.to_le_bytes());
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            canon.write(&[5]);
            canon.write(&base.0.to_le_bytes());
            hash_opt_u32(canon, *variant);
            canon.write(&field.to_le_bytes());
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            canon.write(&[6]);
            canon.write(&base.0.to_le_bytes());
            hash_opt_u32(canon, *variant);
            canon.write(&field.to_le_bytes());
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::Discriminant(v) => {
            canon.write(&[7]);
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::SetDiscriminant { base, variant } => {
            canon.write(&[8]);
            canon.write(&base.0.to_le_bytes());
            canon.write(&variant.to_le_bytes());
        }
        OpKind::CellAlloc(c) => {
            canon.write(&[9]);
            canon.write(&c.0.to_le_bytes());
        }
        OpKind::CellLoad(c) => {
            canon.write(&[10]);
            canon.write(&c.0.to_le_bytes());
        }
        OpKind::CellStore { cell, v } => {
            canon.write(&[11]);
            canon.write(&cell.0.to_le_bytes());
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            canon.write(&[12, u8::from(*mutable)]);
            hash_root_and_path(canon, *root, path, &mut refs.root_tys);
        }
        OpKind::RawView {
            root,
            path,
            mutable,
        } => {
            canon.write(&[13, u8::from(*mutable)]);
            hash_root_and_path(canon, *root, path, &mut refs.root_tys);
        }
        OpKind::SliceView { ptr, len } => {
            canon.write(&[14]);
            canon.write(&ptr.0.to_le_bytes());
            canon.write(&len.0.to_le_bytes());
        }
        OpKind::Deref(v) => {
            canon.write(&[15]);
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::StoreThrough { ptr, v } => {
            canon.write(&[16]);
            canon.write(&ptr.0.to_le_bytes());
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::Binary { op, l, r, ty } => {
            canon.write(&[17]);
            hash_binary_op(canon, *op);
            canon.write(&l.0.to_le_bytes());
            canon.write(&r.0.to_le_bytes());
            canon.write(&ty.0.to_le_bytes());
            refs.root_tys.push(*ty);
        }
        OpKind::Unary { op, v, ty } => {
            canon.write(&[18]);
            hash_unary_op(canon, *op);
            canon.write(&v.0.to_le_bytes());
            canon.write(&ty.0.to_le_bytes());
            refs.root_tys.push(*ty);
        }
        OpKind::Cast { kind, v, from, to } => {
            canon.write(&[19]);
            hash_cast_kind(canon, *kind);
            canon.write(&v.0.to_le_bytes());
            canon.write(&from.0.to_le_bytes());
            canon.write(&to.0.to_le_bytes());
            refs.root_tys.push(*from);
            refs.root_tys.push(*to);
        }
        OpKind::Call {
            callee,
            args,
            track_caller,
            semantic,
        } => {
            hash_call_op_scan_dual(canon, raw, *callee, args, *track_caller, semantic, cx, refs);
        }
        OpKind::Intrinsic {
            name,
            types,
            fallback,
            args,
            track_caller,
        } => {
            canon.write(&[21]);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), *name, interns);
            canon.write(&(types.len() as u64).to_le_bytes());
            for &ty in types {
                canon.write(&ty.0.to_le_bytes());
                refs.root_tys.push(ty);
            }
            match fallback {
                Some(dir) => {
                    canon.write(&[1]);
                    hash_item_id(canon, dir.item);
                    hash_resolved_str_dual(canon, raw.as_deref_mut(), dir.link_name, interns);
                    refs.record_direct_ref(*dir, interns);
                }
                None => canon.write(&[0]),
            }
            canon.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                canon.write(&a.0.to_le_bytes());
            }
            hash_caller_location_dual(canon, raw, *track_caller, interns, cx.prehashed);
        }
        OpKind::Host { payload, args } => {
            canon.write(&[22]);
            hash_host_payload_scan_dual(canon, raw, payload, interns, refs);
            canon.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                canon.write(&a.0.to_le_bytes());
            }
        }
        OpKind::Drop { root, path, glue } => {
            canon.write(&[23]);
            hash_root_and_path(canon, *root, path, &mut refs.root_tys);
            match *glue {
                DropGlue::None => canon.write(&[0]),
                DropGlue::Direct(dir) => {
                    canon.write(&[1]);
                    hash_item_id(canon, dir.item);
                    hash_resolved_str_dual(canon, raw, dir.link_name, interns);
                    refs.record_direct_ref(dir, interns);
                    refs.record_direct_call_drop_target(dir.item, dir.link_name, interns);
                }
                DropGlue::Dynamic => canon.write(&[2]),
            }
        }
        OpKind::Assert {
            cond,
            expected,
            msg,
            track_caller,
        } => {
            canon.write(&[24, u8::from(*expected)]);
            canon.write(&cond.0.to_le_bytes());
            hash_assert_msg(canon, msg);
            hash_caller_location_dual(canon, raw, *track_caller, interns, cx.prehashed);
        }
        OpKind::SpillRead(slot) => {
            canon.write(&[25]);
            canon.write(&slot.get().to_le_bytes());
        }
        OpKind::SpillWrite { index, v } => {
            canon.write(&[26]);
            canon.write(&index.get().to_le_bytes());
            canon.write(&v.0.to_le_bytes());
        }
        OpKind::NativeMap(op) => hash_native_map_op_scan(canon, op, &mut refs.root_tys),
        OpKind::VtableEq { fat, vtable } => {
            canon.write(&[28]);
            canon.write(&fat.0.to_le_bytes());
            hash_resolved_str_dual(canon, raw, *vtable, interns);
        }
        OpKind::NativeRc(op) => hash_native_rc_op_scan(canon, op, &mut refs.root_tys),
        OpKind::NativeVec(op) => hash_native_vec_op_scan(canon, op, &mut refs.root_tys),
        OpKind::SoaVec(op) => hash_soa_vec_op_scan(canon, op, &mut refs.root_tys),
    }
}

fn hash_native_map_op_scan(
    hasher: &mut Hasher128,
    op: &mires_jir_ssa::repr::NativeMapOp,
    root_tys: &mut Vec<TypeId>,
) {
    hasher.write(&[27]);
    hash_std(hasher, op);
    root_tys.push(op.meta.map_ty);
    root_tys.push(op.meta.key_ty);
    if let Some(vty) = op.meta.val_ty() {
        root_tys.push(vty);
    }
}

fn hash_native_rc_op_scan(
    hasher: &mut Hasher128,
    op: &mires_jir_ssa::repr::NativeRcOp,
    root_tys: &mut Vec<TypeId>,
) {
    hasher.write(&[29]);
    hash_std(hasher, op);
    op.for_each_type(|ty| root_tys.push(ty));
}

fn hash_native_vec_op_scan(
    hasher: &mut Hasher128,
    op: &mires_jir_ssa::repr::NativeVecOp,
    root_tys: &mut Vec<TypeId>,
) {
    hasher.write(&[30]);
    hash_std(hasher, op);
    op.for_each_type(|ty| root_tys.push(ty));
}

fn hash_soa_vec_op_scan(
    hasher: &mut Hasher128,
    op: &mires_jir_ssa::repr::SoaVecOp,
    root_tys: &mut Vec<TypeId>,
) {
    hasher.write(&[31]);
    hash_std(hasher, op);
    op.for_each_type(|ty| root_tys.push(ty));
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal dual-stream call op hasher sharing FuncDualHashCx"
)]
fn hash_call_op_scan_dual<'a>(
    canon: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    callee: RCallee,
    args: &[mires_jir_ssa::repr::ValueId],
    track_caller: CallerLocation,
    semantic: &CallSemantic,
    cx: &FuncDualHashCx<'a, '_>,
    refs: &mut FuncScanRefs<'a, '_>,
) {
    let interns = cx.interns;
    canon.write(&[20]);
    match callee {
        RCallee::Direct { item, link_name } => {
            canon.write(&[0]);
            hash_item_id(canon, item);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), link_name, interns);
            refs.record_direct_ref(DirectItemRef { item, link_name }, interns);
            refs.record_direct_call_drop_target(item, link_name, interns);
        }
        RCallee::Foreign { definition, symbol } => {
            canon.write(&[1]);
            hash_def_id(canon, definition);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), symbol, interns);
            if !matches!(refs.mode, FuncScanMode::PostDceKey | FuncScanMode::HashOnly) {
                if let Some(s) = interns.str(symbol) {
                    refs.referenced_fn_names.push(s);
                }
            }
        }
        RCallee::Indirect {
            function,
            signature,
        } => {
            canon.write(&[2]);
            canon.write(&function.0.to_le_bytes());
            canon.write(&signature.0.to_le_bytes());
            refs.root_tys.push(signature);
        }
        RCallee::Virtual { slot, receiver } => {
            canon.write(&[3]);
            canon.write(&slot.to_le_bytes());
            canon.write(&receiver.0.to_le_bytes());
            refs.root_tys.push(receiver);
        }
        RCallee::Runtime { member, sysroot } => {
            canon.write(&[4, u8::from(sysroot)]);
            hash_resolved_str_dual(canon, raw.as_deref_mut(), member, interns);
        }
        RCallee::Nop => canon.write(&[5]),
    }
    canon.write(&(args.len() as u64).to_le_bytes());
    for a in args {
        canon.write(&a.0.to_le_bytes());
    }
    hash_caller_location_dual(
        canon,
        raw.as_deref_mut(),
        track_caller,
        interns,
        cx.prehashed,
    );
    match semantic {
        CallSemantic::Ordinary => canon.write(&[0]),
        CallSemantic::Standard(op) => {
            canon.write(&[1]);
            hash_std(canon, op);
        }
        CallSemantic::Host(payload) => {
            canon.write(&[2]);
            hash_host_payload_scan_dual(canon, raw, payload, interns, refs);
        }
        CallSemantic::RawParts => canon.write(&[3]),
        CallSemantic::GlobalAllocator => canon.write(&[4]),
    }
}

fn hash_func_and_scan_dual_into<'a, 'b>(
    canon: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    cx: &FuncDualHashCx<'a, 'b>,
    refs: &mut FuncScanRefs<'a, 'b>,
) {
    let func = cx.func;
    hash_item_id(canon, func.item);
    hash_abi_signature(canon, func.sig.abi);
    canon.write(&(func.sig.arguments.len() as u64).to_le_bytes());
    for &arg_ty in &func.sig.arguments {
        canon.write(&arg_ty.0.to_le_bytes());
        refs.root_tys.push(arg_ty);
    }
    canon.write(&func.sig.result.0.to_le_bytes());
    refs.root_tys.push(func.sig.result);

    canon.write(&(func.values.len() as u64).to_le_bytes());
    for vdef in &func.values {
        canon.write(&vdef.ty.0.to_le_bytes());
        canon.write(&[vdef.carrier as u8]);
        if cx.hash_origins {
            canon.write(&vdef.origin.0.to_le_bytes());
        }
        refs.root_tys.push(vdef.ty);
    }

    canon.write(&(func.cells.len() as u64).to_le_bytes());
    for cdef in &func.cells {
        canon.write(&cdef.ty.0.to_le_bytes());
        canon.write(&[u8::from(cdef.boxed), u8::from(cdef.preserve_identity)]);
        if cx.hash_origins {
            canon.write(&cdef.origin.0.to_le_bytes());
        }
        refs.root_tys.push(cdef.ty);
    }

    canon.write(&(func.blocks.len() as u64).to_le_bytes());
    for block in &func.blocks {
        canon.write(&(block.params.len() as u64).to_le_bytes());
        for p in &block.params {
            canon.write(&p.0.to_le_bytes());
        }
        canon.write(&(block.plain_ops.len() as u64).to_le_bytes());
        for op in &block.plain_ops {
            hash_op_scan_dual(canon, raw.as_deref_mut(), op, cx, refs);
        }
        match &block.term {
            RTerm::Goto(target) => {
                canon.write(&[0]);
                hash_block_target(canon, target);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                canon.write(&[1]);
                canon.write(&scrut.0.to_le_bytes());
                canon.write(&scrut_ty.0.to_le_bytes());
                refs.root_tys.push(*scrut_ty);
                canon.write(&(cases.len() as u64).to_le_bytes());
                for case in cases {
                    canon.write(&case.value.to_le_bytes());
                    hash_block_target(canon, &case.target);
                }
                hash_block_target(canon, default);
            }
            RTerm::Return(val) => {
                canon.write(&[2]);
                hash_opt_u32(canon, val.map(|v| v.0));
            }
            RTerm::Unreachable => canon.write(&[3]),
            RTerm::Throw(val) => {
                canon.write(&[4]);
                hash_opt_u32(canon, val.map(|v| v.0));
            }
            RTerm::Invoke { op, normal, unwind } => {
                canon.write(&[5]);
                hash_op_scan_dual(canon, raw.as_deref_mut(), op, cx, refs);
                hash_block_target(canon, normal);
                hash_block_target(canon, unwind);
            }
        }
    }
    refs.finalize();
}

fn hash_func_and_scan_dual<'a, 'b>(
    canon: &mut Hasher128,
    raw: Option<&mut Hasher128>,
    cx: &FuncDualHashCx<'a, 'b>,
) -> FuncScanRefs<'a, 'b> {
    let func = cx.func;
    let mut refs = FuncScanRefs {
        mode: FuncScanMode::Full,
        root_tys: Vec::with_capacity(
            func.sig.arguments.len() + func.values.len() + func.cells.len() + 4,
        ),
        ..FuncScanRefs::default()
    };
    hash_func_and_scan_dual_into(canon, raw, cx, &mut refs);
    refs
}

struct FuncHashCx<'a, 'b> {
    func: &'b Func,
    interns: &'a Interns,
    hash_origins: bool,
    mode: InternsIdMode,
    prehashed: Option<&'b PrehashedInterns>,
}

fn hash_op_scan<'a, 'b>(
    hasher: &mut Hasher128,
    op: &'b Op,
    cx: &FuncHashCx<'a, 'b>,
    refs: &mut FuncScanRefs<'a, 'b>,
) {
    let func = cx.func;
    let interns = cx.interns;
    let mode = cx.mode;
    hash_opt_u32(hasher, op.result.map(|v| v.0));
    if cx.hash_origins {
        hasher.write(&op.origin.0.to_le_bytes());
    }
    match &op.kind {
        OpKind::Const(tree) => {
            hasher.write(&[0]);
            let ty = op.result.and_then(|v| func.ty(v));
            hash_const_tree_scan(hasher, tree, ty, interns, mode, refs);
        }
        OpKind::Copy(v) => {
            hasher.write(&[1]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Move(v) => {
            hasher.write(&[2]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => {
            hasher.write(&[3]);
            hasher.write(&ty.0.to_le_bytes());
            refs.root_tys.push(*ty);
            hasher.write(&variant.to_le_bytes());
            hash_opt_u32(hasher, *active_field);
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hasher.write(&f.0.to_le_bytes());
            }
        }
        OpKind::Repeat { v, count } => {
            hasher.write(&[4]);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&count.to_le_bytes());
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            hasher.write(&[5]);
            hasher.write(&base.0.to_le_bytes());
            hash_opt_u32(hasher, *variant);
            hasher.write(&field.to_le_bytes());
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            hasher.write(&[6]);
            hasher.write(&base.0.to_le_bytes());
            hash_opt_u32(hasher, *variant);
            hasher.write(&field.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Discriminant(v) => {
            hasher.write(&[7]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::SetDiscriminant { base, variant } => {
            hasher.write(&[8]);
            hasher.write(&base.0.to_le_bytes());
            hasher.write(&variant.to_le_bytes());
        }
        OpKind::CellAlloc(c) => {
            hasher.write(&[9]);
            hasher.write(&c.0.to_le_bytes());
        }
        OpKind::CellLoad(c) => {
            hasher.write(&[10]);
            hasher.write(&c.0.to_le_bytes());
        }
        OpKind::CellStore { cell, v } => {
            hasher.write(&[11]);
            hasher.write(&cell.0.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            hasher.write(&[12, u8::from(*mutable)]);
            hash_root_and_path(hasher, *root, path, &mut refs.root_tys);
        }
        OpKind::RawView {
            root,
            path,
            mutable,
        } => {
            hasher.write(&[13, u8::from(*mutable)]);
            hash_root_and_path(hasher, *root, path, &mut refs.root_tys);
        }
        OpKind::SliceView { ptr, len } => {
            hasher.write(&[14]);
            hasher.write(&ptr.0.to_le_bytes());
            hasher.write(&len.0.to_le_bytes());
        }
        OpKind::Deref(v) => {
            hasher.write(&[15]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::StoreThrough { ptr, v } => {
            hasher.write(&[16]);
            hasher.write(&ptr.0.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Binary { op, l, r, ty } => {
            hasher.write(&[17]);
            hash_binary_op(hasher, *op);
            hasher.write(&l.0.to_le_bytes());
            hasher.write(&r.0.to_le_bytes());
            hasher.write(&ty.0.to_le_bytes());
            refs.root_tys.push(*ty);
        }
        OpKind::Unary { op, v, ty } => {
            hasher.write(&[18]);
            hash_unary_op(hasher, *op);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&ty.0.to_le_bytes());
            refs.root_tys.push(*ty);
        }
        OpKind::Cast { kind, v, from, to } => {
            hasher.write(&[19]);
            hash_cast_kind(hasher, *kind);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&from.0.to_le_bytes());
            hasher.write(&to.0.to_le_bytes());
            refs.root_tys.push(*from);
            refs.root_tys.push(*to);
        }
        OpKind::Call {
            callee,
            args,
            track_caller,
            semantic,
        } => {
            hash_call_op_scan(hasher, *callee, args, *track_caller, semantic, cx, refs);
        }
        OpKind::Intrinsic {
            name,
            types,
            fallback,
            args,
            track_caller,
        } => {
            hasher.write(&[21]);
            hash_resolved_str(hasher, *name, interns, mode);
            hasher.write(&(types.len() as u64).to_le_bytes());
            for &ty in types {
                hasher.write(&ty.0.to_le_bytes());
                refs.root_tys.push(ty);
            }
            match fallback {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    hash_resolved_str(hasher, dir.link_name, interns, mode);
                    refs.record_direct_ref(*dir, interns);
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
            hash_caller_location(hasher, *track_caller, interns, mode, cx.prehashed);
        }
        OpKind::Host { payload, args } => {
            hasher.write(&[22]);
            hash_host_payload_scan(hasher, payload, interns, mode, refs);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
        }
        OpKind::Drop { root, path, glue } => {
            hasher.write(&[23]);
            hash_root_and_path(hasher, *root, path, &mut refs.root_tys);
            match *glue {
                DropGlue::None => hasher.write(&[0]),
                DropGlue::Direct(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    hash_resolved_str(hasher, dir.link_name, interns, mode);
                    refs.record_direct_ref(dir, interns);
                }
                DropGlue::Dynamic => hasher.write(&[2]),
            }
        }
        OpKind::Assert {
            cond,
            expected,
            msg,
            track_caller,
        } => {
            hasher.write(&[24, u8::from(*expected)]);
            hasher.write(&cond.0.to_le_bytes());
            hash_assert_msg(hasher, msg);
            hash_caller_location(hasher, *track_caller, interns, mode, cx.prehashed);
        }
        OpKind::SpillRead(slot) => {
            hasher.write(&[25]);
            hasher.write(&slot.get().to_le_bytes());
        }
        OpKind::SpillWrite { index, v } => {
            hasher.write(&[26]);
            hasher.write(&index.get().to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::NativeMap(op) => hash_native_map_op_scan(hasher, op, &mut refs.root_tys),
        OpKind::VtableEq { fat, vtable } => {
            hasher.write(&[28]);
            hasher.write(&fat.0.to_le_bytes());
            hash_resolved_str(hasher, *vtable, interns, mode);
        }
        OpKind::NativeRc(op) => hash_native_rc_op_scan(hasher, op, &mut refs.root_tys),
        OpKind::NativeVec(op) => hash_native_vec_op_scan(hasher, op, &mut refs.root_tys),
        OpKind::SoaVec(op) => hash_soa_vec_op_scan(hasher, op, &mut refs.root_tys),
    }
}

fn hash_call_op_scan<'a>(
    hasher: &mut Hasher128,
    callee: RCallee,
    args: &[mires_jir_ssa::repr::ValueId],
    track_caller: CallerLocation,
    semantic: &CallSemantic,
    cx: &FuncHashCx<'a, '_>,
    refs: &mut FuncScanRefs<'a, '_>,
) {
    let interns = cx.interns;
    let mode = cx.mode;
    hasher.write(&[20]);
    match callee {
        RCallee::Direct { item, link_name } => {
            hasher.write(&[0]);
            hash_item_id(hasher, item);
            hash_resolved_str(hasher, link_name, interns, mode);
            refs.record_direct_ref(DirectItemRef { item, link_name }, interns);
        }
        RCallee::Foreign { definition, symbol } => {
            hasher.write(&[1]);
            hash_def_id(hasher, definition);
            hash_resolved_str(hasher, symbol, interns, mode);
            if let Some(s) = interns.str(symbol) {
                refs.referenced_fn_names.push(s);
            }
        }
        RCallee::Indirect {
            function,
            signature,
        } => {
            hasher.write(&[2]);
            hasher.write(&function.0.to_le_bytes());
            hasher.write(&signature.0.to_le_bytes());
            refs.root_tys.push(signature);
        }
        RCallee::Virtual { slot, receiver } => {
            hasher.write(&[3]);
            hasher.write(&slot.to_le_bytes());
            hasher.write(&receiver.0.to_le_bytes());
            refs.root_tys.push(receiver);
        }
        RCallee::Runtime { member, sysroot } => {
            hasher.write(&[4, u8::from(sysroot)]);
            hash_resolved_str(hasher, member, interns, mode);
        }
        RCallee::Nop => hasher.write(&[5]),
    }
    hasher.write(&(args.len() as u64).to_le_bytes());
    for a in args {
        hasher.write(&a.0.to_le_bytes());
    }
    hash_caller_location(hasher, track_caller, interns, mode, cx.prehashed);
    match semantic {
        CallSemantic::Ordinary => hasher.write(&[0]),
        CallSemantic::Standard(op) => {
            hasher.write(&[1]);
            hash_std(hasher, op);
        }
        CallSemantic::Host(payload) => {
            hasher.write(&[2]);
            hash_host_payload_scan(hasher, payload, interns, mode, refs);
        }
        CallSemantic::RawParts => hasher.write(&[3]),
        CallSemantic::GlobalAllocator => hasher.write(&[4]),
    }
}

/// Exhaustively hashes `func` (resolving every interned string/bytes/source-fact) and scans its
/// referenced types, direct callees, function names, static definitions, and `ConstSlot`s in one
/// pass.
#[cfg(test)]
fn hash_func_canonical_and_scan<'a>(
    hasher: &mut Hasher128,
    func: &'a Func,
    interns: &'a Interns,
    hash_origins: bool,
) -> FuncScanRefs<'a, 'a> {
    hash_func_and_scan_with_mode(
        hasher,
        &FuncHashCx {
            func,
            interns,
            hash_origins,
            mode: InternsIdMode::Canonical,
            prehashed: None,
        },
    )
}

fn hash_func_and_scan_with_mode<'a, 'b>(
    hasher: &mut Hasher128,
    cx: &FuncHashCx<'a, 'b>,
) -> FuncScanRefs<'a, 'b> {
    let func = cx.func;
    let mut refs = FuncScanRefs {
        root_tys: Vec::with_capacity(
            func.sig.arguments.len() + func.values.len() + func.cells.len() + 4,
        ),
        ..FuncScanRefs::default()
    };
    hash_item_id(hasher, func.item);
    hash_abi_signature(hasher, func.sig.abi);
    hasher.write(&(func.sig.arguments.len() as u64).to_le_bytes());
    for &arg_ty in &func.sig.arguments {
        hasher.write(&arg_ty.0.to_le_bytes());
        refs.root_tys.push(arg_ty);
    }
    hasher.write(&func.sig.result.0.to_le_bytes());
    refs.root_tys.push(func.sig.result);

    hasher.write(&(func.values.len() as u64).to_le_bytes());
    for vdef in &func.values {
        hasher.write(&vdef.ty.0.to_le_bytes());
        hasher.write(&[vdef.carrier as u8]);
        if cx.hash_origins {
            hasher.write(&vdef.origin.0.to_le_bytes());
        }
        refs.root_tys.push(vdef.ty);
    }

    hasher.write(&(func.cells.len() as u64).to_le_bytes());
    for cdef in &func.cells {
        hasher.write(&cdef.ty.0.to_le_bytes());
        hasher.write(&[u8::from(cdef.boxed), u8::from(cdef.preserve_identity)]);
        if cx.hash_origins {
            hasher.write(&cdef.origin.0.to_le_bytes());
        }
        refs.root_tys.push(cdef.ty);
    }

    hasher.write(&(func.blocks.len() as u64).to_le_bytes());
    for block in &func.blocks {
        hasher.write(&(block.params.len() as u64).to_le_bytes());
        for p in &block.params {
            hasher.write(&p.0.to_le_bytes());
        }
        hasher.write(&(block.plain_ops.len() as u64).to_le_bytes());
        for op in &block.plain_ops {
            hash_op_scan(hasher, op, cx, &mut refs);
        }
        match &block.term {
            RTerm::Goto(target) => {
                hasher.write(&[0]);
                hash_block_target(hasher, target);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                hasher.write(&[1]);
                hasher.write(&scrut.0.to_le_bytes());
                hasher.write(&scrut_ty.0.to_le_bytes());
                refs.root_tys.push(*scrut_ty);
                hasher.write(&(cases.len() as u64).to_le_bytes());
                for case in cases {
                    hasher.write(&case.value.to_le_bytes());
                    hash_block_target(hasher, &case.target);
                }
                hash_block_target(hasher, default);
            }
            RTerm::Return(val) => {
                hasher.write(&[2]);
                hash_opt_u32(hasher, val.map(|v| v.0));
            }
            RTerm::Unreachable => hasher.write(&[3]),
            RTerm::Throw(val) => {
                hasher.write(&[4]);
                hash_opt_u32(hasher, val.map(|v| v.0));
            }
            RTerm::Invoke { op, normal, unwind } => {
                hasher.write(&[5]);
                hash_op_scan(hasher, op, cx, &mut refs);
                hash_block_target(hasher, normal);
                hash_block_target(hasher, unwind);
            }
        }
    }
    refs.finalize();
    refs
}

// -------------------------------------------------------------------------------------------
// Iterative canonical JS-AST hashing (`Stmt` / `Expr`)
// -------------------------------------------------------------------------------------------

fn un_op_tag(op: UnOp) -> u8 {
    match op {
        UnOp::Neg => 0,
        UnOp::Pos => 1,
        UnOp::Not => 2,
        UnOp::BitNot => 3,
        UnOp::TypeOf => 4,
        UnOp::Void => 5,
    }
}

fn bin_op_tag(op: BinOp) -> u8 {
    match op {
        BinOp::Add => 0,
        BinOp::Sub => 1,
        BinOp::Mul => 2,
        BinOp::Div => 3,
        BinOp::Rem => 4,
        BinOp::Eq => 5,
        BinOp::Ne => 6,
        BinOp::StrictEq => 7,
        BinOp::StrictNe => 8,
        BinOp::Lt => 9,
        BinOp::Le => 10,
        BinOp::Gt => 11,
        BinOp::Ge => 12,
        BinOp::Instanceof => 13,
        BinOp::And => 14,
        BinOp::Or => 15,
        BinOp::BitAnd => 16,
        BinOp::BitOr => 17,
        BinOp::BitXor => 18,
        BinOp::Shl => 19,
        BinOp::Shr => 20,
        BinOp::UShr => 21,
    }
}

fn compound_op_tag(op: CompoundOp) -> u8 {
    match op {
        CompoundOp::Add => 0,
        CompoundOp::Sub => 1,
        CompoundOp::Mul => 2,
        CompoundOp::Div => 3,
        CompoundOp::Rem => 4,
        CompoundOp::BitAnd => 5,
        CompoundOp::BitOr => 6,
        CompoundOp::BitXor => 7,
        CompoundOp::Shl => 8,
        CompoundOp::Shr => 9,
        CompoundOp::UShr => 10,
        CompoundOp::And => 11,
        CompoundOp::Or => 12,
    }
}

enum AstHashTask<'a> {
    Stmt(&'a Stmt),
    Expr(&'a Expr),
    AssignTarget(&'a AssignTarget),
    ArgOrElem(&'a ArgOrElem),
    ArrowBody(&'a ArrowBody),
    SwitchCase(&'a SwitchCase),
    PropKey(&'a PropKey),
    LetDecl(&'a str, Option<&'a Expr>),
}

fn run_ast_hash_stack(mut stack: Vec<AstHashTask<'_>>, hasher: &mut Hasher128) {
    while let Some(task) = stack.pop() {
        match task {
            AstHashTask::Stmt(stmt) => hash_stmt_node(stmt, hasher, &mut stack),
            AstHashTask::Expr(expr) => hash_expr_node(expr, hasher, &mut stack),
            AstHashTask::AssignTarget(target) => match target {
                AssignTarget::Ident(name) => {
                    hasher.write(&[0]);
                    hash_str_lp(hasher, name);
                }
                AssignTarget::Member { object, prop } => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, prop.as_str());
                    stack.push(AstHashTask::Expr(object));
                }
                AssignTarget::Index(obj, idx) => {
                    hasher.write(&[2]);
                    stack.push(AstHashTask::Expr(idx));
                    stack.push(AstHashTask::Expr(obj));
                }
            },
            AstHashTask::ArgOrElem(arg) => match arg {
                ArgOrElem::Value(e) => {
                    hasher.write(&[0]);
                    stack.push(AstHashTask::Expr(e));
                }
                ArgOrElem::Spread(e) => {
                    hasher.write(&[1]);
                    stack.push(AstHashTask::Expr(e));
                }
            },
            AstHashTask::ArrowBody(body) => match body {
                ArrowBody::Expr(e) => {
                    hasher.write(&[0]);
                    stack.push(AstHashTask::Expr(e));
                }
                ArrowBody::Block(stmts) => {
                    hasher.write(&[1]);
                    hasher.write(&(stmts.len() as u64).to_le_bytes());
                    for s in stmts.iter().rev() {
                        stack.push(AstHashTask::Stmt(s));
                    }
                }
            },
            AstHashTask::SwitchCase(case) => match case {
                SwitchCase::Cases { first, rest, body } => {
                    hasher.write(&[0]);
                    hasher.write(&(rest.len() as u64).to_le_bytes());
                    hasher.write(&(body.len() as u64).to_le_bytes());
                    for s in body.iter().rev() {
                        stack.push(AstHashTask::Stmt(s));
                    }
                    for r in rest.iter().rev() {
                        stack.push(AstHashTask::Expr(r));
                    }
                    stack.push(AstHashTask::Expr(first));
                }
                SwitchCase::Default { body } => {
                    hasher.write(&[1]);
                    hasher.write(&(body.len() as u64).to_le_bytes());
                    for s in body.iter().rev() {
                        stack.push(AstHashTask::Stmt(s));
                    }
                }
            },
            AstHashTask::PropKey(key) => match key {
                PropKey::Plain(name) => {
                    hasher.write(&[0]);
                    hash_str_lp(hasher, name.as_str());
                }
                PropKey::Proto => hasher.write(&[1]),
            },
            AstHashTask::LetDecl(name, init) => {
                hash_str_lp(hasher, name);
                match init {
                    Some(e) => {
                        hasher.write(&[1]);
                        stack.push(AstHashTask::Expr(e));
                    }
                    None => hasher.write(&[0]),
                }
            }
        }
    }
}

fn hash_stmt_node<'a>(stmt: &'a Stmt, hasher: &mut Hasher128, stack: &mut Vec<AstHashTask<'a>>) {
    match stmt {
        Stmt::ExprStmt(e) => {
            hasher.write(&[0]);
            stack.push(AstHashTask::Expr(e));
        }
        Stmt::Let(name, init) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, name);
            match init {
                Some(e) => {
                    hasher.write(&[1]);
                    stack.push(AstHashTask::Expr(e));
                }
                None => hasher.write(&[0]),
            }
        }
        Stmt::Lets(decls) => {
            hasher.write(&[2]);
            hasher.write(&(decls.len() as u64).to_le_bytes());
            for (name, init) in decls.iter().rev() {
                stack.push(AstHashTask::LetDecl(name.as_str(), init.as_ref()));
            }
        }
        Stmt::Const(name, init) => {
            hasher.write(&[3]);
            hash_str_lp(hasher, name);
            stack.push(AstHashTask::Expr(init));
        }
        Stmt::Return(opt) => {
            hasher.write(&[4]);
            match opt {
                Some(e) => {
                    hasher.write(&[1]);
                    stack.push(AstHashTask::Expr(e));
                }
                None => hasher.write(&[0]),
            }
        }
        Stmt::If(cond, then_b, else_b) => {
            hasher.write(&[5]);
            hasher.write(&(then_b.len() as u64).to_le_bytes());
            match else_b {
                Some(eb) => {
                    hasher.write(&[1]);
                    hasher.write(&(eb.len() as u64).to_le_bytes());
                    for s in eb.iter().rev() {
                        stack.push(AstHashTask::Stmt(s));
                    }
                }
                None => hasher.write(&[0]),
            }
            for s in then_b.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
            stack.push(AstHashTask::Expr(cond));
        }
        Stmt::Switch(disc, cases) => {
            hasher.write(&[6]);
            hasher.write(&(cases.len() as u64).to_le_bytes());
            for c in cases.iter().rev() {
                stack.push(AstHashTask::SwitchCase(c));
            }
            stack.push(AstHashTask::Expr(disc));
        }
        Stmt::Labeled(label, inner) => {
            hasher.write(&[7]);
            hash_str_lp(hasher, label);
            stack.push(AstHashTask::Stmt(inner));
        }
        Stmt::LoopForever(body) => {
            hasher.write(&[8]);
            hasher.write(&(body.len() as u64).to_le_bytes());
            for s in body.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
        }
        Stmt::While(cond, body) => {
            hasher.write(&[9]);
            hasher.write(&(body.len() as u64).to_le_bytes());
            for s in body.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
            stack.push(AstHashTask::Expr(cond));
        }
        Stmt::Continue(opt) => {
            hasher.write(&[10]);
            match opt {
                Some(l) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, l);
                }
                None => hasher.write(&[0]),
            }
        }
        Stmt::Break(opt) => {
            hasher.write(&[11]);
            match opt {
                Some(l) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, l);
                }
                None => hasher.write(&[0]),
            }
        }
        Stmt::Throw(e) => {
            hasher.write(&[12]);
            stack.push(AstHashTask::Expr(e));
        }
        Stmt::TryCatch {
            body,
            binding,
            handler,
        } => {
            hasher.write(&[13]);
            hash_str_lp(hasher, binding);
            hasher.write(&(body.len() as u64).to_le_bytes());
            hasher.write(&(handler.len() as u64).to_le_bytes());
            for s in handler.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
            for s in body.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
        }
        Stmt::FunctionDecl { name, params, body } => {
            hasher.write(&[14]);
            hash_str_lp(hasher, name);
            hasher.write(&(params.len() as u64).to_le_bytes());
            for p in params {
                hash_str_lp(hasher, p);
            }
            hasher.write(&(body.len() as u64).to_le_bytes());
            for s in body.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
        }
        Stmt::Import { specifiers, source } => {
            hasher.write(&[15]);
            hash_str_lp(hasher, source);
            match specifiers {
                ImportSpecifiers::Namespace(ns) => {
                    hasher.write(&[0]);
                    hash_str_lp(hasher, ns);
                }
                ImportSpecifiers::Named(pairs) => {
                    hasher.write(&[1]);
                    hasher.write(&(pairs.len() as u64).to_le_bytes());
                    for (exported, local) in pairs {
                        hash_str_lp(hasher, exported);
                        hash_str_lp(hasher, local);
                    }
                }
            }
        }
        Stmt::Block(body) => {
            hasher.write(&[16]);
            hasher.write(&(body.len() as u64).to_le_bytes());
            for s in body.iter().rev() {
                stack.push(AstHashTask::Stmt(s));
            }
        }
        Stmt::Comment(text) => {
            hasher.write(&[17]);
            hash_str_lp(hasher, text);
        }
        Stmt::Loc(loc) => {
            hasher.write(&[18]);
            hash_loc(hasher, loc);
        }
    }
}

fn hash_expr_node<'a>(expr: &'a Expr, hasher: &mut Hasher128, stack: &mut Vec<AstHashTask<'a>>) {
    match expr {
        Expr::Num(n) => {
            hasher.write(&[0]);
            hasher.write(&n.to_bits().to_le_bytes());
        }
        Expr::BigInt(digits) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, digits);
        }
        Expr::Str(s) => {
            hasher.write(&[2]);
            hash_str_lp(hasher, s);
        }
        Expr::Bool(b) => {
            hasher.write(&[3, u8::from(*b)]);
        }
        Expr::Undefined => hasher.write(&[4]),
        Expr::Null => hasher.write(&[5]),
        Expr::Ident(name) => {
            hasher.write(&[6]);
            hash_str_lp(hasher, name);
        }
        Expr::Member(obj, prop) => {
            hasher.write(&[7]);
            hash_str_lp(hasher, prop);
            stack.push(AstHashTask::Expr(obj));
        }
        Expr::Index(obj, idx) => {
            hasher.write(&[8]);
            stack.push(AstHashTask::Expr(idx));
            stack.push(AstHashTask::Expr(obj));
        }
        Expr::Call(callee, args) => {
            hasher.write(&[9]);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args.iter().rev() {
                stack.push(AstHashTask::ArgOrElem(a));
            }
            stack.push(AstHashTask::Expr(callee));
        }
        Expr::New(callee, args) => {
            hasher.write(&[10]);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args.iter().rev() {
                stack.push(AstHashTask::ArgOrElem(a));
            }
            stack.push(AstHashTask::Expr(callee));
        }
        Expr::Unary(op, inner) => {
            hasher.write(&[11, un_op_tag(*op)]);
            stack.push(AstHashTask::Expr(inner));
        }
        Expr::Binary(op, l, r) => {
            hasher.write(&[12, bin_op_tag(*op)]);
            stack.push(AstHashTask::Expr(r));
            stack.push(AstHashTask::Expr(l));
        }
        Expr::Assign(lhs, rhs) => {
            hasher.write(&[13]);
            stack.push(AstHashTask::Expr(rhs));
            stack.push(AstHashTask::AssignTarget(lhs));
        }
        Expr::CompoundAssign(op, lhs, rhs) => {
            hasher.write(&[14, compound_op_tag(*op)]);
            stack.push(AstHashTask::Expr(rhs));
            stack.push(AstHashTask::AssignTarget(lhs));
        }
        Expr::Cond(c, t, f) => {
            hasher.write(&[15]);
            stack.push(AstHashTask::Expr(f));
            stack.push(AstHashTask::Expr(t));
            stack.push(AstHashTask::Expr(c));
        }
        Expr::Object(entries) => {
            hasher.write(&[16]);
            hasher.write(&(entries.len() as u64).to_le_bytes());
            for (k, v) in entries.iter().rev() {
                stack.push(AstHashTask::Expr(v));
                stack.push(AstHashTask::PropKey(k));
            }
        }
        Expr::Array(elems) => {
            hasher.write(&[17]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            // Fast-path leading leaf array elements (e.g. huge numeric/string LUTs) inline
            // without allocating/pushing thousands of `AstHashTask` frames, preserving exact DFS
            // byte order with `run_ast_hash_stack`.
            let mut prefix_end = 0usize;
            for (idx, e) in elems.iter().enumerate() {
                match e {
                    ArgOrElem::Value(Expr::Num(n)) => {
                        let mut buf = [0u8; 10];
                        buf[2..10].copy_from_slice(&n.to_bits().to_le_bytes());
                        hasher.write(&buf);
                    }
                    ArgOrElem::Value(Expr::BigInt(digits)) => {
                        hasher.write(&[0, 1]);
                        hash_str_lp(hasher, digits);
                    }
                    ArgOrElem::Value(Expr::Str(s)) => {
                        hasher.write(&[0, 2]);
                        hash_str_lp(hasher, s);
                    }
                    ArgOrElem::Value(Expr::Bool(b)) => {
                        hasher.write(&[0, 3, u8::from(*b)]);
                    }
                    ArgOrElem::Value(Expr::Undefined) => hasher.write(&[0, 4]),
                    ArgOrElem::Value(Expr::Null) => hasher.write(&[0, 5]),
                    ArgOrElem::Value(Expr::Ident(name)) => {
                        hasher.write(&[0, 6]);
                        hash_str_lp(hasher, name);
                    }
                    _ => {
                        prefix_end = idx;
                        break;
                    }
                }
                prefix_end = idx + 1;
            }
            if prefix_end < elems.len() {
                for e in elems[prefix_end..].iter().rev() {
                    stack.push(AstHashTask::ArgOrElem(e));
                }
            }
        }
        Expr::Arrow(params, body) => {
            hasher.write(&[18]);
            hasher.write(&(params.len() as u64).to_le_bytes());
            for p in params {
                hash_str_lp(hasher, p);
            }
            stack.push(AstHashTask::ArrowBody(body));
        }
        Expr::Seq(items) => {
            hasher.write(&[19]);
            hasher.write(&(items.len() as u64).to_le_bytes());
            for e in items.iter().rev() {
                stack.push(AstHashTask::Expr(e));
            }
        }
        Expr::Raw(code) => {
            hasher.write(&[20]);
            hash_str_lp(hasher, code);
        }
    }
}

fn hash_loc(hasher: &mut Hasher128, loc: &jsast::Loc) {
    hash_str_lp(hasher, loc.file.as_ref());
    hasher.write(&loc.line.to_le_bytes());
    hasher.write(&loc.col.to_le_bytes());
}

/// Iteratively hashes a JavaScript AST [`Stmt`] into `hasher` (stack-safe on arbitrary nesting).
pub(crate) fn hash_stmt_canonical(stmt: &Stmt, hasher: &mut Hasher128) {
    let mut stack = Vec::with_capacity(64);
    stack.push(AstHashTask::Stmt(stmt));
    run_ast_hash_stack(stack, hasher);
}

/// Computes the standalone 128-bit canonical digest of a JavaScript AST [`Stmt`].
pub(crate) fn hash_stmt_to_digest(stmt: &Stmt) -> Hash128 {
    let mut hasher = Hasher128::new();
    hash_stmt_canonical(stmt, &mut hasher);
    hasher.finish()
}

/// Iteratively hashes a JavaScript AST [`Expr`] into `hasher` (stack-safe on arbitrary nesting).
pub(crate) fn hash_expr_canonical(expr: &Expr, hasher: &mut Hasher128) {
    let mut stack = Vec::with_capacity(64);
    stack.push(AstHashTask::Expr(expr));
    run_ast_hash_stack(stack, hasher);
}

// -------------------------------------------------------------------------------------------
// Narrow analysis & plan slice hashers
// -------------------------------------------------------------------------------------------

fn hash_vec_resize_effect(hasher: &mut Hasher128, effect: &VecResizeEffect) {
    match effect {
        VecResizeEffect::Unknown => hasher.write(&[0]),
        VecResizeEffect::Known(set) => {
            hasher.write(&[1]);
            hasher.write(&(set.len() as u64).to_le_bytes());
            for ty in set {
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
}

fn hash_fn_effect_summary(hasher: &mut Hasher128, summary: &FnEffectSummary) {
    hasher.write(&[u8::from(summary.may_call_external)]);
    hash_vec_resize_effect(hasher, &summary.vec_resize);
}

fn hash_field_effects_slice(
    hasher: &mut Hasher128,
    fe: &FieldEffects,
    func: &Func,
    interns: &Interns,
    peeled_tys: &[TypeId],
    referenced_fn_names: &[&str],
) {
    let has_slot_imm = !fe.slot_immutable_fields.is_empty();
    let has_val_imm = !fe.value_immutable_fields.is_empty();
    hasher.write(&[
        u8::from(fe.closed_world),
        u8::from(fe.has_custom_allocator),
        u8::from(has_slot_imm),
        u8::from(has_val_imm),
    ]);
    if fe.closed_world && (has_slot_imm || has_val_imm) {
        for &pty in peeled_tys {
            hasher.write(&[1]);
            hasher.write(&pty.0.to_le_bytes());
            if has_slot_imm {
                for &(_, field) in fe.slot_immutable_fields.range((pty, 0)..=(pty, u32::MAX)) {
                    hasher.write(&[1]);
                    hasher.write(&field.to_le_bytes());
                }
            }
            hasher.write(&[0]);
            if has_val_imm {
                for &(_, field) in fe.value_immutable_fields.range((pty, 0)..=(pty, u32::MAX)) {
                    hasher.write(&[1]);
                    hasher.write(&field.to_le_bytes());
                }
            }
            hasher.write(&[0]);
        }
    }
    hasher.write(&[0]);
    for block in &func.blocks {
        for op in block.all_ops() {
            // `FieldEffects::op_effect_summary` unconditionally returns `FnEffectSummary::empty()`
            // for every other `OpKind` variant; skip invoking it on non-effectful ops.
            if matches!(
                op.kind,
                OpKind::Call { .. }
                    | OpKind::Drop { .. }
                    | OpKind::SetField { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::CellStore { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
            ) {
                let summary = fe.op_effect_summary(func, &interns.types, Some(interns), op);
                hash_fn_effect_summary(hasher, &summary);
            }
        }
    }
    hasher.write(&(referenced_fn_names.len() as u64).to_le_bytes());
    if !fe.fn_effects.is_empty() {
        hasher.write(&[1]);
        for &sym in referenced_fn_names {
            match fe.fn_effects.get(sym) {
                Some(s) => {
                    hasher.write(&[1]);
                    hash_fn_effect_summary(hasher, s);
                }
                None => hasher.write(&[0]),
            }
        }
    } else {
        hasher.write(&[0]);
    }
}

fn hash_return_vec_len(hasher: &mut Hasher128, rvl: &ReturnVecLen) {
    match rvl {
        ReturnVecLen::Const(c) => {
            hasher.write(&[0]);
            hasher.write(&c.to_le_bytes());
        }
        ReturnVecLen::Param(p) => {
            hasher.write(&[1]);
            hasher.write(&(*p as u64).to_le_bytes());
        }
        ReturnVecLen::ParamSliceLen(p) => {
            hasher.write(&[2]);
            hasher.write(&(*p as u64).to_le_bytes());
        }
        ReturnVecLen::OneShlParam { shift_param, bits } => {
            hasher.write(&[3]);
            hasher.write(&(*shift_param as u64).to_le_bytes());
            hasher.write(&bits.to_le_bytes());
        }
        ReturnVecLen::CondBoolParam {
            cond_param,
            when_true,
            when_false,
        } => {
            hasher.write(&[4]);
            hasher.write(&(*cond_param as u64).to_le_bytes());
            hash_return_vec_len(hasher, when_true);
            hash_return_vec_len(hasher, when_false);
        }
    }
}

fn hash_arena_invariant(hasher: &mut Hasher128, inv: &ArenaInvariant) {
    hash_def_id(hasher, inv.elem_def);
    hasher.write(&(inv.fields.len() as u64).to_le_bytes());
    for (&field, &kind) in &inv.fields {
        hasher.write(&field.to_le_bytes());
        match kind {
            ArenaFieldKind::AlwaysValid => hasher.write(&[0]),
            ArenaFieldKind::ValidOrSentinel { sentinel } => {
                hasher.write(&[1]);
                hasher.write(&sentinel.to_le_bytes());
            }
            ArenaFieldKind::VecOfValidIndices => hasher.write(&[2]),
        }
    }
    hasher.write(&(inv.holder_fields.len() as u64).to_le_bytes());
    for &(def, field) in &inv.holder_fields {
        hash_def_id(hasher, def);
        hasher.write(&field.to_le_bytes());
    }
}

/// O(1) lookup indexes built once per Phase C batch from [`ProgramBoundsFacts`] so
/// `compute_prepare_opt_key_with_precomputed_fast` and `compute_fn_lower_key_with_scratch` avoid
/// repeated `BTreeMap` traversals across thousands of functions.
pub(crate) struct BoundsFastLookup<'a> {
    source: &'a ProgramBoundsFacts,
    param_arena_indices: LookupMap<ItemId, &'a [ParamArenaIndex]>,
    param_slice_eq_len: LookupMap<ItemId, &'a [ParamSliceEqLen]>,
    return_vec_len: LookupMap<ItemId, &'a ReturnVecLen>,
    return_vec_elem_bound: LookupMap<ItemId, ReturnVecElemBound>,
    return_arena_index: LookupMap<ItemId, ReturnArenaIndex>,
    arenas: LookupMap<DefinitionId, &'a ArenaInvariant>,
    monotone_len_vecs: LookupSet<DefinitionId>,
    static_array_bounds: LookupMap<DefinitionId, (u128, u128)>,
    static_array_small_elems: LookupMap<DefinitionId, &'a [u128]>,
    static_array_lens: LookupMap<DefinitionId, u128>,
}

pub(crate) fn build_bounds_fast_lookup(facts: &ProgramBoundsFacts) -> BoundsFastLookup<'_> {
    let mut param_arena_indices = LookupMap::with_capacity(facts.param_arena_indices.len());
    for (&k, v) in &facts.param_arena_indices {
        param_arena_indices.insert(k, v.as_slice());
    }
    let mut param_slice_eq_len = LookupMap::with_capacity(facts.param_slice_eq_len.len());
    for (&k, v) in &facts.param_slice_eq_len {
        param_slice_eq_len.insert(k, v.as_slice());
    }
    let mut return_vec_len = LookupMap::with_capacity(facts.return_vec_len.len());
    for (&k, v) in &facts.return_vec_len {
        return_vec_len.insert(k, v);
    }
    let mut return_vec_elem_bound = LookupMap::with_capacity(facts.return_vec_elem_bound.len());
    for (&k, &v) in &facts.return_vec_elem_bound {
        return_vec_elem_bound.insert(k, v);
    }
    let mut return_arena_index = LookupMap::with_capacity(facts.return_arena_index.len());
    for (&k, &v) in &facts.return_arena_index {
        return_arena_index.insert(k, v);
    }
    let mut arenas = LookupMap::with_capacity(facts.arenas.len());
    for (&k, v) in &facts.arenas {
        arenas.insert(k, v);
    }
    let mut monotone_len_vecs = LookupSet::with_capacity(facts.monotone_len_vecs.len());
    for &k in &facts.monotone_len_vecs {
        monotone_len_vecs.insert(k);
    }
    let mut static_array_bounds = LookupMap::with_capacity(facts.static_array_bounds.len());
    for (&k, &v) in &facts.static_array_bounds {
        static_array_bounds.insert(k, v);
    }
    let mut static_array_small_elems =
        LookupMap::with_capacity(facts.static_array_small_elems.len());
    for (&k, v) in &facts.static_array_small_elems {
        static_array_small_elems.insert(k, v.as_slice());
    }
    let mut static_array_lens = LookupMap::with_capacity(facts.static_array_lens.len());
    for (&k, &v) in &facts.static_array_lens {
        static_array_lens.insert(k, v);
    }
    BoundsFastLookup {
        source: facts,
        param_arena_indices,
        param_slice_eq_len,
        return_vec_len,
        return_vec_elem_bound,
        return_arena_index,
        arenas,
        monotone_len_vecs,
        static_array_bounds,
        static_array_small_elems,
        static_array_lens,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounds slice hasher threading optional O(1) lookup tables and reusable arena-def scratch"
)]
fn hash_bounds_facts_slice(
    hasher: &mut Hasher128,
    facts: Option<&ProgramBoundsFacts>,
    bounds_fast: Option<&BoundsFastLookup<'_>>,
    func_item: ItemId,
    adt_defs: &[DefinitionId],
    direct_callees: &[ItemId],
    static_defs: &[DefinitionId],
    extra_arena_defs: &mut Vec<DefinitionId>,
) {
    let Some(af) = facts else {
        hasher.write(&[0]);
        return;
    };
    let fast = bounds_fast.filter(|b| std::ptr::eq(b.source, af));
    hasher.write(&[1]);
    extra_arena_defs.clear();

    let param_arenas = match fast {
        Some(b) => b.param_arena_indices.get(&func_item).copied(),
        None => af.param_arena_indices.get(&func_item).map(Vec::as_slice),
    };
    match param_arenas {
        Some(list) => {
            hasher.write(&[1]);
            hasher.write(&(list.len() as u64).to_le_bytes());
            for &ParamArenaIndex {
                idx_param,
                arena_param,
                holder_field,
                elem_def,
                sentinel,
            } in list
            {
                hasher.write(&(idx_param as u64).to_le_bytes());
                hasher.write(&(arena_param as u64).to_le_bytes());
                hash_opt_u32(hasher, holder_field);
                hash_def_id(hasher, elem_def);
                extra_arena_defs.push(elem_def);
                match sentinel {
                    Some(s) => {
                        hasher.write(&[1]);
                        hasher.write(&s.to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
            }
        }
        None => hasher.write(&[0]),
    }

    let slice_eq = match fast {
        Some(b) => b.param_slice_eq_len.get(&func_item).copied(),
        None => af.param_slice_eq_len.get(&func_item).map(Vec::as_slice),
    };
    match slice_eq {
        Some(list) => {
            hasher.write(&[1]);
            hasher.write(&(list.len() as u64).to_le_bytes());
            for &ParamSliceEqLen { param_a, param_b } in list {
                hasher.write(&(param_a as u64).to_le_bytes());
                hasher.write(&(param_b as u64).to_le_bytes());
            }
        }
        None => hasher.write(&[0]),
    }

    let has_ret_vec_len = !af.return_vec_len.is_empty();
    let has_ret_elem_bound = !af.return_vec_elem_bound.is_empty();
    let has_ret_arena = !af.return_arena_index.is_empty();
    hasher.write(&[
        u8::from(has_ret_vec_len),
        u8::from(has_ret_elem_bound),
        u8::from(has_ret_arena),
    ]);
    if has_ret_vec_len || has_ret_elem_bound || has_ret_arena {
        for &callee in direct_callees {
            if has_ret_vec_len {
                let rvl = match fast {
                    Some(b) => b.return_vec_len.get(&callee).copied(),
                    None => af.return_vec_len.get(&callee),
                };
                match rvl {
                    Some(rvl) => {
                        hasher.write(&[1]);
                        hash_return_vec_len(hasher, rvl);
                    }
                    None => hasher.write(&[0]),
                }
            }
            if has_ret_elem_bound {
                let reb = match fast {
                    Some(b) => b.return_vec_elem_bound.get(&callee),
                    None => af.return_vec_elem_bound.get(&callee),
                };
                match reb {
                    Some(&ReturnVecElemBound::LtParamSliceLen { slice_param }) => {
                        hasher.write(&[1]);
                        hasher.write(&(slice_param as u64).to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
            }
            if has_ret_arena {
                let rai = match fast {
                    Some(b) => b.return_arena_index.get(&callee),
                    None => af.return_arena_index.get(&callee),
                };
                match rai {
                    Some(&ReturnArenaIndex {
                        arena_param,
                        holder_field,
                        elem_def,
                        sentinel,
                    }) => {
                        hasher.write(&[1]);
                        hasher.write(&(arena_param as u64).to_le_bytes());
                        hash_opt_u32(hasher, holder_field);
                        hash_def_id(hasher, elem_def);
                        extra_arena_defs.push(elem_def);
                        match sentinel {
                            Some(s) => {
                                hasher.write(&[1]);
                                hasher.write(&s.to_le_bytes());
                            }
                            None => hasher.write(&[0]),
                        }
                    }
                    None => hasher.write(&[0]),
                }
            }
        }
    }

    let has_arenas = !af.arenas.is_empty();
    let has_mono = !af.monotone_len_vecs.is_empty();
    hasher.write(&[u8::from(has_arenas), u8::from(has_mono)]);
    if has_arenas || has_mono {
        let hash_one_arena_def = |hasher: &mut Hasher128, def: &DefinitionId| {
            if has_arenas {
                let inv = match fast {
                    Some(b) => b.arenas.get(def).copied(),
                    None => af.arenas.get(def),
                };
                match inv {
                    Some(inv) => {
                        hasher.write(&[1]);
                        hash_arena_invariant(hasher, inv);
                    }
                    None => hasher.write(&[0]),
                }
            }
            if has_mono {
                let is_mono = match fast {
                    Some(b) => b.monotone_len_vecs.contains(def),
                    None => af.monotone_len_vecs.contains(def),
                };
                hasher.write(&[u8::from(is_mono)]);
            }
        };
        if extra_arena_defs.is_empty() {
            for def in adt_defs {
                hash_one_arena_def(hasher, def);
            }
        } else {
            extra_arena_defs.extend_from_slice(adt_defs);
            extra_arena_defs.sort_unstable();
            extra_arena_defs.dedup();
            for def in extra_arena_defs.iter() {
                hash_one_arena_def(hasher, def);
            }
        }
    }

    let has_stat_bounds = !af.static_array_bounds.is_empty();
    let has_stat_small = !af.static_array_small_elems.is_empty();
    let has_stat_lens = !af.static_array_lens.is_empty();
    hasher.write(&[
        u8::from(has_stat_bounds),
        u8::from(has_stat_small),
        u8::from(has_stat_lens),
    ]);
    if has_stat_bounds || has_stat_small || has_stat_lens {
        for def in static_defs {
            if has_stat_bounds {
                let sb = match fast {
                    Some(b) => b.static_array_bounds.get(def),
                    None => af.static_array_bounds.get(def),
                };
                match sb {
                    Some(&(lo, hi)) => {
                        hasher.write(&[1]);
                        hasher.write(&lo.to_le_bytes());
                        hasher.write(&hi.to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
            }
            if has_stat_small {
                let ss = match fast {
                    Some(b) => b.static_array_small_elems.get(def).copied(),
                    None => af.static_array_small_elems.get(def).map(Vec::as_slice),
                };
                match ss {
                    Some(elems) => {
                        hasher.write(&[1]);
                        hasher.write(&(elems.len() as u64).to_le_bytes());
                        for &el in elems {
                            hasher.write(&el.to_le_bytes());
                        }
                    }
                    None => hasher.write(&[0]),
                }
            }
            if has_stat_lens {
                let sl = match fast {
                    Some(b) => b.static_array_lens.get(def),
                    None => af.static_array_lens.get(def),
                };
                match sl {
                    Some(&len) => {
                        hasher.write(&[1]);
                        hasher.write(&len.to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
            }
        }
    }
}

/// O(1) `&str -> Summary` index built once per Phase C batch from [`EffectsSummaries`]
/// so `compute_prepare_opt_key_with_precomputed_fast` avoids `BTreeMap<JsName>` lookups and
/// `JsName` allocations for every referenced callee.
pub(super) type EffectsFastLookup<'a> = LookupMap<&'a str, crate::analysis::effects::Summary>;

pub(super) fn build_effects_fast_lookup(effects: &EffectsSummaries) -> EffectsFastLookup<'_> {
    let mut map = LookupMap::with_capacity(effects.len());
    for (name, state) in effects.iter() {
        if let Some(summary) = state.usable() {
            map.insert(name.as_str(), *summary);
        }
    }
    map
}

fn hash_effects_slice<'a>(
    hasher: &mut Hasher128,
    effects: Option<&EffectsSummaries>,
    effects_fast: Option<&EffectsFastLookup<'_>>,
    referenced_fn_names: impl IntoIterator<Item = &'a str>,
) {
    let Some(effects) = effects else {
        hasher.write(&[0]);
        return;
    };
    if effects.len() == 0 {
        hasher.write(&[2]);
        return;
    }
    hasher.write(&[1]);
    for sym in referenced_fn_names {
        let usable = match effects_fast {
            Some(fast) => fast.get(sym),
            None => effects.usable(&JsName::new(sym.to_owned())),
        };
        match usable {
            None => hasher.write(&[0]),
            Some(u) => {
                let p_tag = match u.purity {
                    EffectsPurity::Const => 0u8,
                    EffectsPurity::Read => 1u8,
                    EffectsPurity::Effect => 2u8,
                };
                hasher.write(&[1, p_tag, u8::from(u.may_unwind), u8::from(u.may_abort)]);
            }
        }
    }
}

fn hash_closure_node(hasher: &mut Hasher128, node: &ClosureNode) {
    match node {
        ClosureNode::Zst { ty } => {
            hasher.write(&[0]);
            hasher.write(&ty.0.to_le_bytes());
        }
        ClosureNode::Value { ty } => {
            hasher.write(&[1]);
            hasher.write(&ty.0.to_le_bytes());
        }
        ClosureNode::ScalarRef { ref_ty, pointee_ty } => {
            hasher.write(&[2]);
            hasher.write(&ref_ty.0.to_le_bytes());
            hasher.write(&pointee_ty.0.to_le_bytes());
        }
        ClosureNode::Closure { ty, by_ref, upvars } => {
            hasher.write(&[3]);
            hasher.write(&ty.0.to_le_bytes());
            match by_ref {
                Some((rty, m)) => {
                    hasher.write(&[1, u8::from(*m)]);
                    hasher.write(&rty.0.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for u in upvars {
                hash_closure_node(hasher, u);
            }
        }
    }
}

fn hash_product_node(hasher: &mut Hasher128, node: &ProductNode) {
    match node {
        ProductNode::Zst { ty } => {
            hasher.write(&[0]);
            hasher.write(&ty.0.to_le_bytes());
        }
        ProductNode::Leaf { ty, components } => {
            hasher.write(&[1]);
            hasher.write(&ty.0.to_le_bytes());
            hasher.write(&(components.len() as u64).to_le_bytes());
            for c in components {
                let tag = match c {
                    LaneComponent::Value => 0u8,
                    LaneComponent::Buffer => 1u8,
                    LaneComponent::Offset => 2u8,
                    LaneComponent::Length => 3u8,
                };
                hasher.write(&[tag]);
            }
        }
        ProductNode::Product { ty, fields } => {
            hasher.write(&[2]);
            hasher.write(&ty.0.to_le_bytes());
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_product_node(hasher, f);
            }
        }
    }
}

fn hash_tagged_shape(hasher: &mut Hasher128, shape: &TaggedShape) {
    hasher.write(&shape.ty.0.to_le_bytes());
    hasher.write(&shape.payload_lanes.to_le_bytes());
    hasher.write(&(shape.lanes.len() as u64).to_le_bytes());
    for TaggedLane {
        variant,
        field,
        present_variants,
        node,
        may_hold_object,
        slot_offset,
    } in &shape.lanes
    {
        hasher.write(&variant.to_le_bytes());
        hasher.write(&field.to_le_bytes());
        hasher.write(&slot_offset.to_le_bytes());
        hasher.write(&(present_variants.len() as u64).to_le_bytes());
        for &v in present_variants {
            hasher.write(&v.to_le_bytes());
        }
        hasher.write(&(may_hold_object.len() as u64).to_le_bytes());
        for &b in may_hold_object {
            hasher.write(&[u8::from(b)]);
        }
        hash_product_node(hasher, node);
    }
    hasher.write(&(shape.fields.len() as u64).to_le_bytes());
    for &(v, f) in &shape.fields {
        hasher.write(&v.to_le_bytes());
        hasher.write(&f.to_le_bytes());
    }
}

fn hash_recursive_shape(hasher: &mut Hasher128, shape: &RecursiveShape) {
    hasher.write(&shape.ty.0.to_le_bytes());
    hash_product_node(hasher, &shape.root);
    hasher.write(&(shape.fields.len() as u64).to_le_bytes());
    for &f in &shape.fields {
        hasher.write(&f.to_le_bytes());
    }
}

fn hash_niche_payload_shape(hasher: &mut Hasher128, payload: &NichePayloadShape) {
    match payload {
        NichePayloadShape::Product(node) => {
            hasher.write(&[0]);
            hash_product_node(hasher, node);
        }
        NichePayloadShape::Tagged(tagged) => {
            hasher.write(&[1]);
            hash_tagged_shape(hasher, tagged);
        }
    }
}

fn hash_flat_param(hasher: &mut Hasher128, p: &FlatParam) {
    hasher.write(&p.ty.0.to_le_bytes());
    match &p.kind {
        FlatParamKind::Aggregate {
            field_tys,
            passed,
            access,
        } => {
            hasher.write(&[0]);
            hasher.write(&(field_tys.len() as u64).to_le_bytes());
            for ty in field_tys {
                hasher.write(&ty.0.to_le_bytes());
            }
            hasher.write(&(passed.len() as u64).to_le_bytes());
            for &idx in passed {
                hasher.write(&idx.to_le_bytes());
            }
            match *access {
                ParamAccess::ByValue => hasher.write(&[0]),
                ParamAccess::SharedRef => hasher.write(&[1]),
                ParamAccess::MutRef { written_mask } => {
                    hasher.write(&[2]);
                    hasher.write(&written_mask.to_le_bytes());
                }
            }
        }
        FlatParamKind::ClosureFlat {
            node,
            lanes,
            i64_pair_lanes,
        } => {
            hasher.write(&[1]);
            hash_closure_node(hasher, node);
            hasher.write(&(lanes.len() as u64).to_le_bytes());
            for ty in lanes {
                hasher.write(&ty.0.to_le_bytes());
            }
            hasher.write(&i64_pair_lanes.to_le_bytes());
        }
        FlatParamKind::ScalarRef { access } => {
            let tag = match access {
                ScalarRefAccess::Shared => 0u8,
                ScalarRefAccess::MutReadOnly => 1u8,
                ScalarRefAccess::MutWritten => 2u8,
            };
            hasher.write(&[2, tag]);
        }
        FlatParamKind::DirectRef { mutable } => {
            hasher.write(&[3, u8::from(*mutable)]);
        }
        FlatParamKind::OptDirectRef(OptDirectRefShape {
            opt_owned_ty,
            pointee_ty,
            ref_ty,
            discr_ty,
            discr_width,
            none_variant,
            some_variant,
            none_discr,
            some_field,
            owned_none_variant,
            owned_some_variant,
            owned_some_field,
        }) => {
            hasher.write(&[10]);
            hasher.write(&opt_owned_ty.0.to_le_bytes());
            hasher.write(&pointee_ty.0.to_le_bytes());
            hasher.write(&ref_ty.0.to_le_bytes());
            hasher.write(&discr_ty.0.to_le_bytes());
            hash_int_width(hasher, *discr_width);
            hasher.write(&none_variant.to_le_bytes());
            hasher.write(&some_variant.to_le_bytes());
            hasher.write(&none_discr.to_le_bytes());
            hasher.write(&some_field.to_le_bytes());
            hasher.write(&owned_none_variant.to_le_bytes());
            hasher.write(&owned_some_variant.to_le_bytes());
            hasher.write(&owned_some_field.to_le_bytes());
        }
        FlatParamKind::MutEnum {
            field_tys,
            passed,
            written,
        } => {
            hasher.write(&[4, u8::from(*written)]);
            hasher.write(&(field_tys.len() as u64).to_le_bytes());
            for ty in field_tys {
                hasher.write(&ty.0.to_le_bytes());
            }
            hasher.write(&(passed.len() as u64).to_le_bytes());
            for &idx in passed {
                hasher.write(&idx.to_le_bytes());
            }
        }
        FlatParamKind::Slice {
            field_tys,
            zero_offset,
        } => {
            hasher.write(&[5, u8::from(*zero_offset)]);
            hasher.write(&(field_tys.len() as u64).to_le_bytes());
            for ty in field_tys {
                hasher.write(&ty.0.to_le_bytes());
            }
        }
        FlatParamKind::ByteStr { mode, usize_ty } => {
            let tag = match mode {
                ByteStrParam::Full => 0u8,
                ByteStrParam::Sub => 1u8,
            };
            hasher.write(&[6, tag]);
            hasher.write(&usize_ty.0.to_le_bytes());
        }
        FlatParamKind::I64Pair => hasher.write(&[7]),
        FlatParamKind::Tagged(shape) => {
            hasher.write(&[8]);
            hash_tagged_shape(hasher, shape);
        }
        FlatParamKind::Recursive(shape) => {
            hasher.write(&[9]);
            hash_recursive_shape(hasher, shape);
        }
    }
}

fn hash_flat_result(hasher: &mut Hasher128, r: &FlatResult) {
    hasher.write(&r.ty.0.to_le_bytes());
    match &r.kind {
        FlatResultKind::Aggregate { field_tys, passed } => {
            hasher.write(&[0]);
            hasher.write(&(field_tys.len() as u64).to_le_bytes());
            for ty in field_tys {
                hasher.write(&ty.0.to_le_bytes());
            }
            hasher.write(&passed.first.to_le_bytes());
            hasher.write(&(passed.rest.len() as u64).to_le_bytes());
            for &idx in &passed.rest {
                hasher.write(&idx.to_le_bytes());
            }
        }
        FlatResultKind::I64Pair => hasher.write(&[1]),
        FlatResultKind::Tagged(shape) => {
            hasher.write(&[2]);
            hash_tagged_shape(hasher, shape);
        }
        FlatResultKind::Recursive(shape) => {
            hasher.write(&[3]);
            hash_recursive_shape(hasher, shape);
        }
        FlatResultKind::Sentinel(s) => {
            hasher.write(&[4]);
            hasher.write(&s.ty.0.to_le_bytes());
            hasher.write(&s.ok_variant.to_le_bytes());
            match &s.ok_payload {
                SentinelOkPayload::Zst => hasher.write(&[0]),
                SentinelOkPayload::Single { field, ty } => {
                    hasher.write(&[1]);
                    hasher.write(&field.to_le_bytes());
                    hasher.write(&ty.0.to_le_bytes());
                }
                SentinelOkPayload::Multi { field, payload } => {
                    hasher.write(&[2]);
                    hasher.write(&field.to_le_bytes());
                    hash_niche_payload_shape(hasher, payload);
                }
            }
            hasher.write(&s.err_variant.to_le_bytes());
            match s.err_field {
                Some((f, ty)) => {
                    hasher.write(&[1]);
                    hasher.write(&f.to_le_bytes());
                    hasher.write(&ty.0.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
        }
        FlatResultKind::NicheProduct(np) => {
            hasher.write(&[5]);
            hasher.write(&np.ty.0.to_le_bytes());
            hasher.write(&np.none_variant.to_le_bytes());
            hasher.write(&np.some_variant.to_le_bytes());
            hasher.write(&np.some_field.to_le_bytes());
            hash_niche_payload_shape(hasher, &np.payload);
        }
        FlatResultKind::Slice { zero_offset } => {
            hasher.write(&[6, u8::from(*zero_offset)]);
        }
        FlatResultKind::ByValueRef { pointee } => {
            hasher.write(&[7]);
            hasher.write(&pointee.0.to_le_bytes());
        }
        FlatResultKind::ByValueOptRef(bv) => {
            hasher.write(&[8]);
            hasher.write(&bv.ty.0.to_le_bytes());
            hasher.write(&bv.none_variant.to_le_bytes());
            hasher.write(&bv.some_variant.to_le_bytes());
            hasher.write(&bv.some_field.to_le_bytes());
            hasher.write(&bv.ref_ty.0.to_le_bytes());
            hasher.write(&bv.pointee.0.to_le_bytes());
        }
    }
}

fn hash_flat_sig(hasher: &mut Hasher128, sig: &FlatSig) {
    hasher.write(&(sig.params.len() as u64).to_le_bytes());
    for p in &sig.params {
        match p {
            Some(fp) => {
                hasher.write(&[1]);
                hash_flat_param(hasher, fp);
            }
            None => hasher.write(&[0]),
        }
    }
    match &sig.result {
        Some(res) => {
            hasher.write(&[1]);
            hash_flat_result(hasher, res);
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&sig.spill.to_le_bytes());
    hasher.write(&[u8::from(sig.returns_out_field)]);
}

fn hash_abi_plan_slice(
    hasher: &mut Hasher128,
    plan: &AbiPlan,
    name: &JsName,
    func_item: ItemId,
    direct_callees: &[ItemId],
    retargets: &CallRetargets,
) {
    hasher.write(&[u8::from(plan.touches(name))]);
    match plan.clones().get(name) {
        Some(src) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, src.as_str());
        }
        None => hasher.write(&[0]),
    }
    let spills = plan.spill_names();
    hasher.write(&(spills.len() as u64).to_le_bytes());
    for s in spills {
        hash_str_lp(hasher, s.as_str());
    }
    match plan.sentinel_err_name() {
        Some(se) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, se.as_str());
        }
        None => hasher.write(&[0]),
    }
    match plan.target_signature(name, func_item) {
        Some(sig) => {
            hasher.write(&[1]);
            hash_flat_sig(hasher, sig);
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&(retargets.len() as u64).to_le_bytes());
    for (&item_id, target_name) in retargets {
        hash_item_id(hasher, item_id);
        hash_str_lp(hasher, target_name.as_str());
        match plan.call_signature(item_id) {
            Some(sig) => {
                hasher.write(&[1]);
                hash_flat_sig(hasher, sig);
            }
            None => hasher.write(&[0]),
        }
    }
    for &callee_id in direct_callees {
        match plan.call_signature(callee_id) {
            Some(sig) => {
                hasher.write(&[1]);
                hash_flat_sig(hasher, sig);
            }
            None => hasher.write(&[0]),
        }
    }
}

fn hash_rc_cell_inline_op(hasher: &mut Hasher128, op: &RcCellInlineOp) {
    hash_std(hasher, &op.op);
    hasher.write(&[
        u8::from(op.payload_indirect),
        u8::from(op.payload_zst),
        u8::from(op.rc_direct),
        u8::from(op.guard_direct),
    ]);
    match &op.rc_payload {
        None => hasher.write(&[0]),
        Some(RcPayloadKind::Sized { indirect, zst }) => {
            hasher.write(&[1, u8::from(*indirect), u8::from(*zst)]);
        }
        Some(RcPayloadKind::Slice {
            elem_ty,
            elem_zst,
            elem_align,
            elem_indirect,
            elem_ta,
            elem_utf16_str,
        }) => {
            hasher.write(&[
                2,
                u8::from(*elem_zst),
                u8::from(*elem_indirect),
                u8::from(*elem_utf16_str),
            ]);
            hasher.write(&elem_ty.0.to_le_bytes());
            hasher.write(&elem_align.to_le_bytes());
            match elem_ta {
                Some(ta) => hasher.write(&[1, ta.raw_tag()]),
                None => hasher.write(&[0]),
            }
        }
        Some(RcPayloadKind::Str) => hasher.write(&[3]),
        Some(RcPayloadKind::Counted {
            indirect,
            zst,
            intrusive,
            detail,
        }) => {
            hasher.write(&[4, u8::from(*indirect), u8::from(*zst), u8::from(*intrusive)]);
            hash_rc_counted_detail(hasher, detail);
        }
    }
    match op.lock_ok_repr {
        None => hasher.write(&[0]),
        Some(LockOkRepr::Bare) => hasher.write(&[1]),
        Some(LockOkRepr::NullNone) => hasher.write(&[2]),
        Some(LockOkRepr::IntTagZero) => hasher.write(&[3]),
        Some(LockOkRepr::IntTagEmptyObj) => hasher.write(&[4]),
        Some(LockOkRepr::IntTagField0 { key_is_underscore }) => {
            hasher.write(&[5, u8::from(key_is_underscore)]);
        }
        Some(LockOkRepr::TagOkStr) => hasher.write(&[6]),
        Some(LockOkRepr::TagOkEmptyObj) => hasher.write(&[7]),
        Some(LockOkRepr::TagOkField0 { key_is_underscore }) => {
            hasher.write(&[8, u8::from(key_is_underscore)]);
        }
    }
}

fn hash_rc_counted_detail(hasher: &mut Hasher128, detail: &RcCountedDetail) {
    match detail {
        RcCountedDetail::Basic => hasher.write(&[0]),
        RcCountedDetail::Drop { elem_drop_glue } => {
            hasher.write(&[1]);
            match elem_drop_glue {
                Some(n) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, n.as_str());
                }
                None => hasher.write(&[0]),
            }
        }
        RcCountedDetail::GetMut { option_repr } => {
            hasher.write(&[2]);
            match option_repr {
                RcOptionRepr::NullNiche => hasher.write(&[0]),
                RcOptionRepr::SentinelNiche { sentinel } => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, sentinel);
                }
                RcOptionRepr::IntTag {
                    none_tag,
                    some_tag,
                    key_is_underscore,
                } => {
                    hasher.write(&[2, u8::from(*key_is_underscore)]);
                    hasher.write(&none_tag.to_le_bytes());
                    hasher.write(&some_tag.to_le_bytes());
                }
                RcOptionRepr::Tag { key_is_underscore } => {
                    hasher.write(&[3, u8::from(*key_is_underscore)]);
                }
            }
        }
        RcCountedDetail::MakeMut {
            clone_mode,
            elem_drop_glue,
        } => {
            hasher.write(&[3]);
            match clone_mode {
                RcMakeMutClone::CopyScalar => hasher.write(&[0]),
                RcMakeMutClone::Call(n) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, n.as_str());
                }
            }
            match elem_drop_glue {
                Some(n) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, n.as_str());
                }
                None => hasher.write(&[0]),
            }
        }
        RcCountedDetail::TryUnwrap { result_repr } => {
            hasher.write(&[4]);
            match result_repr {
                RcResultRepr::NullNicheOkNone => hasher.write(&[0]),
                RcResultRepr::SentinelNicheOkNone { sentinel } => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, sentinel);
                }
                RcResultRepr::ErrBox { ctor } => {
                    hasher.write(&[2]);
                    hash_str_lp(hasher, ctor);
                }
                RcResultRepr::IntTag {
                    ok_zst,
                    ok_key_is_underscore,
                    err_key_is_underscore,
                } => {
                    hasher.write(&[
                        3,
                        u8::from(*ok_zst),
                        u8::from(*ok_key_is_underscore),
                        u8::from(*err_key_is_underscore),
                    ]);
                }
                RcResultRepr::Tag {
                    ok_zst,
                    ok_key_is_underscore,
                    err_key_is_underscore,
                } => {
                    hasher.write(&[
                        4,
                        u8::from(*ok_zst),
                        u8::from(*ok_key_is_underscore),
                        u8::from(*err_key_is_underscore),
                    ]);
                }
            }
        }
    }
}

fn hash_packed_tuple_spec(hasher: &mut Hasher128, spec: PackedTupleSpec) {
    hasher.write(&[
        spec.a.bits,
        u8::from(spec.a.is_bool()),
        u8::from(spec.a.is_signed()),
        spec.b.bits,
        u8::from(spec.b.is_bool()),
        u8::from(spec.b.is_signed()),
    ]);
}

fn hash_map_inline_op(hasher: &mut Hasher128, op: &MapInlineOp) {
    match op {
        MapInlineOp::Entry(MapEntryMeta {
            map_ty,
            occ_variant,
            vac_variant,
            key_is_indirect,
            val_layout,
            preserve_key,
            key_encoding,
            tier1,
            adaptive_str,
        }) => {
            hasher.write(&[
                0,
                u8::from(*key_is_indirect),
                u8::from(*preserve_key),
                u8::from(*adaptive_str),
            ]);
            hasher.write(&map_ty.0.to_le_bytes());
            hasher.write(&occ_variant.to_le_bytes());
            hasher.write(&vac_variant.to_le_bytes());
            match val_layout {
                EntryValLayout::Zst { align } => {
                    hasher.write(&[0]);
                    hasher.write(&align.to_le_bytes());
                }
                EntryValLayout::Direct => hasher.write(&[1]),
                EntryValLayout::Indirect => hasher.write(&[2]),
                EntryValLayout::UnboxedDirect => hasher.write(&[3]),
            }
            match *key_encoding {
                EntryKeyEncoding::Direct { is_bool } => hasher.write(&[0, u8::from(is_bool)]),
                EntryKeyEncoding::PackedTuple(spec) => {
                    hasher.write(&[1]);
                    hash_packed_tuple_spec(hasher, spec);
                }
                EntryKeyEncoding::NativeString => hasher.write(&[2]),
                EntryKeyEncoding::NativeVecU16 => hasher.write(&[3]),
                EntryKeyEncoding::NativeUtf16StrVec => hasher.write(&[4]),
                EntryKeyEncoding::NativeVecU8 => hasher.write(&[5]),
                EntryKeyEncoding::U16SliceRef => hasher.write(&[6]),
                EntryKeyEncoding::U8SliceRef => hasher.write(&[7]),
                EntryKeyEncoding::ObjIdUnwrapSlot => hasher.write(&[8]),
            }
            match tier1 {
                Some(t1) => {
                    hasher.write(&[1]);
                    hash_std(hasher, t1);
                }
                None => hasher.write(&[0]),
            }
        }
        MapInlineOp::EntryAux { map_ty, op } => {
            hasher.write(&[1]);
            hasher.write(&map_ty.0.to_le_bytes());
            match op {
                HashAuxOp::OccupiedKey => hasher.write(&[0]),
                HashAuxOp::OccupiedGet => hasher.write(&[1]),
                HashAuxOp::OccupiedGetMut => hasher.write(&[2]),
                HashAuxOp::OccupiedIntoMut => hasher.write(&[3]),
                HashAuxOp::OccupiedInsert => hasher.write(&[4]),
                HashAuxOp::OccupiedRemove => hasher.write(&[5]),
                HashAuxOp::OccupiedRemoveEntry => hasher.write(&[6]),
                HashAuxOp::VacantKey => hasher.write(&[7]),
                HashAuxOp::VacantIntoKey => hasher.write(&[8]),
                HashAuxOp::VacantInsert => hasher.write(&[9]),
                HashAuxOp::VacantInsertEntry => hasher.write(&[10]),
                HashAuxOp::VacantDrop => hasher.write(&[11]),
                HashAuxOp::IterNext(f) => hasher.write(&[12, *f as u8]),
                HashAuxOp::IterSizeHint(f) => hasher.write(&[13, *f as u8]),
                HashAuxOp::IterLen(f) => hasher.write(&[14, *f as u8]),
                HashAuxOp::IterClone(f) => hasher.write(&[15, *f as u8]),
                HashAuxOp::IterDefault(f) => hasher.write(&[16, *f as u8]),
                HashAuxOp::IterDrop(f) => hasher.write(&[17, *f as u8]),
            }
        }
        MapInlineOp::Tier1IterNext(Tier1IterNextMeta {
            map_ty,
            family,
            layout,
        }) => {
            hasher.write(&[2, *family as u8]);
            hasher.write(&map_ty.0.to_le_bytes());
            hash_std(hasher, layout);
        }
        MapInlineOp::PureTransparentClone { outer_ty, inner_ty } => {
            hasher.write(&[3]);
            hasher.write(&outer_ty.0.to_le_bytes());
            hasher.write(&inner_ty.0.to_le_bytes());
        }
    }
}

fn hash_component_summary(hasher: &mut Hasher128, c: ComponentSummary) {
    let wtag: u8 = match c.world {
        PtrWorldKind::World1Managed => 0,
        PtrWorldKind::World2Linear => 1,
        PtrWorldKind::MixedStraddling {
            needs_w2_guard,
            needs_blk_check,
        } => 2 | (u8::from(needs_w2_guard) << 2) | (u8::from(needs_blk_check) << 3),
    };
    hasher.write(&[
        wtag,
        c.byte_view as u8,
        u8::from(c.may_be_raw_alloc),
        u8::from(c.has_int_to_ptr),
        u8::from(c.touches_raw_bytes),
        u8::from(c.scalar_only_raw_alloc),
    ]);
}

fn hash_ptr_node(hasher: &mut Hasher128, node: PtrNode) {
    match node {
        PtrNode::FnParam { item, param_idx } => {
            hasher.write(&[0]);
            hash_item_id(hasher, item);
            hasher.write(&param_idx.to_le_bytes());
        }
        PtrNode::FnRet { item } => {
            hasher.write(&[1]);
            hash_item_id(hasher, item);
        }
        PtrNode::ParamPointee { item, param_idx } => {
            hasher.write(&[2]);
            hash_item_id(hasher, item);
            hasher.write(&param_idx.to_le_bytes());
        }
        PtrNode::RetPointee { item } => {
            hasher.write(&[3]);
            hash_item_id(hasher, item);
        }
        PtrNode::AdtField {
            def,
            type_hash,
            variant,
            field,
        } => {
            hasher.write(&[4]);
            hash_def_id(hasher, def);
            hasher.write(&type_hash.to_le_bytes());
            hash_opt_u32(hasher, variant);
            hasher.write(&field.to_le_bytes());
        }
        PtrNode::AnonField { type_hash, field } => {
            hasher.write(&[5]);
            hasher.write(&type_hash.to_le_bytes());
            hasher.write(&field.to_le_bytes());
        }
        PtrNode::IndirectPointee { pointee_hash } => {
            hasher.write(&[6]);
            hasher.write(&pointee_hash.to_le_bytes());
        }
        PtrNode::Static { name_hash } => {
            hasher.write(&[7]);
            hasher.write(&name_hash.to_le_bytes());
        }
        PtrNode::AllocSite {
            item,
            block,
            op_idx,
        } => {
            hasher.write(&[8]);
            hash_item_id(hasher, item);
            hasher.write(&block.to_le_bytes());
            hasher.write(&op_idx.to_le_bytes());
        }
        PtrNode::LocalClass { item, local_id } => {
            hasher.write(&[9]);
            hash_item_id(hasher, item);
            hasher.write(&local_id.to_le_bytes());
        }
        PtrNode::IndirectSig { sig_hash, slot } => {
            hasher.write(&[10]);
            hasher.write(&sig_hash.to_le_bytes());
            match slot {
                IndirectSlot::Ret => hasher.write(&[0]),
                IndirectSlot::Param(i) => {
                    hasher.write(&[1]);
                    hasher.write(&i.to_le_bytes());
                }
            }
        }
        PtrNode::DynVtableSlot {
            trait_def,
            vtable_slot,
            slot,
        } => {
            hasher.write(&[11]);
            match trait_def {
                Some(d) => {
                    hasher.write(&[1]);
                    hash_def_id(hasher, d);
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&vtable_slot.to_le_bytes());
            match slot {
                IndirectSlot::Ret => hasher.write(&[0]),
                IndirectSlot::Param(i) => {
                    hasher.write(&[1]);
                    hasher.write(&i.to_le_bytes());
                }
            }
        }
        PtrNode::OpaqueExternal => hasher.write(&[12]),
    }
}

pub(crate) fn compute_ptr_world_plan_digest(pw: &PtrWorldPlan) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.fn_cache.pw_plan.v2\0");
    h.write(&pw.opaque_component.0.to_le_bytes());
    h.write(&[
        u8::from(pw.u16_pure_world1),
        u8::from(pw.any_world2_linear),
        u8::from(pw.config.default_allocator()),
        u8::from(pw.config.optimized()),
        u8::from(pw.config.global_raw_alloc_reachable()),
        u8::from(pw.config.global_has_int_to_ptr()),
        pw.config.world2_mode.tag(),
        pw.config.global_byte_view as u8,
    ]);
    h.write(&(pw.escaped_raw_byte_structs.len() as u64).to_le_bytes());
    for &def in &pw.escaped_raw_byte_structs {
        hash_def_id(&mut h, def);
    }
    h.write(&(pw.components.len() as u64).to_le_bytes());
    for &c in &pw.components {
        hash_component_summary(&mut h, c);
    }
    h.write(&(pw.node_to_component.len() as u64).to_le_bytes());
    for (&node, &cid) in &pw.node_to_component {
        hash_ptr_node(&mut h, node);
        h.write(&cid.0.to_le_bytes());
    }
    h.write(&(pw.item_summaries.len() as u64).to_le_bytes());
    for (&id, &(pc, sum)) in &pw.item_summaries {
        hash_item_id(&mut h, id);
        h.write(&pc.to_le_bytes());
        hash_component_summary(&mut h, sum);
    }
    h.finish()
}

fn compute_resolved_ptr_world_hash(
    pw: &PtrWorldPlan,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> Hash128 {
    let resolved = pw.resolve_func(func.item, func, interns, items, heap);
    let mut pw_h = Hasher128::new();
    hash_component_summary(&mut pw_h, resolved.func_join());
    for v_idx in 0..func.values.len() {
        let vid = mires_jir_ssa::repr::ValueId(v_idx as u32);
        hash_component_summary(&mut pw_h, resolved.summary_of(vid));
    }
    for c_idx in 0..func.cells.len() {
        let cid = mires_jir_ssa::repr::CellId(c_idx as u32);
        hash_component_summary(&mut pw_h, resolved.cell_summary_of(cid));
    }
    pw_h.finish()
}

fn compute_struct_pw_fields_digest(
    pty: TypeId,
    field_count: u32,
    types: &TypeTable,
    pw: &PtrWorldPlan,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(&field_count.to_le_bytes());
    if let Some(mut node) = crate::analysis::ptr_world::field_node_for_type(types, pty, None, 0) {
        for idx in 0..field_count {
            if let PtrNode::AdtField { ref mut field, .. } = node {
                *field = idx;
            } else if let Some(n) =
                crate::analysis::ptr_world::field_node_for_type(types, pty, None, idx)
            {
                node = n;
            } else {
                continue;
            }
            match pw.node_summary(&node) {
                Some(s) => {
                    h.write(&[1]);
                    hash_component_summary(&mut h, s);
                }
                None => h.write(&[0]),
            }
        }
    }
    h.finish()
}

fn hash_ptr_world_slice(
    hasher: &mut Hasher128,
    pw: Option<&PtrWorldPlan>,
    input: &HeapSliceInput<'_, '_>,
) {
    let Some(pw) = pw else {
        hasher.write(&[0]);
        return;
    };
    let HeapSliceInput {
        heap,
        func,
        interns,
        items,
        scan,
        closure,
        func_canon_hash,
        closure_canon_hash,
        type_cache,
        env_hash,
        phase_c_cache,
        ..
    } = *input;
    let is_base_pw = env_hash.ptr_world_digest(pw).is_some();
    let is_base_heap = std::ptr::eq(heap, env_hash.base_heap);
    hasher.write(&[
        1,
        u8::from(pw.u16_pure_world1),
        u8::from(pw.any_world2_linear),
    ]);
    if is_base_pw {
        let has_escaped = !env_hash.base_pw_escaped_raw_byte_structs.is_empty();
        for &def in closure.adt_defs() {
            hasher.write(&[u8::from(
                has_escaped && env_hash.base_pw_escaped_raw_byte_structs.contains(&def),
            )]);
        }
    } else {
        for &def in closure.adt_defs() {
            hasher.write(&[u8::from(pw.escaped_raw_byte_structs.contains(&def))]);
        }
    }
    let resolved_hash =
        if let (Some(pc), Some(pw_d)) = (phase_c_cache, env_hash.ptr_world_digest(pw)) {
            let mut k = Hasher128::new();
            k.write(b"mires.phase_c.pw_resolve.v3\0");
            k.write(&exe_fingerprint().to_bytes());
            k.write(&func_canon_hash.to_bytes());
            k.write(&closure_canon_hash.to_bytes());
            k.write(&pw_d.to_bytes());
            let ext_present = heap.cache_observable().ext.is_some();
            let native_vec_on = heap.native_vec_enabled();
            let native_rc_on = heap.native_rc_enabled();
            k.write(&[
                u8::from(heap.typed_heap_enabled()),
                u8::from(heap.rc_alloc_slice_enabled()),
                u8::from(heap.native_string_enabled()),
                u8::from(native_vec_on),
                u8::from(native_rc_on),
                u8::from(heap.utf16_str_enabled()),
                u8::from(heap.fat_str()),
                u8::from(ext_present),
            ]);
            if ext_present {
                let any_vec_or_rc = native_vec_on || heap.rc_alloc_slice_enabled() || native_rc_on;
                k.write(&[u8::from(any_vec_or_rc)]);
                if any_vec_or_rc {
                    if is_base_heap {
                        let all_mask = env_hash.base_heap_ext_all_mask;
                        if env_hash.base_heap_ext_ty_flags.is_empty() {
                            let pair = [
                                u8::from(native_vec_on && (all_mask & 0b11) == 0),
                                u8::from((all_mask & 0b100) != 0),
                            ];
                            for _ in closure.peeled_tys() {
                                k.write(&pair);
                            }
                            if native_rc_on {
                                let rc_bit = [u8::from((all_mask & 0b100) != 0)];
                                for _ in closure.visited_tys() {
                                    k.write(&rc_bit);
                                }
                            }
                        } else {
                            for &pty in closure.peeled_tys() {
                                let bits = all_mask
                                    | env_hash
                                        .base_heap_ext_ty_flags
                                        .get(&pty)
                                        .copied()
                                        .unwrap_or(0);
                                k.write(&[
                                    u8::from(native_vec_on && (bits & 0b11) == 0),
                                    u8::from((bits & 0b100) != 0),
                                ]);
                            }
                            if native_rc_on {
                                for &ty in closure.visited_tys() {
                                    let bits = all_mask
                                        | env_hash
                                            .base_heap_ext_ty_flags
                                            .get(&ty)
                                            .copied()
                                            .unwrap_or(0);
                                    k.write(&[u8::from((bits & 0b100) != 0)]);
                                }
                            }
                        }
                    } else {
                        for &pty in closure.peeled_tys() {
                            k.write(&[
                                u8::from(heap.is_native_vec_ty(&interns.types, pty)),
                                u8::from(heap.is_rc_retyped(pty)),
                            ]);
                        }
                        if native_rc_on {
                            for &ty in closure.visited_tys() {
                                k.write(&[u8::from(heap.is_rc_retyped(ty))]);
                            }
                        }
                    }
                }
                if native_rc_on {
                    if let Some(ext) = heap.cache_observable().ext {
                        let dp = &ext.native_rc.disqualified_pointees;
                        k.write(&[u8::from(dp.is_all())]);
                        if let crate::analysis::heap::TrackedSet::Exact(set) = dp {
                            k.write(&[u8::from(!set.is_empty())]);
                            if !set.is_empty() {
                                for &ty in closure
                                    .peeled_tys()
                                    .iter()
                                    .chain(closure.visited_tys().iter())
                                {
                                    k.write(&[u8::from(set.contains(&ty))]);
                                }
                            }
                        }
                    }
                }
            }
            let direct_callees = scan.direct_callees();
            k.write(&(direct_callees.len() as u64).to_le_bytes());
            for &id in direct_callees {
                match env_hash.item_entry(items, id).and_then(|e| e.standard) {
                    Some(op) => {
                        k.write(&[1]);
                        hash_std(&mut k, &op);
                    }
                    None => k.write(&[0]),
                }
            }
            let extra_items = closure.extra_item_ids();
            k.write(&(extra_items.len() as u64).to_le_bytes());
            for &id in extra_items {
                match env_hash
                    .item_entry(items, id)
                    .and_then(|e| Some((&e.arguments, e.result?)))
                {
                    Some((args, ret)) => {
                        k.write(&[1]);
                        k.write(&(args.len() as u64).to_le_bytes());
                        for &ty in args {
                            k.write(&ty.0.to_le_bytes());
                            type_cache.hash_single_closure_cached(&mut k, ty, interns);
                        }
                        k.write(&ret.0.to_le_bytes());
                        type_cache.hash_single_closure_cached(&mut k, ret, interns);
                    }
                    None => k.write(&[0]),
                }
            }
            let resolve_key = k.finish();
            if let Some(hit) = pc.get_ptr_world_resolve(resolve_key) {
                hit
            } else {
                let computed = compute_resolved_ptr_world_hash(pw, func, interns, items, heap);
                pc.insert_ptr_world_resolve(resolve_key, computed);
                computed
            }
        } else {
            compute_resolved_ptr_world_hash(pw, func, interns, items, heap)
        };
    hasher.write(&resolved_hash.to_bytes());
    if pw.any_world2_linear {
        scan.for_each_referenced_static_name(|stat_name| {
            let snode = PtrNode::Static {
                name_hash: crate::analysis::ptr_world::static_name_hash(stat_name),
            };
            match pw.node_summary(&snode) {
                Some(s) => {
                    hasher.write(&[1]);
                    hash_component_summary(hasher, s);
                }
                None => hasher.write(&[0]),
            }
        });
        scan.for_each_const_slot_static_hash(&interns.types, |slot_hash| {
            let snode = PtrNode::Static {
                name_hash: slot_hash,
            };
            match pw.node_summary(&snode) {
                Some(s) => {
                    hasher.write(&[1]);
                    hash_component_summary(hasher, s);
                }
                None => hasher.write(&[0]),
            }
        });
        let table_entry = type_cache.table_entry_for(interns);
        for &pty in closure.peeled_tys() {
            if is_base_pw {
                if let Some(d) = table_entry.base_pw_struct_field_digest(pty, interns, pw) {
                    hasher.write(&d.to_bytes());
                }
            } else if let Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) = interns.types.get(pty).map(|d| &d.kind)
            {
                if !fields.is_empty() {
                    let d = compute_struct_pw_fields_digest(
                        pty,
                        fields.len() as u32,
                        &interns.types,
                        pw,
                    );
                    hasher.write(&d.to_bytes());
                }
            }
        }
    }
}

struct HeapSliceInput<'a, 'c> {
    heap: &'a HeapPlan,
    item: &'a LinkItem,
    func: &'a Func,
    interns: &'a Interns,
    items: &'a ItemIndex,
    scan: ScanRef<'a, 'c>,
    closure: ClosureRef<'a, 'c>,
    all_fn_names: &'a [&'a str],
    func_canon_hash: Hash128,
    closure_canon_hash: Hash128,
    type_cache: &'a TypeTableHashCache<'a>,
    env_hash: &'a LinkPhaseEnvHash<'a>,
    phase_c_cache: Option<&'a PhaseCAnalysesMemCache>,
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive HeapFacadeKey hash covering every per-function heap lowering dependency"
)]
fn hash_heap_slice(hasher: &mut Hasher128, input: &HeapSliceInput<'_, '_>) {
    // Exhaustively destructure `HeapFacadeKey` so any new `HeapPlan` field causes a compile error
    // until handled here.
    let HeapFacadeKey {
        typed_heap_mode,
        world2_mode,
        flags,
        raw_alloc_reach,
        any_boxed,
        boxed_defs,
        boxed_non_adt_keys,
        raw_field_projected_defs,
        raw_field_projected_non_adt_keys,
        slot_mutated_boxed_defs,
        observed_zst_fields,
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        unboxed_box_types,
        smi_u32_fields,
        split_i64_fields,
        addr_free_ref_params,
        unsize_vtables,
        std_crate_ids,
        ext,
    } = input.heap.cache_observable();

    let mode_tag = match typed_heap_mode {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    hasher.write(&[
        mode_tag,
        world2_mode.tag(),
        flags.bits(),
        u8::from(raw_alloc_reach.any()),
        u8::from(raw_alloc_reach.non_rc()),
        u8::from(any_boxed),
        u8::from(boxed_defs.is_all()),
        u8::from(boxed_non_adt_keys.is_all()),
        u8::from(observed_zst_fields.is_all()),
        u8::from(input.heap.skips_hook(Some(input.item))),
    ]);

    hasher.write(&(std_crate_ids.len() as u64).to_le_bytes());
    for &cid in std_crate_ids {
        hasher.write(&cid.to_le_bytes());
    }

    let env = input.env_hash;
    let use_base_heap = std::ptr::eq(input.heap, env.base_heap);
    if let TrackedSet::Exact(set) = boxed_defs {
        hasher.write(&[u8::from(!set.is_empty())]);
        if !set.is_empty() {
            if use_base_heap {
                for &def in input.closure.adt_defs() {
                    hasher.write(&[u8::from(env.base_heap_boxed_defs.contains(&def))]);
                }
            } else {
                for &def in input.closure.adt_defs() {
                    hasher.write(&[u8::from(set.contains(&def))]);
                }
            }
        }
    }
    hasher.write(&[u8::from(!raw_field_projected_defs.is_empty())]);
    if !raw_field_projected_defs.is_empty() {
        if use_base_heap {
            for &def in input.closure.adt_defs() {
                hasher.write(&[u8::from(env.base_heap_raw_proj_defs.contains(&def))]);
            }
        } else {
            for &def in input.closure.adt_defs() {
                hasher.write(&[u8::from(raw_field_projected_defs.contains(&def))]);
            }
        }
    }
    hasher.write(&[u8::from(!slot_mutated_boxed_defs.is_empty())]);
    if !slot_mutated_boxed_defs.is_empty() {
        if use_base_heap {
            for &def in input.closure.adt_defs() {
                hasher.write(&[u8::from(env.base_heap_slot_mut_boxed_defs.contains(&def))]);
            }
        } else {
            for &def in input.closure.adt_defs() {
                hasher.write(&[u8::from(slot_mutated_boxed_defs.contains(&def))]);
            }
        }
    }
    if let TrackedSet::Exact(set) = boxed_non_adt_keys {
        hasher.write(&[u8::from(!set.is_empty())]);
        if !set.is_empty() {
            input.closure.for_each_non_adt_box_key(|k| {
                hasher.write(&[u8::from(set.contains(k))]);
            });
        }
    }
    hasher.write(&[u8::from(!raw_field_projected_non_adt_keys.is_empty())]);
    if !raw_field_projected_non_adt_keys.is_empty() {
        input.closure.for_each_non_adt_box_key(|k| {
            hasher.write(&[u8::from(raw_field_projected_non_adt_keys.contains(k))]);
        });
    }
    if let TrackedSet::Exact(set) = observed_zst_fields {
        hasher.write(&[u8::from(!set.is_empty())]);
        if !set.is_empty() {
            for &z in input.closure.zst_keys() {
                hasher.write(&[u8::from(set.contains(&z))]);
            }
        }
    }

    let any_vec_sets = !packed_arr_vec_types.is_empty()
        || !smi_arr_vec_types.is_empty()
        || !bare_arr_vec_types.is_empty()
        || !unboxed_box_types.is_empty();
    let has_smi_fields = !smi_u32_fields.is_empty();
    let has_split_i64 = !split_i64_fields.is_empty();
    hasher.write(&[
        u8::from(any_vec_sets),
        u8::from(has_smi_fields),
        u8::from(has_split_i64),
    ]);
    if any_vec_sets {
        if use_base_heap {
            for &ty in input.closure.visited_tys() {
                let bits = env.base_heap_vec_ty_flags.get(&ty).copied().unwrap_or(0);
                hasher.write(&[bits & 1, (bits >> 1) & 1, (bits >> 2) & 1, (bits >> 3) & 1]);
            }
        } else {
            for &ty in input.closure.visited_tys() {
                hasher.write(&[
                    u8::from(packed_arr_vec_types.contains(&ty)),
                    u8::from(smi_arr_vec_types.contains(&ty)),
                    u8::from(bare_arr_vec_types.contains(&ty)),
                    u8::from(unboxed_box_types.contains(&ty)),
                ]);
            }
        }
    }
    if any_vec_sets || has_smi_fields || has_split_i64 {
        if use_base_heap {
            for &pty in input.closure.peeled_tys() {
                if any_vec_sets {
                    let bits = env.base_heap_vec_ty_flags.get(&pty).copied().unwrap_or(0);
                    hasher.write(&[bits & 1, (bits >> 1) & 1, (bits >> 2) & 1, (bits >> 3) & 1]);
                }
                if has_smi_fields {
                    if let Some(fields) = env.base_heap_smi_u32_by_ty.get(&pty) {
                        for &field in fields {
                            hasher.write(&[1]);
                            hasher.write(&field.to_le_bytes());
                        }
                    }
                    hasher.write(&[0]);
                }
                if has_split_i64 {
                    if let Some(fields) = env.base_heap_split_i64_by_ty.get(&pty) {
                        for &field in fields {
                            hasher.write(&[1]);
                            hasher.write(&field.to_le_bytes());
                        }
                    }
                    hasher.write(&[0]);
                }
            }
        } else {
            for &pty in input.closure.peeled_tys() {
                if any_vec_sets {
                    hasher.write(&[
                        u8::from(packed_arr_vec_types.contains(&pty)),
                        u8::from(smi_arr_vec_types.contains(&pty)),
                        u8::from(bare_arr_vec_types.contains(&pty)),
                        u8::from(unboxed_box_types.contains(&pty)),
                    ]);
                }
                if has_smi_fields {
                    for &(_, field) in smi_u32_fields.range((pty, 0)..=(pty, u32::MAX)) {
                        hasher.write(&[1]);
                        hasher.write(&field.to_le_bytes());
                    }
                    hasher.write(&[0]);
                }
                if has_split_i64 {
                    for &(_, field) in split_i64_fields.range((pty, 0)..=(pty, u32::MAX)) {
                        hasher.write(&[1]);
                        hasher.write(&field.to_le_bytes());
                    }
                    hasher.write(&[0]);
                }
            }
        }
    }

    let id_free_params = input.heap.identity_free_array_params();
    let any_param_masks = !id_free_params.is_empty()
        || !addr_free_ref_params.no_addr_no_ret.is_empty()
        || !addr_free_ref_params.no_addr_may_ret.is_empty()
        || !addr_free_ref_params.offset0_only_read.is_empty()
        || !addr_free_ref_params.offset0_only_rw.is_empty();
    hasher.write(&[u8::from(any_param_masks)]);
    if any_param_masks {
        if use_base_heap {
            const ZEROS: [u8; 40] = [0u8; 40];
            for &sym in input.all_fn_names {
                match env.base_heap_param_masks.get(sym) {
                    Some(buf) => hasher.write(buf),
                    None => hasher.write(&ZEROS),
                }
            }
        } else {
            for &sym in input.all_fn_names {
                let id_free = id_free_params.get(sym).copied().unwrap_or(0);
                let no_ret = addr_free_ref_params
                    .no_addr_no_ret
                    .get(sym)
                    .copied()
                    .unwrap_or(0);
                let may_ret = addr_free_ref_params
                    .no_addr_may_ret
                    .get(sym)
                    .copied()
                    .unwrap_or(0);
                let off0_r = addr_free_ref_params
                    .offset0_only_read
                    .get(sym)
                    .copied()
                    .unwrap_or(0);
                let off0_rw = addr_free_ref_params
                    .offset0_only_rw
                    .get(sym)
                    .copied()
                    .unwrap_or(0);
                let mut buf = [0u8; 40];
                buf[0..8].copy_from_slice(&id_free.to_le_bytes());
                buf[8..16].copy_from_slice(&no_ret.to_le_bytes());
                buf[16..24].copy_from_slice(&may_ret.to_le_bytes());
                buf[24..32].copy_from_slice(&off0_r.to_le_bytes());
                buf[32..40].copy_from_slice(&off0_rw.to_le_bytes());
                hasher.write(&buf);
            }
        }
    }

    if !unsize_vtables.is_empty() {
        if use_base_heap {
            for &ty in input
                .closure
                .visited_tys()
                .iter()
                .chain(input.closure.peeled_tys().iter())
            {
                if let Some(entries) = env.base_heap_unsize_vtables_by_ty.get(&ty) {
                    for &(principal, mask) in entries {
                        hasher.write(&[1, mask]);
                        hasher.write(&ty.0.to_le_bytes());
                        match principal {
                            Some(d) => {
                                hasher.write(&[1]);
                                hash_def_id(hasher, d);
                            }
                            None => hasher.write(&[0]),
                        }
                    }
                }
            }
        } else {
            let max_def = DefinitionId {
                crate_id: u64::MAX,
                local_hash: u64::MAX,
            };
            for &ty in input
                .closure
                .visited_tys()
                .iter()
                .chain(input.closure.peeled_tys().iter())
            {
                for (&(_, principal), &mask) in
                    unsize_vtables.range((ty, None)..=(ty, Some(max_def)))
                {
                    hasher.write(&[1, mask]);
                    hasher.write(&ty.0.to_le_bytes());
                    match principal {
                        Some(d) => {
                            hasher.write(&[1]);
                            hash_def_id(hasher, d);
                        }
                        None => hasher.write(&[0]),
                    }
                }
            }
        }
    }
    hasher.write(&[0]);

    match ext {
        None => hasher.write(&[0]),
        Some(HeapPlanExt {
            vec_internally_accessed,
            vec_from_raw_disqualified,
            rc_retyped,
            boxed_array_elems,
            isolated_raw_alloc_needs_byte_slice_ref,
            ptr_world,
            native_rc:
                NativeRcPlan {
                    raw_map_handles,
                    count_observed_handles,
                    disqualified_pointees,
                },
            intrusive_native_rc_types,
            intrusive_native_rc_pointees,
            noop_drop_dyn_principals,
            noop_drop_dyn_tys,
        }) => {
            let any_exact_ext_ty_sets = matches!(vec_internally_accessed, TrackedSet::Exact(s) if !s.is_empty())
                || matches!(vec_from_raw_disqualified, TrackedSet::Exact(s) if !s.is_empty())
                || matches!(rc_retyped, TrackedSet::Exact(s) if !s.is_empty())
                || matches!(raw_map_handles, TrackedSet::Exact(s) if !s.is_empty())
                || matches!(count_observed_handles, TrackedSet::Exact(s) if !s.is_empty())
                || !intrusive_native_rc_types.is_empty()
                || !intrusive_native_rc_pointees.is_empty()
                || !noop_drop_dyn_tys.is_empty();
            hasher.write(&[
                1,
                u8::from(vec_internally_accessed.is_all()),
                u8::from(vec_from_raw_disqualified.is_all()),
                u8::from(rc_retyped.is_all()),
                u8::from(boxed_array_elems.is_all()),
                u8::from(*isolated_raw_alloc_needs_byte_slice_ref),
                u8::from(raw_map_handles.is_all()),
                u8::from(count_observed_handles.is_all()),
                u8::from(disqualified_pointees.is_all()),
                u8::from(!intrusive_native_rc_types.is_empty()),
                u8::from(!intrusive_native_rc_pointees.is_empty()),
                u8::from(!noop_drop_dyn_principals.is_empty()),
                u8::from(!noop_drop_dyn_tys.is_empty()),
                u8::from(any_exact_ext_ty_sets),
            ]);
            if let TrackedSet::Exact(set) = disqualified_pointees {
                hasher.write(&[u8::from(!set.is_empty())]);
                if !set.is_empty() {
                    for &ty in input
                        .closure
                        .visited_tys()
                        .iter()
                        .chain(input.closure.peeled_tys().iter())
                    {
                        hasher.write(&[u8::from(set.contains(&ty))]);
                    }
                }
            }
            if any_exact_ext_ty_sets {
                if use_base_heap {
                    let all_mask = env.base_heap_ext_all_mask;
                    for &ty in input
                        .closure
                        .visited_tys()
                        .iter()
                        .chain(input.closure.peeled_tys().iter())
                    {
                        let bits =
                            all_mask | env.base_heap_ext_ty_flags.get(&ty).copied().unwrap_or(0);
                        hasher.write(&[bits]);
                    }
                } else {
                    for &ty in input
                        .closure
                        .visited_tys()
                        .iter()
                        .chain(input.closure.peeled_tys().iter())
                    {
                        let bits = u8::from(vec_internally_accessed.contains(&ty))
                            | (u8::from(vec_from_raw_disqualified.contains(&ty)) << 1)
                            | (u8::from(rc_retyped.contains(&ty)) << 2)
                            | (u8::from(raw_map_handles.contains(&ty)) << 3)
                            | (u8::from(count_observed_handles.contains(&ty)) << 4)
                            | (u8::from(intrusive_native_rc_types.contains(&ty)) << 5)
                            | (u8::from(intrusive_native_rc_pointees.contains(&ty)) << 6)
                            | (u8::from(noop_drop_dyn_tys.contains(&ty)) << 7);
                        hasher.write(&[bits]);
                    }
                }
            }
            if !noop_drop_dyn_principals.is_empty() {
                if use_base_heap {
                    for principal in input.closure.dyn_principals().iter().flatten() {
                        hasher.write(&[u8::from(
                            env.base_heap_noop_drop_dyn_principals
                                .contains(&principal.def),
                        )]);
                    }
                } else {
                    for principal in input.closure.dyn_principals().iter().flatten() {
                        hasher
                            .write(&[u8::from(noop_drop_dyn_principals.contains(&principal.def))]);
                    }
                }
            }
            if let TrackedSet::Exact(set) = boxed_array_elems {
                hasher.write(&[u8::from(!set.is_empty())]);
                if !set.is_empty() {
                    for &elem_key in input.closure.non_adt_elem_keys() {
                        hasher.write(&[u8::from(set.contains(&elem_key))]);
                    }
                }
            }
            hash_ptr_world_slice(hasher, ptr_world.as_ref(), input);
        }
    }
}

fn hash_pod_flat_slice(
    hasher: &mut Hasher128,
    pod_flat: &PodFlatPlan,
    env_hash: &LinkPhaseEnvHash<'_>,
    peeled_tys: &[TypeId],
) {
    hasher.write(&[u8::from(!pod_flat.is_empty())]);
    if pod_flat.is_empty() {
        return;
    }
    let fast = env_hash
        .base_pod_flat
        .as_ref()
        .filter(|(src, _)| std::ptr::eq(*src, pod_flat))
        .map(|(_, map)| map);
    for &pty in peeled_tys {
        let layout = match fast {
            Some(map) => map.get(&pty).copied(),
            None => pod_flat.layouts().get(&pty),
        };
        match layout {
            None => hasher.write(&[0]),
            Some(PodFlatLayout {
                elem,
                len,
                depth,
                fields,
                nested_pod_flat,
            }) => {
                let etag = match elem {
                    PodFlatElem::U8 => 0u8,
                    PodFlatElem::I8 => 1u8,
                };
                hasher.write(&[1, etag, *depth]);
                hasher.write(&len.to_le_bytes());
                hasher.write(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    match *f {
                        PodFlatFieldKind::Zst => hasher.write(&[0]),
                        PodFlatFieldKind::ByteLeaf { offset } => {
                            hasher.write(&[1]);
                            hasher.write(&offset.to_le_bytes());
                        }
                        PodFlatFieldKind::SubBytes { offset, len, ty } => {
                            hasher.write(&[2]);
                            hasher.write(&offset.to_le_bytes());
                            hasher.write(&len.to_le_bytes());
                            hasher.write(&ty.0.to_le_bytes());
                        }
                    }
                }
                hasher.write(&(nested_pod_flat.len() as u64).to_le_bytes());
                for ty in nested_pod_flat {
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
    }
}

fn hash_flat_i64_array_slice(
    hasher: &mut Hasher128,
    plan: &FlatI64ArrayPlan,
    env_hash: &LinkPhaseEnvHash<'_>,
    pre_abi_name: &JsName,
    types: &TypeTable,
    peeled_tys: &[TypeId],
) {
    hasher.write(&[
        u8::from(!plan.is_empty()),
        u8::from(plan.is_item_audited(pre_abi_name)),
    ]);
    if plan.is_empty() {
        return;
    }
    let fast = env_hash
        .base_flat_i64_array
        .as_ref()
        .filter(|(src, _)| std::ptr::eq(*src, plan))
        .map(|(_, set)| set);
    for &pty in peeled_tys {
        let info = if let Some(set) = fast {
            if set.contains(&pty) {
                plan.info(types, pty)
            } else {
                None
            }
        } else {
            plan.info(types, pty)
        };
        match info {
            None => hasher.write(&[0]),
            Some(info) => {
                hasher.write(&[1, u8::from(info.signed)]);
                hasher.write(&(info.len as u64).to_le_bytes());
                hasher.write(&info.elem_ty.0.to_le_bytes());
            }
        }
    }
}

fn hash_flat_leaf_kind(hasher: &mut Hasher128, kind: FlatLeafKind) {
    let tag = match kind {
        FlatLeafKind::DirectScalar => 0u8,
        FlatLeafKind::NullNicheOrRef => 1u8,
    };
    hasher.write(&[tag]);
}

fn hash_flat_fields_slice(
    hasher: &mut Hasher128,
    plan: &FlatFieldsPlan,
    env_hash: &LinkPhaseEnvHash<'_>,
    pre_abi_name: &JsName,
    types: &TypeTable,
    peeled_tys: &[TypeId],
) {
    hasher.write(&[
        u8::from(!plan.is_empty()),
        u8::from(plan.is_item_audited(pre_abi_name)),
    ]);
    if plan.is_empty() {
        return;
    }
    let fast = env_hash
        .base_flat_fields
        .as_ref()
        .filter(|(src, _)| std::ptr::eq(*src, plan))
        .map(|(_, set)| set);
    for &pty in peeled_tys {
        let entry = if let Some(set) = fast {
            if set.contains(&pty) {
                plan.get(types, pty)
            } else {
                None
            }
        } else {
            plan.get(types, pty)
        };
        match entry {
            None => hasher.write(&[0]),
            Some(FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
                len,
                elem_ty,
                elem_kind,
                keys,
            })) => {
                hasher.write(&[1]);
                hasher.write(&(*len as u64).to_le_bytes());
                hasher.write(&elem_ty.0.to_le_bytes());
                hash_flat_leaf_kind(hasher, *elem_kind);
                hasher.write(&(keys.len() as u64).to_le_bytes());
                for k in keys {
                    hash_str_lp(hasher, k);
                }
            }
            Some(FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields,
                total_js_keys,
            })) => {
                hasher.write(&[2]);
                hasher.write(&(*total_js_keys as u64).to_le_bytes());
                hasher.write(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    match f {
                        FlatStructField::Zst => hasher.write(&[0]),
                        FlatStructField::Direct { key, ty } => {
                            hasher.write(&[1]);
                            hash_str_lp(hasher, key);
                            hasher.write(&ty.0.to_le_bytes());
                        }
                        FlatStructField::UnboxedString { key, ty } => {
                            hasher.write(&[2]);
                            hash_str_lp(hasher, key);
                            hasher.write(&ty.0.to_le_bytes());
                        }
                        FlatStructField::FlatArray {
                            prefix,
                            array_ty,
                            len,
                            elem_ty,
                            elem_kind,
                            keys,
                        } => {
                            hasher.write(&[3]);
                            hash_str_lp(hasher, prefix);
                            hasher.write(&array_ty.0.to_le_bytes());
                            hasher.write(&(*len as u64).to_le_bytes());
                            hasher.write(&elem_ty.0.to_le_bytes());
                            hash_flat_leaf_kind(hasher, *elem_kind);
                            hasher.write(&(keys.len() as u64).to_le_bytes());
                            for k in keys {
                                hash_str_lp(hasher, k);
                            }
                        }
                        FlatStructField::FlatStruct {
                            prefix,
                            child_ty,
                            child_is_flattened,
                            leaves,
                        } => {
                            hasher.write(&[4, u8::from(*child_is_flattened)]);
                            hash_str_lp(hasher, prefix);
                            hasher.write(&child_ty.0.to_le_bytes());
                            hasher.write(&(leaves.len() as u64).to_le_bytes());
                            for FlatLeaf {
                                suffix,
                                full_key,
                                ty,
                                kind,
                                path,
                            } in leaves
                            {
                                hash_str_lp(hasher, suffix);
                                hash_str_lp(hasher, full_key);
                                hasher.write(&ty.0.to_le_bytes());
                                hash_flat_leaf_kind(hasher, *kind);
                                hasher.write(&(path.len() as u64).to_le_bytes());
                                for step in path {
                                    match *step {
                                        FlatStep::Field(idx) => {
                                            hasher.write(&[0]);
                                            hasher.write(&idx.to_le_bytes());
                                        }
                                        FlatStep::ConstIndex(idx) => {
                                            hasher.write(&[1]);
                                            hasher.write(&(idx as u64).to_le_bytes());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn hash_soa_aggregate(hasher: &mut Hasher128, agg: &SoaAggregate) {
    hasher.write(&agg.ty.0.to_le_bytes());
    match agg.kind {
        SoaAggregateKind::Struct => hasher.write(&[0]),
        SoaAggregateKind::Tuple { total_fields } => {
            hasher.write(&[1]);
            hasher.write(&(total_fields as u64).to_le_bytes());
        }
    }
    hasher.write(&(agg.children.len() as u64).to_le_bytes());
    for SoaChild {
        field_idx,
        key,
        ty,
        kind,
    } in &agg.children
    {
        hasher.write(&field_idx.to_le_bytes());
        match key {
            SoaFieldKey::TuplePos(pos) => {
                hasher.write(&[0]);
                hasher.write(&pos.to_le_bytes());
            }
            SoaFieldKey::StructProp(prop) => {
                hasher.write(&[1]);
                hash_str_lp(hasher, prop);
            }
        }
        hasher.write(&ty.0.to_le_bytes());
        match kind {
            SoaChildKind::Leaf { col_idx } => {
                hasher.write(&[0]);
                hasher.write(&col_idx.as_u32().to_le_bytes());
            }
            SoaChildKind::Nested(sub) => {
                hasher.write(&[1]);
                hash_soa_aggregate(hasher, sub);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hashes SoA plan slice including callee and DropGlueIndex noop_drop_fn status"
)]
fn hash_soa_slice(
    hasher: &mut Hasher128,
    soa: &SoaPlan,
    env_hash: &LinkPhaseEnvHash<'_>,
    skip_soa: bool,
    item: &LinkItem,
    interns: &Interns,
    visited_tys: &[TypeId],
    peeled_tys: &[TypeId],
    all_fn_names: &[&str],
    drop_glue: &DropGlueIndex,
) {
    let types = &interns.types;
    let fast = env_hash
        .base_soa
        .as_ref()
        .filter(|(src, _)| std::ptr::eq(*src, soa))
        .map(|(_, map)| map);
    // Derive `may_touch_soa` directly from the post-opt `Func`'s transitive peeled type closure
    // (`peeled_tys`) so `LinkJir::Decoded` and `LinkJir::EvictedFn` produce 100% identical keys.
    let may_touch_soa = if skip_soa || soa.is_empty() {
        false
    } else if soa.is_noop_drop_fn(&item.name) {
        true
    } else if let Some(map) = fast {
        peeled_tys.iter().any(|pty| map.contains_key(pty))
    } else {
        peeled_tys.iter().any(|pty| soa.layouts().contains_key(pty))
    };
    hasher.write(&[
        u8::from(skip_soa),
        u8::from(!soa.is_empty()),
        u8::from(soa.is_item_audited(&item.name)),
        u8::from(soa.is_noop_drop_fn(&item.name)),
        u8::from(may_touch_soa),
    ]);
    if skip_soa || soa.is_empty() {
        return;
    }
    // Pin `soa.is_noop_drop_fn_str` for every referenced callee / `DropGlue::Direct` link name
    // and every `DropGlueIndex` target reachable from this function's type closure so drop-elision
    // decisions in `lower/js/call` and `lower/js/host` never serve stale cached JS.
    hasher.write(&(all_fn_names.len() as u64).to_le_bytes());
    for &sym in all_fn_names {
        hasher.write(&[u8::from(soa.is_noop_drop_fn_str(sym))]);
    }
    if !drop_glue.is_empty() {
        hasher.write(&[1]);
        for &ty in visited_tys.iter().chain(peeled_tys.iter()) {
            let is_noop = env_hash
                .drop_glue_name(drop_glue, ty)
                .is_some_and(|glue_name| soa.is_noop_drop_fn_str(glue_name));
            hasher.write(&[u8::from(is_noop)]);
        }
    } else {
        hasher.write(&[0]);
    }
    for &pty in peeled_tys {
        hasher.write(&[u8::from(soa.contains_sub_agg(types, pty))]);
        let layout = match fast {
            Some(map) => map.get(&pty).copied(),
            None => soa.layouts().get(&pty),
        };
        match layout {
            None => hasher.write(&[0]),
            Some(SoaLayout {
                elem_ty,
                root,
                fields,
                elem_size,
                min_cap,
                max_elems,
                id,
                empty_name,
                alloc_name,
                zeroed_name,
                grow_name,
                reserve_name,
                try_reserve_name,
                shrink_name,
                copy_name,
            }) => {
                hasher.write(&[1]);
                hasher.write(&elem_ty.0.to_le_bytes());
                hasher.write(&elem_size.get().to_le_bytes());
                hasher.write(&min_cap.to_le_bytes());
                hasher.write(&max_elems.to_le_bytes());
                hasher.write(&id.to_le_bytes());
                for hname in [
                    empty_name,
                    alloc_name,
                    zeroed_name,
                    grow_name,
                    reserve_name,
                    try_reserve_name,
                    shrink_name,
                    copy_name,
                ] {
                    hash_str_lp(hasher, hname.as_str());
                }
                hash_soa_aggregate(hasher, root);
                hasher.write(&(fields.len() as u64).to_le_bytes());
                for SoaField {
                    field_path,
                    col_name,
                    ty,
                    scalar,
                    non_zero_zeroed,
                    is_heap_smi_u32,
                    null_zeroed,
                } in fields.iter()
                {
                    hasher.write(&(field_path.len() as u64).to_le_bytes());
                    for &p in field_path {
                        hasher.write(&p.to_le_bytes());
                    }
                    hash_str_lp(hasher, col_name);
                    hasher.write(&ty.0.to_le_bytes());
                    hash_std(hasher, scalar);
                    match non_zero_zeroed {
                        Some(v) => {
                            hasher.write(&[1]);
                            hasher.write(&v.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                    hasher.write(&[u8::from(*is_heap_smi_u32), u8::from(*null_zeroed)]);
                }
            }
        }
    }
}

fn hash_erased_cast_slice(
    hasher: &mut Hasher128,
    facts: Option<&ErasedCastFacts>,
    env_hash: &LinkPhaseEnvHash<'_>,
    peeled_tys: &[TypeId],
) {
    let Some(f) = facts else {
        hasher.write(&[0]);
        return;
    };
    let has_targets = !f.erased_cast_targets.is_empty();
    let has_zst = !f.non_arith_zst_erasers.is_empty();
    let has_fields = !f.safe_erased_adt_fields.is_empty();
    let has_callees = !f.safe_erased_adt_callees.is_empty();
    let has_fn_fidx = !f.adt_key_fn_fidx.is_empty();
    hasher.write(&[
        1,
        u8::from(f.has_safe_erased_adts()),
        u8::from(has_targets),
        u8::from(has_zst),
        u8::from(has_fields),
        u8::from(has_callees),
        u8::from(has_fn_fidx),
    ]);
    if !(has_targets || has_zst || has_fields || has_callees || has_fn_fidx) {
        return;
    }
    if let Some(fast) = env_hash
        .base_erased_cast
        .as_ref()
        .filter(|(src, _)| std::ptr::eq(*src, f))
        .map(|(_, fast)| fast)
    {
        for &pty in peeled_tys {
            if has_targets || has_zst {
                hasher.write(&[
                    u8::from(has_targets && fast.targets.contains(&pty)),
                    u8::from(has_zst && fast.zst.contains(&pty)),
                ]);
            }
            if has_fields {
                if let Some(list) = fast.fields_by_ty.get(&pty) {
                    for &(var, fidx) in list {
                        hasher.write(&[1]);
                        hasher.write(&pty.0.to_le_bytes());
                        hasher.write(&var.to_le_bytes());
                        hasher.write(&fidx.to_le_bytes());
                    }
                }
                hasher.write(&[0]);
            }
            if has_callees {
                if let Some(list) = fast.callees_by_ty.get(&pty) {
                    for &(var, fidx, callee) in list {
                        hasher.write(&[1]);
                        hasher.write(&pty.0.to_le_bytes());
                        hasher.write(&var.to_le_bytes());
                        hasher.write(&fidx.to_le_bytes());
                        hash_item_id(hasher, callee);
                    }
                }
                hasher.write(&[0]);
            }
            if has_fn_fidx {
                if let Some(list) = fast.fn_fidx_by_ty.get(&pty) {
                    for &(var, fidx, fn_fidx) in list {
                        hasher.write(&[1]);
                        hasher.write(&pty.0.to_le_bytes());
                        hasher.write(&var.to_le_bytes());
                        hasher.write(&fidx.to_le_bytes());
                        hasher.write(&fn_fidx.to_le_bytes());
                    }
                }
                hasher.write(&[0]);
            }
        }
        return;
    }
    let min_item = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 0,
        },
        instantiation: 0,
    };
    let max_item = ItemId {
        definition: DefinitionId {
            crate_id: u64::MAX,
            local_hash: u64::MAX,
        },
        instantiation: u128::MAX,
    };
    for &pty in peeled_tys {
        if has_targets || has_zst {
            hasher.write(&[
                u8::from(has_targets && f.erased_cast_targets.contains(&pty)),
                u8::from(has_zst && f.non_arith_zst_erasers.contains(&pty)),
            ]);
        }
        if has_fields {
            for &(ty, var, fidx) in f
                .safe_erased_adt_fields
                .range((pty, 0, 0)..=(pty, u32::MAX, u32::MAX))
            {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
                hasher.write(&var.to_le_bytes());
                hasher.write(&fidx.to_le_bytes());
            }
            hasher.write(&[0]);
        }
        if has_callees {
            for &((ty, var, fidx), callee) in f
                .safe_erased_adt_callees
                .range(((pty, 0, 0), min_item)..=((pty, u32::MAX, u32::MAX), max_item))
            {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
                hasher.write(&var.to_le_bytes());
                hasher.write(&fidx.to_le_bytes());
                hash_item_id(hasher, callee);
            }
            hasher.write(&[0]);
        }
        if has_fn_fidx {
            for (&(ty, var, fidx), &fn_fidx) in f
                .adt_key_fn_fidx
                .range((pty, 0, 0)..=(pty, u32::MAX, u32::MAX))
            {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
                hasher.write(&var.to_le_bytes());
                hasher.write(&fidx.to_le_bytes());
                hasher.write(&fn_fidx.to_le_bytes());
            }
            hasher.write(&[0]);
        }
    }
}

fn hash_item_entry(hasher: &mut Hasher128, entry: &ItemEntry) {
    hash_str_lp(hasher, &entry.name);
    match entry.params {
        Some(p) => {
            hasher.write(&[1]);
            hasher.write(&(p as u64).to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
    match entry.result {
        Some(ty) => {
            hasher.write(&[1]);
            hasher.write(&ty.0.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&(entry.arguments.len() as u64).to_le_bytes());
    for ty in &entry.arguments {
        hasher.write(&ty.0.to_le_bytes());
    }
    hasher.write(&[
        u8::from(entry.caller_location),
        u8::from(entry.is_core),
        u8::from(entry.is_zst_closure_receiver),
    ]);
    match entry.caller_location_def {
        Some(d) => {
            hasher.write(&[1]);
            hash_def_id(hasher, d);
        }
        None => hasher.write(&[0]),
    }
    match entry.standard {
        Some(op) => {
            hasher.write(&[1]);
            hash_std(hasher, &op);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_ascii_slice(
    hasher: &mut Hasher128,
    ascii: Option<FuncAsciiFacts<'_>>,
    direct_callees: &[ItemId],
) {
    let Some(fa) = ascii else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[1]);
    match fa.known {
        Some(vals) => {
            hasher.write(&[1]);
            hasher.write(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                hasher.write(&v.0.to_le_bytes());
            }
        }
        None => hasher.write(&[0]),
    }
    match fa.slice_error_fail {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => hasher.write(&[0]),
    }
    for &callee in direct_callees {
        hasher.write(&[
            u8::from(fa.is_slice_reverse(callee)),
            u8::from(fa.is_slice_revswap(callee)),
            u8::from(fa.is_slice_starts_with(callee)),
            u8::from(fa.is_slice_ends_with(callee)),
        ]);
    }
}

fn hash_vtable_pic_entries(
    hasher: &mut Hasher128,
    pics: &VtablePicIndex,
    principal: mires_object::jir::semantic::TraitRefKey,
) {
    match pics.get(&principal) {
        None => hasher.write(&[0]),
        Some(entries) => {
            hasher.write(&[1]);
            hasher.write(&(entries.len() as u64).to_le_bytes());
            for e in entries {
                hash_str_lp(hasher, &e.vtable);
                hasher.write(&(e.methods.len() as u64).to_le_bytes());
                for (&slot, m) in &e.methods {
                    hasher.write(&slot.to_le_bytes());
                    hash_str_lp(hasher, &m.name);
                    hasher.write(&(m.param_count as u64).to_le_bytes());
                    hasher.write(&(m.arg_tys.len() as u64).to_le_bytes());
                    for ty in &m.arg_tys {
                        hasher.write(&ty.0.to_le_bytes());
                    }
                    match m.ret_ty {
                        Some(ty) => {
                            hasher.write(&[1]);
                            hasher.write(&ty.0.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------
// Per-link precomputed lookup tables (`LinkPhaseEnvHash`)
// -------------------------------------------------------------------------------------------

struct ErasedCastFastLookup {
    targets: LookupSet<TypeId>,
    zst: LookupSet<TypeId>,
    fields_by_ty: LookupMap<TypeId, Vec<(u32, u32)>>,
    callees_by_ty: LookupMap<TypeId, Vec<(u32, u32, ItemId)>>,
    fn_fidx_by_ty: LookupMap<TypeId, Vec<(u32, u32, u32)>>,
}

impl ErasedCastFastLookup {
    fn build(f: &ErasedCastFacts) -> Self {
        let mut targets = LookupSet::with_capacity(f.erased_cast_targets.len());
        for &ty in &f.erased_cast_targets {
            targets.insert(ty);
        }
        let mut zst = LookupSet::with_capacity(f.non_arith_zst_erasers.len());
        for &ty in &f.non_arith_zst_erasers {
            zst.insert(ty);
        }
        let mut fields_by_ty: LookupMap<TypeId, Vec<(u32, u32)>> = LookupMap::new();
        for &(ty, var, fidx) in &f.safe_erased_adt_fields {
            fields_by_ty.entry(ty).or_default().push((var, fidx));
        }
        let mut callees_by_ty: LookupMap<TypeId, Vec<(u32, u32, ItemId)>> = LookupMap::new();
        for &((ty, var, fidx), callee) in &f.safe_erased_adt_callees {
            callees_by_ty
                .entry(ty)
                .or_default()
                .push((var, fidx, callee));
        }
        let mut fn_fidx_by_ty: LookupMap<TypeId, Vec<(u32, u32, u32)>> = LookupMap::new();
        for (&(ty, var, fidx), &fn_fidx) in &f.adt_key_fn_fidx {
            fn_fidx_by_ty
                .entry(ty)
                .or_default()
                .push((var, fidx, fn_fidx));
        }
        Self {
            targets,
            zst,
            fields_by_ty,
            callees_by_ty,
            fn_fidx_by_ty,
        }
    }
}

/// Optional extra per-link references bundled for [`LinkPhaseEnvHash::build_full`].
pub(crate) struct LinkPhaseEnvExtras<'a> {
    pub(crate) precomputed_pw_digest: Option<Hash128>,
    pub(crate) drop_glue: Option<&'a DropGlueIndex>,
    pub(crate) vec_oob_asserts: Option<&'a BTreeMap<ItemId, ItemId>>,
    pub(crate) type_cache: Option<&'a TypeTableHashCache<'a>>,
    pub(crate) erased_cast_facts: Option<&'a ErasedCastFacts>,
    pub(crate) base_windowed: Option<&'a BTreeMap<JsName, u64>>,
    pub(crate) base_readonly: Option<&'a BTreeSet<JsName>>,
    pub(crate) bounds_fast: Option<&'a BoundsFastLookup<'a>>,
    pub(crate) pod_flat: Option<&'a PodFlatPlan>,
    pub(crate) flat_i64_array: Option<&'a FlatI64ArrayPlan>,
    pub(crate) flat_fields: Option<&'a FlatFieldsPlan>,
    pub(crate) soa: Option<&'a SoaPlan>,
}

struct WindowedFastLookup<'a> {
    source: &'a BTreeMap<JsName, u64>,
    by_name: LookupMap<&'a str, u64>,
}

/// Precomputed link-wide reverse indexes built ONCE per `lower_initial` so per-function
/// `FnLowerKey` hashing stays O(function size) with zero whole-program scans per function.
pub(crate) struct LinkPhaseEnvHash<'a> {
    core_location_meta_hash: Hash128,
    base_items: &'a ItemIndex,
    items_fast: LookupMap<ItemId, &'a ItemEntry>,
    base_vec_oob: Option<&'a BTreeMap<ItemId, ItemId>>,
    vec_oob_fast: LookupMap<ItemId, ItemId>,
    base_drop_glue: Option<&'a DropGlueIndex>,
    drop_glue_fast: LookupMap<TypeId, &'a str>,
    base_repr: &'a ReprOutcome,
    committed_iter_fast: LookupSet<TypeId>,
    rc_cell_ops_fast: LookupMap<&'a str, &'a RcCellInlineOp>,
    map_inline_ops_fast: LookupMap<&'a str, &'a MapInlineOp>,
    rc_cell_entries: Vec<(ItemId, &'a ItemEntry, &'a RcCellInlineOp)>,
    rc_cell_by_direct_ty: LookupMap<TypeId, Vec<usize>>,
    rc_cell_by_pointee_ty: LookupMap<TypeId, Vec<(usize, TypeId)>>,
    rc_cell_unresolved: Vec<usize>,
    non_fat_vtables_by_principal: BTreeMap<Option<crate::jir::TraitRefKey>, Vec<(TypeId, &'a str)>>,
    fat_vtables_by_principal: BTreeMap<Option<crate::jir::TraitRefKey>, Vec<(TypeId, &'a str)>>,
    base_heap: &'a HeapPlan,
    base_heap_boxed_defs: LookupSet<DefinitionId>,
    base_heap_raw_proj_defs: LookupSet<DefinitionId>,
    base_heap_slot_mut_boxed_defs: LookupSet<DefinitionId>,
    base_heap_vec_ty_flags: LookupMap<TypeId, u8>,
    base_heap_smi_u32_by_ty: LookupMap<TypeId, Vec<u32>>,
    base_heap_split_i64_by_ty: LookupMap<TypeId, Vec<u32>>,
    base_heap_param_masks: LookupMap<&'a str, [u8; 40]>,
    base_heap_unsize_vtables_by_ty: LookupMap<TypeId, Vec<(Option<DefinitionId>, u8)>>,
    base_heap_ext_all_mask: u8,
    base_heap_ext_ty_flags: LookupMap<TypeId, u8>,
    base_heap_noop_drop_dyn_principals: LookupSet<DefinitionId>,
    base_pw_escaped_raw_byte_structs: LookupSet<DefinitionId>,
    base_ptr_world: Option<(&'a PtrWorldPlan, Hash128)>,
    base_erased_cast: Option<(&'a ErasedCastFacts, ErasedCastFastLookup)>,
    base_windowed: Option<WindowedFastLookup<'a>>,
    base_readonly: Option<(&'a BTreeSet<JsName>, LookupSet<&'a str>)>,
    bounds_fast: Option<&'a BoundsFastLookup<'a>>,
    base_pod_flat: Option<(&'a PodFlatPlan, LookupMap<TypeId, &'a PodFlatLayout>)>,
    base_flat_i64_array: Option<(&'a FlatI64ArrayPlan, LookupSet<TypeId>)>,
    base_flat_fields: Option<(&'a FlatFieldsPlan, LookupSet<TypeId>)>,
    base_soa: Option<(&'a SoaPlan, LookupMap<TypeId, &'a SoaLayout>)>,
}

impl<'a> LinkPhaseEnvHash<'a> {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "convenience wrapper used by unit tests")
    )]
    pub(crate) fn build(
        items: &'a ItemIndex,
        repr: &'a ReprOutcome,
        str_region: &'a InstalledStrRegion,
        base_vtables: &'a VtableIndex,
        base_heap: &'a HeapPlan,
    ) -> Self {
        Self::build_with_pw_digest(items, repr, str_region, base_vtables, base_heap, None)
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "convenience wrapper used by unit tests")
    )]
    pub(crate) fn build_with_pw_digest(
        items: &'a ItemIndex,
        repr: &'a ReprOutcome,
        str_region: &'a InstalledStrRegion,
        base_vtables: &'a VtableIndex,
        base_heap: &'a HeapPlan,
        precomputed_pw_digest: Option<Hash128>,
    ) -> Self {
        Self::build_full(
            items,
            repr,
            str_region,
            base_vtables,
            base_heap,
            LinkPhaseEnvExtras {
                precomputed_pw_digest,
                drop_glue: None,
                vec_oob_asserts: None,
                type_cache: None,
                erased_cast_facts: None,
                base_windowed: None,
                base_readonly: None,
                bounds_fast: None,
                pod_flat: None,
                flat_i64_array: None,
                flat_fields: None,
                soa: None,
            },
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "builds O(1) lookup views once per Phase C link to avoid per-function BTree traversals"
    )]
    pub(crate) fn build_full(
        items: &'a ItemIndex,
        repr: &'a ReprOutcome,
        str_region: &'a InstalledStrRegion,
        base_vtables: &'a VtableIndex,
        base_heap: &'a HeapPlan,
        extras: LinkPhaseEnvExtras<'a>,
    ) -> Self {
        let mut global_loc_defs = BTreeSet::new();
        let mut named_core_crates = BTreeSet::new();
        let mut std_core_crates = BTreeSet::new();
        let mut items_fast = LookupMap::with_capacity(items.len());
        let mut rc_cell_entries = Vec::new();
        let mut rc_cell_ops_fast = LookupMap::with_capacity(repr.rc_cell_ops.len());
        for (name, op) in &repr.rc_cell_ops {
            rc_cell_ops_fast.insert(name.as_str(), op);
        }
        let mut map_inline_ops_fast = LookupMap::with_capacity(repr.map_inline_ops.len());
        for (name, op) in &repr.map_inline_ops {
            map_inline_ops_fast.insert(name.as_str(), op);
        }
        let mut committed_iter_fast = LookupSet::with_capacity(repr.committed_iter_types.len());
        for &ty in &repr.committed_iter_types {
            committed_iter_fast.insert(ty);
        }
        let has_rc_ops = !rc_cell_ops_fast.is_empty();
        for (&item_id, entry) in items {
            items_fast.insert(item_id, entry);
            if let Some(def) = entry.caller_location_def {
                global_loc_defs.insert(def);
            }
            if entry.is_core {
                named_core_crates.insert(item_id.definition.crate_id);
            }
            if entry.standard.is_some_and(|std_op| {
                std_op.is_str() || matches!(std_op, StandardOperation::SliceSwap)
            }) {
                std_core_crates.insert(item_id.definition.crate_id);
            }
            if has_rc_ops {
                if let Some(&inline) = rc_cell_ops_fast.get(entry.name.as_str()) {
                    rc_cell_entries.push((item_id, entry, inline));
                }
            }
        }

        let mut rc_cell_by_direct_ty: LookupMap<TypeId, Vec<usize>> = LookupMap::new();
        let mut rc_cell_by_pointee_ty: LookupMap<TypeId, Vec<(usize, TypeId)>> = LookupMap::new();
        let mut rc_cell_unresolved: Vec<usize> = Vec::new();
        for (idx, &(_, entry, inline)) in rc_cell_entries.iter().enumerate() {
            match inline.op {
                StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString => {
                    if let Some(ty) = entry.result {
                        rc_cell_by_direct_ty.entry(ty).or_default().push(idx);
                    }
                }
                StandardOperation::RcTryUnwrap => {
                    if let Some(&ty) = entry.arguments.first() {
                        rc_cell_by_direct_ty.entry(ty).or_default().push(idx);
                    }
                }
                StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut => {
                    if let Some(&arg) = entry.arguments.first() {
                        if let Some(pointee) = extras
                            .type_cache
                            .and_then(|tc| tc.resolve_pointee_across_tables(arg))
                        {
                            rc_cell_by_pointee_ty
                                .entry(pointee)
                                .or_default()
                                .push((idx, arg));
                        } else {
                            rc_cell_unresolved.push(idx);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut vec_oob_fast = LookupMap::new();
        if let Some(oob) = extras.vec_oob_asserts {
            vec_oob_fast = LookupMap::with_capacity(oob.len());
            for (&k, &v) in oob {
                vec_oob_fast.insert(k, v);
            }
        }
        let mut drop_glue_fast = LookupMap::new();
        if let Some(dg) = extras.drop_glue {
            drop_glue_fast = LookupMap::with_capacity(dg.len());
            for (&ty, name) in dg {
                drop_glue_fast.insert(ty, name.as_str());
            }
        }

        let mut h = Hasher128::new();
        h.write(b"mires.fn_cache.core_loc_meta.v1\0");
        hasher_write_def_set(&mut h, &global_loc_defs);
        hasher_write_u64_set(&mut h, &named_core_crates);
        hasher_write_u64_set(&mut h, &std_core_crates);
        let core_location_meta_hash = h.finish();

        let group_vtables = |vtables: &'a VtableIndex| -> BTreeMap<
            Option<crate::jir::TraitRefKey>,
            Vec<(TypeId, &'a str)>,
        > {
            let mut map: BTreeMap<Option<crate::jir::TraitRefKey>, Vec<(TypeId, &'a str)>> =
                BTreeMap::new();
            for (&(concrete_ty, principal), vt_name) in vtables {
                map.entry(principal)
                    .or_default()
                    .push((concrete_ty, vt_name.as_str()));
            }
            map
        };
        let non_fat_vtables_by_principal =
            group_vtables(str_region.vtables_for(false, base_vtables));
        let fat_vtables_by_principal = group_vtables(str_region.vtables_for(true, base_vtables));

        let obs = base_heap.cache_observable();
        let mut base_heap_boxed_defs = LookupSet::new();
        if let TrackedSet::Exact(set) = obs.boxed_defs {
            base_heap_boxed_defs = LookupSet::with_capacity(set.len());
            for &def in set {
                base_heap_boxed_defs.insert(def);
            }
        }
        let mut base_heap_raw_proj_defs =
            LookupSet::with_capacity(obs.raw_field_projected_defs.len());
        for &def in obs.raw_field_projected_defs {
            base_heap_raw_proj_defs.insert(def);
        }
        let mut base_heap_slot_mut_boxed_defs =
            LookupSet::with_capacity(obs.slot_mutated_boxed_defs.len());
        for &def in obs.slot_mutated_boxed_defs {
            base_heap_slot_mut_boxed_defs.insert(def);
        }
        let mut base_heap_vec_ty_flags: LookupMap<TypeId, u8> = LookupMap::new();
        for &ty in obs.packed_arr_vec_types {
            *base_heap_vec_ty_flags.entry(ty).or_insert(0) |= 1 << 0;
        }
        for &ty in obs.smi_arr_vec_types {
            *base_heap_vec_ty_flags.entry(ty).or_insert(0) |= 1 << 1;
        }
        for &ty in obs.bare_arr_vec_types {
            *base_heap_vec_ty_flags.entry(ty).or_insert(0) |= 1 << 2;
        }
        for &ty in obs.unboxed_box_types {
            *base_heap_vec_ty_flags.entry(ty).or_insert(0) |= 1 << 3;
        }
        let mut base_heap_smi_u32_by_ty: LookupMap<TypeId, Vec<u32>> = LookupMap::new();
        for &(ty, field) in obs.smi_u32_fields {
            base_heap_smi_u32_by_ty.entry(ty).or_default().push(field);
        }
        let mut base_heap_split_i64_by_ty: LookupMap<TypeId, Vec<u32>> = LookupMap::new();
        for &(ty, field) in obs.split_i64_fields {
            base_heap_split_i64_by_ty.entry(ty).or_default().push(field);
        }
        let mut base_heap_param_masks: LookupMap<&'a str, [u8; 40]> = LookupMap::new();
        for (name, &v) in base_heap.identity_free_array_params() {
            base_heap_param_masks
                .entry(name.as_str())
                .or_insert([0u8; 40])[0..8]
                .copy_from_slice(&v.to_le_bytes());
        }
        for (name, &v) in &obs.addr_free_ref_params.no_addr_no_ret {
            base_heap_param_masks
                .entry(name.as_str())
                .or_insert([0u8; 40])[8..16]
                .copy_from_slice(&v.to_le_bytes());
        }
        for (name, &v) in &obs.addr_free_ref_params.no_addr_may_ret {
            base_heap_param_masks
                .entry(name.as_str())
                .or_insert([0u8; 40])[16..24]
                .copy_from_slice(&v.to_le_bytes());
        }
        for (name, &v) in &obs.addr_free_ref_params.offset0_only_read {
            base_heap_param_masks
                .entry(name.as_str())
                .or_insert([0u8; 40])[24..32]
                .copy_from_slice(&v.to_le_bytes());
        }
        for (name, &v) in &obs.addr_free_ref_params.offset0_only_rw {
            base_heap_param_masks
                .entry(name.as_str())
                .or_insert([0u8; 40])[32..40]
                .copy_from_slice(&v.to_le_bytes());
        }
        let mut base_heap_unsize_vtables_by_ty: LookupMap<TypeId, Vec<(Option<DefinitionId>, u8)>> =
            LookupMap::new();
        for (&(ty, principal), &mask) in obs.unsize_vtables {
            base_heap_unsize_vtables_by_ty
                .entry(ty)
                .or_default()
                .push((principal, mask));
        }
        let mut base_heap_ext_all_mask = 0u8;
        let mut base_heap_ext_ty_flags: LookupMap<TypeId, u8> = LookupMap::new();
        let mut base_heap_noop_drop_dyn_principals = LookupSet::new();
        let mut base_pw_escaped_raw_byte_structs = LookupSet::new();
        if let Some(ext) = obs.ext {
            match &ext.vec_internally_accessed {
                TrackedSet::All => base_heap_ext_all_mask |= 1 << 0,
                TrackedSet::Exact(set) => {
                    for &ty in set {
                        *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 0;
                    }
                }
            }
            match &ext.vec_from_raw_disqualified {
                TrackedSet::All => base_heap_ext_all_mask |= 1 << 1,
                TrackedSet::Exact(set) => {
                    for &ty in set {
                        *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 1;
                    }
                }
            }
            match &ext.rc_retyped {
                TrackedSet::All => base_heap_ext_all_mask |= 1 << 2,
                TrackedSet::Exact(set) => {
                    for &ty in set {
                        *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 2;
                    }
                }
            }
            match &ext.native_rc.raw_map_handles {
                TrackedSet::All => base_heap_ext_all_mask |= 1 << 3,
                TrackedSet::Exact(set) => {
                    for &ty in set {
                        *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 3;
                    }
                }
            }
            match &ext.native_rc.count_observed_handles {
                TrackedSet::All => base_heap_ext_all_mask |= 1 << 4,
                TrackedSet::Exact(set) => {
                    for &ty in set {
                        *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 4;
                    }
                }
            }
            for &ty in &ext.intrusive_native_rc_types {
                *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 5;
            }
            for &ty in &ext.intrusive_native_rc_pointees {
                *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 6;
            }
            for &ty in &ext.noop_drop_dyn_tys {
                *base_heap_ext_ty_flags.entry(ty).or_insert(0) |= 1 << 7;
            }
            if !ext.noop_drop_dyn_principals.is_empty() {
                base_heap_noop_drop_dyn_principals =
                    LookupSet::with_capacity(ext.noop_drop_dyn_principals.len());
                for &def in &ext.noop_drop_dyn_principals {
                    base_heap_noop_drop_dyn_principals.insert(def);
                }
            }
            if let Some(pw) = ext.ptr_world.as_ref() {
                base_pw_escaped_raw_byte_structs =
                    LookupSet::with_capacity(pw.escaped_raw_byte_structs.len());
                for &def in &pw.escaped_raw_byte_structs {
                    base_pw_escaped_raw_byte_structs.insert(def);
                }
            }
        }

        let base_ptr_world = base_heap.ptr_world().map(|pw| {
            (
                pw,
                extras
                    .precomputed_pw_digest
                    .unwrap_or_else(|| compute_ptr_world_plan_digest(pw)),
            )
        });
        let base_erased_cast = extras
            .erased_cast_facts
            .map(|f| (f, ErasedCastFastLookup::build(f)));
        let base_windowed = extras.base_windowed.map(|w| {
            let mut m = LookupMap::with_capacity(w.len());
            for (k, &v) in w {
                m.insert(k.as_str(), v);
            }
            WindowedFastLookup {
                source: w,
                by_name: m,
            }
        });
        let base_readonly = extras.base_readonly.map(|ro| {
            let mut s = LookupSet::with_capacity(ro.len());
            for k in ro {
                s.insert(k.as_str());
            }
            (ro, s)
        });
        let base_pod_flat = extras.pod_flat.filter(|p| !p.is_empty()).map(|p| {
            let layouts = p.layouts();
            let mut m = LookupMap::with_capacity(layouts.len());
            for (&ty, layout) in layouts {
                m.insert(ty, layout);
            }
            (p, m)
        });
        let base_flat_i64_array = extras.flat_i64_array.filter(|p| !p.is_empty()).map(|p| {
            let mut s = LookupSet::new();
            for ty in p.types() {
                s.insert(ty);
            }
            (p, s)
        });
        let base_flat_fields = extras.flat_fields.filter(|p| !p.is_empty()).map(|p| {
            let mut s = LookupSet::new();
            for ty in p.types() {
                s.insert(ty);
            }
            (p, s)
        });
        let base_soa = extras.soa.filter(|p| !p.is_empty()).map(|p| {
            let layouts = p.layouts();
            let mut m = LookupMap::with_capacity(layouts.len());
            for (&ty, layout) in layouts {
                m.insert(ty, layout);
            }
            (p, m)
        });

        Self {
            core_location_meta_hash,
            base_items: items,
            items_fast,
            base_vec_oob: extras.vec_oob_asserts,
            vec_oob_fast,
            base_drop_glue: extras.drop_glue,
            drop_glue_fast,
            base_repr: repr,
            committed_iter_fast,
            rc_cell_ops_fast,
            map_inline_ops_fast,
            rc_cell_entries,
            rc_cell_by_direct_ty,
            rc_cell_by_pointee_ty,
            rc_cell_unresolved,
            non_fat_vtables_by_principal,
            fat_vtables_by_principal,
            base_heap,
            base_heap_boxed_defs,
            base_heap_raw_proj_defs,
            base_heap_slot_mut_boxed_defs,
            base_heap_vec_ty_flags,
            base_heap_smi_u32_by_ty,
            base_heap_split_i64_by_ty,
            base_heap_param_masks,
            base_heap_unsize_vtables_by_ty,
            base_heap_ext_all_mask,
            base_heap_ext_ty_flags,
            base_heap_noop_drop_dyn_principals,
            base_pw_escaped_raw_byte_structs,
            base_ptr_world,
            base_erased_cast,
            base_windowed,
            base_readonly,
            bounds_fast: extras.bounds_fast,
            base_pod_flat,
            base_flat_i64_array,
            base_flat_fields,
            base_soa,
        }
    }

    #[inline]
    fn item_entry<'b>(&'b self, items: &'b ItemIndex, id: ItemId) -> Option<&'b ItemEntry> {
        if std::ptr::eq(items, self.base_items) {
            self.items_fast.get(&id).copied()
        } else {
            items.get(&id)
        }
    }

    #[inline]
    fn vec_oob_assert(&self, map: &BTreeMap<ItemId, ItemId>, id: ItemId) -> Option<ItemId> {
        if self.base_vec_oob.is_some_and(|b| std::ptr::eq(map, b)) {
            self.vec_oob_fast.get(&id).copied()
        } else {
            map.get(&id).copied()
        }
    }

    #[inline]
    fn drop_glue_name<'b>(&'b self, dg: &'b DropGlueIndex, ty: TypeId) -> Option<&'b str> {
        if self.base_drop_glue.is_some_and(|b| std::ptr::eq(dg, b)) {
            self.drop_glue_fast.get(&ty).copied()
        } else {
            dg.get(&ty).map(String::as_str)
        }
    }

    #[inline]
    fn ptr_world_digest(&self, pw: &PtrWorldPlan) -> Option<Hash128> {
        self.base_ptr_world
            .and_then(|(base_pw, digest)| std::ptr::eq(pw, base_pw).then_some(digest))
    }

    fn vtables_by_principal(
        &self,
        is_fat: bool,
    ) -> &BTreeMap<Option<crate::jir::TraitRefKey>, Vec<(TypeId, &'a str)>> {
        if is_fat {
            &self.fat_vtables_by_principal
        } else {
            &self.non_fat_vtables_by_principal
        }
    }
}

fn hasher_write_def_set(h: &mut Hasher128, set: &BTreeSet<DefinitionId>) {
    h.write(&(set.len() as u64).to_le_bytes());
    for &def in set {
        hash_def_id(h, def);
    }
}

fn hasher_write_u64_set(h: &mut Hasher128, set: &BTreeSet<u64>) {
    h.write(&(set.len() as u64).to_le_bytes());
    for &val in set {
        h.write(&val.to_le_bytes());
    }
}

// -------------------------------------------------------------------------------------------
// Cache 1 key builders: `OptFuncMemCache`
// -------------------------------------------------------------------------------------------

/// Computes the deterministic [`OptFuncKey`] for `run_whole_program_field_effects_prepass`
/// (`thin_lto.b1_field_effects.opt`).
pub(crate) fn compute_field_effects_opt_key<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    opts_digest: Hash128,
    field_effects: &FieldEffects,
    type_cache: &TypeTableHashCache<'a>,
) -> OptFuncKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.opt_fn.field_effects.v2\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&opts_digest.to_bytes());
    hasher.write(&[u8::from(crate::opt::witness::enabled())]);
    hash_str_lp(&mut hasher, name.as_str());
    hash_carrier_policy(&mut hasher, func.carrier_policy());

    let prehashed = type_cache.entry_for(interns);
    let scan = hash_func_and_scan_with_mode(
        &mut hasher,
        &FuncHashCx {
            func: func.as_func(),
            interns,
            hash_origins: true,
            mode: InternsIdMode::IncludeRawIds,
            prehashed: Some(prehashed),
        },
    );
    let (peeled_tys, extra_fn_names) = type_cache.hash_closure_field_effects(
        &mut hasher,
        &scan.root_tys,
        interns,
        InternsIdMode::IncludeRawIds,
    );
    let mut all_fn_names: Vec<&str> = scan.referenced_fn_names;
    if !extra_fn_names.is_empty() {
        all_fn_names.extend(extra_fn_names);
        all_fn_names.sort_unstable();
        all_fn_names.dedup();
    }

    hash_field_effects_slice(
        &mut hasher,
        field_effects,
        func.as_func(),
        interns,
        &peeled_tys,
        &all_fn_names,
    );
    OptFuncKey::from_hash(hasher.finish())
}

fn finish_canonical_func_with_types_digest(
    policy: CarrierPolicy,
    canonical_func_hash: Hash128,
    closure_canon_hash: Hash128,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.phase_c.fn_canon_with_types.v1\0");
    hash_carrier_policy(&mut h, policy);
    h.write(&canonical_func_hash.to_bytes());
    h.write(&closure_canon_hash.to_bytes());
    h.finish()
}

fn finish_prepare_opt_body_and_types_hash(
    policy: CarrierPolicy,
    canonical_func_hash: Hash128,
    raw_ids_func_hash: Hash128,
    closure_canon_hash: Hash128,
    closure_raw_hash: Hash128,
) -> Hash128 {
    let mut h = Hasher128::new();
    hash_carrier_policy(&mut h, policy);
    h.write(&canonical_func_hash.to_bytes());
    h.write(&raw_ids_func_hash.to_bytes());
    h.write(&closure_canon_hash.to_bytes());
    h.write(&closure_raw_hash.to_bytes());
    h.finish()
}

/// Single-pass precomputed digest and dependency summary of a pre-opt `VerifiedFunc<AbiRewritten>`,
/// shared across `effects`, `bounds`, and `compute_prepare_opt_key` so each function is walked
/// once per Phase C batch.
pub(super) struct PrecomputedPreOptFunc<'a> {
    /// Pre-opt carrier policy + canonical/raw body hashes used to detect `unchanged_by_opt`.
    pub(super) carrier_policy: CarrierPolicy,
    pub(super) canonical_func_hash: Hash128,
    pub(super) raw_ids_func_hash: Hash128,
    /// Canonical `(func + type_closure + carrier_policy)` digest for whole-program analysis caches
    /// (`effects`, `bounds`).
    pub(super) canonical_with_types_digest: Hash128,
    /// Raw-ID-sensitive `(func + type_closure + carrier_policy)` digest for `OptFuncKey`.
    pub(super) prepare_opt_body_and_types_hash: Hash128,
    pub(super) adt_defs: Vec<DefinitionId>,
    pub(super) all_callees: Vec<ItemId>,
    pub(super) all_fn_names: Vec<&'a str>,
    pub(super) referenced_static_defs: Vec<DefinitionId>,
}

/// Precomputes canonical and raw-ID digests + `prepare_opt` dependency sets for one pre-opt
/// function in a single IR walk and single type-closure BFS, reusing caller-owned scratch buffers.
pub(super) fn precompute_pre_opt_func_with_scratch<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    scratch: &mut TypeWalkScratch,
) -> PrecomputedPreOptFunc<'a> {
    let prehashed = type_cache.entry_for(interns);
    let mut canon_h = Hasher128::new();
    let mut raw_h = Hasher128::new();
    let mut root_tys = std::mem::take(&mut scratch.root_tys);
    root_tys.clear();
    let mut scan = FuncScanRefs {
        mode: FuncScanMode::PrepareOpt,
        root_tys,
        ..FuncScanRefs::default()
    };
    hash_func_and_scan_dual_into(
        &mut canon_h,
        Some(&mut raw_h),
        &FuncDualHashCx {
            func: func.as_func(),
            interns,
            hash_origins: true,
            prehashed: Some(prehashed),
        },
        &mut scan,
    );
    let canonical_func_hash = canon_h.finish();
    let raw_ids_func_hash = raw_h.finish();

    let mut closure_canon_h = Hasher128::new();
    let mut closure_raw_h = Hasher128::new();
    let (adt_defs, extra_item_ids, extra_fn_names) = type_cache
        .hash_closure_prepare_opt_dual_with_scratch(
            &mut closure_canon_h,
            &mut closure_raw_h,
            &scan.root_tys,
            interns,
            scratch,
        );
    scratch.root_tys = scan.root_tys;
    let closure_canon_hash = closure_canon_h.finish();
    let closure_raw_hash = closure_raw_h.finish();

    let mut all_callees = scan.direct_callees;
    if !extra_item_ids.is_empty() {
        all_callees.extend(extra_item_ids);
        all_callees.sort_unstable();
        all_callees.dedup();
    }
    let mut all_fn_names: Vec<&'a str> = scan.referenced_fn_names;
    if !extra_fn_names.is_empty() {
        all_fn_names.extend(extra_fn_names);
        all_fn_names.sort_unstable();
        all_fn_names.dedup();
    }

    let policy = func.carrier_policy();
    PrecomputedPreOptFunc {
        carrier_policy: policy,
        canonical_func_hash,
        raw_ids_func_hash,
        canonical_with_types_digest: finish_canonical_func_with_types_digest(
            policy,
            canonical_func_hash,
            closure_canon_hash,
        ),
        prepare_opt_body_and_types_hash: finish_prepare_opt_body_and_types_hash(
            policy,
            canonical_func_hash,
            raw_ids_func_hash,
            closure_canon_hash,
            closure_raw_hash,
        ),
        adt_defs,
        all_callees,
        all_fn_names,
        referenced_static_defs: scan.referenced_static_defs,
    }
}

/// Precomputes canonical and raw-ID digests + `prepare_opt` dependency sets for one pre-opt
/// function in a single IR walk and single type-closure BFS.
pub(super) fn precompute_pre_opt_func<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
) -> PrecomputedPreOptFunc<'a> {
    let mut scratch = TypeWalkScratch::new();
    precompute_pre_opt_func_with_scratch(func, interns, type_cache, &mut scratch)
}

/// Single-hasher raw-ID walk of [`Func`] with zero [`Interns`] string/bytes/source-fact lookups.
///
/// Valid strictly when paired with a pinning [`PrehashedInterns::instance_id`] (which guarantees
/// identical immutable [`Interns`] tables ABA-safely).
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive single-hasher raw-ID walk over Func and nested IR enums under deny(wildcard_enum_match_arm)"
)]
fn hash_func_raw_only(h: &mut Hasher128, func: &Func, hash_origins: bool) {
    fn hash_const_raw(h: &mut Hasher128, tree: &ConstTree) {
        match tree {
            ConstTree::Unit => h.write(&[0]),
            ConstTree::Scalar { bits, width } => {
                h.write(&[1]);
                h.write(&bits.to_le_bytes());
                hash_std(h, width);
            }
            ConstTree::Str(id) => {
                h.write(&[2]);
                h.write(&id.0.to_le_bytes());
            }
            ConstTree::Aggregate(fields) => {
                h.write(&[3]);
                h.write(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    hash_const_raw(h, f);
                }
            }
            ConstTree::Variant { variant, fields } => {
                h.write(&[4]);
                h.write(&variant.0.to_le_bytes());
                h.write(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    hash_const_raw(h, f);
                }
            }
            ConstTree::Reference(inner) => {
                h.write(&[5]);
                hash_const_raw(h, inner);
            }
            ConstTree::Slice(elems) => {
                h.write(&[6]);
                h.write(&(elems.len() as u64).to_le_bytes());
                for e in elems {
                    hash_const_raw(h, e);
                }
            }
            ConstTree::Global { target, offset } => {
                h.write(&[7]);
                match *target {
                    GlobalReference::Function(dir) => {
                        h.write(&[0]);
                        hash_item_id(h, dir.item);
                        h.write(&dir.link_name.0.to_le_bytes());
                    }
                    GlobalReference::Static(sref) => {
                        h.write(&[1]);
                        hash_def_id(h, sref.definition);
                        h.write(&sref.link_name.0.to_le_bytes());
                    }
                    GlobalReference::Type(ty) => {
                        h.write(&[2]);
                        h.write(&ty.0.to_le_bytes());
                    }
                }
                h.write(&offset.to_le_bytes());
            }
            ConstTree::Address(addr) => {
                h.write(&[8]);
                h.write(&addr.to_le_bytes());
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                h.write(&[9]);
                hash_const_raw(h, data);
                h.write(&concrete.0.to_le_bytes());
                h.write(&vtable.0.to_le_bytes());
            }
            ConstTree::SliceAddress { address, length } => {
                h.write(&[10]);
                h.write(&address.to_le_bytes());
                h.write(&length.to_le_bytes());
            }
            ConstTree::StaticField { target, path } => {
                h.write(&[11]);
                hash_def_id(h, target.definition);
                h.write(&target.link_name.0.to_le_bytes());
                h.write(&((1 + path.rest.len()) as u64).to_le_bytes());
                for step in std::iter::once(&path.first).chain(path.rest.iter()) {
                    match *step {
                        StaticStep::Field(s) => {
                            h.write(&[0]);
                            h.write(&s.0.to_le_bytes());
                        }
                        StaticStep::Index(i) => {
                            h.write(&[1]);
                            h.write(&i.to_le_bytes());
                        }
                    }
                }
            }
            ConstTree::StaticSlice {
                target,
                path,
                start,
                length,
            } => {
                h.write(&[12]);
                hash_def_id(h, target.definition);
                h.write(&target.link_name.0.to_le_bytes());
                h.write(&(path.len() as u64).to_le_bytes());
                for step in path {
                    match *step {
                        StaticStep::Field(s) => {
                            h.write(&[0]);
                            h.write(&s.0.to_le_bytes());
                        }
                        StaticStep::Index(i) => {
                            h.write(&[1]);
                            h.write(&i.to_le_bytes());
                        }
                    }
                }
                h.write(&start.to_le_bytes());
                h.write(&length.to_le_bytes());
            }
            ConstTree::ConstSlot { index, elements } => {
                h.write(&[13]);
                h.write(&index.to_le_bytes());
                h.write(&(elements.len() as u64).to_le_bytes());
                for e in elements {
                    hash_const_raw(h, e);
                }
            }
        }
    }

    fn hash_host_raw(h: &mut Hasher128, payload: &HostPayload) {
        match payload {
            HostPayload::Extern(id) => {
                h.write(&[0]);
                h.write(&id.0.to_le_bytes());
            }
            HostPayload::Block(id) => {
                h.write(&[1]);
                h.write(&id.0.to_le_bytes());
            }
            HostPayload::Marker {
                section,
                def,
                helpers,
            } => {
                h.write(&[2]);
                h.write(&section.0.to_le_bytes());
                hash_def_id(h, *def);
                h.write(&(helpers.len() as u64).to_le_bytes());
                for &(key, helper) in helpers {
                    h.write(&key.0.to_le_bytes());
                    hash_item_id(h, helper.item);
                    h.write(&helper.link_name.0.to_le_bytes());
                }
            }
            HostPayload::Map { marker } => {
                h.write(&[3]);
                h.write(&marker.0.to_le_bytes());
            }
        }
    }

    fn hash_caller_loc_raw(h: &mut Hasher128, loc: CallerLocation) {
        match loc {
            CallerLocation::None => h.write(&[0]),
            CallerLocation::Forward => h.write(&[1]),
            CallerLocation::Site(id) => {
                h.write(&[2]);
                h.write(&id.0.to_le_bytes());
            }
            CallerLocation::NotTracked => h.write(&[3]),
        }
    }

    fn hash_root_path_raw(h: &mut Hasher128, root: Root, path: &[Proj]) {
        match root {
            Root::Value(v) => {
                h.write(&[0]);
                h.write(&v.0.to_le_bytes());
            }
            Root::Cell(c) => {
                h.write(&[1]);
                h.write(&c.0.to_le_bytes());
            }
        }
        h.write(&(path.len() as u64).to_le_bytes());
        for proj in path {
            match *proj {
                Proj::Deref => h.write(&[0]),
                Proj::Field { field, ty } => {
                    h.write(&[1]);
                    h.write(&field.to_le_bytes());
                    h.write(&ty.0.to_le_bytes());
                }
                Proj::Index(v) => {
                    h.write(&[2]);
                    h.write(&v.0.to_le_bytes());
                }
                Proj::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                } => {
                    h.write(&[3]);
                    h.write(&offset.to_le_bytes());
                    h.write(&min_length.to_le_bytes());
                    h.write(&[u8::from(from_end)]);
                }
                Proj::Subslice { from, to, from_end } => {
                    h.write(&[4]);
                    h.write(&from.to_le_bytes());
                    h.write(&to.to_le_bytes());
                    h.write(&[u8::from(from_end)]);
                }
                Proj::Downcast { variant } => {
                    h.write(&[5]);
                    h.write(&variant.to_le_bytes());
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive match over every OpKind variant under deny(wildcard_enum_match_arm)"
    )]
    fn hash_op_raw(h: &mut Hasher128, op: &Op, hash_origins: bool) {
        hash_opt_u32(h, op.result.map(|v| v.0));
        if hash_origins {
            h.write(&op.origin.0.to_le_bytes());
        }
        match &op.kind {
            OpKind::Const(tree) => {
                h.write(&[0]);
                hash_const_raw(h, tree);
            }
            OpKind::Copy(v) => {
                h.write(&[1]);
                h.write(&v.0.to_le_bytes());
            }
            OpKind::Move(v) => {
                h.write(&[2]);
                h.write(&v.0.to_le_bytes());
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                h.write(&[3]);
                h.write(&ty.0.to_le_bytes());
                h.write(&variant.to_le_bytes());
                hash_opt_u32(h, *active_field);
                h.write(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    h.write(&f.0.to_le_bytes());
                }
            }
            OpKind::Repeat { v, count } => {
                h.write(&[4]);
                h.write(&v.0.to_le_bytes());
                h.write(&count.to_le_bytes());
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                h.write(&[5]);
                h.write(&base.0.to_le_bytes());
                hash_opt_u32(h, *variant);
                h.write(&field.to_le_bytes());
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                h.write(&[6]);
                h.write(&base.0.to_le_bytes());
                hash_opt_u32(h, *variant);
                h.write(&field.to_le_bytes());
                h.write(&v.0.to_le_bytes());
            }
            OpKind::Discriminant(v) => {
                h.write(&[7]);
                h.write(&v.0.to_le_bytes());
            }
            OpKind::SetDiscriminant { base, variant } => {
                h.write(&[8]);
                h.write(&base.0.to_le_bytes());
                h.write(&variant.to_le_bytes());
            }
            OpKind::CellAlloc(c) => {
                h.write(&[9]);
                h.write(&c.0.to_le_bytes());
            }
            OpKind::CellLoad(c) => {
                h.write(&[10]);
                h.write(&c.0.to_le_bytes());
            }
            OpKind::CellStore { cell, v } => {
                h.write(&[11]);
                h.write(&cell.0.to_le_bytes());
                h.write(&v.0.to_le_bytes());
            }
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => {
                h.write(&[12, u8::from(*mutable)]);
                hash_root_path_raw(h, *root, path);
            }
            OpKind::RawView {
                root,
                path,
                mutable,
            } => {
                h.write(&[13, u8::from(*mutable)]);
                hash_root_path_raw(h, *root, path);
            }
            OpKind::SliceView { ptr, len } => {
                h.write(&[14]);
                h.write(&ptr.0.to_le_bytes());
                h.write(&len.0.to_le_bytes());
            }
            OpKind::Deref(v) => {
                h.write(&[15]);
                h.write(&v.0.to_le_bytes());
            }
            OpKind::StoreThrough { ptr, v } => {
                h.write(&[16]);
                h.write(&ptr.0.to_le_bytes());
                h.write(&v.0.to_le_bytes());
            }
            OpKind::Binary { op, l, r, ty } => {
                h.write(&[17]);
                hash_binary_op(h, *op);
                h.write(&l.0.to_le_bytes());
                h.write(&r.0.to_le_bytes());
                h.write(&ty.0.to_le_bytes());
            }
            OpKind::Unary { op, v, ty } => {
                h.write(&[18]);
                hash_unary_op(h, *op);
                h.write(&v.0.to_le_bytes());
                h.write(&ty.0.to_le_bytes());
            }
            OpKind::Cast { kind, v, from, to } => {
                h.write(&[19]);
                hash_cast_kind(h, *kind);
                h.write(&v.0.to_le_bytes());
                h.write(&from.0.to_le_bytes());
                h.write(&to.0.to_le_bytes());
            }
            OpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => {
                h.write(&[20]);
                match *callee {
                    RCallee::Direct { item, link_name } => {
                        h.write(&[0]);
                        hash_item_id(h, item);
                        h.write(&link_name.0.to_le_bytes());
                    }
                    RCallee::Foreign { definition, symbol } => {
                        h.write(&[1]);
                        hash_def_id(h, definition);
                        h.write(&symbol.0.to_le_bytes());
                    }
                    RCallee::Indirect {
                        function,
                        signature,
                    } => {
                        h.write(&[2]);
                        h.write(&function.0.to_le_bytes());
                        h.write(&signature.0.to_le_bytes());
                    }
                    RCallee::Virtual { slot, receiver } => {
                        h.write(&[3]);
                        h.write(&slot.to_le_bytes());
                        h.write(&receiver.0.to_le_bytes());
                    }
                    RCallee::Runtime { member, sysroot } => {
                        h.write(&[4, u8::from(sysroot)]);
                        h.write(&member.0.to_le_bytes());
                    }
                    RCallee::Nop => h.write(&[5]),
                }
                h.write(&(args.len() as u64).to_le_bytes());
                for a in args {
                    h.write(&a.0.to_le_bytes());
                }
                hash_caller_loc_raw(h, *track_caller);
                match semantic {
                    CallSemantic::Ordinary => h.write(&[0]),
                    CallSemantic::Standard(op) => {
                        h.write(&[1]);
                        hash_std(h, op);
                    }
                    CallSemantic::Host(payload) => {
                        h.write(&[2]);
                        hash_host_raw(h, payload);
                    }
                    CallSemantic::RawParts => h.write(&[3]),
                    CallSemantic::GlobalAllocator => h.write(&[4]),
                }
            }
            OpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => {
                h.write(&[21]);
                h.write(&name.0.to_le_bytes());
                h.write(&(types.len() as u64).to_le_bytes());
                for &ty in types {
                    h.write(&ty.0.to_le_bytes());
                }
                match fallback {
                    Some(dir) => {
                        h.write(&[1]);
                        hash_item_id(h, dir.item);
                        h.write(&dir.link_name.0.to_le_bytes());
                    }
                    None => h.write(&[0]),
                }
                h.write(&(args.len() as u64).to_le_bytes());
                for a in args {
                    h.write(&a.0.to_le_bytes());
                }
                hash_caller_loc_raw(h, *track_caller);
            }
            OpKind::Host { payload, args } => {
                h.write(&[22]);
                hash_host_raw(h, payload);
                h.write(&(args.len() as u64).to_le_bytes());
                for a in args {
                    h.write(&a.0.to_le_bytes());
                }
            }
            OpKind::Drop { root, path, glue } => {
                h.write(&[23]);
                hash_root_path_raw(h, *root, path);
                match *glue {
                    DropGlue::None => h.write(&[0]),
                    DropGlue::Direct(dir) => {
                        h.write(&[1]);
                        hash_item_id(h, dir.item);
                        h.write(&dir.link_name.0.to_le_bytes());
                    }
                    DropGlue::Dynamic => h.write(&[2]),
                }
            }
            OpKind::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => {
                h.write(&[24, u8::from(*expected)]);
                h.write(&cond.0.to_le_bytes());
                hash_assert_msg(h, msg);
                hash_caller_loc_raw(h, *track_caller);
            }
            OpKind::SpillRead(slot) => {
                h.write(&[25]);
                h.write(&slot.get().to_le_bytes());
            }
            OpKind::SpillWrite { index, v } => {
                h.write(&[26]);
                h.write(&index.get().to_le_bytes());
                h.write(&v.0.to_le_bytes());
            }
            OpKind::NativeMap(op) => {
                h.write(&[27]);
                hash_std(h, op.as_ref());
            }
            OpKind::VtableEq { fat, vtable } => {
                h.write(&[28]);
                h.write(&fat.0.to_le_bytes());
                h.write(&vtable.0.to_le_bytes());
            }
            OpKind::NativeRc(op) => {
                h.write(&[29]);
                hash_std(h, op.as_ref());
            }
            OpKind::NativeVec(op) => {
                h.write(&[30]);
                hash_std(h, op.as_ref());
            }
            OpKind::SoaVec(op) => {
                h.write(&[31]);
                hash_std(h, op.as_ref());
            }
        }
    }

    hash_item_id(h, func.item);
    hash_abi_signature(h, func.sig.abi);
    h.write(&(func.sig.arguments.len() as u64).to_le_bytes());
    for &arg_ty in &func.sig.arguments {
        h.write(&arg_ty.0.to_le_bytes());
    }
    h.write(&func.sig.result.0.to_le_bytes());
    h.write(&(func.values.len() as u64).to_le_bytes());
    for vdef in &func.values {
        h.write(&vdef.ty.0.to_le_bytes());
        h.write(&[vdef.carrier as u8]);
        if hash_origins {
            h.write(&vdef.origin.0.to_le_bytes());
        }
    }
    h.write(&(func.cells.len() as u64).to_le_bytes());
    for cdef in &func.cells {
        h.write(&cdef.ty.0.to_le_bytes());
        h.write(&[u8::from(cdef.boxed), u8::from(cdef.preserve_identity)]);
        if hash_origins {
            h.write(&cdef.origin.0.to_le_bytes());
        }
    }
    h.write(&(func.blocks.len() as u64).to_le_bytes());
    for block in &func.blocks {
        h.write(&(block.params.len() as u64).to_le_bytes());
        for p in &block.params {
            h.write(&p.0.to_le_bytes());
        }
        h.write(&(block.plain_ops.len() as u64).to_le_bytes());
        for op in &block.plain_ops {
            hash_op_raw(h, op, hash_origins);
        }
        match &block.term {
            RTerm::Goto(target) => {
                h.write(&[0]);
                hash_block_target(h, target);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                h.write(&[1]);
                h.write(&scrut.0.to_le_bytes());
                h.write(&scrut_ty.0.to_le_bytes());
                h.write(&(cases.len() as u64).to_le_bytes());
                for case in cases {
                    h.write(&case.value.to_le_bytes());
                    hash_block_target(h, &case.target);
                }
                hash_block_target(h, default);
            }
            RTerm::Return(val) => {
                h.write(&[2]);
                hash_opt_u32(h, val.map(|v| v.0));
            }
            RTerm::Unreachable => h.write(&[3]),
            RTerm::Throw(val) => {
                h.write(&[4]);
                hash_opt_u32(h, val.map(|v| v.0));
            }
            RTerm::Invoke { op, normal, unwind } => {
                h.write(&[5]);
                hash_op_raw(h, op, hash_origins);
                hash_block_target(h, normal);
                hash_block_target(h, unwind);
            }
        }
    }
}

/// Computes the raw-ID-only hash stream matching `CachedOptPostMeta::post_opt_raw_ids_func_hash`,
/// used after O(|ops|) `Interns`-ID remapping of a canon-cached post-opt function.
pub(super) fn compute_func_raw_ids_hash(
    func: &Func,
    interns: &Interns,
    type_cache: &TypeTableHashCache<'_>,
) -> Hash128 {
    let prehashed = type_cache.entry_for(interns);
    let mut canon_h = Hasher128::new();
    let mut raw_h = Hasher128::new();
    let mut scan = FuncScanRefs {
        mode: FuncScanMode::HashOnly,
        ..FuncScanRefs::default()
    };
    hash_func_and_scan_dual_into(
        &mut canon_h,
        Some(&mut raw_h),
        &FuncDualHashCx {
            func,
            interns,
            hash_origins: true,
            prehashed: Some(prehashed),
        },
        &mut scan,
    );
    raw_h.finish()
}

/// Computes a zero-BFS, single-hasher cache key for [`CachedPreOptScan`] in
/// [`PhaseCAnalysesMemCache`] using the monotonic [`PrehashedInterns::instance_id`] (which pins
/// the entire immutable [`Interns`] table ABA-safely) plus a raw-ID body digest.
pub(super) fn compute_pre_opt_scan_cache_key_with_scratch<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    _scratch: &mut TypeWalkScratch,
) -> Hash128 {
    let prehashed = type_cache.entry_for(interns);
    let mut key_h = Hasher128::new();
    key_h.write(b"mires.phase_c.pre_opt_scan.v2\0");
    key_h.write(&prehashed.instance_id().to_le_bytes());
    hash_carrier_policy(&mut key_h, func.carrier_policy());
    hash_func_raw_only(&mut key_h, func.as_func(), true);
    key_h.finish()
}

/// Fast single-hasher key for [`PhaseCAnalysesMemCache::post_dce_post_meta`] valid when the
/// function's immutable [`Interns`] instance matches a previous link (zero string/type lookups).
pub(super) fn compute_post_dce_post_meta_fast_key<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    body_ref: Option<mires_object::item::BodyRef<'_>>,
) -> Hash128 {
    let prehashed = type_cache.entry_for(interns);
    let drop_glue_ty = body_ref.and_then(|br| match br.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
        _ => None,
    });
    let body_sig = body_ref.and_then(|br| br.fn_signature());
    let mut key_h = Hasher128::new();
    key_h.write(b"mires.phase_c.post_dce_post_meta.fast.v1\0");
    key_h.write(&exe_fingerprint().to_bytes());
    hash_str_lp(&mut key_h, name.as_str());
    key_h.write(&prehashed.instance_id().to_le_bytes());
    hash_carrier_policy(&mut key_h, func.carrier_policy());
    hash_func_raw_only(&mut key_h, func.as_func(), true);
    match body_ref {
        Some(_) => {
            key_h.write(&[1]);
            key_h.write(&hash_body_ref_extra_roots(drop_glue_ty, body_sig).to_bytes());
        }
        None => key_h.write(&[0]),
    }
    key_h.finish()
}

/// Canonical `(func + type_closure)` digest of a [`PreAbi`] function, used by incremental
/// economic-group ABI screening so unchanged functions in a recompiled CGU keep identical digests.
pub(super) fn hash_pre_abi_func_with_types_canonical<'a>(
    func: &mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    scratch: &mut TypeWalkScratch,
) -> Hash128 {
    let prehashed = type_cache.entry_for(interns);
    let mut canon_h = Hasher128::new();
    let mut root_tys = std::mem::take(&mut scratch.root_tys);
    root_tys.clear();
    let mut scan = FuncScanRefs {
        mode: FuncScanMode::PostDceKey,
        root_tys,
        ..FuncScanRefs::default()
    };
    hash_func_and_scan_dual_into(
        &mut canon_h,
        None,
        &FuncDualHashCx {
            func: func.as_func(),
            interns,
            hash_origins: false,
            prehashed: Some(prehashed),
        },
        &mut scan,
    );
    scan.root_tys.sort_unstable();
    scan.root_tys.dedup();
    let mut closure_h = Hasher128::new();
    let mut raw_dummy = Hasher128::new();
    let _ = type_cache.hash_closure_prepare_opt_dual_with_scratch(
        &mut closure_h,
        &mut raw_dummy,
        &scan.root_tys,
        interns,
        scratch,
    );
    scratch.root_tys = scan.root_tys;
    let mut out = Hasher128::new();
    out.write(b"mires.abi_screen.pre_abi_fn.v1\0");
    out.write(&canon_h.finish().to_bytes());
    out.write(&closure_h.finish().to_bytes());
    out.finish()
}

/// Hashes every publicly observable field of an [`AbiPlan`] used by local ABI screening and
/// lowering (`flat_map`, `touched`, `clones`, `synthetic_items`, `call_retargets`, `spill_names`,
/// `sentinel_err`). Callers screening groups must fail closed if `site_retargeted_callers` is
/// non-empty.
pub(super) fn hash_abi_plan_full(hasher: &mut Hasher128, plan: &AbiPlan) {
    hasher.write(&(plan.flat_map().len() as u64).to_le_bytes());
    for (&id, sig) in plan.flat_map() {
        hash_item_id(hasher, id);
        hash_flat_sig(hasher, sig);
        match plan.source_name(id) {
            Some(src) => {
                hasher.write(&[1]);
                hash_str_lp(hasher, src.as_str());
            }
            None => hasher.write(&[0]),
        }
    }
    hasher.write(&(plan.touched_names().len() as u64).to_le_bytes());
    for name in plan.touched_names() {
        hash_str_lp(hasher, name.as_str());
    }
    hasher.write(&(plan.clones().len() as u64).to_le_bytes());
    for (clone_name, src_name) in plan.clones() {
        hash_str_lp(hasher, clone_name.as_str());
        hash_str_lp(hasher, src_name.as_str());
    }
    hasher.write(&(plan.synthetic_items.len() as u64).to_le_bytes());
    for (clone_name, &id) in &plan.synthetic_items {
        hash_str_lp(hasher, clone_name.as_str());
        hash_item_id(hasher, id);
    }
    let retargeted: Vec<&JsName> = plan.retargeted_callers().collect();
    hasher.write(&(retargeted.len() as u64).to_le_bytes());
    for caller in retargeted {
        hash_str_lp(hasher, caller.as_str());
        let rt = plan.call_retargets(caller);
        hasher.write(&(rt.len() as u64).to_le_bytes());
        for (&id, target) in rt {
            hash_item_id(hasher, id);
            hash_str_lp(hasher, target.as_str());
        }
    }
    let spills = plan.spill_names();
    hasher.write(&(spills.len() as u64).to_le_bytes());
    for s in spills {
        hash_str_lp(hasher, s.as_str());
    }
    match plan.sentinel_err_name() {
        Some(se) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, se.as_str());
        }
        None => hasher.write(&[0]),
    }
}

/// Converts a freshly scanned [`PrecomputedPreOptFunc`] into an owned [`CachedPreOptScan`] for
/// storage in [`PhaseCAnalysesMemCache::pre_opt_scans`].
pub(super) fn precompute_pre_opt_scan_owned_with_scratch<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    scratch: &mut TypeWalkScratch,
) -> CachedPreOptScan {
    let pre = precompute_pre_opt_func_with_scratch(func, interns, type_cache, scratch);
    CachedPreOptScan {
        carrier_policy: pre.carrier_policy,
        canonical_func_hash: pre.canonical_func_hash,
        raw_ids_func_hash: pre.raw_ids_func_hash,
        canonical_with_types_digest: pre.canonical_with_types_digest,
        prepare_opt_body_and_types_hash: pre.prepare_opt_body_and_types_hash,
        adt_defs: pre.adt_defs,
        all_callees: pre.all_callees,
        all_fn_names: pre
            .all_fn_names
            .into_iter()
            .map(|s| JsName::new(s.to_owned()))
            .collect(),
        referenced_static_defs: pre.referenced_static_defs,
    }
}

#[inline]
fn hash_body_ref_extra_roots(
    drop_glue_ty: Option<TypeId>,
    body_sig: Option<&Signature>,
) -> Hash128 {
    let mut h = Hasher128::new();
    match drop_glue_ty {
        Some(ty) => {
            h.write(&[1]);
            h.write(&ty.0.to_le_bytes());
        }
        None => h.write(&[0]),
    }
    match body_sig {
        Some(sig) => {
            h.write(&[1]);
            h.write(&(sig.arguments.len() as u64).to_le_bytes());
            for &ty in &sig.arguments {
                h.write(&ty.0.to_le_bytes());
            }
            h.write(&sig.result.0.to_le_bytes());
        }
        None => h.write(&[0]),
    }
    h.finish()
}

/// Computes a zero-allocation, zero-BFS key for caching [`CachedOptPostMeta`] of a
/// `post_dce`-mutated function whenever every `TypeId` directly mentioned by `func` (and optional
/// `body_ref`) is already covered by the pre-`post_dce` [`OwnedTypeClosure::visited_tys`].
///
/// Fails closed (`None`) if `post_dce` introduced any `TypeId` outside `prev_closure.visited_tys`.
pub(super) fn compute_post_dce_post_meta_key_with_scratch<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    prev_closure: &OwnedTypeClosure,
    body_ref: Option<mires_object::item::BodyRef<'_>>,
    scratch: &mut TypeWalkScratch,
) -> Option<Hash128> {
    let prehashed = type_cache.entry_for(interns);
    let mut canon_h = Hasher128::new();
    let mut raw_h = Hasher128::new();
    let mut root_tys = std::mem::take(&mut scratch.root_tys);
    root_tys.clear();
    let mut scan = FuncScanRefs {
        mode: FuncScanMode::PostDceKey,
        root_tys,
        ..FuncScanRefs::default()
    };
    hash_func_and_scan_dual_into(
        &mut canon_h,
        Some(&mut raw_h),
        &FuncDualHashCx {
            func: func.as_func(),
            interns,
            hash_origins: true,
            prehashed: Some(prehashed),
        },
        &mut scan,
    );
    let drop_glue_ty = body_ref.and_then(|br| match br.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
        _ => None,
    });
    let body_sig = body_ref.and_then(|br| br.fn_signature());
    if let Some(ty) = drop_glue_ty {
        scan.root_tys.push(ty);
    }
    if let Some(sig) = body_sig {
        scan.root_tys.extend_from_slice(&sig.arguments);
        scan.root_tys.push(sig.result);
    }
    let covered = &prev_closure.visited_tys;
    let mut last_ok: Option<TypeId> = None;
    let mut all_covered = true;
    for &ty in &scan.root_tys {
        if last_ok == Some(ty) {
            continue;
        }
        if covered.binary_search(&ty).is_ok() {
            last_ok = Some(ty);
        } else {
            all_covered = false;
            break;
        }
    }
    scratch.root_tys = scan.root_tys;
    if !all_covered {
        return None;
    }
    let mut key_h = Hasher128::new();
    key_h.write(b"mires.phase_c.post_dce_post_meta.v2\0");
    key_h.write(&exe_fingerprint().to_bytes());
    hash_str_lp(&mut key_h, name.as_str());
    hash_carrier_policy(&mut key_h, func.carrier_policy());
    key_h.write(&canon_h.finish().to_bytes());
    key_h.write(&raw_h.finish().to_bytes());
    key_h.write(&prev_closure.closure_canon_hash.to_bytes());
    match body_ref {
        Some(_) => {
            key_h.write(&[1]);
            key_h.write(&hash_body_ref_extra_roots(drop_glue_ty, body_sig).to_bytes());
        }
        None => key_h.write(&[0]),
    }
    Some(key_h.finish())
}

/// Computes post-opt canonical digests, owned IR scan metadata, and cached canonical type closure
/// for `OptFuncPostMeta`, enabling `ascii`, `post_dce`, `compute_thin_lto_recursive_fns_jir`, and
/// `compute_fn_lower_key` to skip re-walking post-opt `Func`s and type tables on `OptFuncMemCache`
/// hits.
///
/// When `body_ref` is `Some`, merges `DropGlue::ty` and `body_ref.fn_signature()` types into
/// `owned_scan.root_tys` and `owned_closure` so `compute_fn_lower_key` never falls back to a
/// redundant `hash_closure_full` BFS for ABI-flattened or unused-arg functions.
pub(super) fn compute_opt_post_meta<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    pre_opt: Option<&PrecomputedPreOptFunc<'a>>,
    body_ref: Option<mires_object::item::BodyRef<'_>>,
) -> CachedOptPostMeta {
    compute_opt_post_meta_with_pre_hashes(
        func,
        interns,
        type_cache,
        pre_opt.map(|p| (p.carrier_policy, p.canonical_func_hash, p.raw_ids_func_hash)),
        body_ref,
    )
}

pub(super) fn compute_opt_post_meta_with_cached_pre<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    pre_opt: Option<&CachedPreOptScan>,
    body_ref: Option<mires_object::item::BodyRef<'_>>,
) -> CachedOptPostMeta {
    compute_opt_post_meta_with_pre_hashes(
        func,
        interns,
        type_cache,
        pre_opt.map(|p| (p.carrier_policy, p.canonical_func_hash, p.raw_ids_func_hash)),
        body_ref,
    )
}

fn compute_opt_post_meta_with_pre_hashes<'a>(
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    type_cache: &TypeTableHashCache<'a>,
    pre_opt_hashes: Option<(CarrierPolicy, Hash128, Hash128)>,
    body_ref: Option<mires_object::item::BodyRef<'_>>,
) -> CachedOptPostMeta {
    let prehashed = type_cache.entry_for(interns);
    let mut canon_h = Hasher128::new();
    let mut raw_h = Hasher128::new();
    let mut scan = hash_func_and_scan_dual(
        &mut canon_h,
        Some(&mut raw_h),
        &FuncDualHashCx {
            func: func.as_func(),
            interns,
            hash_origins: true,
            prehashed: Some(prehashed),
        },
    );
    let post_opt_canonical_func_hash = canon_h.finish();
    let post_opt_raw_ids_func_hash = raw_h.finish();
    let unchanged_by_opt = pre_opt_hashes.is_some_and(|(pol, canon, raw)| {
        pol == func.carrier_policy()
            && canon == post_opt_canonical_func_hash
            && raw == post_opt_raw_ids_func_hash
    });
    let body_ref_roots_hash = body_ref.map(|br| {
        let drop_glue_ty = match br.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
            _ => None,
        };
        let body_sig = br.fn_signature();
        let mut added = false;
        if let Some(ty) = drop_glue_ty {
            scan.root_tys.push(ty);
            added = true;
        }
        if let Some(sig) = body_sig {
            scan.root_tys.extend_from_slice(&sig.arguments);
            scan.root_tys.push(sig.result);
            added = true;
        }
        if added {
            scan.root_tys.sort_unstable();
            scan.root_tys.dedup();
        }
        hash_body_ref_extra_roots(drop_glue_ty, body_sig)
    });
    let mut closure_h = Hasher128::new();
    let closure = type_cache.hash_closure_full(
        &mut closure_h,
        &scan.root_tys,
        interns,
        InternsIdMode::Canonical,
    );
    let closure_canon_hash = closure_h.finish();
    let post_opt_with_types_digest = finish_canonical_func_with_types_digest(
        func.carrier_policy(),
        post_opt_canonical_func_hash,
        closure_canon_hash,
    );
    let direct_call_drop_targets: Vec<(ItemId, Option<JsName>)> = scan
        .direct_call_drop_targets
        .into_iter()
        .map(|(id, name)| (id, name.map(|s| JsName::new(s.to_owned()))))
        .collect();
    let const_slot_static_hashes: Vec<u128> = scan
        .const_slots
        .iter()
        .filter_map(|&(ty, elements)| {
            let pointee = crate::lower::js::value::pointee_of(&interns.types, ty)?;
            let (slot_hash, _, _) = crate::analysis::ptr_world::const_slot_static_hash(
                &interns.types,
                pointee,
                elements,
            )?;
            Some(slot_hash)
        })
        .collect();
    let owned_scan = Some(OwnedFuncScanRefs {
        root_tys: scan.root_tys,
        direct_callees: scan.direct_callees,
        referenced_fn_names: scan
            .referenced_fn_names
            .into_iter()
            .map(|s| JsName::new(s.to_owned()))
            .collect(),
        referenced_static_defs: scan.referenced_static_defs,
        referenced_static_names: scan
            .referenced_static_names
            .into_iter()
            .map(|s| JsName::new(s.to_owned()))
            .collect(),
        const_slot_static_hashes,
    });
    let owned_closure = Some(closure.into_owned(closure_canon_hash));
    CachedOptPostMeta {
        post_opt_canonical_func_hash,
        post_opt_raw_ids_func_hash,
        post_opt_with_types_digest,
        unchanged_by_opt,
        owned_scan,
        owned_closure,
        body_ref_roots_hash,
        direct_call_drop_targets,
    }
}

/// Computes the deterministic [`OptFuncKey`] for `prepare_opt_func` (shared by
/// `prepare_bstr_ascii_thin_lto` and `lower_initial` fallback).
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "convenience wrapper used by unit tests")
)]
pub(super) fn compute_prepare_opt_key<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    opts_digest: Hash128,
    opt_cx: &OptFuncCx<'_>,
    type_cache: &TypeTableHashCache<'a>,
) -> OptFuncKey {
    compute_prepare_opt_key_with_precomputed(
        name,
        func,
        interns,
        opts_digest,
        opt_cx,
        type_cache,
        None,
    )
}

/// Computes the deterministic [`OptFuncKey`] for `prepare_opt_func`, reusing a precomputed
/// [`PrecomputedPreOptFunc`] when available so `func` and `type_cache` are never re-walked.
///
/// Produces a key bit-identical whether `precomputed` is `Some` or `None`.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "convenience wrapper used by unit tests")
)]
pub(super) fn compute_prepare_opt_key_with_precomputed<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    opts_digest: Hash128,
    opt_cx: &OptFuncCx<'_>,
    type_cache: &TypeTableHashCache<'a>,
    precomputed: Option<&PrecomputedPreOptFunc<'a>>,
) -> OptFuncKey {
    compute_prepare_opt_key_with_precomputed_fast(
        name,
        func,
        interns,
        opts_digest,
        opt_cx,
        None,
        None,
        type_cache,
        precomputed,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "fast OptFuncKey builder threading precomputed scan and O(1) bounds/effects lookups"
)]
pub(super) fn compute_prepare_opt_key_with_precomputed_fast<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    opts_digest: Hash128,
    opt_cx: &OptFuncCx<'_>,
    bounds_fast: Option<&BoundsFastLookup<'_>>,
    effects_fast: Option<&EffectsFastLookup<'_>>,
    type_cache: &TypeTableHashCache<'a>,
    precomputed: Option<&PrecomputedPreOptFunc<'a>>,
) -> OptFuncKey {
    let owned_pre;
    let pre = match precomputed {
        Some(p) => p,
        None => {
            owned_pre = precompute_pre_opt_func(func, interns, type_cache);
            &owned_pre
        }
    };
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.opt_fn.prepare.v4\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&opts_digest.to_bytes());
    hasher.write(&[u8::from(crate::opt::witness::enabled())]);
    hash_str_lp(&mut hasher, name.as_str());
    hasher.write(&pre.prepare_opt_body_and_types_hash.to_bytes());

    let mut env_h = Hasher128::new();
    let mut extra_arena_defs = Vec::new();
    hash_bounds_facts_slice(
        &mut env_h,
        opt_cx.bounds_facts,
        bounds_fast,
        func.item,
        &pre.adt_defs,
        &pre.all_callees,
        &pre.referenced_static_defs,
        &mut extra_arena_defs,
    );
    hash_effects_slice(
        &mut env_h,
        opt_cx.effects,
        effects_fast,
        pre.all_fn_names.iter().copied(),
    );
    hasher.write(&env_h.finish().to_bytes());
    OptFuncKey::from_hash(hasher.finish())
}

#[expect(
    clippy::too_many_arguments,
    reason = "fast dual raw+canonical OptFuncKey builder sharing bounds/effects slice hashing"
)]
pub(super) fn compute_prepare_opt_keys_dual_with_cached_scan_fast<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    opts_digest: Hash128,
    opt_cx: &OptFuncCx<'_>,
    bounds_fast: Option<&BoundsFastLookup<'_>>,
    effects_fast: Option<&EffectsFastLookup<'_>>,
    type_cache: &TypeTableHashCache<'a>,
    cached_pre: Option<&CachedPreOptScan>,
    extra_arena_defs: &mut Vec<DefinitionId>,
) -> (OptFuncKey, Hash128) {
    let mut raw_h = Hasher128::new();
    raw_h.write(b"mires.daemon.opt_fn.prepare.v4\0");
    raw_h.write(&exe_fingerprint().to_bytes());
    raw_h.write(&opts_digest.to_bytes());
    raw_h.write(&[u8::from(crate::opt::witness::enabled())]);
    hash_str_lp(&mut raw_h, name.as_str());

    let mut canon_h = Hasher128::new();
    canon_h.write(b"mires.daemon.opt_fn.prepare.canon.v1\0");
    canon_h.write(&exe_fingerprint().to_bytes());
    canon_h.write(&opts_digest.to_bytes());
    canon_h.write(&[u8::from(crate::opt::witness::enabled())]);
    hash_str_lp(&mut canon_h, name.as_str());

    let mut env_h = Hasher128::new();
    if let Some(pre) = cached_pre {
        raw_h.write(&pre.prepare_opt_body_and_types_hash.to_bytes());
        canon_h.write(&pre.canonical_with_types_digest.to_bytes());
        hash_bounds_facts_slice(
            &mut env_h,
            opt_cx.bounds_facts,
            bounds_fast,
            func.item,
            &pre.adt_defs,
            &pre.all_callees,
            &pre.referenced_static_defs,
            extra_arena_defs,
        );
        hash_effects_slice(
            &mut env_h,
            opt_cx.effects,
            effects_fast,
            pre.all_fn_names.iter().map(JsName::as_str),
        );
    } else {
        let pre = precompute_pre_opt_func(func, interns, type_cache);
        raw_h.write(&pre.prepare_opt_body_and_types_hash.to_bytes());
        canon_h.write(&pre.canonical_with_types_digest.to_bytes());
        hash_bounds_facts_slice(
            &mut env_h,
            opt_cx.bounds_facts,
            bounds_fast,
            func.item,
            &pre.adt_defs,
            &pre.all_callees,
            &pre.referenced_static_defs,
            extra_arena_defs,
        );
        hash_effects_slice(
            &mut env_h,
            opt_cx.effects,
            effects_fast,
            pre.all_fn_names.iter().copied(),
        );
    }
    let env_digest = env_h.finish();
    raw_h.write(&env_digest.to_bytes());
    canon_h.write(&env_digest.to_bytes());
    (OptFuncKey::from_hash(raw_h.finish()), canon_h.finish())
}

#[expect(
    clippy::too_many_arguments,
    reason = "fast OptFuncKey builder threading CachedPreOptScan, O(1) bounds/effects lookups, and reusable scratch"
)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper retained alongside dual raw+canonical builder"
    )
)]
pub(super) fn compute_prepare_opt_key_with_cached_scan_fast<'a>(
    name: &JsName,
    func: &VerifiedFunc<AbiRewritten>,
    interns: &'a Interns,
    opts_digest: Hash128,
    opt_cx: &OptFuncCx<'_>,
    bounds_fast: Option<&BoundsFastLookup<'_>>,
    effects_fast: Option<&EffectsFastLookup<'_>>,
    type_cache: &TypeTableHashCache<'a>,
    cached_pre: Option<&CachedPreOptScan>,
    extra_arena_defs: &mut Vec<DefinitionId>,
) -> OptFuncKey {
    compute_prepare_opt_keys_dual_with_cached_scan_fast(
        name,
        func,
        interns,
        opts_digest,
        opt_cx,
        bounds_fast,
        effects_fast,
        type_cache,
        cached_pre,
        extra_arena_defs,
    )
    .0
}

// -------------------------------------------------------------------------------------------
// Cache 2 key builder: `FnLowerMemCache`
// -------------------------------------------------------------------------------------------

/// Inputs bundled for [`compute_fn_lower_key`].
pub(super) struct FnLowerKeyInput<'a> {
    pub(super) name: &'a JsName,
    pub(super) item: &'a LinkItem,
    pub(super) func: &'a VerifiedFunc<AbiRewritten>,
    pub(super) interns: &'a Interns,
    pub(super) lcx: &'a LowerAllCx<'a>,
    pub(super) opt_cx: &'a OptFuncCx<'a>,
    pub(super) abi_plan: &'a AbiPlan,
    pub(super) heap: &'a HeapPlan,
    pub(super) windowed: &'a BTreeMap<JsName, u64>,
    pub(super) ascii: Option<FuncAsciiFacts<'a>>,
    pub(super) readonly_callees: Option<&'a Arc<BTreeSet<JsName>>>,
    pub(super) erased_cast_facts: Option<&'a ErasedCastFacts>,
    pub(super) spill_prefix: &'a str,
    pub(super) sentinel_err: &'a JsName,
    pub(super) opts_digest: Hash128,
    pub(super) is_streaming: bool,
    pub(super) type_cache: &'a TypeTableHashCache<'a>,
    pub(super) env_hash: &'a LinkPhaseEnvHash<'a>,
    pub(super) precomputed_post_opt: Option<&'a CachedOptPostMeta>,
    pub(super) phase_c_cache: Option<&'a PhaseCAnalysesMemCache>,
}

/// Fast raw-ID fingerprint of an [`OriginTable`] (zero `Interns` string/SourceFact lookups),
/// valid strictly within one immutable [`PrehashedInterns`] instance.
fn raw_origin_table_hash(origins: &OriginTable) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.fn_cache.raw_origins.v1\0");
    h.write(&origins.item_path.0.to_le_bytes());
    hash_opt_u32(&mut h, origins.root.map(|s| s.0));
    h.write(&(origins.origins.len() as u64).to_le_bytes());
    for origin in &origins.origins {
        match origin.kind {
            OriginKind::Statement => h.write(&[0]),
            OriginKind::Terminator => h.write(&[1]),
            OriginKind::Local => h.write(&[2]),
            OriginKind::Argument => h.write(&[3]),
            OriginKind::Constant => h.write(&[4]),
            OriginKind::Generated(id) => {
                h.write(&[5]);
                h.write(&id.0.to_le_bytes());
            }
        }
        hash_opt_u32(&mut h, origin.source.map(|s| s.0));
        hash_opt_u32(&mut h, origin.local_name.map(|s| s.0));
        h.write(&(origin.inline_stack.len() as u64).to_le_bytes());
        for &oid in &origin.inline_stack {
            h.write(&oid.0.to_le_bytes());
        }
    }
    h.write(&(origins.statements.len() as u64).to_le_bytes());
    for &oid in &origins.statements {
        h.write(&oid.0.to_le_bytes());
    }
    h.write(&(origins.terminators.len() as u64).to_le_bytes());
    for &oid in &origins.terminators {
        h.write(&oid.0.to_le_bytes());
    }
    h.write(&(origins.locals.len() as u64).to_le_bytes());
    for &oid in &origins.locals {
        h.write(&oid.0.to_le_bytes());
    }
    h.finish()
}

fn hash_item_origins_for_lower(
    hasher: &mut Hasher128,
    item: &LinkItem,
    interns: &Interns,
    prehashed: Option<&PrehashedInterns>,
    opts: &Opts,
) -> Option<()> {
    let summary = item.jir.summary()?;
    let thin = summary.thin();
    let may_read_spans = thin.is_none_or(|t| t.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS));
    if let Some(origins) = item.jir.origins() {
        hasher.write(&[1]);
        let digest = match prehashed {
            Some(pre) => pre.cached_origin_full_hash(origins, interns),
            None => ThinSummary::compute_origin_full_hash(Some(origins), interns),
        };
        hasher.write(&digest.to_bytes());
        return Some(());
    }
    if needs_origins(opts) || may_read_spans {
        if let Some(t) = thin.filter(|t| t.has_canonical_hashes()) {
            hasher.write(&[1]);
            hasher.write(&t.origin_full_hash.to_bytes());
            return Some(());
        }
        if let Some(obj) = item.jir.object() {
            let ck = object_section_checksum(obj, SectionId::Origins)?;
            hasher.write(&[3]);
            hasher.write(&ck.to_bytes());
            return Some(());
        }
        return None;
    }
    hasher.write(&[0]);
    Some(())
}

fn hash_body_signature(hasher: &mut Hasher128, sig: &Signature, root_tys: &mut Vec<TypeId>) {
    hash_abi_signature(hasher, sig.abi);
    hasher.write(&(sig.arguments.len() as u64).to_le_bytes());
    for &ty in &sig.arguments {
        hasher.write(&ty.0.to_le_bytes());
        root_tys.push(ty);
    }
    hasher.write(&sig.result.0.to_le_bytes());
    root_tys.push(sig.result);
}

fn hash_body_signature_check_covered(
    hasher: &mut Hasher128,
    sig: &Signature,
    sorted_roots: &[TypeId],
) -> bool {
    let mut all_covered = true;
    hash_abi_signature(hasher, sig.abi);
    hasher.write(&(sig.arguments.len() as u64).to_le_bytes());
    for &ty in &sig.arguments {
        hasher.write(&ty.0.to_le_bytes());
        if all_covered && sorted_roots.binary_search(&ty).is_err() {
            all_covered = false;
        }
    }
    hasher.write(&sig.result.0.to_le_bytes());
    if all_covered && sorted_roots.binary_search(&sig.result).is_err() {
        all_covered = false;
    }
    all_covered
}

fn hash_body_signature_only(hasher: &mut Hasher128, sig: &Signature) {
    hash_abi_signature(hasher, sig.abi);
    hasher.write(&(sig.arguments.len() as u64).to_le_bytes());
    for &ty in &sig.arguments {
        hasher.write(&ty.0.to_le_bytes());
    }
    hasher.write(&sig.result.0.to_le_bytes());
}

fn hash_fn_lower_repr_and_indexes<'a>(
    hasher: &mut Hasher128,
    input: &FnLowerKeyInput<'a>,
    is_fat: bool,
    retargets: &CallRetargets,
    closure: ClosureRef<'_, '_>,
    (all_item_ids, all_fn_names): (&[ItemId], &[&str]),
    matched_rc_indices: &mut Vec<(usize, TypeId)>,
) {
    let lcx = input.lcx;
    let repr = lcx.repr;
    let env = input.env_hash;
    let use_base_repr = std::ptr::eq(repr, env.base_repr);
    let has_iter_types = !repr.committed_iter_types.is_empty();
    let has_rc_ops = !repr.rc_cell_ops.is_empty();
    let has_map_ops = !repr.map_inline_ops.is_empty();
    hasher.write(&[
        u8::from(repr.has_native_map()),
        u8::from(repr.has_rc_cell()),
        u8::from(repr.touched.contains(input.name)),
        u8::from(has_iter_types),
        u8::from(has_rc_ops),
        u8::from(has_map_ops),
    ]);
    if has_iter_types {
        if use_base_repr {
            for &ty in closure
                .visited_tys()
                .iter()
                .chain(closure.peeled_tys().iter())
            {
                hasher.write(&[u8::from(env.committed_iter_fast.contains(&ty))]);
            }
        } else {
            for &ty in closure
                .visited_tys()
                .iter()
                .chain(closure.peeled_tys().iter())
            {
                hasher.write(&[u8::from(repr.committed_iter_types.contains(&ty))]);
            }
        }
    }
    if has_rc_ops || has_map_ops {
        if use_base_repr {
            for &sym in all_fn_names {
                if has_rc_ops {
                    match env.rc_cell_ops_fast.get(sym) {
                        Some(&op) => {
                            hasher.write(&[1]);
                            hash_rc_cell_inline_op(hasher, op);
                        }
                        None => hasher.write(&[0]),
                    }
                }
                if has_map_ops {
                    match env.map_inline_ops_fast.get(sym) {
                        Some(&op) => {
                            hasher.write(&[1]);
                            hash_map_inline_op(hasher, op);
                        }
                        None => hasher.write(&[0]),
                    }
                }
            }
        } else {
            for &sym in all_fn_names {
                if has_rc_ops {
                    match repr.rc_cell_ops.get(sym) {
                        Some(op) => {
                            hasher.write(&[1]);
                            hash_rc_cell_inline_op(hasher, op);
                        }
                        None => hasher.write(&[0]),
                    }
                }
                if has_map_ops {
                    match repr.map_inline_ops.get(sym) {
                        Some(op) => {
                            hasher.write(&[1]);
                            hash_map_inline_op(hasher, op);
                        }
                        None => hasher.write(&[0]),
                    }
                }
            }
        }
    }
    if !closure.rc_arc_tys().is_empty() && !env.rc_cell_entries.is_empty() {
        matched_rc_indices.clear();
        for &rc_ty in closure.rc_arc_tys() {
            if let Some(indices) = env.rc_cell_by_direct_ty.get(&rc_ty) {
                for &idx in indices {
                    matched_rc_indices.push((idx, rc_ty));
                }
            }
            if let Some(entries) = env.rc_cell_by_pointee_ty.get(&rc_ty) {
                for &(idx, arg_ty) in entries {
                    if crate::lower::js::value::pointee_of(&input.interns.types, arg_ty)
                        == Some(rc_ty)
                    {
                        matched_rc_indices.push((idx, rc_ty));
                    }
                }
            }
        }
        for &idx in &env.rc_cell_unresolved {
            let &(_, entry, _) = &env.rc_cell_entries[idx];
            if let Some(rc_ty) = entry
                .arguments
                .first()
                .and_then(|&arg| crate::lower::js::value::pointee_of(&input.interns.types, arg))
            {
                if closure.rc_arc_tys().binary_search(&rc_ty).is_ok() {
                    matched_rc_indices.push((idx, rc_ty));
                }
            }
        }
        if matched_rc_indices.len() > 1 {
            matched_rc_indices.sort_unstable_by_key(|&(idx, _)| idx);
        }
        for &(idx, rc_ty) in matched_rc_indices.iter() {
            let &(item_id, _, inline) = &env.rc_cell_entries[idx];
            hasher.write(&[1, u8::from(retargets.contains_key(&item_id))]);
            hash_item_id(hasher, item_id);
            hasher.write(&rc_ty.0.to_le_bytes());
            hash_rc_cell_inline_op(hasher, inline);
        }
    }
    hasher.write(&[0]);

    // Indexes: `ItemIndex`, `DropGlueIndex`, `VecOobAssertIndex`, `VtableIndex`, `VtablePicIndex`.
    let items = lcx.ctx.items;
    let has_oob = !lcx.ctx.vec_oob_asserts.is_empty();
    hasher.write(&[u8::from(items.is_empty()), u8::from(has_oob)]);
    hasher.write(&env.core_location_meta_hash.to_bytes());
    if !items.is_empty() || has_oob {
        for &id in all_item_ids {
            match env.item_entry(items, id) {
                Some(entry) => {
                    hasher.write(&[1]);
                    hash_item_entry(hasher, entry);
                }
                None => hasher.write(&[0]),
            }
            if has_oob {
                match env.vec_oob_assert(lcx.ctx.vec_oob_asserts, id) {
                    Some(assert_id) => {
                        hasher.write(&[1]);
                        hash_item_id(hasher, assert_id);
                        match env.item_entry(items, assert_id) {
                            Some(entry) => {
                                hasher.write(&[1]);
                                hash_item_entry(hasher, entry);
                            }
                            None => hasher.write(&[0]),
                        }
                    }
                    None => hasher.write(&[0]),
                }
            }
        }
    }

    let drop_glue: &DropGlueIndex = lcx.ctx.drop_glue;
    hasher.write(&[u8::from(!drop_glue.is_empty())]);
    if !drop_glue.is_empty() {
        for &ty in closure
            .visited_tys()
            .iter()
            .chain(closure.peeled_tys().iter())
        {
            match env.drop_glue_name(drop_glue, ty) {
                Some(glue_name) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, glue_name);
                }
                None => hasher.write(&[0]),
            }
        }
    }

    if !closure.dyn_principals().is_empty() {
        let vtables = lcx.str_region.vtables_for(is_fat, lcx.ctx.vtables);
        let vtables_by_principal = env.vtables_by_principal(is_fat);
        let vtable_pics = (!is_fat)
            .then_some(lcx.vtable_pics)
            .flatten()
            .unwrap_or(&crate::lower::js::unsize::EMPTY_VTABLE_PICS);
        for &principal in closure.dyn_principals() {
            if !vtables.is_empty() {
                for &ty in closure
                    .visited_tys()
                    .iter()
                    .chain(closure.peeled_tys().iter())
                {
                    match vtables.get(&(ty, principal)) {
                        Some(vt) => {
                            hasher.write(&[1]);
                            hash_str_lp(hasher, vt);
                        }
                        None => hasher.write(&[0]),
                    }
                }
            }
            if let Some(list) = vtables_by_principal.get(&principal) {
                hasher.write(&(list.len() as u64).to_le_bytes());
                for &(concrete_ty, vt_name) in list {
                    hasher.write(&concrete_ty.0.to_le_bytes());
                    hash_str_lp(hasher, vt_name);
                    if input.interns.types.get(concrete_ty).is_some() {
                        hasher.write(&[1]);
                        input.type_cache.hash_single_closure_cached(
                            hasher,
                            concrete_ty,
                            input.interns,
                        );
                    } else {
                        hasher.write(&[0]);
                    }
                }
            } else {
                hasher.write(&[0]);
            }
            if let Some(p_key) = principal {
                hash_vtable_pic_entries(hasher, vtable_pics, p_key);
            }
        }
    }
}

/// Reusable per-worker scratch buffers for [`compute_fn_lower_key_with_scratch`], eliminating
/// repeated heap allocations across batches of thousands of functions.
#[derive(Default)]
pub(super) struct FnLowerKeyScratch {
    all_item_ids: Vec<ItemId>,
    extra_arena_defs: Vec<DefinitionId>,
    matched_rc_indices: Vec<(usize, TypeId)>,
}

impl FnLowerKeyScratch {
    pub(super) fn new() -> Self {
        Self {
            all_item_ids: Vec::with_capacity(32),
            extra_arena_defs: Vec::with_capacity(8),
            matched_rc_indices: Vec::with_capacity(8),
        }
    }
}

/// Computes the exhaustive [`FnLowerKey`] for a post-`opt` `Fn` item, or returns `None`
/// (fail-closed) when required summary/origin identity metadata is unavailable.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "convenience wrapper used by unit tests")
)]
pub(super) fn compute_fn_lower_key(input: &FnLowerKeyInput<'_>) -> Option<FnLowerKey> {
    let mut scratch = FnLowerKeyScratch::new();
    compute_fn_lower_key_with_scratch(input, &mut scratch)
}

/// Computes [`FnLowerKey`] reusing caller-owned scratch buffers across a worker chunk.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive FnLowerKey hash mixing all per-function IR, plan, and env dependencies"
)]
pub(super) fn compute_fn_lower_key_with_scratch(
    input: &FnLowerKeyInput<'_>,
    scratch: &mut FnLowerKeyScratch,
) -> Option<FnLowerKey> {
    let item = input.item;
    let summary = item.jir.summary()?;
    let body_ref = item.jir.body_ref()?;
    let lcx = input.lcx;
    let opts = lcx.ctx.opts;
    let plan = input.abi_plan;
    let str_repr = lcx.str_region.str_repr_for(input.name, Some(plan));
    let is_fat = str_repr.is_fat();
    let plan_retargets = plan.call_retargets(input.name);
    let merged_retargets = lcx
        .str_region
        .merged_retargets_for(str_repr, plan_retargets);
    let retargets = merged_retargets.as_ref().unwrap_or(plan_retargets);

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.fn_lower.v6\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&input.opts_digest.to_bytes());
    let str_repr_tag = match str_repr {
        StrWireRepr::Bytes => 0u8,
        StrWireRepr::FatSlice => 1u8,
        StrWireRepr::HostUtf16 => 2u8,
    };
    let bv_tag = match lcx.ctx.byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteInitialized => 2u8,
        ByteViewPlan::RawByteDerefs => 3u8,
    };
    hasher.write(&[
        u8::from(crate::opt::witness::enabled()),
        u8::from(input.is_streaming),
        str_repr_tag,
        bv_tag,
        lcx.ctx.devirt_policy.cache_tag(),
        u8::from(lcx.ctx.fat_str),
        u8::from(lcx.ctx.track_panic_unwind),
        u8::from(lcx.has_int_to_ptr),
        u8::from(lcx.str_region.is_speculative_region()),
    ]);
    hash_str_lp(&mut hasher, input.name.as_str());
    hash_str_lp(&mut hasher, input.spill_prefix);
    hash_str_lp(&mut hasher, input.sentinel_err.as_str());
    match lcx.bigints {
        Some(bi) => {
            hasher.write(&[1]);
            hash_str_lp(&mut hasher, &bi.ok());
        }
        None => hasher.write(&[0]),
    }

    hash_item_kind(&mut hasher, item.kind);
    hash_linkage(&mut hasher, &item.linkage);
    hash_semantic_key(&mut hasher, &summary.key);
    match summary.abi() {
        Some(abi) => {
            hasher.write(&[1]);
            hash_abi_signature(&mut hasher, abi);
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&summary.class().0.to_le_bytes());
    hash_item_kind(&mut hasher, summary.kind);
    match body_ref.semantic() {
        Some(sem) => {
            hasher.write(&[1]);
            hash_body_semantic(&mut hasher, sem);
        }
        None => hasher.write(&[0]),
    }
    hash_str_lp(&mut hasher, &item.debug_path);
    hash_str_lp(&mut hasher, &item.crate_name);

    let prehashed = input.type_cache.entry_for(input.interns);
    hash_item_origins_for_lower(&mut hasher, item, input.interns, Some(prehashed), opts)?;

    hash_carrier_policy(&mut hasher, input.func.carrier_policy());
    let computed_scan_storage: Option<FuncScanRefs<'_, '_>>;
    let computed_closure_storage: Option<TypeClosure<'_>>;
    let (func_canon_hash, scan_ref, closure_ref, closure_canon_hash) =
        if let Some((canon_hash, owned_scan, owned_closure_opt, cached_body_roots_hash)) =
            input.precomputed_post_opt.and_then(|meta| {
                meta.owned_scan.as_ref().map(|owned| {
                    (
                        meta.post_opt_canonical_func_hash,
                        owned,
                        meta.owned_closure.as_ref(),
                        meta.body_ref_roots_hash,
                    )
                })
            })
        {
            hasher.write(&canon_hash.to_bytes());
            let drop_glue_ty = match body_ref.semantic() {
                Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
                _ => None,
            };
            let body_sig = body_ref.fn_signature();
            let exact_body_roots = cached_body_roots_hash
                .is_some_and(|h| h == hash_body_ref_extra_roots(drop_glue_ty, body_sig));
            let extra_covered = if exact_body_roots {
                if let Some(sig) = body_sig {
                    hasher.write(&[1]);
                    hash_body_signature_only(&mut hasher, sig);
                } else {
                    hasher.write(&[0]);
                }
                true
            } else {
                let mut covered =
                    drop_glue_ty.is_none_or(|ty| owned_scan.root_tys.binary_search(&ty).is_ok());
                if let Some(sig) = body_sig {
                    hasher.write(&[1]);
                    covered &=
                        hash_body_signature_check_covered(&mut hasher, sig, &owned_scan.root_tys);
                } else {
                    hasher.write(&[0]);
                }
                // Only reuse a `body_ref_roots_hash == None` closure when no extra roots exist;
                // if `cached_body_roots_hash` was `Some` with a different body_ref, fail closed to
                // recomputing from `func`? Note `owned_scan.root_tys` may contain old body_ref
                // roots, so require `cached_body_roots_hash.is_none() && covered`.
                cached_body_roots_hash.is_none() && covered
            };
            if let Some(oc) = owned_closure_opt.filter(|_| extra_covered) {
                hasher.write(&oc.closure_canon_hash.to_bytes());
                (
                    canon_hash,
                    ScanRef::Owned(owned_scan),
                    ClosureRef::Owned(oc),
                    oc.closure_canon_hash,
                )
            } else if cached_body_roots_hash.is_none() {
                let mut root_tys = owned_scan.root_tys.clone();
                if let Some(ty) = drop_glue_ty {
                    root_tys.push(ty);
                }
                if let Some(sig) = body_sig {
                    root_tys.extend_from_slice(&sig.arguments);
                    root_tys.push(sig.result);
                }
                if !extra_covered {
                    root_tys.sort_unstable();
                    root_tys.dedup();
                }
                let mut closure_h = Hasher128::new();
                let closure = input.type_cache.hash_closure_full(
                    &mut closure_h,
                    &root_tys,
                    input.interns,
                    InternsIdMode::Canonical,
                );
                let closure_digest = closure_h.finish();
                hasher.write(&closure_digest.to_bytes());
                computed_closure_storage = Some(closure);
                (
                    canon_hash,
                    ScanRef::Owned(owned_scan),
                    ClosureRef::Computed(computed_closure_storage.as_ref().expect("set above")),
                    closure_digest,
                )
            } else {
                // `cached_body_roots_hash` mismatched (rare `body_ref` change for identical IR):
                // re-scan `func` cleanly so `root_tys` never carries stale `body_ref` types.
                let mut func_h = Hasher128::new();
                let mut scan = hash_func_and_scan_dual(
                    &mut func_h,
                    None,
                    &FuncDualHashCx {
                        func: input.func.as_func(),
                        interns: input.interns,
                        hash_origins: true,
                        prehashed: Some(prehashed),
                    },
                );
                let mut extra_root_tys = false;
                if let Some(ty) = drop_glue_ty {
                    scan.root_tys.push(ty);
                    extra_root_tys = true;
                }
                if let Some(sig) = body_sig {
                    scan.root_tys.extend_from_slice(&sig.arguments);
                    scan.root_tys.push(sig.result);
                    extra_root_tys = true;
                }
                if extra_root_tys {
                    scan.root_tys.sort_unstable();
                    scan.root_tys.dedup();
                }
                let mut closure_h = Hasher128::new();
                let closure = input.type_cache.hash_closure_full(
                    &mut closure_h,
                    &scan.root_tys,
                    input.interns,
                    InternsIdMode::Canonical,
                );
                let closure_digest = closure_h.finish();
                hasher.write(&closure_digest.to_bytes());
                computed_scan_storage = Some(scan);
                computed_closure_storage = Some(closure);
                (
                    canon_hash,
                    ScanRef::Computed(computed_scan_storage.as_ref().expect("set above")),
                    ClosureRef::Computed(computed_closure_storage.as_ref().expect("set above")),
                    closure_digest,
                )
            }
        } else {
            let mut func_h = Hasher128::new();
            let mut scan = hash_func_and_scan_dual(
                &mut func_h,
                None,
                &FuncDualHashCx {
                    func: input.func.as_func(),
                    interns: input.interns,
                    hash_origins: true,
                    prehashed: Some(prehashed),
                },
            );
            let canon_hash = func_h.finish();
            hasher.write(&canon_hash.to_bytes());
            let mut extra_root_tys = false;
            if let Some(BodySemantic::DropGlue { ty, .. }) = body_ref.semantic() {
                scan.root_tys.push(ty);
                extra_root_tys = true;
            }
            if let Some(sig) = body_ref.fn_signature() {
                hasher.write(&[1]);
                hash_body_signature(&mut hasher, sig, &mut scan.root_tys);
                extra_root_tys = true;
            } else {
                hasher.write(&[0]);
            }
            if extra_root_tys {
                scan.root_tys.sort_unstable();
                scan.root_tys.dedup();
            }
            let mut closure_h = Hasher128::new();
            let closure = input.type_cache.hash_closure_full(
                &mut closure_h,
                &scan.root_tys,
                input.interns,
                InternsIdMode::Canonical,
            );
            let closure_digest = closure_h.finish();
            hasher.write(&closure_digest.to_bytes());
            computed_scan_storage = Some(scan);
            computed_closure_storage = Some(closure);
            (
                canon_hash,
                ScanRef::Computed(computed_scan_storage.as_ref().expect("set above")),
                ClosureRef::Computed(computed_closure_storage.as_ref().expect("set above")),
                closure_digest,
            )
        };

    let all_item_ids = &mut scratch.all_item_ids;
    all_item_ids.clear();
    all_item_ids.extend_from_slice(scan_ref.direct_callees());
    all_item_ids.push(input.func.item);
    all_item_ids.extend_from_slice(closure_ref.closure_item_ids());
    all_item_ids.extend_from_slice(closure_ref.extra_item_ids());
    all_item_ids.extend(retargets.keys().copied());
    all_item_ids.sort_unstable();
    all_item_ids.dedup();

    let mut all_fn_names: Vec<&str> = Vec::with_capacity(
        scan_ref.referenced_fn_names_len()
            + closure_ref.extra_fn_names_len()
            + retargets.len()
            + all_item_ids.len()
            + 1,
    );
    scan_ref.extend_referenced_fn_names(&mut all_fn_names);
    all_fn_names.push(input.name.as_str());
    closure_ref.extend_extra_fn_names(&mut all_fn_names);
    all_fn_names.extend(retargets.values().map(JsName::as_str));
    if !lcx.ctx.items.is_empty() {
        for &id in all_item_ids.iter() {
            if let Some(entry) = input.env_hash.item_entry(lcx.ctx.items, id) {
                all_fn_names.push(entry.name.as_str());
            }
        }
    }
    if !is_fat && !closure_ref.dyn_principals().is_empty() {
        if let Some(pics) = lcx.vtable_pics {
            for principal in closure_ref.dyn_principals().iter().flatten() {
                if let Some(entries) = pics.get(principal) {
                    for e in entries {
                        for m in e.methods.values() {
                            all_fn_names.push(m.name.as_str());
                        }
                    }
                }
            }
        }
    }
    all_fn_names.sort_unstable();
    all_fn_names.dedup();

    hash_abi_plan_slice(
        &mut hasher,
        plan,
        input.name,
        input.func.item,
        all_item_ids,
        retargets,
    );
    hash_fn_lower_repr_and_indexes(
        &mut hasher,
        input,
        is_fat,
        retargets,
        closure_ref,
        (all_item_ids, &all_fn_names),
        &mut scratch.matched_rc_indices,
    );
    hash_heap_slice(
        &mut hasher,
        &HeapSliceInput {
            heap: input.heap,
            item,
            func: input.func.as_func(),
            interns: input.interns,
            items: lcx.ctx.items,
            scan: scan_ref,
            closure: closure_ref,
            all_fn_names: &all_fn_names,
            func_canon_hash,
            closure_canon_hash,
            type_cache: input.type_cache,
            env_hash: input.env_hash,
            phase_c_cache: input.phase_c_cache,
        },
    );

    let pre_abi_name = plan.clones().get(input.name).unwrap_or(input.name);
    let skip_soa = input.heap.skips_hook(Some(item));
    let peeled_tys = closure_ref.peeled_tys();
    hash_pod_flat_slice(&mut hasher, lcx.pod_flat, input.env_hash, peeled_tys);
    hash_flat_i64_array_slice(
        &mut hasher,
        lcx.flat_i64_array,
        input.env_hash,
        pre_abi_name,
        &input.interns.types,
        peeled_tys,
    );
    hash_flat_fields_slice(
        &mut hasher,
        lcx.flat_fields,
        input.env_hash,
        pre_abi_name,
        &input.interns.types,
        peeled_tys,
    );
    hash_soa_slice(
        &mut hasher,
        lcx.soa,
        input.env_hash,
        skip_soa,
        item,
        input.interns,
        closure_ref.visited_tys(),
        peeled_tys,
        &all_fn_names,
        lcx.ctx.drop_glue,
    );
    hash_erased_cast_slice(
        &mut hasher,
        input.erased_cast_facts,
        input.env_hash,
        peeled_tys,
    );

    hasher.write(&[u8::from(!input.windowed.is_empty())]);
    if !input.windowed.is_empty() {
        if let Some(wfast) = input
            .env_hash
            .base_windowed
            .as_ref()
            .filter(|w| std::ptr::eq(w.source, input.windowed))
        {
            for &sym in all_fn_names.iter() {
                let win_mask = wfast.by_name.get(sym).copied().unwrap_or(0);
                hasher.write(&win_mask.to_le_bytes());
            }
        } else {
            for &sym in all_fn_names.iter() {
                let win_mask = input.windowed.get(sym).copied().unwrap_or(0);
                hasher.write(&win_mask.to_le_bytes());
            }
        }
    }
    match input.readonly_callees {
        None => hasher.write(&[0]),
        Some(ro) if ro.is_empty() => hasher.write(&[2]),
        Some(ro) => {
            hasher.write(&[1]);
            if let Some((_, ro_fast)) = input
                .env_hash
                .base_readonly
                .as_ref()
                .filter(|(src, _)| std::ptr::eq(*src, ro.as_ref()))
            {
                for &sym in all_fn_names.iter() {
                    hasher.write(&[u8::from(ro_fast.contains(sym))]);
                }
            } else {
                for &sym in all_fn_names.iter() {
                    hasher.write(&[u8::from(ro.contains(sym))]);
                }
            }
        }
    }
    hash_bounds_facts_slice(
        &mut hasher,
        input.opt_cx.bounds_facts,
        input.env_hash.bounds_fast,
        input.func.item,
        closure_ref.adt_defs(),
        all_item_ids,
        scan_ref.referenced_static_defs(),
        &mut scratch.extra_arena_defs,
    );
    hash_ascii_slice(&mut hasher, input.ascii, all_item_ids);

    Some(FnLowerKey::from_hash(hasher.finish()))
}

fn hash_pod_flat_layout(hasher: &mut Hasher128, layout: &PodFlatLayout) {
    let PodFlatLayout {
        elem,
        len,
        depth,
        fields,
        nested_pod_flat,
    } = layout;
    let etag = match elem {
        PodFlatElem::U8 => 0u8,
        PodFlatElem::I8 => 1u8,
    };
    hasher.write(&[1, etag, *depth]);
    hasher.write(&len.to_le_bytes());
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for f in fields {
        match *f {
            PodFlatFieldKind::Zst => hasher.write(&[0]),
            PodFlatFieldKind::ByteLeaf { offset } => {
                hasher.write(&[1]);
                hasher.write(&offset.to_le_bytes());
            }
            PodFlatFieldKind::SubBytes { offset, len, ty } => {
                hasher.write(&[2]);
                hasher.write(&offset.to_le_bytes());
                hasher.write(&len.to_le_bytes());
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
    hasher.write(&(nested_pod_flat.len() as u64).to_le_bytes());
    for ty in nested_pod_flat {
        hasher.write(&ty.0.to_le_bytes());
    }
}

fn hash_flat_fields_entry_full(hasher: &mut Hasher128, entry: &FlatFieldsEntry) {
    match entry {
        FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
            len,
            elem_ty,
            elem_kind,
            keys,
        }) => {
            hasher.write(&[1]);
            hasher.write(&(*len as u64).to_le_bytes());
            hasher.write(&elem_ty.0.to_le_bytes());
            hash_flat_leaf_kind(hasher, *elem_kind);
            hasher.write(&(keys.len() as u64).to_le_bytes());
            for k in keys {
                hash_str_lp(hasher, k);
            }
        }
        FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
            fields,
            total_js_keys,
        }) => {
            hasher.write(&[2]);
            hasher.write(&(*total_js_keys as u64).to_le_bytes());
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                match f {
                    FlatStructField::Zst => hasher.write(&[0]),
                    FlatStructField::Direct { key, ty } => {
                        hasher.write(&[1]);
                        hash_str_lp(hasher, key);
                        hasher.write(&ty.0.to_le_bytes());
                    }
                    FlatStructField::UnboxedString { key, ty } => {
                        hasher.write(&[2]);
                        hash_str_lp(hasher, key);
                        hasher.write(&ty.0.to_le_bytes());
                    }
                    FlatStructField::FlatArray {
                        prefix,
                        array_ty,
                        len,
                        elem_ty,
                        elem_kind,
                        keys,
                    } => {
                        hasher.write(&[3]);
                        hash_str_lp(hasher, prefix);
                        hasher.write(&array_ty.0.to_le_bytes());
                        hasher.write(&(*len as u64).to_le_bytes());
                        hasher.write(&elem_ty.0.to_le_bytes());
                        hash_flat_leaf_kind(hasher, *elem_kind);
                        hasher.write(&(keys.len() as u64).to_le_bytes());
                        for k in keys {
                            hash_str_lp(hasher, k);
                        }
                    }
                    FlatStructField::FlatStruct {
                        prefix,
                        child_ty,
                        child_is_flattened,
                        leaves,
                    } => {
                        hasher.write(&[4, u8::from(*child_is_flattened)]);
                        hash_str_lp(hasher, prefix);
                        hasher.write(&child_ty.0.to_le_bytes());
                        hasher.write(&(leaves.len() as u64).to_le_bytes());
                        for FlatLeaf {
                            suffix,
                            full_key,
                            ty,
                            kind,
                            path,
                        } in leaves
                        {
                            hash_str_lp(hasher, suffix);
                            hash_str_lp(hasher, full_key);
                            hasher.write(&ty.0.to_le_bytes());
                            hash_flat_leaf_kind(hasher, *kind);
                            hasher.write(&(path.len() as u64).to_le_bytes());
                            for step in path {
                                match *step {
                                    FlatStep::Field(idx) => {
                                        hasher.write(&[0]);
                                        hasher.write(&idx.to_le_bytes());
                                    }
                                    FlatStep::ConstIndex(idx) => {
                                        hasher.write(&[1]);
                                        hasher.write(&(idx as u64).to_le_bytes());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn hash_soa_layout_full(hasher: &mut Hasher128, layout: &SoaLayout) {
    let SoaLayout {
        elem_ty,
        root,
        fields,
        elem_size,
        min_cap,
        max_elems,
        id,
        empty_name,
        alloc_name,
        zeroed_name,
        grow_name,
        reserve_name,
        try_reserve_name,
        shrink_name,
        copy_name,
    } = layout;
    hasher.write(&elem_ty.0.to_le_bytes());
    hasher.write(&elem_size.get().to_le_bytes());
    hasher.write(&min_cap.to_le_bytes());
    hasher.write(&max_elems.to_le_bytes());
    hasher.write(&id.to_le_bytes());
    for hname in [
        empty_name,
        alloc_name,
        zeroed_name,
        grow_name,
        reserve_name,
        try_reserve_name,
        shrink_name,
        copy_name,
    ] {
        hash_str_lp(hasher, hname.as_str());
    }
    hash_soa_aggregate(hasher, root);
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for SoaField {
        field_path,
        col_name,
        ty,
        scalar,
        non_zero_zeroed,
        is_heap_smi_u32,
        null_zeroed,
    } in fields.iter()
    {
        hasher.write(&(field_path.len() as u64).to_le_bytes());
        for &p in field_path {
            hasher.write(&p.to_le_bytes());
        }
        hash_str_lp(hasher, col_name);
        hasher.write(&ty.0.to_le_bytes());
        hash_std(hasher, scalar);
        match non_zero_zeroed {
            Some(v) => {
                hasher.write(&[1]);
                hasher.write(&v.to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
        hasher.write(&[u8::from(*is_heap_smi_u32), u8::from(*null_zeroed)]);
    }
}

fn hash_non_adt_elem_key(hasher: &mut Hasher128, key: NonAdtElemKey) {
    match key {
        NonAdtElemKey::Adt(def) => {
            hasher.write(&[0]);
            hash_def_id(hasher, def);
        }
        NonAdtElemKey::Int(signed, width) => {
            hasher.write(&[1, u8::from(signed)]);
            hash_int_width(hasher, width);
        }
        NonAdtElemKey::Float(width) => {
            hasher.write(&[2]);
            hash_std(hasher, &width);
        }
        NonAdtElemKey::Bool => hasher.write(&[3]),
        NonAdtElemKey::Char => hasher.write(&[4]),
        NonAdtElemKey::Str => hasher.write(&[5]),
        NonAdtElemKey::Ref => hasher.write(&[6]),
        NonAdtElemKey::Raw => hasher.write(&[7]),
        NonAdtElemKey::Array(len) => {
            hasher.write(&[8]);
            hasher.write(&len.to_le_bytes());
        }
        NonAdtElemKey::Slice => hasher.write(&[9]),
        NonAdtElemKey::Tuple(n) => {
            hasher.write(&[10]);
            hasher.write(&(n as u64).to_le_bytes());
        }
        NonAdtElemKey::Closure(def) => {
            hasher.write(&[11]);
            hash_def_id(hasher, def);
        }
        NonAdtElemKey::Coroutine(def) => {
            hasher.write(&[12]);
            hash_def_id(hasher, def);
        }
        NonAdtElemKey::CoroutineClosure(def) => {
            hasher.write(&[13]);
            hash_def_id(hasher, def);
        }
        NonAdtElemKey::Other => hasher.write(&[14]),
    }
}

fn hash_non_adt_box_key(hasher: &mut Hasher128, key: &NonAdtBoxKey) {
    match key {
        NonAdtBoxKey::Tuple(elems) => {
            hasher.write(&[0]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for &e in elems {
                hash_non_adt_elem_key(hasher, e);
            }
        }
        NonAdtBoxKey::Closure(def) => {
            hasher.write(&[1]);
            hash_def_id(hasher, *def);
        }
        NonAdtBoxKey::Coroutine(def) => {
            hasher.write(&[2]);
            hash_def_id(hasher, *def);
        }
        NonAdtBoxKey::CoroutineClosure(def) => {
            hasher.write(&[3]);
            hash_def_id(hasher, *def);
        }
        NonAdtBoxKey::Other => hasher.write(&[4]),
    }
}

fn hash_zst_key(hasher: &mut Hasher128, key: ZstKey) {
    match key {
        ZstKey::Unit => hasher.write(&[0]),
        ZstKey::Adt(def) => {
            hasher.write(&[1]);
            hash_def_id(hasher, def);
        }
        ZstKey::Array0 => hasher.write(&[2]),
        ZstKey::Other => hasher.write(&[3]),
    }
}

fn hash_heap_plan_full(
    hasher: &mut Hasher128,
    heap: &HeapPlan,
    precomputed_pw_digest: Option<Hash128>,
) {
    let HeapFacadeKey {
        typed_heap_mode,
        world2_mode,
        flags,
        raw_alloc_reach,
        any_boxed,
        boxed_defs,
        boxed_non_adt_keys,
        raw_field_projected_defs,
        raw_field_projected_non_adt_keys,
        slot_mutated_boxed_defs,
        observed_zst_fields,
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        unboxed_box_types,
        smi_u32_fields,
        split_i64_fields,
        addr_free_ref_params,
        unsize_vtables,
        std_crate_ids,
        ext,
    } = heap.cache_observable();

    let mode_tag = match typed_heap_mode {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    hasher.write(&[
        mode_tag,
        world2_mode.tag(),
        flags.bits(),
        u8::from(raw_alloc_reach.any()),
        u8::from(raw_alloc_reach.non_rc()),
        u8::from(any_boxed),
    ]);
    match boxed_defs {
        TrackedSet::All => hasher.write(&[1]),
        TrackedSet::Exact(set) => {
            hasher.write(&[0]);
            hasher_write_def_set(hasher, set);
        }
    }
    match boxed_non_adt_keys {
        TrackedSet::All => hasher.write(&[1]),
        TrackedSet::Exact(set) => {
            hasher.write(&[0]);
            hasher.write(&(set.len() as u64).to_le_bytes());
            for k in set {
                hash_non_adt_box_key(hasher, k);
            }
        }
    }
    hasher_write_def_set(hasher, raw_field_projected_defs);
    hasher_write_def_set(hasher, slot_mutated_boxed_defs);
    hasher.write(&(raw_field_projected_non_adt_keys.len() as u64).to_le_bytes());
    for k in raw_field_projected_non_adt_keys {
        hash_non_adt_box_key(hasher, k);
    }
    match observed_zst_fields {
        TrackedSet::All => hasher.write(&[1]),
        TrackedSet::Exact(set) => {
            hasher.write(&[0]);
            hasher.write(&(set.len() as u64).to_le_bytes());
            for &z in set {
                hash_zst_key(hasher, z);
            }
        }
    }
    for set in [
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        unboxed_box_types,
    ] {
        hasher.write(&(set.len() as u64).to_le_bytes());
        for &ty in set {
            hasher.write(&ty.0.to_le_bytes());
        }
    }
    for set in [smi_u32_fields, split_i64_fields] {
        hasher.write(&(set.len() as u64).to_le_bytes());
        for &(ty, f) in set {
            hasher.write(&ty.0.to_le_bytes());
            hasher.write(&f.to_le_bytes());
        }
    }
    for map in [
        heap.identity_free_array_params(),
        &addr_free_ref_params.no_addr_no_ret,
        &addr_free_ref_params.no_addr_may_ret,
        &addr_free_ref_params.offset0_only_read,
        &addr_free_ref_params.offset0_only_rw,
    ] {
        hasher.write(&(map.len() as u64).to_le_bytes());
        for (k, &v) in map {
            hash_str_lp(hasher, k.as_str());
            hasher.write(&v.to_le_bytes());
        }
    }
    hasher.write(&(unsize_vtables.len() as u64).to_le_bytes());
    for (&(ty, principal), &mask) in unsize_vtables {
        hasher.write(&ty.0.to_le_bytes());
        match principal {
            Some(d) => {
                hasher.write(&[1]);
                hash_def_id(hasher, d);
            }
            None => hasher.write(&[0]),
        }
        hasher.write(&[mask]);
    }
    hasher_write_u64_set(hasher, std_crate_ids);
    match ext {
        None => hasher.write(&[0]),
        Some(HeapPlanExt {
            vec_internally_accessed,
            vec_from_raw_disqualified,
            rc_retyped,
            boxed_array_elems,
            isolated_raw_alloc_needs_byte_slice_ref,
            ptr_world,
            native_rc:
                NativeRcPlan {
                    raw_map_handles,
                    count_observed_handles,
                    disqualified_pointees,
                },
            intrusive_native_rc_types,
            intrusive_native_rc_pointees,
            noop_drop_dyn_principals,
            noop_drop_dyn_tys,
        }) => {
            hasher.write(&[1, u8::from(*isolated_raw_alloc_needs_byte_slice_ref)]);
            for ts in [
                vec_internally_accessed,
                vec_from_raw_disqualified,
                rc_retyped,
                raw_map_handles,
                count_observed_handles,
                disqualified_pointees,
            ] {
                match ts {
                    TrackedSet::All => hasher.write(&[1]),
                    TrackedSet::Exact(set) => {
                        hasher.write(&[0]);
                        hasher.write(&(set.len() as u64).to_le_bytes());
                        for &ty in set {
                            hasher.write(&ty.0.to_le_bytes());
                        }
                    }
                }
            }
            for set in [
                intrusive_native_rc_types,
                intrusive_native_rc_pointees,
                noop_drop_dyn_tys,
            ] {
                hasher.write(&(set.len() as u64).to_le_bytes());
                for &ty in set {
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
            hasher_write_def_set(hasher, noop_drop_dyn_principals);
            match boxed_array_elems {
                TrackedSet::All => hasher.write(&[1]),
                TrackedSet::Exact(set) => {
                    hasher.write(&[0]);
                    hasher.write(&(set.len() as u64).to_le_bytes());
                    for &k in set {
                        hash_non_adt_elem_key(hasher, k);
                    }
                }
            }
            match ptr_world {
                None => hasher.write(&[0]),
                Some(pw) => {
                    hasher.write(&[1]);
                    let pw_d =
                        precomputed_pw_digest.unwrap_or_else(|| compute_ptr_world_plan_digest(pw));
                    hasher.write(&pw_d.to_bytes());
                }
            }
        }
    }
}

/// Precomputed batch-level digest shared by every function in a Phase C `batch_probe` call for
/// O(1) [`FnLowerKey`] memoization.
pub(super) struct FnLowerBatchEnvDigest {
    pub(super) common_digest: Hash128,
    pub(super) base_heap_digest: Hash128,
    pub(super) base_windowed_digest: Hash128,
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes exhaustive batch-level digest once per Phase C batch for FnLowerKey memoization"
)]
pub(super) fn compute_fn_lower_batch_env_digest(
    lcx: &LowerAllCx<'_>,
    env_hash: &LinkPhaseEnvHash<'_>,
    opts_digest: Hash128,
    is_streaming: bool,
    spill_prefix: &str,
    sentinel_err: &JsName,
    readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&ErasedCastFacts>,
    ascii_facts_digest: Option<Hash128>,
) -> FnLowerBatchEnvDigest {
    let hash_items_and_indexes = || -> Hash128 {
        let mut h = Hasher128::new();
        h.write(&env_hash.core_location_meta_hash.to_bytes());
        let soa_active = !lcx.soa.is_empty();
        h.write(&(lcx.ctx.items.len() as u64).to_le_bytes());
        for (&id, entry) in lcx.ctx.items {
            hash_item_id(&mut h, id);
            hash_item_entry(&mut h, entry);
            h.write(&[u8::from(
                soa_active && lcx.soa.is_noop_drop_fn_str(&entry.name),
            )]);
        }
        h.write(&(lcx.ctx.drop_glue.len() as u64).to_le_bytes());
        for (&ty, name) in lcx.ctx.drop_glue {
            h.write(&ty.0.to_le_bytes());
            hash_str_lp(&mut h, name);
            h.write(&[u8::from(soa_active && lcx.soa.is_noop_drop_fn_str(name))]);
        }
        h.write(&(lcx.ctx.vec_oob_asserts.len() as u64).to_le_bytes());
        for (&id, &aid) in lcx.ctx.vec_oob_asserts {
            hash_item_id(&mut h, id);
            hash_item_id(&mut h, aid);
        }
        for is_fat in [false, true] {
            let vtables = lcx.str_region.vtables_for(is_fat, lcx.ctx.vtables);
            h.write(&(vtables.len() as u64).to_le_bytes());
            for (&(ty, principal), vt_name) in vtables {
                h.write(&ty.0.to_le_bytes());
                match principal {
                    Some(key) => {
                        h.write(&[1]);
                        hash_def_id(&mut h, key.def);
                        h.write(&key.args_hash.to_le_bytes());
                    }
                    None => h.write(&[0]),
                }
                hash_str_lp(&mut h, vt_name);
            }
        }
        match lcx.vtable_pics {
            None => h.write(&[0]),
            Some(pics) => {
                h.write(&[1]);
                h.write(&(pics.len() as u64).to_le_bytes());
                for &principal in pics.keys() {
                    hash_def_id(&mut h, principal.def);
                    h.write(&principal.args_hash.to_le_bytes());
                    hash_vtable_pic_entries(&mut h, pics, principal);
                }
            }
        }
        h.finish()
    };

    let hash_plans = || -> Hash128 {
        let mut h = Hasher128::new();
        let repr = lcx.repr;
        h.write(&[
            u8::from(repr.has_native_map()),
            u8::from(repr.has_rc_cell()),
        ]);
        h.write(&(repr.committed_iter_types.len() as u64).to_le_bytes());
        for &ty in &repr.committed_iter_types {
            h.write(&ty.0.to_le_bytes());
        }
        h.write(&(repr.rc_cell_ops.len() as u64).to_le_bytes());
        for (name, op) in &repr.rc_cell_ops {
            hash_str_lp(&mut h, name.as_str());
            hash_rc_cell_inline_op(&mut h, op);
        }
        h.write(&(repr.map_inline_ops.len() as u64).to_le_bytes());
        for (name, op) in &repr.map_inline_ops {
            hash_str_lp(&mut h, name.as_str());
            hash_map_inline_op(&mut h, op);
        }

        h.write(&(lcx.pod_flat.layouts().len() as u64).to_le_bytes());
        for (&ty, layout) in lcx.pod_flat.layouts() {
            h.write(&ty.0.to_le_bytes());
            hash_pod_flat_layout(&mut h, layout);
        }
        h.write(&(lcx.flat_i64_array.committed_types().len() as u64).to_le_bytes());
        for (&ty, info) in lcx.flat_i64_array.committed_types() {
            h.write(&ty.0.to_le_bytes());
            h.write(&[u8::from(info.signed)]);
            h.write(&(info.len as u64).to_le_bytes());
            h.write(&info.elem_ty.0.to_le_bytes());
        }
        h.write(&(lcx.flat_fields.entries().len() as u64).to_le_bytes());
        for (&ty, entry) in lcx.flat_fields.entries() {
            h.write(&ty.0.to_le_bytes());
            hash_flat_fields_entry_full(&mut h, entry);
        }
        h.write(&(lcx.soa.layouts().len() as u64).to_le_bytes());
        for (&ty, layout) in lcx.soa.layouts() {
            h.write(&ty.0.to_le_bytes());
            hash_soa_layout_full(&mut h, layout);
        }
        match erased_cast_facts {
            None => h.write(&[0]),
            Some(f) => {
                h.write(&[1, u8::from(f.has_safe_erased_adts())]);
                h.write(&(f.erased_cast_targets.len() as u64).to_le_bytes());
                for &ty in &f.erased_cast_targets {
                    h.write(&ty.0.to_le_bytes());
                }
                h.write(&(f.non_arith_zst_erasers.len() as u64).to_le_bytes());
                for &ty in &f.non_arith_zst_erasers {
                    h.write(&ty.0.to_le_bytes());
                }
                h.write(&(f.safe_erased_adt_fields.len() as u64).to_le_bytes());
                for &(ty, var, fidx) in &f.safe_erased_adt_fields {
                    h.write(&ty.0.to_le_bytes());
                    h.write(&var.to_le_bytes());
                    h.write(&fidx.to_le_bytes());
                }
                h.write(&(f.safe_erased_adt_callees.len() as u64).to_le_bytes());
                for &((ty, var, fidx), callee) in &f.safe_erased_adt_callees {
                    h.write(&ty.0.to_le_bytes());
                    h.write(&var.to_le_bytes());
                    h.write(&fidx.to_le_bytes());
                    hash_item_id(&mut h, callee);
                }
                h.write(&(f.adt_key_fn_fidx.len() as u64).to_le_bytes());
                for (&(ty, var, fidx), &fn_fidx) in &f.adt_key_fn_fidx {
                    h.write(&ty.0.to_le_bytes());
                    h.write(&var.to_le_bytes());
                    h.write(&fidx.to_le_bytes());
                    h.write(&fn_fidx.to_le_bytes());
                }
            }
        }
        match readonly_callees {
            None => h.write(&[0]),
            Some(ro) => {
                h.write(&[1]);
                h.write(&(ro.len() as u64).to_le_bytes());
                for n in ro.iter() {
                    hash_str_lp(&mut h, n.as_str());
                }
            }
        }
        h.finish()
    };

    let hash_base_heap = || -> Hash128 {
        let mut h = Hasher128::new();
        let pw_d = env_hash.base_ptr_world.map(|(_, d)| d);
        hash_heap_plan_full(&mut h, lcx.ctx.heap, pw_d);
        h.finish()
    };

    let hash_base_windowed = || -> Hash128 {
        let mut h = Hasher128::new();
        h.write(&(lcx.windowed_chunk_slice_params.len() as u64).to_le_bytes());
        for (name, &mask) in lcx.windowed_chunk_slice_params {
            hash_str_lp(&mut h, name.as_str());
            h.write(&mask.to_le_bytes());
        }
        h.finish()
    };

    let (items_d, plans_d, base_heap_digest, base_windowed_digest) =
        if crate::par::num_threads() > 1 && lcx.ctx.items.len() >= 128 {
            std::thread::scope(|s| {
                let h_items = s.spawn(hash_items_and_indexes);
                let h_plans = s.spawn(hash_plans);
                let h_heap = s.spawn(hash_base_heap);
                let w_d = hash_base_windowed();
                (
                    h_items.join().expect("fn_lower_memo items hash panicked"),
                    h_plans.join().expect("fn_lower_memo plans hash panicked"),
                    h_heap.join().expect("fn_lower_memo heap hash panicked"),
                    w_d,
                )
            })
        } else {
            (
                hash_items_and_indexes(),
                hash_plans(),
                hash_base_heap(),
                hash_base_windowed(),
            )
        };

    let mut common = Hasher128::new();
    common.write(b"mires.daemon.fn_lower.memo_batch.v3\0");
    common.write(&exe_fingerprint().to_bytes());
    common.write(&opts_digest.to_bytes());
    let bv_tag = match lcx.ctx.byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteInitialized => 2u8,
        ByteViewPlan::RawByteDerefs => 3u8,
    };
    common.write(&[
        u8::from(crate::opt::witness::enabled()),
        u8::from(is_streaming),
        bv_tag,
        lcx.ctx.devirt_policy.cache_tag(),
        u8::from(lcx.ctx.fat_str),
        u8::from(lcx.ctx.track_panic_unwind),
        u8::from(lcx.has_int_to_ptr),
        u8::from(lcx.str_region.is_speculative_region()),
    ]);
    hash_str_lp(&mut common, spill_prefix);
    hash_str_lp(&mut common, sentinel_err.as_str());
    match lcx.bigints {
        Some(bi) => {
            common.write(&[1]);
            hash_str_lp(&mut common, &bi.ok());
        }
        None => common.write(&[0]),
    }
    match ascii_facts_digest {
        Some(d) => {
            common.write(&[1]);
            common.write(&d.to_bytes());
        }
        None => common.write(&[0]),
    }
    common.write(&items_d.to_bytes());
    common.write(&plans_d.to_bytes());

    FnLowerBatchEnvDigest {
        common_digest: common.finish(),
        base_heap_digest,
        base_windowed_digest,
    }
}

/// Computes the per-miss-group environment digest combining `batch` with the group's `AbiPlan`,
/// optional `HeapPlan` override, and optional `windowed` override.
pub(super) fn compute_fn_lower_group_env_digest(
    batch: &FnLowerBatchEnvDigest,
    abi_plan: &AbiPlan,
    heap_override: Option<&HeapPlan>,
    windowed_override: Option<&BTreeMap<JsName, u64>>,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.daemon.fn_lower.memo_group.v1\0");
    h.write(&batch.common_digest.to_bytes());
    hash_abi_plan_full(&mut h, abi_plan);
    match heap_override {
        None => h.write(&batch.base_heap_digest.to_bytes()),
        Some(heap) => {
            let mut hh = Hasher128::new();
            hash_heap_plan_full(&mut hh, heap, None);
            h.write(&hh.finish().to_bytes());
        }
    }
    match windowed_override {
        None => h.write(&batch.base_windowed_digest.to_bytes()),
        Some(win) => {
            let mut wh = Hasher128::new();
            wh.write(&(win.len() as u64).to_le_bytes());
            for (name, &mask) in win {
                hash_str_lp(&mut wh, name.as_str());
                wh.write(&mask.to_le_bytes());
            }
            h.write(&wh.finish().to_bytes());
        }
    }
    h.finish()
}

/// Computes an O(1)-style memoization key for [`compute_fn_lower_key_with_scratch`] using
/// precomputed [`CachedOptPostMeta`] + group environment digest, keeping `bounds_facts` hashed
/// per-function so localized bounds edits still memo-hit all unchanged functions.
///
/// Returns `None` (failing closed to exact `compute_fn_lower_key_with_scratch`) whenever
/// `precomputed_post_opt` lacks `owned_scan`/`owned_closure` or its `body_ref_roots_hash` does not
/// match `item.jir.body_ref()`.
#[expect(
    clippy::too_many_arguments,
    reason = "O(1) FnLowerKey memo key builder pinning every per-function input outside group_env_digest"
)]
pub(super) fn compute_fn_lower_memo_key<'a>(
    group_env_digest: Hash128,
    name: &JsName,
    item: &LinkItem,
    func_item: ItemId,
    carrier_policy: CarrierPolicy,
    interns: &'a Interns,
    lcx: &LowerAllCx<'_>,
    opt_cx: &OptFuncCx<'_>,
    abi_plan: &AbiPlan,
    heap: &HeapPlan,
    type_cache: &TypeTableHashCache<'a>,
    env_hash: &LinkPhaseEnvHash<'_>,
    precomputed_post_opt: &CachedOptPostMeta,
    scratch: &mut FnLowerKeyScratch,
) -> Option<Hash128> {
    let summary = item.jir.summary()?;
    let body_ref = item.jir.body_ref()?;
    let owned_scan = precomputed_post_opt.owned_scan.as_ref()?;
    let owned_closure = precomputed_post_opt.owned_closure.as_ref()?;
    let drop_glue_ty = match body_ref.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
        _ => None,
    };
    let body_sig = body_ref.fn_signature();
    let body_roots_h = hash_body_ref_extra_roots(drop_glue_ty, body_sig);
    if precomputed_post_opt.body_ref_roots_hash != Some(body_roots_h) {
        return None;
    }

    let str_repr = lcx.str_region.str_repr_for(name, Some(abi_plan));
    let str_repr_tag = match str_repr {
        StrWireRepr::Bytes => 0u8,
        StrWireRepr::FatSlice => 1u8,
        StrWireRepr::HostUtf16 => 2u8,
    };
    let plan_retargets = abi_plan.call_retargets(name);
    let merged_retargets = lcx
        .str_region
        .merged_retargets_for(str_repr, plan_retargets);
    let retargets = merged_retargets.as_ref().unwrap_or(plan_retargets);

    let pre_abi_name = abi_plan.clones().get(name).unwrap_or(name);
    let skip_soa = heap.skips_hook(Some(item));
    let prehashed = type_cache.entry_for(interns);
    let needs_interns_pin = !owned_closure.dyn_principals.is_empty()
        || !owned_closure.extra_item_ids.is_empty()
        || (!owned_closure.rc_arc_tys.is_empty() && !env_hash.rc_cell_entries.is_empty());

    let mut h = Hasher128::new();
    h.write(b"mires.daemon.fn_lower.memo.v2\0");
    h.write(&group_env_digest.to_bytes());
    h.write(&[
        str_repr_tag,
        u8::from(lcx.repr.touched.contains(name)),
        u8::from(skip_soa),
        u8::from(lcx.flat_i64_array.is_item_audited(pre_abi_name)),
        u8::from(lcx.flat_fields.is_item_audited(pre_abi_name)),
        u8::from(lcx.soa.is_item_audited(&item.name)),
        u8::from(lcx.soa.is_noop_drop_fn(&item.name)),
        u8::from(needs_interns_pin),
    ]);
    if needs_interns_pin {
        h.write(&prehashed.instance_id().to_le_bytes());
    }
    hash_str_lp(&mut h, name.as_str());
    hash_item_id(&mut h, func_item);
    hash_item_kind(&mut h, item.kind);
    hash_linkage(&mut h, &item.linkage);
    hash_semantic_key(&mut h, &summary.key);
    match summary.abi() {
        Some(abi) => {
            h.write(&[1]);
            hash_abi_signature(&mut h, abi);
        }
        None => h.write(&[0]),
    }
    h.write(&summary.class().0.to_le_bytes());
    hash_item_kind(&mut h, summary.kind);
    match body_ref.semantic() {
        Some(sem) => {
            h.write(&[1]);
            hash_body_semantic(&mut h, sem);
        }
        None => h.write(&[0]),
    }
    hash_str_lp(&mut h, &item.debug_path);
    hash_str_lp(&mut h, &item.crate_name);
    hash_item_origins_for_lower(&mut h, item, interns, Some(prehashed), lcx.ctx.opts)?;

    hash_carrier_policy(&mut h, carrier_policy);
    h.write(&precomputed_post_opt.post_opt_canonical_func_hash.to_bytes());
    h.write(&owned_closure.closure_canon_hash.to_bytes());
    h.write(&body_roots_h.to_bytes());
    if let Some(sig) = body_sig {
        h.write(&[1]);
        hash_body_signature_only(&mut h, sig);
    } else {
        h.write(&[0]);
    }
    h.write(&(retargets.len() as u64).to_le_bytes());
    for (&id, target) in retargets {
        hash_item_id(&mut h, id);
        hash_str_lp(&mut h, target.as_str());
    }
    if !skip_soa && !lcx.soa.is_empty() {
        for &pty in &owned_closure.peeled_tys {
            h.write(&[u8::from(lcx.soa.contains_sub_agg(&interns.types, pty))]);
        }
        for sym in &owned_scan.referenced_fn_names {
            h.write(&[u8::from(lcx.soa.is_noop_drop_fn(sym))]);
        }
        for sym in &owned_closure.extra_fn_names {
            h.write(&[u8::from(lcx.soa.is_noop_drop_fn(sym))]);
        }
        for target in retargets.values() {
            h.write(&[u8::from(lcx.soa.is_noop_drop_fn(target))]);
        }
    }
    // Keep `bounds_facts` per-function so edits affecting 1-2 functions' bounds still memo-hit
    // all remaining unchanged functions.
    if opt_cx.bounds_facts.is_some() {
        let all_item_ids = &mut scratch.all_item_ids;
        all_item_ids.clear();
        all_item_ids.extend_from_slice(&owned_scan.direct_callees);
        all_item_ids.push(func_item);
        all_item_ids.extend_from_slice(&owned_closure.closure_item_ids);
        all_item_ids.extend_from_slice(&owned_closure.extra_item_ids);
        all_item_ids.extend(retargets.keys().copied());
        all_item_ids.sort_unstable();
        all_item_ids.dedup();
        hash_bounds_facts_slice(
            &mut h,
            opt_cx.bounds_facts,
            env_hash.bounds_fast,
            func_item,
            &owned_closure.adt_defs,
            all_item_ids,
            &owned_scan.referenced_static_defs,
            &mut scratch.extra_arena_defs,
        );
    } else {
        h.write(&[0]);
    }
    Some(h.finish())
}

// -------------------------------------------------------------------------------------------
// Cache 3 key builder: `ApplyKey` & `PrepareApplyKey`
// -------------------------------------------------------------------------------------------

fn hash_fat_str_fn_role(hasher: &mut Hasher128, role: &FatStrFnRole) {
    match role {
        FatStrFnRole::NstrAsStr => hasher.write(&[0]),
        FatStrFnRole::NstrFromStr => hasher.write(&[1]),
        FatStrFnRole::NstrPushStr => hasher.write(&[2]),
        FatStrFnRole::StrEq => hasher.write(&[3]),
        FatStrFnRole::StrCmp {
            less,
            equal,
            greater,
        } => {
            hasher.write(&[4]);
            hash_expr_canonical(less, hasher);
            hash_expr_canonical(equal, hasher);
            hash_expr_canonical(greater, hasher);
        }
        FatStrFnRole::StrStartsWith => hasher.write(&[5]),
        FatStrFnRole::StrEndsWith => hasher.write(&[6]),
        FatStrFnRole::EncodeUtf8 => hasher.write(&[7]),
    }
}

fn hash_fat_str_opt_for_sym(hasher: &mut Hasher128, sym: &str, ctx: &FatStrOptCtx) {
    match ctx.const_bytes.get(sym) {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => hasher.write(&[0]),
    }
    match ctx.fn_roles.get(sym) {
        Some(role) => {
            hasher.write(&[1]);
            hash_fat_str_fn_role(hasher, role);
        }
        None => hasher.write(&[0]),
    }
    match ctx.vtable_remaps.get(sym) {
        Some(target) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, target);
            match ctx.const_bytes.get(target) {
                Some(s) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, s);
                }
                None => hasher.write(&[0]),
            }
            match ctx.fn_roles.get(target) {
                Some(role) => {
                    hasher.write(&[1]);
                    hash_fat_str_fn_role(hasher, role);
                }
                None => hasher.write(&[0]),
            }
        }
        None => hasher.write(&[0]),
    }
}

/// O(1) `&str` lookup index over [`FatStrOptCtx`] built once per Phase C prepare/stream batch,
/// avoiding repeated `BTreeMap<String>` traversals across thousands of `compute_apply_key` calls.
pub(crate) struct FatStrOptFastLookup<'a> {
    source: &'a FatStrOptCtx,
    const_bytes: LookupMap<&'a str, &'a str>,
    fn_roles: LookupMap<&'a str, &'a FatStrFnRole>,
    vtable_remaps: LookupMap<&'a str, &'a str>,
}

impl<'a> FatStrOptFastLookup<'a> {
    pub(crate) fn build(ctx: &'a FatStrOptCtx) -> Self {
        let mut const_bytes = LookupMap::with_capacity(ctx.const_bytes.len());
        for (k, v) in &ctx.const_bytes {
            const_bytes.insert(k.as_str(), v.as_str());
        }
        let mut fn_roles = LookupMap::with_capacity(ctx.fn_roles.len());
        for (k, v) in &ctx.fn_roles {
            fn_roles.insert(k.as_str(), v);
        }
        let mut vtable_remaps = LookupMap::with_capacity(ctx.vtable_remaps.len());
        for (k, v) in &ctx.vtable_remaps {
            vtable_remaps.insert(k.as_str(), v.as_str());
        }
        Self {
            source: ctx,
            const_bytes,
            fn_roles,
            vtable_remaps,
        }
    }
}

fn hash_fat_str_opt_for_sym_fast(
    hasher: &mut Hasher128,
    sym: &str,
    fast: &FatStrOptFastLookup<'_>,
) {
    match fast.const_bytes.get(sym) {
        Some(&s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => hasher.write(&[0]),
    }
    match fast.fn_roles.get(sym) {
        Some(&role) => {
            hasher.write(&[1]);
            hash_fat_str_fn_role(hasher, role);
        }
        None => hasher.write(&[0]),
    }
    match fast.vtable_remaps.get(sym) {
        Some(&target) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, target);
            match fast.const_bytes.get(target) {
                Some(&s) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, s);
                }
                None => hasher.write(&[0]),
            }
            match fast.fn_roles.get(target) {
                Some(&role) => {
                    hasher.write(&[1]);
                    hash_fat_str_fn_role(hasher, role);
                }
                None => hasher.write(&[0]),
            }
        }
        None => hasher.write(&[0]),
    }
}

/// Inputs bundled for [`compute_apply_key`].
pub(crate) struct ApplyKeyInput<'a> {
    pub(crate) item: &'a LinkItem,
    pub(crate) pre_apply_refs: &'a BTreeSet<JsName>,
    pub(crate) opts: &'a Opts,
    pub(crate) opts_digest: Hash128,
    pub(crate) fat_str_opt: &'a FatStrOptCtx,
    pub(crate) plain_box_only: bool,
    pub(crate) fat_str: bool,
    pub(crate) is_recursive: bool,
}

/// Computes the narrow `prepare_apply` environment key for `item` and `pre_apply_refs`, shared
/// between [`CachedFnLower::Streamed`] validation and [`PrepareApplyKey`].
#[cfg(test)]
pub(crate) fn compute_apply_key(input: &ApplyKeyInput<'_>) -> Hash128 {
    compute_apply_key_with_fast(input, None)
}

/// Like [`compute_apply_key`], using a prebuilt O(1) [`FatStrOptFastLookup`] when it matches
/// `input.fat_str_opt`.
pub(crate) fn compute_apply_key_with_fast(
    input: &ApplyKeyInput<'_>,
    fat_str_fast: Option<&FatStrOptFastLookup<'_>>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.apply_env.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&input.opts_digest.to_bytes());
    hasher.write(&[
        u8::from(crate::opt::witness::enabled()),
        u8::from(input.plain_box_only),
        u8::from(input.fat_str),
        u8::from(input.is_recursive),
    ]);
    hash_item_kind(&mut hasher, input.item.kind);
    hash_linkage(&mut hasher, &input.item.linkage);
    hash_str_lp(&mut hasher, &input.item.debug_path);
    match &input.item.dts {
        Some(dts) => {
            hasher.write(&[1]);
            hash_dts(&mut hasher, dts);
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&(input.item.zombies.len() as u64).to_le_bytes());
    for z in &input.item.zombies {
        hash_str_lp(&mut hasher, &z.loc);
        hash_str_lp(&mut hasher, &z.message);
    }

    if input.fat_str && PassConfig::from_opts(input.opts).bstr_opt() && input.opts.is_optimized() {
        hasher.write(&[
            1,
            u8::from(input.fat_str_opt.fast_direct_bytes),
            u8::from(input.fat_str_opt.track_string_capacity),
        ]);
        if let Some(fast) = fat_str_fast.filter(|f| std::ptr::eq(f.source, input.fat_str_opt)) {
            hash_fat_str_opt_for_sym_fast(&mut hasher, input.item.name.as_str(), fast);
            for dep in input.pre_apply_refs {
                hash_fat_str_opt_for_sym_fast(&mut hasher, dep.as_str(), fast);
            }
        } else {
            hash_fat_str_opt_for_sym(&mut hasher, input.item.name.as_str(), input.fat_str_opt);
            for dep in input.pre_apply_refs {
                hash_fat_str_opt_for_sym(&mut hasher, dep.as_str(), input.fat_str_opt);
            }
        }
    } else {
        hasher.write(&[0]);
    }
    hasher.finish()
}

/// Computes the deterministic [`PrepareApplyKey`] for a post-`hoist_consts` retained item.
pub(crate) fn compute_prepare_apply_key(
    item: &LinkItem,
    lowered: &LoweredBody,
    apply_key: Hash128,
) -> PrepareApplyKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.prepare_apply.v2\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hash_str_lp(&mut hasher, item.name.as_str());
    hasher.write(&apply_key.to_bytes());

    let stmt_hash = match lowered.decl.cached_stmt_hash() {
        Some(h) => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_c_prepare_apply_hash_hit");
            h
        }
        None => hash_stmt_to_digest(lowered.decl.as_stmt()),
    };
    hasher.write(&stmt_hash.to_bytes());
    hasher.write(&[u8::from(lowered.decl.is_verified())]);

    hasher.write(&(lowered.refs.len() as u64).to_le_bytes());
    for r in &lowered.refs {
        hash_str_lp(&mut hasher, r.as_str());
    }
    hasher.write(&(lowered.names.len() as u64).to_le_bytes());
    for (js, rust) in &lowered.names {
        hash_str_lp(&mut hasher, js);
        hash_str_lp(&mut hasher, rust);
    }
    match &lowered.loc {
        Some(loc) => {
            hasher.write(&[1]);
            hash_loc(&mut hasher, loc);
        }
        None => hasher.write(&[0]),
    }
    match &lowered.dts {
        Some(dts) => {
            hasher.write(&[1]);
            hash_dts(&mut hasher, dts);
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&(lowered.zombies.len() as u64).to_le_bytes());
    for z in &lowered.zombies {
        hash_str_lp(&mut hasher, &z.loc);
        hash_str_lp(&mut hasher, &z.message);
    }
    hasher.write(&(lowered.bigints.len() as u64).to_le_bytes());
    for bi in &lowered.bigints {
        hash_str_lp(&mut hasher, bi);
    }
    hasher.write(&(lowered.hoisted_consts.len() as u64).to_le_bytes());
    for (k, expr) in &lowered.hoisted_consts {
        hash_str_lp(&mut hasher, k.as_str());
        hash_expr_canonical(expr, &mut hasher);
    }
    PrepareApplyKey::from_hash(hasher.finish())
}

// -------------------------------------------------------------------------------------------
// Fail-closed hit validation & payload conversion helpers
// -------------------------------------------------------------------------------------------

fn is_known_non_const_global(name: &str) -> bool {
    matches!(
        name,
        "__rt"
            | "Array"
            | "ArrayBuffer"
            | "BigInt"
            | "BigInt64Array"
            | "BigUint64Array"
            | "Boolean"
            | "DataView"
            | "Error"
            | "Float32Array"
            | "Float64Array"
            | "Function"
            | "Infinity"
            | "Int16Array"
            | "Int32Array"
            | "Int8Array"
            | "JSON"
            | "Map"
            | "Math"
            | "NaN"
            | "Number"
            | "Object"
            | "Promise"
            | "Proxy"
            | "RangeError"
            | "Reflect"
            | "RegExp"
            | "Set"
            | "String"
            | "Symbol"
            | "TextDecoder"
            | "TextEncoder"
            | "TypeError"
            | "Uint16Array"
            | "Uint32Array"
            | "Uint8Array"
            | "Uint8ClampedArray"
            | "console"
            | "globalThis"
            | "isFinite"
            | "isNaN"
            | "parseFloat"
            | "parseInt"
            | "undefined"
    ) || crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
        || name.starts_with(crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX)
        || name.starts_with("$soa_")
}

/// Exact mirror of `hoist_consts::ref_may_be_const_or_static` so `CachedFnLower::Streamed` hits
/// fail closed if any referenced identifier became a `Static` / `Const` / unknown global in the
/// current link.
pub(crate) fn ref_may_be_const_or_static(
    name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
) -> bool {
    if let Some(item) = table.get(name) {
        return !matches!(item.kind, ItemKind::Fn | ItemKind::Import | ItemKind::Alloc);
    }
    !is_known_non_const_global(name.as_str())
}

#[inline]
fn is_linkable_ref_fast(name: &JsName, defined: &LookupSet<&str>) -> bool {
    defined.contains(name.as_str()) || crate::link::is_namer_name(name.as_str())
}

/// O(|refs|) fail-closed dependency refusal check backed by O(1) `LookupSet<&str>` views of
/// `defined` and `live` (identical semantics to [`check_cached_refs_refusal`]).
pub(crate) fn check_cached_refs_refusal_fast(
    item: &LinkItem,
    refs: &BTreeSet<JsName>,
    defined: &LookupSet<&str>,
    live: &LookupSet<&str>,
) -> Result<bool, ()> {
    use std::cmp::Ordering;

    let mut lowered_it = refs
        .iter()
        .filter(|name| is_linkable_ref_fast(name, defined));
    let mut baseline_it = item
        .refs
        .iter()
        .filter(|name| is_linkable_ref_fast(name, defined));
    let mut cur_low = lowered_it.next();
    let mut cur_base = baseline_it.next();
    let mut changed = false;

    loop {
        match (cur_low, cur_base) {
            (Some(lo), Some(ba)) => match lo.cmp(ba) {
                Ordering::Equal => {
                    cur_low = lowered_it.next();
                    cur_base = baseline_it.next();
                }
                Ordering::Less => {
                    if !live.contains(lo.as_str()) {
                        return Err(());
                    }
                    changed = true;
                    cur_low = lowered_it.next();
                }
                Ordering::Greater => {
                    changed = true;
                    cur_base = baseline_it.next();
                }
            },
            (Some(lo), None) => {
                if !live.contains(lo.as_str()) {
                    return Err(());
                }
                changed = true;
                cur_low = lowered_it.next();
            }
            (None, Some(_)) => {
                changed = true;
                break;
            }
            (None, None) => break,
        }
    }
    Ok(changed)
}

#[inline]
fn is_linkable_ref(name: &JsName, defined: &BTreeSet<JsName>) -> bool {
    defined.contains(name) || crate::link::is_namer_name(name.as_str())
}

/// O(|refs|) fail-closed zero-allocation dependency refusal check mirroring `commit::refusal`,
/// returning the current link's exact `refs_changed` flag when all linkable dependencies are
/// prepared.
pub(crate) fn check_cached_refs_refusal(
    item: &LinkItem,
    refs: &BTreeSet<JsName>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
) -> Result<bool, ()> {
    use std::cmp::Ordering;

    let mut lowered_it = refs.iter().filter(|name| is_linkable_ref(name, defined));
    let mut baseline_it = item
        .refs
        .iter()
        .filter(|name| is_linkable_ref(name, defined));
    let mut cur_low = lowered_it.next();
    let mut cur_base = baseline_it.next();
    let mut changed = false;

    loop {
        match (cur_low, cur_base) {
            (Some(lo), Some(ba)) => match lo.cmp(ba) {
                Ordering::Equal => {
                    cur_low = lowered_it.next();
                    cur_base = baseline_it.next();
                }
                Ordering::Less => {
                    if !live.contains(lo) {
                        return Err(());
                    }
                    changed = true;
                    cur_low = lowered_it.next();
                }
                Ordering::Greater => {
                    changed = true;
                    cur_base = baseline_it.next();
                }
            },
            (Some(lo), None) => {
                if !live.contains(lo) {
                    return Err(());
                }
                changed = true;
                cur_low = lowered_it.next();
            }
            (None, Some(_)) => {
                changed = true;
                break;
            }
            (None, None) => break,
        }
    }
    Ok(changed)
}

/// Records which identifiers in `refs` depended on `VerifyConfig` (`known_globals`, `spills`,
/// `sentinel_err`) when caching a verified `PreparedApply`.
pub(super) fn build_cached_prepare_apply(
    ready: &PreparedApply,
    lex_facts: &ItemLexFacts,
    apply_ctx: &ApplyCtx<'_>,
) -> CachedPrepareApply {
    let mut defined_deps = Vec::new();
    let mut spill_deps = Vec::new();
    let mut uses_sentinel_err = false;
    if let Some(cfg) = apply_ctx.verify_cfg {
        for r in &ready.refs {
            if cfg.known_globals.contains(r.as_str()) {
                defined_deps.push(r.clone());
            }
            if cfg.spills.contains(r) {
                spill_deps.push(r.clone());
            }
        }
        uses_sentinel_err = cfg.sentinel_err.is_some_and(|se| ready.refs.contains(se));
    }
    CachedPrepareApply {
        js: ready.js.clone(),
        refs: ready.refs.clone(),
        map: ready.map.clone(),
        dts: ready.dts.clone(),
        zombies: ready.zombies.clone(),
        lex_facts: lex_facts.clone(),
        defined_deps,
        spill_deps,
        uses_sentinel_err,
    }
}

/// Validates that a cached [`CachedPrepareApply`]'s AST-verification assumptions still hold under
/// the current link's [`VerifyConfig`].
pub(crate) fn prepare_apply_verify_deps_valid(
    cached: &CachedPrepareApply,
    verify_cfg: Option<&VerifyConfig<'_>>,
) -> bool {
    let Some(cfg) = verify_cfg else {
        return true;
    };
    if !cached
        .defined_deps
        .iter()
        .all(|d| cfg.known_globals.contains(d.as_str()))
    {
        return false;
    }
    if !cached.spill_deps.iter().all(|s| cfg.spills.contains(s)) {
        return false;
    }
    if cached
        .refs
        .iter()
        .any(|r| cfg.spills.contains(r) && !cached.spill_deps.contains(r))
    {
        return false;
    }
    let cur_sentinel = cfg.sentinel_err.is_some_and(|se| cached.refs.contains(se));
    cur_sentinel == cached.uses_sentinel_err
}

/// Snapshots a [`LoweredBody`] into a cloneable [`CachedLoweredBody`].
pub(crate) fn build_cached_lowered_body(
    body: &LoweredBody,
    defined: &BTreeSet<JsName>,
) -> CachedLoweredBody {
    let defined_deps = if crate::opt::witness::enabled() {
        body.refs
            .iter()
            .filter(|r| defined.contains(*r))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    CachedLoweredBody {
        decl: body.decl.as_stmt().clone(),
        ast_verified: body.decl.is_verified(),
        refs: body.refs.clone(),
        names: body.names.clone(),
        loc: body.loc.clone(),
        dts: body.dts.clone(),
        zombies: body.zombies.clone(),
        bigints: body.bigints.clone(),
        hoisted_consts: body.hoisted_consts.clone(),
        defined_deps,
    }
}

/// Restores a [`LoweredBody`] from [`CachedLoweredBody`], sharing `cached_ast`'s `Arc<Stmt>` with
/// zero AST cloning when available.
pub(crate) fn restore_lowered_body_cow(
    cached: &CachedLoweredBody,
    defined: &BTreeSet<JsName>,
    cached_ast: Option<Arc<CachedRetainedAst>>,
) -> LoweredBody {
    let keep_verified = cached.ast_verified
        && (!crate::opt::witness::enabled()
            || cached.defined_deps.iter().all(|d| defined.contains(d)));
    let decl = match cached_ast {
        Some(ast) => Decl::from_cached_arc(ast, keep_verified),
        None => Decl::from_stmt(cached.decl.clone(), keep_verified),
    };
    LoweredBody {
        decl,
        refs: cached.refs.clone(),
        names: cached.names.clone(),
        loc: cached.loc.clone(),
        dts: cached.dts.clone(),
        zombies: cached.zombies.clone(),
        js_alloc_origins: Vec::new(),
        bigints: cached.bigints.clone(),
        hoisted_consts: cached.hoisted_consts.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::Linkage;
    use crate::link::thin_lto::stage1::thin_lto_opts_hash;
    use mires_jsast::jsast::PropName;

    fn mk_dummy_item(name: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: format!("crate_test::{name}"),
            crate_name: "crate_test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    #[test]
    fn hash_stmt_canonical_distinguishes_hoisted_names_float_signs_and_proto_keys() {
        let hash_of = |stmt: &Stmt| {
            let mut h = Hasher128::new();
            hash_stmt_canonical(stmt, &mut h);
            h.finish()
        };

        let s_hc0 = jsast::function(
            "f",
            vec!["i".to_owned()],
            vec![Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Ident("$hc_0".to_owned())),
                Box::new(Expr::Ident("i".to_owned())),
            )))],
        );
        let s_hc1 = jsast::function(
            "f",
            vec!["i".to_owned()],
            vec![Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Ident("$hc_1".to_owned())),
                Box::new(Expr::Ident("i".to_owned())),
            )))],
        );
        assert_ne!(
            hash_of(&s_hc0),
            hash_of(&s_hc1),
            "$hc_0 -> $hc_1 rename must change hash_stmt_canonical"
        );

        let pos_zero = Stmt::Return(Some(Expr::Num(0.0)));
        let neg_zero = Stmt::Return(Some(Expr::Num(-0.0)));
        assert_ne!(
            hash_of(&pos_zero),
            hash_of(&neg_zero),
            "+0.0 and -0.0 must hash distinctly"
        );

        let obj_plain = Stmt::Return(Some(Expr::Object(vec![(
            PropKey::Plain(PropName::from_static("a")),
            Expr::Num(1.0),
        )])));
        let obj_proto = Stmt::Return(Some(Expr::Object(vec![(PropKey::Proto, Expr::Num(1.0))])));
        assert_ne!(hash_of(&obj_plain), hash_of(&obj_proto));

        // Deeply nested expression chain (5,000 deep) must hash iteratively without stack overflow.
        let mut deep = Expr::Ident("x".to_owned());
        for i in 0..5_000u32 {
            deep = Expr::Binary(
                BinOp::Add,
                Box::new(deep),
                Box::new(Expr::Num(f64::from(i))),
            );
        }
        let deep_stmt = Stmt::Return(Some(deep));
        let h1 = hash_of(&deep_stmt);
        let h2 = hash_of(&deep_stmt);
        assert_eq!(h1, h2);
    }

    #[test]
    fn apply_key_and_prepare_apply_key_invalidate_on_every_relevant_input() {
        let item = mk_dummy_item("worker");
        let refs = BTreeSet::from([JsName::new("helper$h1".to_owned())]);
        let opts_speed = Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let opts_size = Opts::for_profile(crate::opts::Profile::ReleaseSize);
        let d_speed = thin_lto_opts_hash(&opts_speed);
        let d_size = thin_lto_opts_hash(&opts_size);
        let empty_fat = FatStrOptCtx::default();

        let base = compute_apply_key(&ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts_speed,
            opts_digest: d_speed,
            fat_str_opt: &empty_fat,
            plain_box_only: false,
            fat_str: true,
            is_recursive: false,
        });

        // 1. Mutating `is_recursive` invalidates `ApplyKey`.
        let rec = compute_apply_key(&ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts_speed,
            opts_digest: d_speed,
            fat_str_opt: &empty_fat,
            plain_box_only: false,
            fat_str: true,
            is_recursive: true,
        });
        assert_ne!(base, rec);

        // 2. Mutating `plain_box_only` invalidates `ApplyKey`.
        let pbox = compute_apply_key(&ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts_speed,
            opts_digest: d_speed,
            fat_str_opt: &empty_fat,
            plain_box_only: true,
            fat_str: true,
            is_recursive: false,
        });
        assert_ne!(base, pbox);

        // 3. Mutating `opts` invalidates `ApplyKey`.
        let sz = compute_apply_key(&ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts_size,
            opts_digest: d_size,
            fat_str_opt: &empty_fat,
            plain_box_only: false,
            fat_str: true,
            is_recursive: false,
        });
        assert_ne!(base, sz);

        // 4. Mutating `fat_str_opt` for a referenced symbol invalidates `ApplyKey`, while an
        //    unrelated symbol does NOT bust `ApplyKey`.
        let mut fat_unrelated = FatStrOptCtx::default();
        fat_unrelated
            .const_bytes
            .insert("unrelated$h9".to_owned(), "abc".to_owned());
        let with_unrelated = compute_apply_key(&ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts_speed,
            opts_digest: d_speed,
            fat_str_opt: &fat_unrelated,
            plain_box_only: false,
            fat_str: true,
            is_recursive: false,
        });
        assert_eq!(base, with_unrelated);

        let mut fat_related = FatStrOptCtx::default();
        fat_related
            .vtable_remaps
            .insert("helper$h1".to_owned(), "helper$h1$fstr".to_owned());
        let with_related = compute_apply_key(&ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts_speed,
            opts_digest: d_speed,
            fat_str_opt: &fat_related,
            plain_box_only: false,
            fat_str: true,
            is_recursive: false,
        });
        assert_ne!(base, with_related);

        // 5. `PrepareApplyKey` invalidates when `hoist_consts` renames `$hc_0` -> `$hc_1`.
        let mk_body = |hc: &str| LoweredBody {
            decl: Decl::from_stmt(
                jsast::function(
                    "worker",
                    Vec::new(),
                    vec![Stmt::Return(Some(Expr::Ident(hc.to_owned())))],
                ),
                true,
            ),
            refs: BTreeSet::from([JsName::new(hc.to_owned())]),
            names: Vec::new(),
            loc: None,
            dts: None,
            zombies: Vec::new(),
            js_alloc_origins: Vec::new(),
            bigints: BTreeSet::new(),
            hoisted_consts: BTreeMap::new(),
        };
        let k0 = compute_prepare_apply_key(&item, &mk_body("$hc_0"), base);
        let k1 = compute_prepare_apply_key(&item, &mk_body("$hc_1"), base);
        assert_ne!(k0, k1);
    }

    #[test]
    fn ref_may_be_const_or_static_matches_prescan_table_classification() {
        let mut table = BTreeMap::new();
        table.insert(JsName::new("fn_dep".to_owned()), mk_dummy_item("fn_dep"));
        let mut stat = mk_dummy_item("static_dep");
        stat.kind = ItemKind::Static;
        table.insert(JsName::new("static_dep".to_owned()), stat);
        let mut cst = mk_dummy_item("const_dep");
        cst.kind = ItemKind::Const;
        table.insert(JsName::new("const_dep".to_owned()), cst);

        assert!(!ref_may_be_const_or_static(
            &JsName::new("fn_dep".to_owned()),
            &table
        ));
        assert!(!ref_may_be_const_or_static(
            &JsName::new("__rt".to_owned()),
            &table
        ));
        assert!(!ref_may_be_const_or_static(
            &JsName::new("Uint8Array".to_owned()),
            &table
        ));
        assert!(ref_may_be_const_or_static(
            &JsName::new("static_dep".to_owned()),
            &table
        ));
        assert!(ref_may_be_const_or_static(
            &JsName::new("const_dep".to_owned()),
            &table
        ));
        assert!(ref_may_be_const_or_static(
            &JsName::new("unknown_global".to_owned()),
            &table
        ));
    }

    fn build_test_caller_fixture() -> (
        JsName,
        LinkItem,
        VerifiedFunc<AbiRewritten>,
        Arc<Interns>,
        ItemId,
        TypeId,
    ) {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RBlockId, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, FnBody, InlineHint, Local,
            LocalRole, Signature, Terminator,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};

        let u32_ty = TypeId(10);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        let callee_link = interns.intern_str("callee$h1");
        let caller_path = interns.intern_str("crate_t::caller");
        let caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let callee_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            instantiation: 2,
        };
        let sig = Signature {
            arguments: vec![u32_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb = FuncBuilder::new(caller_id, sig.clone());
        let arg0 = fb.param(u32_ty, OriginId(0));
        let call_res = fb.op(
            RBlockId(0),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: callee_link,
                },
                args: vec![arg0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            OriginId(0),
        );
        fb.terminate(RBlockId(0), RTerm::Return(Some(call_res)));
        let func = fb
            .finish()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid test func")
            .into_abi_rewritten_unchanged();

        let body = Body::Function(FnBody {
            item: caller_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: u32_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: u32_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Terminator,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(0), OriginId(0)]),
            item_path: caller_path,
            root: None,
        };
        let interns_arc = Arc::new(interns);
        let name = JsName::new("caller$h1".to_owned());
        let mut item = mk_dummy_item("caller$h1");
        item.refs = BTreeSet::from([JsName::new("callee$h1".to_owned())]);
        item.jir = crate::item::LinkJir::from_decoded(
            ItemSummary::synthetic_available(name.clone(), Some(caller_id)),
            body,
            origins,
            Arc::clone(&interns_arc),
        );
        (name, item, func, interns_arc, callee_id, u32_ty)
    }

    #[test]
    fn fn_lower_key_and_opt_key_invalidate_on_abi_ascii_effects_and_opts_and_refusal_fails_closed()
    {
        use crate::analysis::ascii::AsciiFacts;
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatSig};
        use crate::plan::flat_fields::FlatFieldsPlan;
        use crate::plan::flat_i64_array::FlatI64ArrayPlan;
        use crate::plan::native_types::ReprOutcome;
        use crate::plan::pod_flat::PodFlatPlan;
        use crate::plan::soa_vec::SoaPlan;
        use mires_jir_ssa::repr::ValueId;

        let (name, item, func, interns_arc, callee_id, u32_ty) = build_test_caller_fixture();

        let opts_speed = Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let opts_size = Opts::for_profile(crate::opts::Profile::ReleaseSize);
        let d_speed = thin_lto_opts_hash(&opts_speed);
        let d_size = thin_lto_opts_hash(&opts_size);
        let type_cache = TypeTableHashCache::from_interns([interns_arc.as_ref()]);

        // 1. `OptFuncKey` (field_effects vs prepare_opt) domain separation + opts/field_effects
        //    sensitivity.
        let fe_default = FieldEffects::default();
        let mut fe_flipped_alloc = FieldEffects::default();
        fe_flipped_alloc.has_custom_allocator = !fe_default.has_custom_allocator;
        let k_fe_base = compute_field_effects_opt_key(
            &name,
            &func,
            interns_arc.as_ref(),
            d_speed,
            &fe_default,
            &type_cache,
        );
        let k_fe_alloc = compute_field_effects_opt_key(
            &name,
            &func,
            interns_arc.as_ref(),
            d_speed,
            &fe_flipped_alloc,
            &type_cache,
        );
        assert_ne!(k_fe_base, k_fe_alloc);

        let opt_cx_speed = OptFuncCx {
            opts: &opts_speed,
            bounds_facts: None,
            effects: None,
        };
        let opt_cx_size = OptFuncCx {
            opts: &opts_size,
            bounds_facts: None,
            effects: None,
        };
        let k_prep_speed = compute_prepare_opt_key(
            &name,
            &func,
            interns_arc.as_ref(),
            d_speed,
            &opt_cx_speed,
            &type_cache,
        );
        let k_prep_size = compute_prepare_opt_key(
            &name,
            &func,
            interns_arc.as_ref(),
            d_size,
            &opt_cx_size,
            &type_cache,
        );
        assert_ne!(k_fe_base, k_prep_speed);
        assert_ne!(k_prep_speed, k_prep_size);

        // 2. `FnLowerKey` invalidates on `abi_plan` callee signature, `ascii` facts, and `opts`.
        let mut table = BTreeMap::new();
        table.insert(name.clone(), item.clone());
        let defined = BTreeSet::from([name.clone(), JsName::new("callee$h1".to_owned())]);
        let live = defined.clone();
        let items_idx = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let vtables = VtableIndex::new();
        let heap = HeapPlan::default();
        let repr = ReprOutcome::default();
        let soa = SoaPlan::default();
        let pod_flat = PodFlatPlan::default();
        let flat_i64 = FlatI64ArrayPlan::default();
        let flat_fields = FlatFieldsPlan::default();
        let str_region = InstalledStrRegion::uniform(false);
        let empty_abi = AbiPlan::default();
        let empty_windowed = BTreeMap::new();
        let names = vec![name.clone()];
        let sentinel_err = JsName::new("$err".to_owned());
        let env_hash = LinkPhaseEnvHash::build(&items_idx, &repr, &str_region, &vtables, &heap);

        let ctx_speed = super::super::phase_c::Ctx {
            opts: &opts_speed,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items_idx,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let ctx_size = super::super::phase_c::Ctx {
            opts: &opts_size,
            ..ctx_speed
        };
        let lcx_speed = LowerAllCx {
            table: &table,
            names: &names,
            ctx: &ctx_speed,
            plan: &empty_abi,
            repr: &repr,
            repr_body_overrides: None,
            soa: &soa,
            pod_flat: &pod_flat,
            flat_i64_array: &flat_i64,
            flat_fields: &flat_fields,
            str_region: &str_region,
            effects: None,
            windowed_chunk_slice_params: &empty_windowed,
            has_int_to_ptr: false,
            defined: &defined,
            live: &live,
            fault: None,
            bigints: None,
            vtable_pics: None,
        };
        let lcx_size = LowerAllCx {
            ctx: &ctx_size,
            ..lcx_speed
        };

        let mk_fn_key = |lcx: &LowerAllCx<'_>,
                         opt_cx: &OptFuncCx<'_>,
                         abi_plan: &AbiPlan,
                         ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'_>>,
                         opts_digest: Hash128| {
            compute_fn_lower_key(&FnLowerKeyInput {
                name: &name,
                item: &item,
                func: &func,
                interns: interns_arc.as_ref(),
                lcx,
                opt_cx,
                abi_plan,
                heap: &heap,
                windowed: &empty_windowed,
                ascii,
                readonly_callees: None,
                erased_cast_facts: None,
                spill_prefix: "$s",
                sentinel_err: &sentinel_err,
                opts_digest,
                is_streaming: true,
                type_cache: &type_cache,
                env_hash: &env_hash,
                precomputed_post_opt: None,
                phase_c_cache: None,
            })
            .expect("fn lower key computes")
        };

        let base_fn_key = mk_fn_key(&lcx_speed, &opt_cx_speed, &empty_abi, None, d_speed);

        // Mutating `abi_plan` callee signature invalidates `FnLowerKey`.
        let callee_abi = AbiPlan::for_target_test(
            callee_id,
            JsName::new("callee$h1".to_owned()),
            FlatSig {
                params: vec![Some(FlatParam::i64_pair(u32_ty))],
                result: None,
                spill: 0,
                returns_out_field: false,
            },
        );
        let abi_changed_key = mk_fn_key(&lcx_speed, &opt_cx_speed, &callee_abi, None, d_speed);
        assert_ne!(base_fn_key, abi_changed_key);

        // Mutating `ascii` facts invalidates `FnLowerKey`.
        let mut ascii_facts = AsciiFacts::default();
        ascii_facts
            .funcs
            .insert(name.clone(), BTreeSet::from([ValueId(0)]));
        let ascii_changed_key = mk_fn_key(
            &lcx_speed,
            &opt_cx_speed,
            &empty_abi,
            Some(ascii_facts.for_item(&name)),
            d_speed,
        );
        assert_ne!(base_fn_key, ascii_changed_key);

        // Mutating `opts` invalidates `FnLowerKey`.
        let opts_changed_key = mk_fn_key(&lcx_size, &opt_cx_size, &empty_abi, None, d_size);
        assert_ne!(base_fn_key, opts_changed_key);

        // 3. `check_cached_refs_refusal` fails closed on unprepared/dangling symbol in `(defined, live)`.
        let ok_refs = BTreeSet::from([JsName::new("callee$h1".to_owned())]);
        assert_eq!(
            check_cached_refs_refusal(&item, &ok_refs, &defined, &live),
            Ok(false)
        );
        let mut dangling_refs = ok_refs.clone();
        dangling_refs.insert(JsName::new("missing$h0000000000000009".to_owned()));
        assert_eq!(
            check_cached_refs_refusal(&item, &dangling_refs, &defined, &live),
            Err(())
        );
        let live_extra = BTreeSet::from([
            name,
            JsName::new("callee$h1".to_owned()),
            JsName::new("extra$h3".to_owned()),
        ]);
        let mut expanded_refs = ok_refs;
        expanded_refs.insert(JsName::new("extra$h3".to_owned()));
        assert_eq!(
            check_cached_refs_refusal(&item, &expanded_refs, &live_extra, &live_extra),
            Ok(true)
        );
    }

    #[test]
    fn opt_func_key_invalidates_on_renumbered_interns_while_canonical_hash_matches() {
        let mut interns_a = Interns::new();
        let file_a = interns_a.intern_str("src/lib.rs");
        let callee_a = interns_a.intern_str("callee$h1");
        let fact_a = interns_a.intern_source_fact(mires_object::jir::origin::SourceFact {
            file: file_a,
            line: 10,
            col: 4,
        });

        let mut interns_b = Interns::new();
        let _pad_str = interns_b.intern_str("padding_to_shift_slots");
        let file_b = interns_b.intern_str("src/lib.rs");
        let callee_b = interns_b.intern_str("callee$h1");
        let _pad_fact = interns_b.intern_source_fact(mires_object::jir::origin::SourceFact {
            file: _pad_str,
            line: 1,
            col: 1,
        });
        let fact_b = interns_b.intern_source_fact(mires_object::jir::origin::SourceFact {
            file: file_b,
            line: 10,
            col: 4,
        });
        assert_ne!(callee_a, callee_b);
        assert_ne!(fact_a, fact_b);

        let build_call_func = |callee_str: StrId, fact_id: SourceFactId, ins: &mut Interns| {
            use mires_jir_ssa::repr::{FuncBuilder, RBlockId};
            use mires_object::jir::origin::OriginId;
            use mires_object::jir::semantic::{AbiSignature, InlineHint, Signature};
            use mires_object::jir::types::{
                IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
            };

            let u32_ty = TypeId(101);
            ins.intern_type(TypeDescriptor {
                id: u32_ty,
                name: None,
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(u32_ty)
                },
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
            });
            let caller_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: vec![u32_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(caller_id, sig);
            let arg0 = fb.param(u32_ty, OriginId(0));
            let call_res = fb.op(
                RBlockId(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 9,
                            },
                            instantiation: 0,
                        },
                        link_name: callee_str,
                    },
                    args: vec![arg0],
                    track_caller: CallerLocation::Site(fact_id),
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(call_res)));
            fb.finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&ins.types)
                .expect("valid PreAbi func")
                .into_abi_rewritten_unchanged()
        };

        let func_a = build_call_func(callee_a, fact_a, &mut interns_a);
        let func_b = build_call_func(callee_b, fact_b, &mut interns_b);

        // Canonical hash (used by `FnLowerKey`) stays equal across CGU-local renumbering.
        let mut ha = Hasher128::new();
        let mut hb = Hasher128::new();
        hash_func_canonical_and_scan(&mut ha, func_a.as_func(), &interns_a, true);
        hash_func_canonical_and_scan(&mut hb, func_b.as_func(), &interns_b, true);
        assert_eq!(ha.finish(), hb.finish());

        // `OptFuncKey` (returning `VerifiedFunc` carrying raw IDs) MUST diverge on renumbering.
        let tc = TypeTableHashCache::from_interns([&interns_a, &interns_b]);
        let fe = FieldEffects::default();
        let name = JsName::new("caller$h1".to_owned());
        let opts_d = Hash128 { lo: 1, hi: 2 };
        let key_a = compute_field_effects_opt_key(&name, &func_a, &interns_a, opts_d, &fe, &tc);
        let key_b = compute_field_effects_opt_key(&name, &func_b, &interns_b, opts_d, &fe, &tc);
        assert_ne!(
            key_a, key_b,
            "OptFuncKey must reject renumbered Interns slots to avoid dangling StrId/SourceFactId"
        );
    }

    #[test]
    fn hash_item_origins_for_lower_matches_loaded_vs_thin_summary_origin_full_hash() {
        use crate::item::LinkJir;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
        use mires_object::jir::semantic::{BasicBlock, Body, FnBody, Local, LocalRole, Terminator};
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};

        let mut ins = Interns::new();
        let unit_ty = TypeId(1);
        ins.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        let path_s = ins.intern_str("app::origins_parity");
        let file_s = ins.intern_str("src/origins.rs");
        let local_s = ins.intern_str("arg_x");
        let gen_s = ins.intern_str("synthetic_glue");
        let sf_root = ins.intern_source_fact(SourceFact {
            file: file_s,
            line: 10,
            col: 1,
        });
        let sf_stmt = ins.intern_source_fact(SourceFact {
            file: file_s,
            line: 14,
            col: 8,
        });
        let sf_mut = ins.intern_source_fact(SourceFact {
            file: file_s,
            line: 15,
            col: 8,
        });

        let mut origins = OriginTable::empty(path_s);
        origins.root = Some(sf_root);
        origins.origins.push(Origin {
            kind: OriginKind::Local,
            source: Some(sf_root),
            local_name: Some(local_s),
            inline_stack: Vec::new(),
        });
        origins.origins.push(Origin {
            kind: OriginKind::Statement,
            source: Some(sf_stmt),
            local_name: None,
            inline_stack: vec![OriginId(0)],
        });
        origins.origins.push(Origin {
            kind: OriginKind::Generated(gen_s),
            source: None,
            local_name: None,
            inline_stack: Vec::new(),
        });
        origins.locals.push(OriginId(0));
        origins.statements.push(OriginId(1));
        origins.terminators.push(OriginId(2));

        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 5,
                    local_hash: 77,
                },
                instantiation: 77,
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: unit_ty,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::Return,
                cleanup: false,
            }]),
        });

        let mut thin_with_spans = ThinSummary::of_with_origins(&body, Some(&origins), &ins);
        thin_with_spans
            .flags
            .insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
        assert!(thin_with_spans.has_canonical_hashes());

        let name = JsName::new("origins_parity$h1".to_owned());
        let summary = ItemSummary::synthetic_available(name.clone(), Some(body.item()))
            .with_thin(Some(thin_with_spans));
        let interns = Arc::new(ins);

        let mk_item = |jir: LinkJir| LinkItem {
            name: name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "app::origins_parity".to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        };

        let item_loaded = mk_item(LinkJir::from_decoded(
            summary.clone(),
            body.clone(),
            origins.clone(),
            Arc::clone(&interns),
        ));
        let item_thin_only = mk_item(LinkJir::from_summary_with_interns(
            summary.clone(),
            Arc::clone(&interns),
        ));
        assert!(item_loaded.jir.origins().is_some());
        assert!(item_thin_only.jir.origins().is_none());

        let hash_one = |item: &LinkItem, opts: &Opts| {
            let mut h = Hasher128::new();
            hash_item_origins_for_lower(&mut h, item, &interns, None, opts)
                .expect("origin hash must succeed");
            h.finish()
        };

        // 1. Source maps OFF + MAY_READ_ORIGIN_SPANS: loaded vs thin-only MUST match bit-for-bit!
        let opts_no_sm = Opts::default();
        let h_loaded_no_sm = hash_one(&item_loaded, &opts_no_sm);
        let h_thin_no_sm = hash_one(&item_thin_only, &opts_no_sm);
        assert_eq!(
            h_loaded_no_sm, h_thin_no_sm,
            "loaded OriginTable and ThinSummary::origin_full_hash must produce identical digest"
        );

        // 2. Source maps ON (`needs_origins == true`): loaded vs thin-only MUST also match!
        let opts_sm = Opts::default().with_source_map(true);
        let h_loaded_sm = hash_one(&item_loaded, &opts_sm);
        let h_thin_sm = hash_one(&item_thin_only, &opts_sm);
        assert_eq!(h_loaded_sm, h_thin_sm);
        assert_eq!(h_loaded_no_sm, h_loaded_sm);

        // 3. Mutating an origin span line number MUST invalidate the digest!
        let mut origins_mut = origins;
        origins_mut.origins[OriginId(1)].source = Some(sf_mut);
        let item_mutated = mk_item(LinkJir::from_decoded(
            summary,
            body,
            origins_mut,
            Arc::clone(&interns),
        ));
        assert_ne!(hash_one(&item_mutated, &opts_no_sm), h_loaded_no_sm);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Decoded vs EvictedFn SoA FnLowerKey parity fixture"
    )]
    fn fn_lower_key_decoded_vs_evicted_matches_with_non_empty_soa_plan() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::plan::abi_flat::AbiPlan;
        use crate::plan::flat_fields::FlatFieldsPlan;
        use crate::plan::flat_i64_array::FlatI64ArrayPlan;
        use crate::plan::native_types::ReprOutcome;
        use crate::plan::pod_flat::PodFlatPlan;
        use crate::plan::soa_vec::{
            SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField,
            SoaFieldKey, SoaFields, SoaLayout, SoaPlan, SoaScalar,
        };
        use mires_jir_ssa::repr::{FuncBuilder, RBlockId, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{FnBodyHeader, ObjectIdentity};
        use mires_object::item::{JsItem, JsItemPayload};
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, BasicBlock, Body, BodySemantic, FnBody, InlineHint, Local, LocalRole,
            Signature, Terminator,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, NominalAbi,
            PinnedBoundary, StructMeta, TypeDescriptor,
        };
        use mires_object::jir::JirItem;

        let u32_ty = TypeId(10);
        let pair_ty = TypeId(20);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        let pair_name = interns.intern_str("Pair");
        let f_a = interns.intern_str("a");
        let f_b = interns.intern_str("b");
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(pair_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_a),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_b),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(pair_ty),
        });

        let mk_fn_spec = |sym: &str, hash: u64, arg_ty: TypeId, ins: &mut Interns| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                instantiation: u128::from(hash),
            };
            let path = ins.intern_str(sym);
            let sig = Signature {
                arguments: vec![arg_ty],
                result: arg_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: arg_ty,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: arg_ty,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: sig.clone(),
            });
            let origins = OriginTable {
                origins: IndexVec::from(vec![Origin {
                    kind: OriginKind::Terminator,
                    source: None,
                    local_name: None,
                    inline_stack: Vec::new(),
                }]),
                statements: Vec::new(),
                terminators: IndexVec::from(vec![OriginId(0)]),
                locals: IndexVec::from(vec![OriginId(0), OriginId(0)]),
                item_path: path,
                root: None,
            };
            let js_item = JsItem {
                name: JsName::new(sym.to_owned()),
                kind: ItemKind::Fn,
                payload: JsItemPayload::encoded(JirItem { body, origins }),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: sym.to_owned(),
                dts: None,
                allocator_provider: Default::default(),
            };
            let mut fb = FuncBuilder::new(item_id, sig);
            let p0 = fb.param(arg_ty, OriginId(0));
            fb.terminate(RBlockId(0), RTerm::Return(Some(p0)));
            (js_item, fb.finish())
        };

        let (touch_js, touch_raw) = mk_fn_spec("touches_soa$h1", 101, pair_ty, &mut interns);
        let (other_js, other_raw) = mk_fn_spec("unrelated_fn$h1", 102, u32_ty, &mut interns);
        let touch_vf = touch_raw
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid touch fn")
            .into_abi_rewritten_unchanged();
        let other_vf = other_raw
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid other fn")
            .into_abi_rewritten_unchanged();

        let bytes = crate::item::write_object(
            &[touch_js, other_js],
            "cgu_soa",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read = crate::item::read_object(&bytes)
            .expect("valid object")
            .expect("mires object");
        let mut decoded_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut evicted_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for mut entry in read.items {
            assert!(entry.jir.decode_with_origins(true).expect("decode"));
            assert!(entry.jir.body().is_some());
            decoded_items.insert(entry.name.clone(), entry.clone());
            assert!(
                entry.jir.evict_fn_body(|fb, _| FnBodyHeader {
                    item: fb.item,
                    semantic: fb.semantic,
                    signature: fb.signature.clone(),
                    caller_location_tys: Vec::new(),
                    has_host_block_or_extern: false,
                    boundary_call_tys: Vec::new(),
                    boundary_host_helpers: Vec::new(),
                    std_call_crates: Vec::new(),
                }),
                "must evict to LinkJir::EvictedFn"
            );
            assert!(entry.jir.body().is_none());
            evicted_items.insert(entry.name.clone(), entry);
        }

        let soa_layout = SoaLayout {
            elem_ty: pair_ty,
            root: SoaAggregate {
                ty: pair_ty,
                kind: SoaAggregateKind::Struct,
                children: vec![
                    SoaChild {
                        field_idx: 0,
                        key: SoaFieldKey::StructProp("a".to_owned()),
                        ty: u32_ty,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx(0),
                        },
                    },
                    SoaChild {
                        field_idx: 1,
                        key: SoaFieldKey::StructProp("b".to_owned()),
                        ty: u32_ty,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx(1),
                        },
                    },
                ],
                field_to_child: BTreeMap::from([(0, 0), (1, 1)]),
            },
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: u32_ty,
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: u32_ty,
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: std::num::NonZeroU64::new(8).expect("non-zero"),
            min_cap: 4,
            max_elems: 1_000_000,
            id: 0,
            empty_name: JsName::new("$soa_e0".to_owned()),
            alloc_name: JsName::new("$soa_a0".to_owned()),
            zeroed_name: JsName::new("$soa_z0".to_owned()),
            grow_name: JsName::new("$soa_g0".to_owned()),
            reserve_name: JsName::new("$soa_r0".to_owned()),
            try_reserve_name: JsName::new("$soa_tr0".to_owned()),
            shrink_name: JsName::new("$soa_s0".to_owned()),
            copy_name: JsName::new("$soa_c0".to_owned()),
        };
        let soa = SoaPlan::from_layouts_for_test(BTreeMap::from([(pair_ty, soa_layout)]));

        let touch_name = JsName::new("touches_soa$h1".to_owned());
        let other_name = JsName::new("unrelated_fn$h1".to_owned());
        let opts = Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let opts_digest = thin_lto_opts_hash(&opts);
        let opt_cx = OptFuncCx {
            opts: &opts,
            bounds_facts: None,
            effects: None,
        };
        let items_idx = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let vtables = VtableIndex::new();
        let heap = HeapPlan::default();
        let repr = ReprOutcome::default();
        let pod_flat = PodFlatPlan::default();
        let flat_i64 = FlatI64ArrayPlan::default();
        let flat_fields = FlatFieldsPlan::default();
        let str_region = InstalledStrRegion::uniform(false);
        let empty_abi = AbiPlan::default();
        let empty_windowed = BTreeMap::new();
        let sentinel_err = JsName::new("$err".to_owned());
        let names = vec![touch_name.clone(), other_name.clone()];
        let defined: BTreeSet<JsName> = names.iter().cloned().collect();
        let live = defined.clone();
        let env_hash = LinkPhaseEnvHash::build(&items_idx, &repr, &str_region, &vtables, &heap);
        let ctx = super::super::phase_c::Ctx {
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items_idx,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };

        let compute_key =
            |table: &BTreeMap<JsName, LinkItem>, name: &JsName, vf: &VerifiedFunc<AbiRewritten>| {
                let item = &table[name];
                let ins = item.jir.interns().expect("interns");
                let tc = TypeTableHashCache::from_interns([ins]);
                let lcx = LowerAllCx {
                    table,
                    names: &names,
                    ctx: &ctx,
                    plan: &empty_abi,
                    repr: &repr,
                    repr_body_overrides: None,
                    soa: &soa,
                    pod_flat: &pod_flat,
                    flat_i64_array: &flat_i64,
                    flat_fields: &flat_fields,
                    str_region: &str_region,
                    effects: None,
                    windowed_chunk_slice_params: &empty_windowed,
                    has_int_to_ptr: false,
                    defined: &defined,
                    live: &live,
                    fault: None,
                    bigints: None,
                    vtable_pics: None,
                };
                compute_fn_lower_key(&FnLowerKeyInput {
                    name,
                    item,
                    func: vf,
                    interns: ins,
                    lcx: &lcx,
                    opt_cx: &opt_cx,
                    abi_plan: &empty_abi,
                    heap: &heap,
                    windowed: &empty_windowed,
                    ascii: None,
                    readonly_callees: None,
                    erased_cast_facts: None,
                    spill_prefix: "$s",
                    sentinel_err: &sentinel_err,
                    opts_digest,
                    is_streaming: true,
                    type_cache: &tc,
                    env_hash: &env_hash,
                    precomputed_post_opt: None,
                    phase_c_cache: None,
                })
                .expect("FnLowerKey must succeed")
            };

        let k_touch_dec = compute_key(&decoded_items, &touch_name, &touch_vf);
        let k_touch_ev = compute_key(&evicted_items, &touch_name, &touch_vf);
        assert_eq!(
            k_touch_dec, k_touch_ev,
            "Decoded vs EvictedFn must produce identical FnLowerKey for SoA-touching fn"
        );

        let k_other_dec = compute_key(&decoded_items, &other_name, &other_vf);
        let k_other_ev = compute_key(&evicted_items, &other_name, &other_vf);
        assert_eq!(
            k_other_dec, k_other_ev,
            "Decoded vs EvictedFn must produce identical FnLowerKey for sibling non-SoA fn in same CGU"
        );

        // Verify `SoaPlan::func_may_touch_soa` matches across Decoded and EvictedFn too.
        for table in [&decoded_items, &evicted_items] {
            let t_item = &table[&touch_name];
            let o_item = &table[&other_name];
            assert!(soa.func_may_touch_soa(
                &touch_name,
                touch_vf.as_func(),
                t_item.jir.body_ref(),
                t_item.jir.interns().expect("interns"),
            ));
            assert!(!soa.func_may_touch_soa(
                &other_name,
                other_vf.as_func(),
                o_item.jir.body_ref(),
                o_item.jir.interns().expect("interns"),
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end body_ref extra-root owned_closure parity fixture"
    )]
    fn fn_lower_key_reuses_body_ref_owned_closure_bit_identical() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::plan::abi_flat::AbiPlan;
        use crate::plan::flat_fields::FlatFieldsPlan;
        use crate::plan::flat_i64_array::FlatI64ArrayPlan;
        use crate::plan::native_types::ReprOutcome;
        use crate::plan::pod_flat::PodFlatPlan;
        use crate::plan::soa_vec::SoaPlan;
        use mires_jir_ssa::repr::{FuncBuilder, RBlockId, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::{
            AbiSignature, BasicBlock, Body, BodySemantic, FnBody, InlineHint, Local, LocalRole,
            Signature, Terminator,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};

        let u32_ty = TypeId(10);
        let extra_sig_ty = TypeId(30);
        let mut interns = Interns::new();
        for ty in [u32_ty, extra_sig_ty] {
            interns.intern_type(TypeDescriptor {
                id: ty,
                name: None,
                kind: TypeKind::Integer {
                    signed: ty == extra_sig_ty,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: ty == extra_sig_ty,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(ty)
                },
            });
        }
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 11,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let post_abi_sig = Signature {
            arguments: vec![u32_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let pre_abi_sig = Signature {
            arguments: vec![extra_sig_ty],
            result: u32_ty,
            abi: post_abi_sig.abi,
        };
        let mut fb = FuncBuilder::new(item_id, post_abi_sig);
        let p0 = fb.param(u32_ty, OriginId(0));
        fb.terminate(RBlockId(0), RTerm::Return(Some(p0)));
        let vf = fb
            .finish()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid fn")
            .into_abi_rewritten_unchanged();
        let path = interns.intern_str("crate_t::abi_flat_sig");
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: u32_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: extra_sig_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: pre_abi_sig,
        });
        let origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Terminator,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(0), OriginId(0)]),
            item_path: path,
            root: None,
        };
        let interns_arc = Arc::new(interns);
        let name = JsName::new("abi_flat_sig$h1".to_owned());
        let mut item = mk_dummy_item("abi_flat_sig$h1");
        item.jir = crate::item::LinkJir::from_decoded(
            ItemSummary::synthetic_available(name.clone(), Some(item_id)),
            body,
            origins,
            Arc::clone(&interns_arc),
        );

        let table = BTreeMap::from([(name.clone(), item.clone())]);
        let phase_c_cache = PhaseCAnalysesMemCache::new();
        let tc = TypeTableHashCache::from_table_cached(
            &table,
            std::slice::from_ref(&name),
            &phase_c_cache,
        );
        let post_meta =
            compute_opt_post_meta(&vf, interns_arc.as_ref(), &tc, None, item.jir.body_ref());
        assert!(post_meta.body_ref_roots_hash.is_some());
        assert!(
            post_meta
                .owned_closure
                .as_ref()
                .expect("owned_closure")
                .visited_tys
                .binary_search(&extra_sig_ty)
                .is_ok(),
            "owned_closure must include pre-ABI body_ref.fn_signature() types"
        );

        let opts = Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let opts_digest = thin_lto_opts_hash(&opts);
        let opt_cx = OptFuncCx {
            opts: &opts,
            bounds_facts: None,
            effects: None,
        };
        let items_idx = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let vtables = VtableIndex::new();
        let heap = HeapPlan::default();
        let repr = ReprOutcome::default();
        let soa = SoaPlan::default();
        let pod_flat = PodFlatPlan::default();
        let flat_i64 = FlatI64ArrayPlan::default();
        let flat_fields = FlatFieldsPlan::default();
        let str_region = InstalledStrRegion::uniform(false);
        let empty_abi = AbiPlan::default();
        let empty_windowed = BTreeMap::new();
        let sentinel_err = JsName::new("$err".to_owned());
        let names = vec![name.clone()];
        let defined = BTreeSet::from([name.clone()]);
        let live = defined.clone();
        let env_hash = LinkPhaseEnvHash::build_full(
            &items_idx,
            &repr,
            &str_region,
            &vtables,
            &heap,
            LinkPhaseEnvExtras {
                precomputed_pw_digest: None,
                drop_glue: Some(&drop_glue),
                vec_oob_asserts: Some(crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS),
                type_cache: Some(&tc),
                erased_cast_facts: None,
                base_windowed: Some(&empty_windowed),
                base_readonly: None,
                bounds_fast: None,
                pod_flat: None,
                flat_i64_array: None,
                flat_fields: None,
                soa: None,
            },
        );
        let ctx = super::super::phase_c::Ctx {
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items_idx,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let lcx = LowerAllCx {
            table: &table,
            names: &names,
            ctx: &ctx,
            plan: &empty_abi,
            repr: &repr,
            repr_body_overrides: None,
            soa: &soa,
            pod_flat: &pod_flat,
            flat_i64_array: &flat_i64,
            flat_fields: &flat_fields,
            str_region: &str_region,
            effects: None,
            windowed_chunk_slice_params: &empty_windowed,
            has_int_to_ptr: false,
            defined: &defined,
            live: &live,
            fault: None,
            bigints: None,
            vtable_pics: None,
        };

        let k_cached = compute_fn_lower_key(&FnLowerKeyInput {
            name: &name,
            item: &item,
            func: &vf,
            interns: interns_arc.as_ref(),
            lcx: &lcx,
            opt_cx: &opt_cx,
            abi_plan: &empty_abi,
            heap: &heap,
            windowed: &empty_windowed,
            ascii: None,
            readonly_callees: None,
            erased_cast_facts: None,
            spill_prefix: "$s",
            sentinel_err: &sentinel_err,
            opts_digest,
            is_streaming: true,
            type_cache: &tc,
            env_hash: &env_hash,
            precomputed_post_opt: Some(&post_meta),
            phase_c_cache: Some(&phase_c_cache),
        })
        .expect("cached key");
        let k_uncached = compute_fn_lower_key(&FnLowerKeyInput {
            name: &name,
            item: &item,
            func: &vf,
            interns: interns_arc.as_ref(),
            lcx: &lcx,
            opt_cx: &opt_cx,
            abi_plan: &empty_abi,
            heap: &heap,
            windowed: &empty_windowed,
            ascii: None,
            readonly_callees: None,
            erased_cast_facts: None,
            spill_prefix: "$s",
            sentinel_err: &sentinel_err,
            opts_digest,
            is_streaming: true,
            type_cache: &tc,
            env_hash: &env_hash,
            precomputed_post_opt: None,
            phase_c_cache: None,
        })
        .expect("uncached key");
        assert_eq!(
            k_cached, k_uncached,
            "CachedOptPostMeta with body_ref_roots_hash must produce bit-identical FnLowerKey"
        );

        // Verify `compute_fn_lower_memo_key` + `fn_lower_key_memo` round-trip and invalidation
        // when `ascii_facts_digest` or `bounds_facts` changes.
        let batch_env_a = compute_fn_lower_batch_env_digest(
            &lcx,
            &env_hash,
            opts_digest,
            true,
            "$s",
            &sentinel_err,
            None,
            None,
            None,
        );
        let group_env_a = compute_fn_lower_group_env_digest(&batch_env_a, &empty_abi, None, None);
        let mut lower_scratch = FnLowerKeyScratch::new();
        let memo_k1 = compute_fn_lower_memo_key(
            group_env_a,
            &name,
            &item,
            vf.item,
            vf.carrier_policy(),
            interns_arc.as_ref(),
            &lcx,
            &opt_cx,
            &empty_abi,
            &heap,
            &tc,
            &env_hash,
            &post_meta,
            &mut lower_scratch,
        )
        .expect("memo key must succeed when owned_scan + owned_closure + body_ref match");
        phase_c_cache.insert_fn_lower_keys_batch([(memo_k1, k_cached)]);
        assert_eq!(
            phase_c_cache.get_fn_lower_keys_batch(&[memo_k1]),
            vec![Some(k_cached)]
        );
        assert_eq!(phase_c_cache.fn_lower_key_memo_stats().hits, 1);

        // Changing `ascii_facts_digest` MUST produce a distinct memo key.
        let batch_env_b = compute_fn_lower_batch_env_digest(
            &lcx,
            &env_hash,
            opts_digest,
            true,
            "$s",
            &sentinel_err,
            None,
            None,
            Some(Hash128::of(b"ascii_changed")),
        );
        let group_env_b = compute_fn_lower_group_env_digest(&batch_env_b, &empty_abi, None, None);
        let memo_k2 = compute_fn_lower_memo_key(
            group_env_b,
            &name,
            &item,
            vf.item,
            vf.carrier_policy(),
            interns_arc.as_ref(),
            &lcx,
            &opt_cx,
            &empty_abi,
            &heap,
            &tc,
            &env_hash,
            &post_meta,
            &mut lower_scratch,
        )
        .expect("memo key with ascii digest");
        assert_ne!(memo_k1, memo_k2);
    }

    #[test]
    fn prehashed_interns_origin_hash_cache_matches_and_invalidates_on_mutation() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
        use mires_object::jir::summary::ThinSummary;

        let mut interns = Interns::new();
        let path_id = interns.intern_str("crate_o::origin_fn");
        let file_a = interns.intern_str("src/a.rs");
        let file_b = interns.intern_str("src/b.rs");
        let sf_a = interns.intern_source_fact(SourceFact {
            file: file_a,
            line: 12,
            col: 4,
        });
        let sf_b = interns.intern_source_fact(SourceFact {
            file: file_b,
            line: 99,
            col: 1,
        });
        let prehashed = PrehashedInterns::new(&interns);

        let mut origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Terminator,
                source: Some(sf_a),
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::new(),
            item_path: path_id,
            root: Some(sf_a),
        };

        let expected1 = ThinSummary::compute_origin_full_hash(Some(&origins), &interns);
        let h1_miss = prehashed.cached_origin_full_hash(&origins, &interns);
        let h1_hit = prehashed.cached_origin_full_hash(&origins, &interns);
        assert_eq!(h1_miss, expected1);
        assert_eq!(h1_hit, expected1);

        // Mutating `OriginTable` (e.g. via inline grafting) must invalidate immediately.
        origins.origins.push(Origin {
            kind: OriginKind::Statement,
            source: Some(sf_b),
            local_name: None,
            inline_stack: vec![OriginId(0)],
        });

        let expected2 = ThinSummary::compute_origin_full_hash(Some(&origins), &interns);
        assert_ne!(expected1, expected2);
        let h2 = prehashed.cached_origin_full_hash(&origins, &interns);
        assert_eq!(h2, expected2);
    }

    #[test]
    fn fat_str_opt_fast_lookup_and_pre_opt_scan_cache_parity() {
        use crate::item::LinkJir;
        use crate::jir::types::{IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts};
        use crate::jir::TypeDescriptor;
        use mires_jir_ssa::repr::{FuncBuilder, RBlockId, RTerm};
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, InlineHint, Signature};
        use mires_object::jir::summary::ItemSummary;

        let mut ctx_fat = FatStrOptCtx::default();
        let item = mk_dummy_item("apply_fast_fn");
        let refs = BTreeSet::from([
            JsName::new("c_bytes".to_owned()),
            JsName::new("fast_fn".to_owned()),
            JsName::new("other".to_owned()),
        ]);
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let opts_digest = Hash128::of(b"apply-fast-opts");

        let empty_fast = FatStrOptFastLookup::build(&ctx_fat);
        let input_empty = ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts,
            opts_digest,
            fat_str_opt: &ctx_fat,
            plain_box_only: false,
            fat_str: true,
            is_recursive: false,
        };
        assert_eq!(
            compute_apply_key(&input_empty),
            compute_apply_key_with_fast(&input_empty, Some(&empty_fast))
        );

        ctx_fat
            .const_bytes
            .insert("c_bytes".to_owned(), "616263".to_owned());
        ctx_fat
            .vtable_remaps
            .insert("fast_fn".to_owned(), "fast_fn$vt".to_owned());
        let pop_fast = FatStrOptFastLookup::build(&ctx_fat);
        let input_pop_fat = ApplyKeyInput {
            item: &item,
            pre_apply_refs: &refs,
            opts: &opts,
            opts_digest,
            fat_str_opt: &ctx_fat,
            plain_box_only: false,
            fat_str: true,
            is_recursive: false,
        };
        let input_pop_non_fat = ApplyKeyInput {
            fat_str: false,
            ..input_pop_fat
        };
        let k_plain = compute_apply_key(&input_pop_fat);
        let k_fast = compute_apply_key_with_fast(&input_pop_fat, Some(&pop_fast));
        assert_eq!(k_plain, k_fast);
        assert_ne!(
            k_fast,
            compute_apply_key_with_fast(&input_pop_non_fat, Some(&pop_fast))
        );

        // Verify `CachedPreOptScan` + `compute_prepare_opt_key_with_cached_scan_fast` matches
        // `PrecomputedPreOptFunc` + `compute_prepare_opt_key_with_precomputed_fast` bit-for-bit.
        let mut interns = Interns::new();
        let t_u32 = TypeId(7);
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 5,
                local_hash: 42,
            },
            instantiation: 1,
        };
        let sig = Signature {
            arguments: vec![t_u32],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb = FuncBuilder::new(item_id, sig);
        let p0 = fb.param(t_u32, OriginId(0));
        fb.terminate(RBlockId(0), RTerm::Return(Some(p0)));
        let vf = fb
            .finish()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid fn")
            .into_abi_rewritten_unchanged();

        let mut table = BTreeMap::new();
        let fn_name = JsName::new("pre_scan_fn".to_owned());
        let mut fn_item = mk_dummy_item("pre_scan_fn");
        fn_item.jir = LinkJir::SummaryOnly {
            summary: Arc::new(ItemSummary::synthetic_available(
                fn_name.clone(),
                Some(item_id),
            )),
            linked_interns: Some(Arc::new(interns)),
        };
        table.insert(fn_name.clone(), fn_item);
        let phase_c_cache = PhaseCAnalysesMemCache::new();
        let tc = TypeTableHashCache::from_table_cached(
            &table,
            std::slice::from_ref(&fn_name),
            &phase_c_cache,
        );
        let interns_ref = table[&fn_name].jir.interns().expect("interns");
        let mut scratch = TypeWalkScratch::new();
        let pre = precompute_pre_opt_func_with_scratch(&vf, interns_ref, &tc, &mut scratch);
        let key1 = compute_pre_opt_scan_cache_key_with_scratch(&vf, interns_ref, &tc, &mut scratch);
        let owned = Arc::new(precompute_pre_opt_scan_owned_with_scratch(
            &vf,
            interns_ref,
            &tc,
            &mut scratch,
        ));
        phase_c_cache.insert_pre_opt_scans_batch(vec![(key1, Arc::clone(&owned))]);
        let hit = phase_c_cache
            .get_pre_opt_scans_batch(&[key1])
            .into_iter()
            .next()
            .flatten()
            .expect("pre_opt_scans hit");
        assert_eq!(phase_c_cache.pre_opt_scans_stats().hits, 1);
        assert_eq!(
            hit.canonical_with_types_digest,
            pre.canonical_with_types_digest
        );
        assert_eq!(
            hit.prepare_opt_body_and_types_hash,
            pre.prepare_opt_body_and_types_hash
        );
        let opt_cx = OptFuncCx {
            opts: &opts,
            bounds_facts: None,
            effects: None,
        };
        let mut extra_defs = Vec::new();
        let k_pre = compute_prepare_opt_key_with_precomputed_fast(
            &fn_name,
            &vf,
            interns_ref,
            opts_digest,
            &opt_cx,
            None,
            None,
            &tc,
            Some(&pre),
        );
        let k_cached = compute_prepare_opt_key_with_cached_scan_fast(
            &fn_name,
            &vf,
            interns_ref,
            opts_digest,
            &opt_cx,
            None,
            None,
            &tc,
            Some(&hit),
            &mut extra_defs,
        );
        assert_eq!(k_pre, k_cached);
    }

    #[test]
    fn compute_ptr_world_plan_digest_tracks_u16_pure_world1_and_escaped_raw_byte_structs() {
        use crate::analysis::byte_views::ByteViewMode;
        use crate::analysis::heap::World2Mode;
        use crate::analysis::ptr_world::{
            ComponentSummary, PtrComponentId, PtrWorldPlan, PtrWorldSolveConfig,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::DefinitionId;

        let mut pw = PtrWorldPlan {
            components: IndexVec::from(vec![ComponentSummary::pure_world1()]),
            node_to_component: BTreeMap::new(),
            item_summaries: BTreeMap::new(),
            escaped_raw_byte_structs: BTreeSet::new(),
            u16_pure_world1: false,
            any_world2_linear: false,
            opaque_component: PtrComponentId(0),
            config: PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Off,
                ByteViewMode::ProxyFreeElideScalar,
                false,
                false,
            ),
        };
        let d_base = compute_ptr_world_plan_digest(&pw);

        pw.u16_pure_world1 = true;
        let d_u16 = compute_ptr_world_plan_digest(&pw);
        assert_ne!(
            d_base, d_u16,
            "flipping `u16_pure_world1` must change `compute_ptr_world_plan_digest`"
        );

        pw.u16_pure_world1 = false;
        pw.escaped_raw_byte_structs.insert(DefinitionId {
            crate_id: 7,
            local_hash: 0x1234_5678,
        });
        let d_escaped = compute_ptr_world_plan_digest(&pw);
        assert_ne!(
            d_base, d_escaped,
            "inserting into `escaped_raw_byte_structs` must change `compute_ptr_world_plan_digest`"
        );
        assert_ne!(d_u16, d_escaped);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs full SoA-eligible Vec<Pair> fixture to exercise FnLowerKey and batch env digest"
    )]
    fn soa_noop_drop_fns_change_fn_lower_key_and_batch_env_digest() {
        use crate::item::LinkJir;
        use crate::jir::ItemSummary;
        use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
        use crate::plan::native_types::NativeBody;
        use crate::plan::soa_vec::SoaPlan;
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RBlockId, RCallee, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DirectItemRef, DropGlue, FnBody,
            InlineHint, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let unit_ty = TypeId(2);
        let pair_ty = TypeId(3);
        let global_ty = TypeId(4);
        let vec_ty = TypeId(5);
        let mut_vec_ty = TypeId(6);

        let f0 = interns.intern_str("f0");
        let f1 = interns.intern_str("f1");
        let pair_name_s = interns.intern_str("Pair");
        let global_name_s = interns.intern_str("Global");
        let vec_name_s = interns.intern_str("Vec");
        let vec_new_sym = interns.intern_str("mires_vec_new");
        let drop_sym = interns.intern_str("drop_vec_pair$h1");

        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(pair_name_s),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pair_name_s,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f1),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(pair_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: global_ty,
            name: Some(global_name_s),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: global_name_s,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(global_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: vec_ty,
            name: Some(vec_name_s),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![pair_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: vec_name_s,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(vec_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: mut_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(mut_vec_ty)
            },
        });

        let drop_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 100,
            },
            instantiation: 1,
        };
        let caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 101,
            },
            instantiation: 1,
        };

        let drop_sig = Signature {
            arguments: vec![mut_vec_ty],
            result: unit_ty,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut drop_fb = FuncBuilder::new(drop_id, drop_sig.clone());
        let _p0 = drop_fb.param(mut_vec_ty, OriginId(0));
        drop_fb.terminate(RBlockId(0), RTerm::Return(None));
        let drop_vf = drop_fb
            .finish()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid drop glue");

        let caller_sig = Signature {
            arguments: vec![u32_ty],
            result: unit_ty,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut caller_fb = FuncBuilder::new(caller_id, caller_sig.clone());
        let _cp0 = caller_fb.param(u32_ty, OriginId(0));
        let cell = caller_fb.cell(vec_ty, false, OriginId(0));
        caller_fb.effect(RBlockId(0), OpKind::CellAlloc(cell), OriginId(0));
        let v_new = caller_fb.op(
            RBlockId(0),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: vec_new_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            vec_ty,
            OriginId(0),
        );
        caller_fb.effect(
            RBlockId(0),
            OpKind::CellStore { cell, v: v_new },
            OriginId(0),
        );
        caller_fb.effect(
            RBlockId(0),
            OpKind::Drop {
                root: Root::Cell(cell),
                path: Vec::new(),
                glue: DropGlue::Direct(DirectItemRef {
                    item: drop_id,
                    link_name: drop_sym,
                }),
            },
            OriginId(0),
        );
        caller_fb.terminate(RBlockId(0), RTerm::Return(None));
        let caller_vf = caller_fb
            .finish()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid caller")
            .into_abi_rewritten_unchanged();

        let interns_arc = Arc::new(interns);
        let drop_name = JsName::new("drop_vec_pair$h1".to_owned());
        let caller_name = JsName::new("caller_drops_vec$h1".to_owned());

        let mk_decoded = |name: &JsName,
                          id: ItemId,
                          sig: Signature,
                          semantic: BodySemantic,
                          linkage: mires_object::object::Linkage| {
            let mut item = mk_dummy_item(name.as_str());
            item.linkage = linkage;
            let body = Body::Function(FnBody {
                item: id,
                signature: sig,
                semantic,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            });
            let summary = ItemSummary::synthetic_available(name.clone(), Some(id))
                .with_linkage(item.linkage.clone());
            item.jir = LinkJir::Decoded {
                summary: Arc::new(summary),
                body: Box::new(body),
                linked_interns: Some(Arc::clone(&interns_arc)),
                origins: Some(Box::new(OriginTable::empty(pair_name_s))),
                object: None,
            };
            item
        };

        let mut table = BTreeMap::new();
        table.insert(
            drop_name.clone(),
            mk_decoded(
                &drop_name,
                drop_id,
                drop_sig,
                BodySemantic::StdContainerDrop,
                mires_object::object::Linkage::rooted(drop_name.clone()),
            ),
        );
        let mut caller_item = mk_decoded(
            &caller_name,
            caller_id,
            caller_sig,
            BodySemantic::Ordinary,
            mires_object::object::Linkage::exported(caller_name.clone()),
        );
        caller_item.refs.insert(drop_name.clone());
        table.insert(caller_name.clone(), caller_item);

        let mut plan_funcs: BTreeMap<JsName, Result<_, crate::decline::Decline>> = BTreeMap::new();
        plan_funcs.insert(drop_name.clone(), Ok(drop_vf.as_func().clone()));
        plan_funcs.insert(caller_name.clone(), Ok(caller_vf.as_func().clone()));
        let repr_bodies: BTreeMap<JsName, NativeBody> = BTreeMap::new();
        let live: BTreeSet<JsName> = [drop_name.clone(), caller_name.clone()]
            .into_iter()
            .collect();
        let opts = Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_native_vec(true);

        let soa_with_noop =
            crate::plan::soa_vec::plan(&table, &plan_funcs, &repr_bodies, &live, &opts, &heap);
        assert!(
            !soa_with_noop.is_empty() && soa_with_noop.is_noop_drop_fn(&drop_name),
            "expected SoA planner to mark `{drop_name}` as a noop_drop_fn"
        );
        let soa_without_noop = SoaPlan::from_layouts_for_test(soa_with_noop.layouts().clone());
        assert!(
            !soa_without_noop.is_noop_drop_fn(&drop_name),
            "control SoaPlan must share layouts but omit noop_drop_fns"
        );

        let opts_digest = thin_lto_opts_hash(&opts);
        let opt_cx = OptFuncCx {
            opts: &opts,
            bounds_facts: None,
            effects: None,
        };
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            drop_id,
            ItemEntry {
                name: drop_name.as_str().to_owned(),
                params: Some(1),
                standard: None,
                arguments: vec![mut_vec_ty],
                result: Some(unit_ty),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
            },
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(vec_ty, drop_name.as_str().to_owned());
        let vtables = VtableIndex::new();
        let repr = ReprOutcome::default();
        let pod_flat = PodFlatPlan::default();
        let flat_i64 = FlatI64ArrayPlan::default();
        let flat_fields = FlatFieldsPlan::default();
        let str_region = InstalledStrRegion::uniform(false);
        let empty_abi = AbiPlan::default();
        let empty_windowed = BTreeMap::new();
        let sentinel_err = JsName::new("$err".to_owned());
        let names = vec![caller_name.clone(), drop_name];
        let defined = live.clone();
        let tc = TypeTableHashCache::from_interns([interns_arc.as_ref()]);
        let ctx = super::super::phase_c::Ctx {
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items_idx,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };

        let compute_both = |soa: &SoaPlan| {
            let env_hash = LinkPhaseEnvHash::build_full(
                &items_idx,
                &repr,
                &str_region,
                &vtables,
                &heap,
                LinkPhaseEnvExtras {
                    precomputed_pw_digest: None,
                    drop_glue: Some(&drop_glue),
                    vec_oob_asserts: None,
                    type_cache: None,
                    erased_cast_facts: None,
                    base_windowed: None,
                    base_readonly: None,
                    bounds_fast: None,
                    pod_flat: None,
                    flat_i64_array: None,
                    flat_fields: None,
                    soa: Some(soa),
                },
            );
            let lcx = LowerAllCx {
                table: &table,
                names: &names,
                ctx: &ctx,
                plan: &empty_abi,
                repr: &repr,
                repr_body_overrides: None,
                soa,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64,
                flat_fields: &flat_fields,
                str_region: &str_region,
                effects: None,
                windowed_chunk_slice_params: &empty_windowed,
                has_int_to_ptr: false,
                defined: &defined,
                live: &live,
                fault: None,
                bigints: None,
                vtable_pics: None,
            };
            let fn_key = compute_fn_lower_key(&FnLowerKeyInput {
                name: &caller_name,
                item: &table[&caller_name],
                func: &caller_vf,
                interns: interns_arc.as_ref(),
                lcx: &lcx,
                opt_cx: &opt_cx,
                abi_plan: &empty_abi,
                heap: &heap,
                windowed: &empty_windowed,
                ascii: None,
                readonly_callees: None,
                erased_cast_facts: None,
                spill_prefix: "$s",
                sentinel_err: &sentinel_err,
                opts_digest,
                is_streaming: true,
                type_cache: &tc,
                env_hash: &env_hash,
                precomputed_post_opt: None,
                phase_c_cache: None,
            })
            .expect("FnLowerKey must succeed");
            let batch_digest = compute_fn_lower_batch_env_digest(
                &lcx,
                &env_hash,
                opts_digest,
                true,
                "$s",
                &sentinel_err,
                None,
                None,
                None,
            );
            (fn_key, batch_digest.common_digest)
        };

        let (k_with, batch_with) = compute_both(&soa_with_noop);
        let (k_without, batch_without) = compute_both(&soa_without_noop);
        assert_ne!(
            k_with, k_without,
            "adding/removing a callee in `soa.noop_drop_fns` must change `compute_fn_lower_key`"
        );
        assert_ne!(
            batch_with, batch_without,
            "adding/removing an indexed item in `soa.noop_drop_fns` must change `compute_fn_lower_batch_env_digest`"
        );
    }
}
