//! The JIR-S schema: semantic bodies, type descriptors, origins, interns, declines, verification.

pub mod codec;
pub mod decline;
mod dependencies;
pub mod hash;
pub mod interns;
pub mod origin;
pub mod semantic;
pub mod summary;
pub mod types;
pub mod verify;

#[cfg(test)]
mod tests;

/// The independent schema of every type in this module.
///
/// The containing object format is versioned too. A clean rebuild is required when this changes;
/// see the crate documentation for the append-only rule that keeps it stable.
///
/// | schema | change |
/// | --- | --- |
/// | 1 | W1/W2: the initial JIR-S schema and the format 20 summary index. |
/// | 2 | W4: `ItemSummary::semantic_hash`, the normalized body hash the dedup rule compares. A struct field, which postcard reads positionally, so an object written under schema 1 is rejected rather than misread. |
/// | 6 | Phase 4 W4d: the `#[js_extern]` descriptor's version 3, whose per-slot host contract an object's `HostPayload::Extern` bytes now carry, and the appended `VersionDecline::CarrierCommitRollback`. Both are read by the producer this schema keys, so an object written by an older one is rejected rather than misread. |
/// | 7 | Phase 6A: versioned physical-call facts in the eager item summary. |
/// | 8 | Phase 12 K1: the append-only `HostPayload::KeyedList` operation with typed callable, cleanup, and source facts. |
/// | 9 | Phase 12 iterator-state lowering: exact standard iterator identity in `TypeMeta`. |
/// | 10 | Source coroutine suspension facts in the object intern table. |
/// | 16 | `AbiSignature::inline_never` preserves `#[inline(never)]` across JIR. |
/// | 17 | `Callee::Runtime { member, sysroot }` records rustc sysroot provenance for foreign runtime shims. |
/// | 18 | `AbiSignature::{inline_hint, inline_always}` preserves `#[inline]` hints and `Terminator::Assert::track_caller` records resolved MIR-inlined `#[track_caller]` locations. |
/// | 19 | Phase 3 typed native `RawVec`/`Box` allocation hooks (`TypedAlloc`, `TypedRealloc`, `TypedDealloc`, `BoxNew`, `TypedDeallocRaw`). |
/// | 20 | Phase 5 native `{ s, cap }` `String` hooks (`NativeStr*`). |
/// | 21 | v4 Phase 3 typed `Rc<[T]>`/`Arc<[T]>` slice allocation hooks (`RcAllocSlice`, `ArcAllocSlice`). |
/// | 25 | Seam 5: `CastKind::DynUpcast { slot }` for explicit `dyn` supertrait upcasting and `SourceFactId::{FORWARD, NOT_TRACKED}` explicit caller-location sentinels on `Call::track_caller`. |
/// | 26 | Root 3: canonical `BoundaryKind` in `TypeMeta` unifying `.d.mts` synthesis and JS↔Rust boundary marshaling (`Box<T>`, `HashSet`, `BTreeSet`, `JsSetEntries`, `JsBTreeSetEntries`, and all host/std boundary types). |
/// | 27 | Stage 3 type-level invariants: `InlineHint` enum on `AbiSignature`, `CallerLocation` enum replacing `SourceFactId` magic sentinels, `BodyKind::Function { locals, blocks }` eliminating illegal empty-CFG states on `Static`/`Vtable`, and generic `AssertMessage<V>`. |
/// | 28 | Wave 2 boundary unifications: `BodySemantic::{JsMarshalToJs, JsMarshalFromJs}` for compiler-driven `MarshalPool` intrinsics (`mires::marshal_to_js` / `marshal_from_js`) and `TypeMeta::tag_key` for custom enum discriminant tag keys (`#[js_export(tag = "...")]`). |
/// | 29 | Wave 4 boundary & codec convergence: `BoundaryKind::{JsObject, HostBox, DisposableCallback}`, `BodySemantic::{JsCodecToJs, JsCodecFromJs}` for `#[derive(ToJs, FromJs)]` lowering through `MarshalPool`, and `Interns::export_schemas` carrying per-ADT variant renames, field renames, and `skip`/`default`/`skip_if_none` metadata with resolved `Default::default` references. |
/// | 30 | Core IR type-level invariants & dead-schema cleanup: private-backed `InternPool<Id, T>` with automatic index rebuild on deserialization, removal of dead third-party `RepresentationCandidate::{LinkedHashMap, IndexMap, IndexSet, MapIter}` and dead `Decline::Cost` / `OpClass::Template`, `SpillSlot(NonZeroU32)`, and removal of dead JIR-R `Carrier` and `OpKind::{Materialize, Convert}` variants. |
/// | 31 | Wave C3 semantic wire tightening & canonical identities: structured `Body::{Function, Static, Vtable}` sum type with `VtableBody` 3-slot header (`drop_in_place`, `size`, `NonZeroU64` `align`, `methods: Vec<VtableMethod>`), dropped redundant `Local::id`/`BasicBlock::id`, folded `CallSemantic::Host(HostPayload)` and `Callee::Indirect { function, signature }`, unified `DirectItemRef` & `StaticRef`, dedicated `ConstTree::ConstSlot`, `StaticPath = NonEmpty<StaticStep>`, and canonical `BodySemantic::{DropGlue { ty, loop_bound }, StdContainerDrop}` + `StandardOperation::{TypeIdEq, TypeIdPartialEq, TypeIdPartialNe}`. |
pub const JIR_SCHEMA: u16 = 31;

use serde::{Deserialize, Serialize};

/// One item's JIR-S: the semantic body and, beside it, its diagnostic origins.
///
/// What the encoder produces and what an object stores. The two travel together everywhere except
/// in the object itself, where the body is content addressed in S3 and the origins live in S5.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct JirItem {
    pub body: Body,
    pub origins: OriginTable,
}

pub use decline::Decline;
pub use hash::Hash128;
pub use interns::{BytesId, InternPool, Interns, InternsCheckpoint, SigId, StrId};
pub use origin::{
    CallerLocation, Origin, OriginId, OriginKind, OriginTable, SourceFact, SourceFactId,
};
pub use semantic::{
    Body, Call, Callee, DefinitionId, DirectItemRef, DropGlueLoop, FnBody, InlineHint, ItemId,
    NonEmpty, StaticBody, StaticPath, StaticRef, TypeId, VtableBody, VtableMethod,
};
pub use summary::{
    ArgOrigin, ItemClass, ItemSummary, MutabilityFacts, PhysicalSummary, PhysicalSummaryValidation,
    SemanticKey, SequenceShape, SummaryPayload, ValidatedPhysicalSummary,
};
pub use types::{
    AdtKind, AdtMeta, BoundaryKind, CoroutineDesc, DropKind, EnumRepr, EnumTagLayout,
    ExportFieldDefault, ExportFieldPolicy, ExportSchema, FloatWidth, IntWidth, LayoutShape,
    SavedLocal, SavedLocalId, SigDescriptor, SigTable, SpecializedEnumRepr, TypeDescriptor,
    TypeTable, WireEnumRepr,
};
pub use verify::{VerifyError, VerifyErrorKind};
