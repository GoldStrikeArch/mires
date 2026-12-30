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

/// Wire schema version for the serialized JIR types.
pub const JIR_SCHEMA: u16 = 47;

use serde::{Deserialize, Serialize};

/// The encoder pairs each body with its positional origins. The object writer
/// stores them separately so identical bodies can share a blob.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct JirItem {
    pub body: Body,
    pub origins: OriginTable,
}

pub use decline::{EncodeDecline, MergeDecline};
pub use hash::Hash128;
pub use interns::{BytesId, InternPool, InternPoolIter, Interns, InternsCheckpoint, SigId, StrId};
pub use origin::{
    CallerLocation, Origin, OriginId, OriginKind, OriginTable, SourceFact, SourceFactId,
};
pub use semantic::{
    Body, Call, Callee, DefinitionId, DirectItemRef, DropGlueLoop, FnBody, InlineHint, ItemId,
    NonEmpty, StaticBody, StaticPath, StaticRef, TraitRefKey, TypeId, VtableBody, VtableMethod,
};
pub use summary::{
    ArgOrigin, ItemClass, ItemSummary, MutabilityFacts, PhysicalSummary, PhysicalSummaryValidation,
    SemanticKey, SequenceShape, SummaryPayload, ValidatedPhysicalSummary,
};
pub use types::{
    AdtKind, BoundaryKind, CoroutineDesc, DropKind, EnumBoundaryKind, EnumMeta, EnumRepr,
    EnumTagLayout, ExportFieldDefault, ExportFieldPolicy, ExportSchema, FieldIdx, FloatWidth,
    HeapAllocator, IntWidth, JsShape, LayoutShape, SavedLocal, SavedLocalId, SigDescriptor,
    SigTable, SpecializedEnumRepr, StructBoundaryKind, StructCandidate, StructMeta,
    TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant, TypeDescriptor, TypeTable,
    TypeTableIter, TypeofTag, TypeofUnionRepr, TypeofVariant, VariantIdx, WellKnownAdt,
    WireEnumRepr, MAX_TAGGED_INT_VARIANTS, MAX_TYPEOF_UNION_VARIANTS,
};
pub use verify::{VerifyError, VerifyErrorKind};
