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

/// Wire schema version for every serialized type in this module.
///
/// Postcard encodes enum variants and struct fields positionally, so any non-append-only layout
/// change bumps `JIR_SCHEMA` and forces stale objects/sysroots to be rejected rather than misread.
/// See the crate documentation for the append-only rule and git history for past bumps.
pub const JIR_SCHEMA: u16 = 33;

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

pub use decline::{EncodeDecline, MergeDecline};
pub use hash::Hash128;
pub use interns::{BytesId, InternPool, InternPoolIter, Interns, InternsCheckpoint, SigId, StrId};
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
    TypeTable, TypeTableIter, WireEnumRepr,
};
pub use verify::{VerifyError, VerifyErrorKind};
