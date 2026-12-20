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
pub const JIR_SCHEMA: u16 = 38;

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
