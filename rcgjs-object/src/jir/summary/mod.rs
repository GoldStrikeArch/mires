//! The item summary index: what the link step knows about every item **before** decoding any body.
//!
//! An object's section S2 is one [`ItemSummary`] per item, read eagerly. It carries the identity
//! the linker deduplicates on ([`SemanticKey`]), the dependency edges the reachability walk follows
//! (`deps`, which are exactly the printed item's over-approximate `refs`), whether the item has a
//! JIR body and where it is, and a coarse [`ItemClass`] for reports and lane policy. Everything a
//! whole-program pass wants to decide *without* inflating bodies is here; the body itself is
//! decoded only once the item is known to be reachable.
//!
//! The second half of the module is the identity rule the link step deduplicates with:
//! [`NormalizedBody`] and [`semantic_hash`] (what makes two bodies the same body),
//! [`merge_duplicates`] (one item reached the linker twice) and [`merge_aliases`] (two items whose
//! printed JavaScript `link_dedup` proved identical). See `JIR.md` for the rule in prose.

mod merge;
mod normalize;
mod physical;
mod thin;

#[cfg(test)]
mod tests;

pub use merge::{merge_aliases, merge_duplicates, merge_headers, MergeDecision, MergeError, Side};
pub use normalize::{reverse_postorder, semantic_hash, successors, NormalizedBody};
pub use physical::{
    ArgOrigin, MutabilityFacts, PhysicalArgumentFacts, PhysicalBoundaryFacts, PhysicalCallFacts,
    PhysicalSummary, PhysicalSummaryValidation, PhysicalValueFacts, SequenceShape,
    ValidatedPhysicalSummary, PHYSICAL_SUMMARY_FORMAT,
};
pub use thin::{ThinCallEdge, ThinFlags, ThinSummary, ThinVtableFact, THIN_SUMMARY_FORMAT};

use serde::{Deserialize, Serialize};

use crate::ident::JsName;
use crate::item::SynthesizedItem;
use crate::jir::decline::EncodeDecline;
use crate::jir::hash::Hash128;
use crate::jir::semantic::{
    AbiSignature, AggregateKind, AssertMessage, Body, Callee, CastKind, ItemId, Operand,
    OperandKind, Rvalue, StatementKind, Terminator, Unwind,
};
use crate::jir::types::{TypeKind, TypeTable};
use crate::object::{BlobRef, ItemKind, Linkage};

/// What two objects have to agree on for their items to be the same item.
///
/// `link_name` is the emitted JavaScript identifier. `item` is the stable Rust identity behind
/// it, `None` for a synthesized item (allocator shim, hoisted constant, import) that has no mono
/// item.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SemanticKey {
    pub link_name: JsName,
    pub item: Option<ItemId>,
}

/// The JIR body payload metadata carried inside an [`ItemSummary`].
///
/// Grouping all body-dependent facts (`body_hash`, `semantic_hash`, `abi`, `physical`, `thin`,
/// `body`, `origin`, `class`) inside [`SummaryPayload::Available`] makes half-populated summaries
/// unrepresentable at compile time.
#[expect(
    clippy::large_enum_variant,
    reason = "nearly every S2 ItemSummary is Available and LinkJir already boxes ItemSummary"
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SummaryPayload {
    /// The item carries a JIR-S body in S3 and an origin table in S5.
    Available {
        /// The content hash of the body's postcard bytes: the **address of its blob** in S3, and
        /// the check the reader makes after inflating it.
        ///
        /// This is a hash of bytes, not of meaning: two codegen units that ran one item through
        /// different MIR pipelines produce bodies that do the same thing and hash differently here.
        /// It is deliberately *not* what the linker deduplicates on — see `semantic_hash`.
        body_hash: Hash128,
        /// The hash of the body's normal form ([`NormalizedBody`]): the identity the link step's
        /// duplicate rule compares.
        semantic_hash: Hash128,
        /// The JavaScript parameter shape, when the item is a function.
        abi: Option<AbiSignature>,
        /// Representation-neutral physical-call facts produced beside the body and validated by the
        /// final linker before an ABI decision may use them.
        physical: Option<PhysicalSummary>,
        /// Compact single-pass whole-program summary produced once during codegen and read eagerly
        /// from S2 without decoding S3 bodies.
        thin: Option<ThinSummary>,
        /// The deflated body blob in S3.
        body: BlobRef,
        /// The deflated origin table blob in S5.
        origin: BlobRef,
        /// Coarse classification of the body.
        class: ItemClass,
    },
    /// Compiler-synthesized item (allocator shim, extern import, global-asm poison) with no
    /// Rust MIR body.
    Synthesized(SynthesizedItem),
    /// The producer declined to encode this item's MIR body.
    Unavailable { decline: EncodeDecline },
}

impl SummaryPayload {
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    pub const fn is_synthesized(&self) -> bool {
        matches!(self, Self::Synthesized(_))
    }

    pub const fn synthesized(&self) -> Option<&SynthesizedItem> {
        match self {
            Self::Synthesized(item) => Some(item),
            Self::Available { .. } | Self::Unavailable { .. } => None,
        }
    }

    pub const fn decline(&self) -> Option<&EncodeDecline> {
        match self {
            Self::Unavailable { decline } => Some(decline),
            Self::Available { .. } | Self::Synthesized(_) => None,
        }
    }
}

/// One item's entry in the summary index.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ItemSummary {
    pub key: SemanticKey,
    pub payload: SummaryPayload,
    /// Every identifier the item references, sorted, excluding the item's own name.
    /// Over-approximate by design; the reachability walk intersects it with the item table.
    pub deps: Vec<JsName>,
    pub kind: ItemKind,
    pub linkage: Linkage,
}

impl ItemSummary {
    /// Builds a minimal synthetic [`SummaryPayload::Available`] summary (for synthetic linker items
    /// and unit tests).
    pub fn synthetic_available(name: JsName, item: Option<ItemId>) -> Self {
        Self {
            key: SemanticKey {
                link_name: name,
                item,
            },
            payload: SummaryPayload::Available {
                body_hash: Hash128::default(),
                semantic_hash: Hash128::default(),
                abi: None,
                physical: None,
                thin: None,
                body: BlobRef::default(),
                origin: BlobRef::default(),
                class: ItemClass::empty(),
            },
            deps: Vec::new(),
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
        }
    }

    /// Builds a minimal synthetic [`SummaryPayload::Unavailable`] summary.
    pub fn synthetic_unavailable(
        name: JsName,
        item: Option<ItemId>,
        decline: EncodeDecline,
    ) -> Self {
        Self {
            key: SemanticKey {
                link_name: name,
                item,
            },
            payload: SummaryPayload::Unavailable { decline },
            deps: Vec::new(),
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
        }
    }

    /// Whether the summary carries a JIR-S body.
    pub const fn is_available(&self) -> bool {
        self.payload.is_available()
    }

    /// Whether the summary describes a compiler-synthesized item.
    pub const fn is_synthesized(&self) -> bool {
        self.payload.is_synthesized()
    }

    /// The synthesized item descriptor when this summary is [`SummaryPayload::Synthesized`].
    pub const fn synthesized(&self) -> Option<&SynthesizedItem> {
        self.payload.synthesized()
    }

    /// Whether the object holds a JIR body blob for this item.
    pub const fn has_body(&self) -> bool {
        self.payload.is_available()
    }

    /// The encoding decline reason when this item has no JIR body.
    pub const fn decline(&self) -> Option<&EncodeDecline> {
        self.payload.decline()
    }

    /// The S3 content hash of the body's postcard bytes, if available.
    pub const fn body_hash(&self) -> Option<Hash128> {
        match &self.payload {
            SummaryPayload::Available { body_hash, .. } => Some(*body_hash),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// The normalized body hash used for deduplication, if available.
    pub const fn semantic_hash(&self) -> Option<Hash128> {
        match &self.payload {
            SummaryPayload::Available { semantic_hash, .. } => Some(*semantic_hash),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// The JavaScript parameter shape, when the item is a function with a body.
    pub const fn abi(&self) -> Option<AbiSignature> {
        match &self.payload {
            SummaryPayload::Available { abi, .. } => *abi,
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// The eager physical summary, when available.
    pub const fn physical(&self) -> Option<&PhysicalSummary> {
        match &self.payload {
            SummaryPayload::Available { physical, .. } => physical.as_ref(),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// Mutably borrows the eager physical summary, when available.
    pub fn physical_mut(&mut self) -> Option<&mut PhysicalSummary> {
        match &mut self.payload {
            SummaryPayload::Available { physical, .. } => physical.as_mut(),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// Replaces the eager physical summary when this item has a body.
    pub fn set_physical(&mut self, value: Option<PhysicalSummary>) {
        if let SummaryPayload::Available { physical, .. } = &mut self.payload {
            *physical = value;
        }
    }

    /// The eager thin summary, when available.
    pub const fn thin(&self) -> Option<&ThinSummary> {
        match &self.payload {
            SummaryPayload::Available { thin, .. } => thin.as_ref(),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// Mutably borrows the eager thin summary, when available.
    pub fn thin_mut(&mut self) -> Option<&mut ThinSummary> {
        match &mut self.payload {
            SummaryPayload::Available { thin, .. } => thin.as_mut(),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// Replaces the eager thin summary when this item has a body.
    pub fn set_thin(&mut self, value: Option<ThinSummary>) {
        if let SummaryPayload::Available { thin, .. } = &mut self.payload {
            *thin = value;
        }
    }

    /// The deflated body blob location in S3, if available.
    pub const fn body_blob(&self) -> Option<BlobRef> {
        match &self.payload {
            SummaryPayload::Available { body, .. } => Some(*body),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// Mutably borrows the deflated body blob location in S3, if available.
    pub fn body_blob_mut(&mut self) -> Option<&mut BlobRef> {
        match &mut self.payload {
            SummaryPayload::Available { body, .. } => Some(body),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// The deflated origin table blob location in S4, if available.
    pub const fn origin_blob(&self) -> Option<BlobRef> {
        match &self.payload {
            SummaryPayload::Available { origin, .. } => Some(*origin),
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => None,
        }
    }

    /// Coarse classification of the item's body (`ItemClass::empty()` when unavailable).
    pub const fn class(&self) -> ItemClass {
        match &self.payload {
            SummaryPayload::Available { class, .. } => *class,
            SummaryPayload::Synthesized(_) | SummaryPayload::Unavailable { .. } => {
                ItemClass::empty()
            }
        }
    }

    pub fn with_deps(mut self, deps: Vec<JsName>) -> Self {
        self.deps = deps;
        self
    }

    pub fn with_kind(mut self, kind: ItemKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn with_linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }

    pub fn with_abi(mut self, abi: Option<AbiSignature>) -> Self {
        if let SummaryPayload::Available { abi: slot, .. } = &mut self.payload {
            *slot = abi;
        }
        self
    }

    pub fn with_physical(mut self, physical: Option<PhysicalSummary>) -> Self {
        self.set_physical(physical);
        self
    }

    pub fn with_thin(mut self, thin: Option<ThinSummary>) -> Self {
        self.set_thin(thin);
        self
    }

    pub fn with_class(mut self, class: ItemClass) -> Self {
        if let SummaryPayload::Available { class: slot, .. } = &mut self.payload {
            *slot = class;
        }
        self
    }

    pub fn with_hashes(mut self, body_hash: Hash128, semantic_hash: Hash128) -> Self {
        if let SummaryPayload::Available {
            body_hash: bh,
            semantic_hash: sh,
            ..
        } = &mut self.payload
        {
            *bh = body_hash;
            *sh = semantic_hash;
        }
        self
    }
}

/// A coarse classification of an item's body, as a bitset. See the associated constants.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub struct ItemClass(pub u16);

impl ItemClass {
    /// A function that makes no calls and whose every local is a scalar (integer, float, bool,
    /// char, unit, never): straight-line arithmetic and control flow.
    pub const SCALAR_LEAF: ItemClass = ItemClass(1 << 0);
    /// Builds or projects into an aggregate (struct, tuple, array, enum, closure).
    pub const AGGREGATE: ItemClass = ItemClass(1 << 1);
    /// Takes or holds a reference.
    pub const REFS: ItemClass = ItemClass(1 << 2);
    /// Takes, holds, or casts a raw pointer.
    pub const POINTERS: ItemClass = ItemClass(1 << 3);
    /// Runs drop glue (`Drop` terminators).
    pub const DROPS: ItemClass = ItemClass(1 << 4);
    /// Has cleanup blocks or unwind edges.
    pub const UNWIND: ItemClass = ItemClass(1 << 5);
    /// Crosses the host boundary: `js!{}`, `#[js_extern]`, view-ABI and collection markers,
    /// runtime shim members, foreign symbols.
    pub const HOST: ItemClass = ItemClass(1 << 6);
    /// Is, builds, or resumes a coroutine.
    pub const COROUTINE: ItemClass = ItemClass(1 << 7);
    pub const STATIC: ItemClass = ItemClass(1 << 8);
    pub const VTABLE: ItemClass = ItemClass(1 << 9);

    const NAMES: [(ItemClass, &'static str); 10] = [
        (Self::SCALAR_LEAF, "scalar-leaf"),
        (Self::AGGREGATE, "aggregate"),
        (Self::REFS, "refs"),
        (Self::POINTERS, "pointers"),
        (Self::DROPS, "drops"),
        (Self::UNWIND, "unwind"),
        (Self::HOST, "host"),
        (Self::COROUTINE, "coroutine"),
        (Self::STATIC, "static"),
        (Self::VTABLE, "vtable"),
    ];

    pub const fn empty() -> ItemClass {
        ItemClass(0)
    }

    pub const fn contains(self, other: ItemClass) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: ItemClass) -> ItemClass {
        ItemClass(self.0 | other.0)
    }

    pub fn insert(&mut self, other: ItemClass) {
        self.0 |= other.0;
    }

    /// The set flags by name, in bit order.
    pub fn names(self) -> Vec<&'static str> {
        Self::NAMES
            .iter()
            .filter(|(flag, _)| self.contains(*flag))
            .map(|(_, name)| *name)
            .collect()
    }

    /// Every flag set at once: the promoted set a lane runs with by default.
    pub const fn all() -> ItemClass {
        let mut bits = 0u16;
        let mut index = 0;
        while index < Self::NAMES.len() {
            bits |= Self::NAMES[index].0 .0;
            index += 1;
        }
        ItemClass(bits)
    }

    /// Parses `js-lane-classes`: `all`, `none`, or a comma list of the names [`Self::names`]
    /// writes. `None` for a name no flag has, which the caller reports as a bad option value.
    pub fn parse(list: &str) -> Option<ItemClass> {
        match list {
            "all" => return Some(Self::all()),
            "none" => return Some(Self::empty()),
            _ => {}
        }
        let mut class = ItemClass::empty();
        for name in list.split(',') {
            let (flag, _) = Self::NAMES.iter().find(|(_, known)| *known == name)?;
            class.insert(*flag);
        }
        Some(class)
    }

    /// Classifies `body`. `types` resolves the locals' kinds; a local whose type the table does not
    /// describe is treated as non-scalar.
    pub fn of(body: &Body, types: &TypeTable) -> ItemClass {
        let mut class = ItemClass::empty();
        let (locals, blocks) = match body {
            Body::Function(func) => (func.locals.as_slice(), func.blocks.as_slice()),
            Body::Static(_) => {
                class.insert(Self::STATIC);
                return class;
            }
            Body::Vtable(_) => {
                class.insert(Self::VTABLE);
                return class;
            }
        };

        let mut calls = false;
        let mut all_scalar = true;
        for local in locals {
            match types.get(local.ty).map(|descriptor| &descriptor.kind) {
                Some(
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Never,
                ) => {}
                Some(TypeKind::Tuple(fields)) if fields.is_empty() => {}
                Some(TypeKind::Reference { .. }) => {
                    all_scalar = false;
                    class.insert(Self::REFS);
                }
                Some(TypeKind::RawPointer { .. }) => {
                    all_scalar = false;
                    class.insert(Self::POINTERS);
                }
                Some(TypeKind::Coroutine(_)) => {
                    all_scalar = false;
                    class.insert(Self::COROUTINE);
                }
                _ => all_scalar = false,
            }
        }

        for block in blocks {
            if block.cleanup {
                class.insert(Self::UNWIND);
            }
            for statement in &block.statements {
                match &statement.kind {
                    StatementKind::Assign { value, .. } => classify_rvalue(value, &mut class),
                    StatementKind::SetDiscriminant { .. } => class.insert(Self::AGGREGATE),
                    StatementKind::CopyNonOverlapping { .. } => class.insert(Self::POINTERS),
                    StatementKind::StorageLive(_)
                    | StatementKind::StorageDead(_)
                    | StatementKind::Assume(_)
                    | StatementKind::Nop => {}
                }
            }
            match &block.terminator {
                Terminator::Call(call) => {
                    calls = true;
                    let host = call.semantic.is_host()
                        || matches!(call.callee, Callee::Foreign { .. } | Callee::Runtime { .. });
                    if host {
                        class.insert(Self::HOST);
                    }
                    classify_unwind(call.unwind, &mut class);
                }
                Terminator::Drop { unwind, .. } => {
                    class.insert(Self::DROPS);
                    classify_unwind(*unwind, &mut class);
                }
                Terminator::Assert {
                    message, unwind, ..
                } => {
                    if matches!(
                        message,
                        AssertMessage::ResumedAfterReturn(_)
                            | AssertMessage::ResumedAfterPanic(_)
                            | AssertMessage::ResumedAfterDrop(_)
                    ) {
                        class.insert(Self::COROUTINE);
                    }
                    classify_unwind(*unwind, &mut class);
                }
                Terminator::UnwindResume | Terminator::UnwindTerminate(_) => {
                    class.insert(Self::UNWIND)
                }
                Terminator::FalseUnwind { unwind, .. } => classify_unwind(*unwind, &mut class),
                Terminator::Goto(_)
                | Terminator::Switch { .. }
                | Terminator::Return
                | Terminator::Unreachable
                | Terminator::FalseEdge { .. } => {}
            }
        }

        if !calls && all_scalar {
            class.insert(Self::SCALAR_LEAF);
        }
        class
    }
}

fn classify_unwind(unwind: Unwind, class: &mut ItemClass) {
    if matches!(unwind, Unwind::Cleanup(_)) {
        class.insert(ItemClass::UNWIND);
    }
}

fn classify_operand(operand: &Operand, class: &mut ItemClass) {
    if let OperandKind::Copy(place) | OperandKind::Move(place) = &operand.kind {
        if !place.projection.is_empty() {
            class.insert(ItemClass::AGGREGATE);
        }
    }
}

fn classify_rvalue(value: &Rvalue, class: &mut ItemClass) {
    match value {
        Rvalue::Use(operand) | Rvalue::Repeat { value: operand, .. } => {
            classify_operand(operand, class)
        }
        Rvalue::Reference { .. } | Rvalue::Reborrow { .. } => class.insert(ItemClass::REFS),
        Rvalue::RawPointer { .. } => class.insert(ItemClass::POINTERS),
        Rvalue::Cast { kind, value, .. } => {
            if matches!(
                kind,
                CastKind::PointerExposeProvenance
                    | CastKind::PointerWithExposedProvenance
                    | CastKind::PtrToPtr
                    | CastKind::FnPtrToPtr
            ) {
                class.insert(ItemClass::POINTERS);
            }
            classify_operand(value, class);
        }
        Rvalue::Binary { left, right, .. } => {
            classify_operand(left, class);
            classify_operand(right, class);
        }
        Rvalue::Unary { value, .. } | Rvalue::WrapUnsafeBinder(value) => {
            classify_operand(value, class)
        }
        Rvalue::Discriminant(_) | Rvalue::CopyForDeref(_) => class.insert(ItemClass::AGGREGATE),
        Rvalue::Aggregate { kind, operands, .. } => {
            class.insert(ItemClass::AGGREGATE);
            match kind {
                AggregateKind::Coroutine(_) | AggregateKind::CoroutineClosure(_) => {
                    class.insert(ItemClass::COROUTINE)
                }
                AggregateKind::RawPointer { .. } => class.insert(ItemClass::POINTERS),
                AggregateKind::Array(_)
                | AggregateKind::Tuple
                | AggregateKind::Adt { .. }
                | AggregateKind::Closure(_) => {}
            }
            for operand in operands {
                classify_operand(operand, class);
            }
        }
    }
}

impl std::fmt::Display for ItemClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = self.names();
        if names.is_empty() {
            return f.write_str("-");
        }
        f.write_str(&names.join("+"))
    }
}
