//! Representation-neutral physical-call facts extracted from JIR-S bodies before decoding.

use serde::{Deserialize, Serialize};

use super::normalize::reverse_postorder;
use crate::jir::hash::Hash128;
use crate::jir::semantic::{
    AssertMessage, BinaryOp, Body, BodySemantic, Call, Callee, CastKind, FnBody, ItemId, LocalRole,
    Operand, OperandKind, Place, Rvalue, Statement, StatementKind, Terminator, TypeId,
};
use crate::jir::types::{TypeKind, TypeTable};

/// The independent schema of [`PhysicalSummary`].
pub const PHYSICAL_SUMMARY_FORMAT: u16 = 2;

/// Stable physical-call facts available before a body is decoded.
///
/// The producer records facts only. The final linker chooses a JavaScript representation after it
/// has merged every object and reconstructed callers by [`ItemId`]. A linker must validate this
/// summary against the decoded body before using it for a physical ABI decision.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PhysicalSummary {
    pub format: u16,
    pub item: ItemId,
    /// The normalized body hash this summary describes.
    pub semantic_hash: Hash128,
    pub parameters: Vec<PhysicalValueFacts>,
    pub result: PhysicalValueFacts,
    /// Direct semantic edges, sorted independently of source and archive order.
    pub calls: Vec<PhysicalCallFacts>,
    pub boundary: PhysicalBoundaryFacts,
}

impl PhysicalSummary {
    /// Builds representation-neutral facts for a function body.
    pub fn of(body: &Body, types: &TypeTable, semantic_hash: Hash128) -> Option<PhysicalSummary> {
        let Body::Function(func) = body else {
            return None;
        };

        let mut by_local = vec![None; func.locals.len()];
        let mut parameters = Vec::new();
        for (id, local) in func.locals.iter_enumerated() {
            if local.role == LocalRole::Argument {
                let index = parameters.len();
                by_local[id.0 as usize] = Some(index);
                parameters.push(PhysicalValueFacts::of_type(local.ty, types));
            }
        }
        let result = PhysicalValueFacts::of_type(func.signature.result, types);
        let mut scan = PhysicalScan {
            by_local,
            parameters,
            calls: Vec::new(),
            boundary: PhysicalBoundaryFacts {
                canonical_wrapper_eligible: func.signature.abi.spread.is_none()
                    && !func.signature.abi.caller_location
                    && !matches!(func.semantic, BodySemantic::DropGlue { .. }),
                ..PhysicalBoundaryFacts::default()
            },
            types,
        };
        scan.body(body, func);
        scan.calls.sort();

        Some(PhysicalSummary {
            format: PHYSICAL_SUMMARY_FORMAT,
            item: func.item,
            semantic_hash,
            parameters: scan.parameters,
            result,
            calls: scan.calls,
            boundary: scan.boundary,
        })
    }

    /// Checks format, item identity, and `semantic_hash` against a checksummed object summary
    /// for a known function body (decoded or evicted) without recomputing full body facts.
    pub fn validate_fn_header(
        &self,
        item: ItemId,
        semantic_hash: Hash128,
    ) -> Result<ValidatedPhysicalSummary<'_>, PhysicalSummaryValidation> {
        if self.format != PHYSICAL_SUMMARY_FORMAT {
            return Err(PhysicalSummaryValidation::Format);
        }
        if self.item != item {
            return Err(PhysicalSummaryValidation::Item);
        }
        if self.semantic_hash != semantic_hash {
            return Err(PhysicalSummaryValidation::Body);
        }
        Ok(ValidatedPhysicalSummary(self))
    }

    /// Checks format, item identity, and `semantic_hash` against a checksummed object summary
    /// without recomputing full body facts (O(1) proof for production linking; use [`Self::validate`]
    /// under witness verification or untrusted inputs).
    pub fn validate_header(
        &self,
        body: &Body,
        semantic_hash: Hash128,
    ) -> Result<ValidatedPhysicalSummary<'_>, PhysicalSummaryValidation> {
        let validated = self.validate_fn_header(body.item(), semantic_hash)?;
        if !matches!(body, Body::Function(_)) {
            return Err(PhysicalSummaryValidation::Facts);
        }
        Ok(validated)
    }

    /// Checks the summary schema, identity, body hash, and every derived fact, returning an
    /// unforgeable [`ValidatedPhysicalSummary`] proof token on success.
    pub fn validate(
        &self,
        body: &Body,
        types: &TypeTable,
        semantic_hash: Hash128,
    ) -> Result<ValidatedPhysicalSummary<'_>, PhysicalSummaryValidation> {
        let _ = self.validate_header(body, semantic_hash)?;
        if Some(self) != PhysicalSummary::of(body, types, semantic_hash).as_ref() {
            return Err(PhysicalSummaryValidation::Facts);
        }
        Ok(ValidatedPhysicalSummary(self))
    }
}

/// Unforgeable proof token witnessing that a [`PhysicalSummary`] passed
/// [`PhysicalSummary::validate`] or [`PhysicalSummary::validate_header`] against a decoded
/// [`Body`] and normalized semantic hash.
///
/// The inner reference is private, so ABI planners that take `ValidatedPhysicalSummary<'_>`
/// cannot accidentally consume an unvalidated or stale summary:
///
/// ```compile_fail
/// use mires_object::jir::summary::{PhysicalSummary, ValidatedPhysicalSummary};
/// fn forge<'a>(raw: &'a PhysicalSummary) -> ValidatedPhysicalSummary<'a> {
///     ValidatedPhysicalSummary(raw)
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ValidatedPhysicalSummary<'a>(&'a PhysicalSummary);

impl<'a> ValidatedPhysicalSummary<'a> {
    /// Borrows the validated [`PhysicalSummary`].
    pub const fn summary(self) -> &'a PhysicalSummary {
        self.0
    }
}

/// Sequence shape of a value's peeled pointee type.
///
/// Replaces the `(slice: bool, exact_length: Option<u64>)` pair so a dynamically-sized slice
/// cannot simultaneously carry a fixed array length.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum SequenceShape {
    /// Neither a dynamically-sized slice nor a fixed-length array.
    #[default]
    None,
    /// Dynamically-sized slice (`[T]`, `&[T]`, `&mut [T]`, `*const [T]`, `*mut [T]`).
    Slice,
    /// Fixed-length array (`[T; len]`, `&[T; len]`, `&mut [T; len]`, ...).
    FixedArray { len: u64 },
}

impl SequenceShape {
    pub const fn is_slice(self) -> bool {
        matches!(self, Self::Slice)
    }

    pub const fn exact_length(self) -> Option<u64> {
        match self {
            Self::FixedArray { len } => Some(len),
            Self::None | Self::Slice => None,
        }
    }
}

/// Mutability and copy-back behavior for a parameter or result value.
///
/// Replaces `(mutable: bool, copy_back: bool)` so an immutable value cannot require copy-back.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum MutabilityFacts {
    /// Immutable value or shared reference.
    #[default]
    Immutable,
    /// Mutable reference or pointer without field writes requiring copy-back.
    MutableReadOnly,
    /// Mutable reference or pointer with field writes that require copy-back.
    MutableCopyBack,
}

impl MutabilityFacts {
    pub const fn is_mutable(self) -> bool {
        matches!(self, Self::MutableReadOnly | Self::MutableCopyBack)
    }

    pub const fn needs_copy_back(self) -> bool {
        matches!(self, Self::MutableCopyBack)
    }
}

/// Where a direct-call argument value came from inside the caller.
///
/// Replaces `(parameter: Option<u16>, constant: bool)` so an argument cannot simultaneously be a
/// forwarded caller parameter and a compile-time constant.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum ArgOrigin {
    /// Whole-value forward of caller parameter at index `0`.
    Parameter(u16),
    /// Compile-time constant or runtime-check operand.
    Constant,
    /// Any other computed, local, or projected operand.
    Computed,
}

impl ArgOrigin {
    pub const fn parameter(self) -> Option<u16> {
        match self {
            Self::Parameter(index) => Some(index),
            Self::Constant | Self::Computed => None,
        }
    }

    pub const fn is_constant(self) -> bool {
        matches!(self, Self::Constant)
    }
}

/// Why a physical summary cannot be consumed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicalSummaryValidation {
    Format,
    Item,
    Body,
    Facts,
}

impl PhysicalSummaryValidation {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Format => "validation.summary-format",
            Self::Item => "validation.summary-item",
            Self::Body => "validation.summary-body",
            Self::Facts => "validation.summary-facts",
        }
    }
}

/// Use and shape facts for one semantic parameter or result.
#[expect(
    clippy::struct_excessive_bools,
    reason = "postcard wire schema recording orthogonal escape, retention, identity, and address facts"
)]
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct PhysicalValueFacts {
    pub ty: TypeId,
    pub field_reads: u32,
    pub field_writes: u32,
    pub whole_forwards: u32,
    pub escapes: bool,
    pub retained: bool,
    pub identity_observed: bool,
    pub address_observed: bool,
    pub mutability: MutabilityFacts,
    pub sequence: SequenceShape,
}

impl PhysicalValueFacts {
    fn of_type(ty: TypeId, types: &TypeTable) -> PhysicalValueFacts {
        let shape = PhysicalTypeFacts::of(ty, types, 0);
        PhysicalValueFacts {
            ty,
            field_reads: 0,
            field_writes: 0,
            whole_forwards: 0,
            escapes: false,
            retained: false,
            identity_observed: false,
            address_observed: false,
            mutability: if shape.mutable {
                MutabilityFacts::MutableReadOnly
            } else {
                MutabilityFacts::Immutable
            },
            sequence: shape.sequence,
        }
    }
}

/// One direct call site expressed only in stable semantic identities and type facts.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct PhysicalCallFacts {
    pub callee: ItemId,
    pub arguments: Vec<PhysicalArgumentFacts>,
    pub result: TypeId,
}

/// One direct call argument before any JavaScript representation is selected.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct PhysicalArgumentFacts {
    pub ty: TypeId,
    pub origin: ArgOrigin,
    pub sequence: SequenceShape,
}

/// Boundaries that can pin a function or require a canonical wrapper.
#[expect(
    clippy::struct_excessive_bools,
    reason = "postcard wire schema recording orthogonal function boundary constraints"
)]
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct PhysicalBoundaryFacts {
    pub canonical_wrapper_eligible: bool,
    pub host: bool,
    pub indirect: bool,
    pub virtual_call: bool,
    pub address_observed: bool,
}

#[derive(Clone, Copy, Default)]
struct PhysicalTypeFacts {
    mutable: bool,
    sequence: SequenceShape,
}

impl PhysicalTypeFacts {
    fn of(ty: TypeId, types: &TypeTable, depth: u8) -> PhysicalTypeFacts {
        if depth > 16 {
            return PhysicalTypeFacts::default();
        }
        let Some(descriptor) = types.get(types.peeled(ty)) else {
            return PhysicalTypeFacts::default();
        };
        match descriptor.kind {
            TypeKind::Reference { pointee, mutable }
            | TypeKind::RawPointer { pointee, mutable } => {
                let mut facts = Self::of(pointee, types, depth + 1);
                facts.mutable |= mutable;
                facts
            }
            TypeKind::Slice(_) => PhysicalTypeFacts {
                mutable: false,
                sequence: SequenceShape::Slice,
            },
            TypeKind::Array { length, .. } => PhysicalTypeFacts {
                mutable: false,
                sequence: SequenceShape::FixedArray { len: length },
            },
            _ => PhysicalTypeFacts::default(),
        }
    }
}

#[derive(Clone, Copy)]
enum PhysicalUse {
    Read,
    Write,
    Forward,
    Retain,
    Escape,
    Identity,
    Address,
}

struct PhysicalScan<'a> {
    by_local: Vec<Option<usize>>,
    parameters: Vec<PhysicalValueFacts>,
    calls: Vec<PhysicalCallFacts>,
    boundary: PhysicalBoundaryFacts,
    types: &'a TypeTable,
}

impl PhysicalScan<'_> {
    fn body(&mut self, body: &Body, func: &FnBody) {
        let mut reachable = vec![false; func.blocks.len()];
        for block_id in reverse_postorder(body) {
            if let Some(slot) = reachable.get_mut(block_id.0 as usize) {
                *slot = true;
            }
        }
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable[block_id.0 as usize] {
                continue;
            }
            for statement in &block.statements {
                self.statement(statement);
            }
            self.terminator(&block.terminator);
        }
        for facts in &mut self.parameters {
            if facts.mutability.is_mutable() && facts.field_writes > 0 {
                facts.mutability = MutabilityFacts::MutableCopyBack;
            }
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match &statement.kind {
            StatementKind::Assign { destination, value } => {
                self.place(destination, PhysicalUse::Write);
                self.rvalue(value);
            }
            StatementKind::SetDiscriminant { place, .. } => self.place(place, PhysicalUse::Write),
            StatementKind::Assume(operand) => self.operand(operand, PhysicalUse::Read),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                self.operand(source, PhysicalUse::Address);
                self.operand(destination, PhysicalUse::Address);
                self.operand(count, PhysicalUse::Read);
                self.boundary.address_observed = true;
            }
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
        }
    }

    fn rvalue(&mut self, value: &Rvalue) {
        match value {
            Rvalue::Use(operand)
            | Rvalue::Repeat { value: operand, .. }
            | Rvalue::WrapUnsafeBinder(operand) => self.operand(operand, PhysicalUse::Read),
            Rvalue::Reference { place, .. }
            | Rvalue::RawPointer { place, .. }
            | Rvalue::Reborrow { place, .. } => {
                self.place(place, PhysicalUse::Address);
                self.boundary.address_observed = true;
            }
            Rvalue::Cast { kind, value, .. } => {
                let use_ = match kind {
                    CastKind::PointerExposeProvenance
                    | CastKind::PointerWithExposedProvenance
                    | CastKind::PtrToPtr
                    | CastKind::FnPtrToPtr => PhysicalUse::Identity,
                    _ => PhysicalUse::Read,
                };
                self.operand(value, use_);
            }
            Rvalue::Binary {
                op, left, right, ..
            } => {
                let use_ = match op {
                    BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Cmp => PhysicalUse::Identity,
                    _ => PhysicalUse::Read,
                };
                self.operand(left, use_);
                self.operand(right, use_);
            }
            Rvalue::Unary { value, .. } => self.operand(value, PhysicalUse::Read),
            Rvalue::Discriminant(place) | Rvalue::CopyForDeref(place) => {
                self.place(place, PhysicalUse::Read)
            }
            Rvalue::Aggregate { operands, .. } => {
                for operand in operands {
                    self.operand(operand, PhysicalUse::Retain);
                }
            }
        }
    }

    fn terminator(&mut self, terminator: &Terminator) {
        match terminator {
            Terminator::Switch { discriminant, .. } => {
                self.operand(discriminant, PhysicalUse::Read)
            }
            Terminator::Call(call) => self.call(call),
            Terminator::Drop { place, .. } => self.place(place, PhysicalUse::Retain),
            Terminator::Assert {
                condition, message, ..
            } => {
                self.operand(condition, PhysicalUse::Read);
                self.assert_message(message);
            }
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
        }
    }

    fn call(&mut self, call: &Call) {
        self.place(&call.destination, PhysicalUse::Write);
        let direct = match &call.callee {
            Callee::Direct(target) => Some(target.item),
            Callee::Indirect { function, .. } => {
                self.operand(function, PhysicalUse::Identity);
                self.boundary.indirect = true;
                None
            }
            Callee::Virtual { .. } => {
                self.boundary.virtual_call = true;
                None
            }
            Callee::Foreign { .. }
            | Callee::Intrinsic { .. }
            | Callee::Runtime { .. }
            | Callee::Nop => None,
        };
        let is_host = call.semantic.is_host();
        let escaping = direct.is_none() || is_host;
        if is_host {
            self.boundary.host = true;
        }
        for argument in &call.arguments {
            self.operand(
                argument,
                if escaping {
                    PhysicalUse::Escape
                } else {
                    PhysicalUse::Forward
                },
            );
        }
        let Some(callee) = direct else { return };
        let arguments = call
            .arguments
            .iter()
            .map(|argument| {
                let shape = PhysicalTypeFacts::of(argument.ty, self.types, 0);
                let origin = if let Some(param) = self.whole_parameter(argument) {
                    ArgOrigin::Parameter(param)
                } else if matches!(
                    argument.kind,
                    OperandKind::Constant(_) | OperandKind::RuntimeCheck(_)
                ) {
                    ArgOrigin::Constant
                } else {
                    ArgOrigin::Computed
                };
                PhysicalArgumentFacts {
                    ty: argument.ty,
                    origin,
                    sequence: shape.sequence,
                }
            })
            .collect();
        self.calls.push(PhysicalCallFacts {
            callee,
            arguments,
            result: call.destination.ty,
        });
    }

    fn assert_message(&mut self, message: &AssertMessage) {
        match message {
            AssertMessage::BoundsCheck { length, index }
            | AssertMessage::Overflow {
                left: length,
                right: index,
                ..
            }
            | AssertMessage::MisalignedPointer {
                required: length,
                found: index,
            } => {
                self.operand(length, PhysicalUse::Read);
                self.operand(index, PhysicalUse::Read);
            }
            AssertMessage::OverflowNeg(operand)
            | AssertMessage::DivisionByZero(operand)
            | AssertMessage::RemainderByZero(operand)
            | AssertMessage::InvalidEnum(operand) => self.operand(operand, PhysicalUse::Read),
            AssertMessage::ResumedAfterReturn(_)
            | AssertMessage::ResumedAfterPanic(_)
            | AssertMessage::ResumedAfterDrop(_)
            | AssertMessage::NullPointer
            | AssertMessage::NullReference => {}
        }
    }

    fn operand(&mut self, operand: &Operand, use_: PhysicalUse) {
        if let OperandKind::Copy(place) | OperandKind::Move(place) = &operand.kind {
            self.place(place, use_);
        }
    }

    fn place(&mut self, place: &Place, use_: PhysicalUse) {
        let Some(index) = self.by_local.get(place.local.0 as usize).copied().flatten() else {
            return;
        };
        let facts = &mut self.parameters[index];
        if !place.projection.is_empty() {
            match use_ {
                PhysicalUse::Write => facts.field_writes += 1,
                _ => facts.field_reads += 1,
            }
        }
        match use_ {
            PhysicalUse::Forward if place.projection.is_empty() => facts.whole_forwards += 1,
            PhysicalUse::Retain if place.projection.is_empty() => facts.retained = true,
            PhysicalUse::Escape if place.projection.is_empty() => facts.escapes = true,
            PhysicalUse::Identity if place.projection.is_empty() => facts.identity_observed = true,
            PhysicalUse::Address => facts.address_observed = true,
            PhysicalUse::Read
            | PhysicalUse::Write
            | PhysicalUse::Forward
            | PhysicalUse::Retain
            | PhysicalUse::Escape
            | PhysicalUse::Identity => {}
        }
    }

    fn whole_parameter(&self, operand: &Operand) -> Option<u16> {
        let place = match &operand.kind {
            OperandKind::Copy(place) | OperandKind::Move(place) if place.projection.is_empty() => {
                place
            }
            _ => return None,
        };
        self.by_local
            .get(place.local.0 as usize)
            .copied()
            .flatten()
            .and_then(|index| u16::try_from(index).ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_vec::IndexVec;
    use crate::jir::interns::Interns;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, DefinitionId, Local, Signature, StaticBody, Terminator,
    };
    use crate::jir::summary::semantic_hash;

    fn sample_item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: u128::from(n),
        }
    }

    fn sample_fn_body(id: ItemId) -> Body {
        let i32_ty = TypeId(3);
        Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![i32_ty],
                result: i32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: i32_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: i32_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        })
    }

    #[test]
    fn validate_header_checks_format_item_hash_and_function_body() {
        let interns = Interns::new();
        let body = sample_fn_body(sample_item(1));
        let hash = semantic_hash(&body, &interns);
        let summary = PhysicalSummary::of(&body, &interns.types, hash).expect("fn physical");

        let validated = summary
            .validate_header(&body, hash)
            .expect("valid header passes O(1) validation");
        assert_eq!(validated.summary(), &summary);

        let mut bad_format = summary.clone();
        bad_format.format += 1;
        assert_eq!(
            bad_format.validate_header(&body, hash),
            Err(PhysicalSummaryValidation::Format)
        );

        let mut bad_item = summary.clone();
        bad_item.item = sample_item(2);
        assert_eq!(
            bad_item.validate_header(&body, hash),
            Err(PhysicalSummaryValidation::Item)
        );

        assert_eq!(
            summary.validate_header(&body, Hash128::of(b"different body")),
            Err(PhysicalSummaryValidation::Body)
        );

        let static_body = Body::Static(StaticBody {
            item: sample_item(1),
            ty: TypeId(3),
            init: crate::jir::semantic::ConstTree::Unit,
            mutable: false,
        });
        assert_eq!(
            summary.validate_header(&static_body, hash),
            Err(PhysicalSummaryValidation::Facts)
        );
    }
}
