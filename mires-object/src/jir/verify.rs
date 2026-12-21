//! Structural verification of a body against its tables, run after encoding and again after
//! every decode so nothing downstream indexes out of bounds.
//!
//! What is checked: every `TypeId` resolves in the [`TypeTable`]; every `StrId`/`BytesId`/
//! `SigId`/`SourceFactId` resolves in the [`Interns`]; local 0 of a function is the return place
//! and the argument locals match the signature; block, local, and type references inside
//! statements and terminators are in range; `Callee::Virtual` dispatches on a `Dynamic` receiver;
//! and (when an origin table is given) its lengths match the body. Enum-tag consistency and sorted
//! unique type ids are checked by [`TypeTable::verify`].
//!
//! Structural invariants made unrepresentable by the schema itself (local/block index identity,
//! function-only fields on statics/vtables, vtable 3-slot header presence and non-zero align,
//! static targets & non-empty paths on `ConstTree::StaticField`, `Callee::Indirect` function
//! operand presence, and `CallSemantic::Host` payload coupling) need no runtime checks here.

use std::fmt;

use super::interns::{BytesId, Interns, StrId};
use super::origin::{CallerLocation, OriginTable, SourceFactId};
use super::semantic::{
    AggregateKind, AssertMessage, BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic,
    Callee, ConstTree, Constant, DirectItemRef, DropGlue, GlobalReference, HostPayload, LocalId,
    LocalRole, Operand, OperandKind, Place, Projection, Rvalue, StatementKind, StaticStep,
    Terminator, TypeId, Unwind, VtableMethod,
};
use super::types::{TypeKind, TypeTable};

/// Structured category of a [`VerifyError`] so callers can match specific failures without
/// inspecting formatted diagnostic strings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VerifyErrorKind {
    /// A JIR-R value was used after being moved on an incoming path.
    UseAfterMove,
    /// Any other structural or semantic verification failure.
    #[default]
    Other,
}

/// A structural or semantic verification failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifyError {
    pub kind: VerifyErrorKind,
    pub message: String,
}

impl VerifyError {
    pub fn new(message: impl Into<String>) -> Self {
        Self::with_kind(VerifyErrorKind::Other, message)
    }

    pub fn with_kind(kind: VerifyErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub(crate) fn missing_type(ty: TypeId, context: &str) -> Self {
        Self::new(format!(
            "late-IR {context} references missing type {:032x}",
            ty.0
        ))
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for VerifyError {}

struct Context<'a> {
    types: &'a TypeTable,
    interns: &'a Interns,
    locals: usize,
    blocks: usize,
}

impl Context<'_> {
    fn ty(&self, ty: TypeId) -> Result<(), VerifyError> {
        self.types.require(ty, "value").map(|_| ())
    }

    fn str(&self, id: StrId) -> Result<(), VerifyError> {
        if self.interns.str(id).is_some() {
            Ok(())
        } else {
            Err(VerifyError::new(format!(
                "late-IR references missing string {}",
                id.0
            )))
        }
    }

    fn bytes(&self, id: BytesId) -> Result<(), VerifyError> {
        if self.interns.bytes(id).is_some() {
            Ok(())
        } else {
            Err(VerifyError::new(format!(
                "late-IR references missing byte blob {}",
                id.0
            )))
        }
    }

    fn source_fact(&self, id: SourceFactId) -> Result<(), VerifyError> {
        if self.interns.source_fact(id).is_some() {
            Ok(())
        } else {
            Err(VerifyError::new(format!(
                "late-IR references missing source fact {}",
                id.0
            )))
        }
    }

    fn local(&self, local: LocalId) -> Result<(), VerifyError> {
        if (local.0 as usize) < self.locals {
            Ok(())
        } else {
            Err(VerifyError::new(format!(
                "late-IR references missing local {}",
                local.0
            )))
        }
    }

    fn block(&self, block: BlockId) -> Result<(), VerifyError> {
        if (block.0 as usize) < self.blocks {
            Ok(())
        } else {
            Err(VerifyError::new(format!(
                "late-IR references missing block {}",
                block.0
            )))
        }
    }

    fn item_ref(&self, item: &DirectItemRef) -> Result<(), VerifyError> {
        self.str(item.link_name)?;
        if self
            .interns
            .str(item.link_name)
            .is_some_and(|name| name.is_empty())
        {
            return Err(VerifyError::new(
                "late-IR direct item reference has an empty link name",
            ));
        }
        Ok(())
    }
}

impl Body {
    /// Verifies the body against its tables. See the module documentation for what is checked.
    pub fn verify(&self, types: &TypeTable, interns: &Interns) -> Result<(), VerifyError> {
        if !interns.export_schemas.is_empty() {
            interns.verify_export_schemas()?;
        }

        match self {
            Body::Function(func) => {
                types.require(func.signature.result, "function result")?;
                for argument in &func.signature.arguments {
                    types.require(*argument, "function argument")?;
                }
                if let BodySemantic::DropGlue { ty, .. } = func.semantic {
                    types.require(ty, "drop glue")?;
                }
                for local in &func.locals {
                    types.require(local.ty, "local")?;
                }
                if func.locals.first().map(|local| local.role) != Some(LocalRole::Return) {
                    return Err(VerifyError::new(
                        "late-IR function local 0 is not the return place",
                    ));
                }
                if func.blocks.is_empty() {
                    return Err(VerifyError::new("late-IR function has no entry block"));
                }
                let arguments: Vec<_> = func
                    .locals
                    .iter()
                    .filter(|local| local.role == LocalRole::Argument)
                    .map(|local| local.ty)
                    .collect();
                if arguments != func.signature.arguments {
                    return Err(VerifyError::new(
                        "late-IR signature does not match argument locals",
                    ));
                }
                if func.locals[LocalId(0)].ty != func.signature.result {
                    return Err(VerifyError::new(
                        "late-IR signature does not match the return local",
                    ));
                }
                if let Some(spread) = func.signature.abi.spread {
                    let Some(spread_local) = func.locals.get(spread.local) else {
                        return Err(VerifyError::new(
                            "late-IR spread argument names a missing local",
                        ));
                    };
                    if spread_local.role != LocalRole::Argument {
                        return Err(VerifyError::new(
                            "late-IR spread argument must name an argument local",
                        ));
                    }
                    let descriptor = types.require(spread_local.ty, "spread argument")?;
                    let TypeKind::Tuple(elements) = &descriptor.kind else {
                        return Err(VerifyError::new(
                            "late-IR spread argument local is not a tuple",
                        ));
                    };
                    if elements.len() != usize::from(spread.arity) {
                        return Err(VerifyError::new(format!(
                            "late-IR spread argument arity {} does not match tuple arity {}",
                            spread.arity,
                            elements.len()
                        )));
                    }
                }
                let expected_parameters = func
                    .signature
                    .arguments
                    .len()
                    .checked_sub(usize::from(func.signature.abi.spread.is_some()))
                    .and_then(|count| {
                        count.checked_add(
                            func.signature
                                .abi
                                .spread
                                .map_or(0, |spread| usize::from(spread.arity)),
                        )
                    })
                    .and_then(|count| {
                        count.checked_add(usize::from(func.signature.abi.caller_location))
                    })
                    .and_then(|count| u16::try_from(count).ok());
                if expected_parameters != Some(func.signature.abi.parameters) {
                    return Err(VerifyError::new(format!(
                        "late-IR ABI parameter count {} does not match signature",
                        func.signature.abi.parameters
                    )));
                }
                let context = Context {
                    types,
                    interns,
                    locals: func.locals.len(),
                    blocks: func.blocks.len(),
                };
                for block in &func.blocks {
                    verify_block(block, &context)?;
                }
            }
            Body::Static(static_body) => {
                types.require(static_body.ty, "static type")?;
                let context = Context {
                    types,
                    interns,
                    locals: 0,
                    blocks: 0,
                };
                verify_const_tree(&static_body.init, &context)?;
            }
            Body::Vtable(vtable) => {
                types.require(vtable.concrete, "vtable concrete type")?;
                let context = Context {
                    types,
                    interns,
                    locals: 0,
                    blocks: 0,
                };
                if let Some(drop_fn) = &vtable.drop_in_place {
                    context.item_ref(drop_fn)?;
                }
                for method in &vtable.methods {
                    match method {
                        VtableMethod::Method(item) => context.item_ref(item)?,
                        VtableMethod::TraitVPtr(name) => context.str(*name)?,
                        VtableMethod::Vacant => {}
                    }
                }
            }
        }
        Ok(())
    }

    /// Checks that an origin table's positional vectors match this body.
    pub fn verify_origins(&self, origins: &OriginTable) -> Result<(), VerifyError> {
        let blocks = self.function_blocks();
        let locals = self.function_locals();
        if origins.statements.len() != self.statement_count() {
            return Err(VerifyError::new(format!(
                "late-IR origin table has {} statement origins for {} statements",
                origins.statements.len(),
                self.statement_count()
            )));
        }
        if origins.terminators.len() != blocks.len() {
            return Err(VerifyError::new(format!(
                "late-IR origin table has {} terminator origins for {} blocks",
                origins.terminators.len(),
                blocks.len()
            )));
        }
        if origins.locals.len() != locals.len() {
            return Err(VerifyError::new(format!(
                "late-IR origin table has {} local origins for {} locals",
                origins.locals.len(),
                locals.len()
            )));
        }
        let count = origins.origins.len();
        let in_range =
            |ids: &[super::origin::OriginId]| ids.iter().all(|id| (id.0 as usize) < count);
        if !in_range(&origins.statements)
            || !in_range(origins.terminators.as_slice())
            || !in_range(origins.locals.as_slice())
            || !origins
                .origins
                .iter()
                .all(|origin| in_range(&origin.inline_stack))
        {
            return Err(VerifyError::new(
                "late-IR origin table references a missing origin",
            ));
        }
        Ok(())
    }
}

fn verify_block(block: &BasicBlock, context: &Context<'_>) -> Result<(), VerifyError> {
    for statement in &block.statements {
        verify_statement(&statement.kind, context)?;
    }
    verify_terminator(&block.terminator, context)
}

fn verify_statement(statement: &StatementKind, context: &Context<'_>) -> Result<(), VerifyError> {
    match statement {
        StatementKind::Assign { destination, value } => {
            verify_place(destination, context)?;
            verify_rvalue(value, context)
        }
        StatementKind::SetDiscriminant { place, .. } => verify_place(place, context),
        StatementKind::StorageLive(local) | StatementKind::StorageDead(local) => {
            context.local(*local)
        }
        StatementKind::Assume(operand) => verify_operand(operand, context),
        StatementKind::CopyNonOverlapping {
            source,
            destination,
            count,
        } => {
            verify_operand(source, context)?;
            verify_operand(destination, context)?;
            verify_operand(count, context)
        }
        StatementKind::Nop => Ok(()),
    }
}

fn verify_rvalue(rvalue: &Rvalue, context: &Context<'_>) -> Result<(), VerifyError> {
    match rvalue {
        Rvalue::Use(value) | Rvalue::WrapUnsafeBinder(value) => verify_operand(value, context),
        Rvalue::Repeat { value, .. } | Rvalue::Unary { value, .. } => {
            verify_operand(value, context)
        }
        Rvalue::Reference { place, .. }
        | Rvalue::RawPointer { place, .. }
        | Rvalue::Discriminant(place)
        | Rvalue::CopyForDeref(place)
        | Rvalue::Reborrow { place, .. } => verify_place(place, context),
        Rvalue::Cast { value, result, .. } => {
            context.ty(*result)?;
            verify_operand(value, context)
        }
        Rvalue::Binary { left, right, .. } => {
            verify_operand(left, context)?;
            verify_operand(right, context)
        }
        Rvalue::Aggregate {
            kind,
            result,
            operands,
        } => {
            context.ty(*result)?;
            match kind {
                AggregateKind::Array(ty) | AggregateKind::RawPointer { pointee: ty, .. } => {
                    context.ty(*ty)?;
                }
                _ => {}
            }
            operands
                .iter()
                .try_for_each(|operand| verify_operand(operand, context))
        }
    }
}

fn verify_operand(operand: &Operand, context: &Context<'_>) -> Result<(), VerifyError> {
    context.ty(operand.ty)?;
    match &operand.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => verify_place(place, context),
        OperandKind::Constant(constant) => verify_constant(constant, context),
        OperandKind::RuntimeCheck(_) => Ok(()),
    }
}

fn verify_constant(constant: &Constant, context: &Context<'_>) -> Result<(), VerifyError> {
    match constant {
        Constant::String(text) => context.str(*text),
        Constant::Pointer { target, .. } => verify_global(target, context),
        Constant::Memory(tree) => verify_const_tree(tree, context),
        Constant::ZeroSized | Constant::Scalar { .. } => Ok(()),
    }
}

fn verify_global(target: &GlobalReference, context: &Context<'_>) -> Result<(), VerifyError> {
    match target {
        GlobalReference::Function(item) => context.str(item.link_name),
        GlobalReference::Static(target) => context.str(target.link_name),
        GlobalReference::Type(ty) => context.ty(*ty),
    }
}

fn verify_const_tree(tree: &ConstTree, context: &Context<'_>) -> Result<(), VerifyError> {
    match tree {
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => fields
            .iter()
            .try_for_each(|field| verify_const_tree(field, context)),
        ConstTree::Reference(value) => verify_const_tree(value, context),
        ConstTree::Dyn {
            data,
            concrete,
            vtable,
        } => {
            verify_const_tree(data, context)?;
            context.ty(*concrete)?;
            context.str(*vtable)
        }
        ConstTree::Global { target, .. } => verify_global(target, context),
        ConstTree::StaticField { target, path } => {
            context.str(target.link_name)?;
            for step in path {
                if let StaticStep::Field(name) = step {
                    context.str(*name)?;
                }
            }
            Ok(())
        }
        ConstTree::StaticSlice { target, path, .. } => {
            context.str(target.link_name)?;
            for step in path {
                if let StaticStep::Field(name) = step {
                    context.str(*name)?;
                }
            }
            Ok(())
        }
        ConstTree::Str(text) => context.str(*text),
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => Ok(()),
    }
}

fn verify_place(place: &Place, context: &Context<'_>) -> Result<(), VerifyError> {
    context.local(place.local)?;
    context.ty(place.ty)?;
    for projection in &place.projection {
        match projection {
            Projection::Field { ty, .. }
            | Projection::OpaqueCast(ty)
            | Projection::UnwrapUnsafeBinder(ty) => context.ty(*ty)?,
            Projection::Index(local) => context.local(*local)?,
            Projection::Deref
            | Projection::ConstantIndex { .. }
            | Projection::Subslice { .. }
            | Projection::Downcast { .. } => {}
        }
    }
    Ok(())
}

fn verify_terminator(terminator: &Terminator, context: &Context<'_>) -> Result<(), VerifyError> {
    match terminator {
        Terminator::Goto(target) => context.block(*target),
        Terminator::Switch {
            discriminant,
            targets,
            otherwise,
        } => {
            verify_operand(discriminant, context)?;
            for (_, target) in targets {
                context.block(*target)?;
            }
            context.block(*otherwise)
        }
        Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_) => Ok(()),
        Terminator::Call(call) => verify_call(call, context),
        Terminator::Drop {
            place,
            target,
            unwind,
            async_drop,
            glue,
            ..
        } => {
            verify_place(place, context)?;
            context.block(*target)?;
            verify_unwind(*unwind, context)?;
            if let Some(target) = async_drop {
                context.block(*target)?;
            }
            if let DropGlue::Direct(item) = glue {
                context.str(item.link_name)?;
            }
            Ok(())
        }
        Terminator::Assert {
            condition,
            message,
            target,
            unwind,
            track_caller,
            ..
        } => {
            verify_operand(condition, context)?;
            verify_assert_message(message, context)?;
            context.block(*target)?;
            verify_unwind(*unwind, context)?;
            if let CallerLocation::Site(fact) = *track_caller {
                context.source_fact(fact)?;
            }
            Ok(())
        }
        Terminator::FalseEdge { real, imaginary } => {
            context.block(*real)?;
            context.block(*imaginary)
        }
        Terminator::FalseUnwind { real, unwind } => {
            context.block(*real)?;
            verify_unwind(*unwind, context)
        }
    }
}

fn verify_call(call: &Call, context: &Context<'_>) -> Result<(), VerifyError> {
    match &call.callee {
        Callee::Direct(item) => context.item_ref(item)?,
        Callee::Foreign { symbol, .. } => context.str(*symbol)?,
        Callee::Indirect {
            function,
            signature,
        } => {
            verify_operand(function, context)?;
            context.ty(*signature)?;
        }
        Callee::Intrinsic {
            name,
            types,
            fallback,
        } => {
            context.str(*name)?;
            types.iter().try_for_each(|ty| context.ty(*ty))?;
            if let Some(fallback) = fallback {
                context.item_ref(fallback)?;
            }
        }
        Callee::Virtual { receiver, .. } => {
            let descriptor = context.types.require(*receiver, "virtual call receiver")?;
            if !matches!(descriptor.kind, TypeKind::Dynamic { .. }) {
                return Err(VerifyError::new(
                    "late-IR virtual call receiver is not a trait object",
                ));
            }
        }
        Callee::Runtime { member, .. } => context.str(*member)?,
        Callee::Nop => {}
    }
    call.arguments
        .iter()
        .try_for_each(|argument| verify_operand(argument, context))?;
    verify_place(&call.destination, context)?;
    if let Some(target) = call.target {
        context.block(target)?;
    }
    verify_unwind(call.unwind, context)?;
    if let CallerLocation::Site(location) = call.track_caller {
        context.source_fact(location)?;
    }
    if let CallSemantic::Host(payload) = &call.semantic {
        match payload {
            HostPayload::Extern(bytes) | HostPayload::Block(bytes) => {
                context.bytes(*bytes)?;
            }
            HostPayload::Marker {
                section, helpers, ..
            } => {
                context.str(*section)?;
                verify_helpers(helpers, context)?;
            }
            HostPayload::Map { marker } => {
                context.str(*marker)?;
            }
        }
    }
    Ok(())
}

/// Every sibling instance a marker records: its name and its link name are interned strings.
fn verify_helpers(
    helpers: &[(
        crate::jir::interns::StrId,
        crate::jir::semantic::DirectItemRef,
    )],
    context: &Context<'_>,
) -> Result<(), VerifyError> {
    for (name, item) in helpers {
        context.str(*name)?;
        context.str(item.link_name)?;
    }
    Ok(())
}

fn verify_unwind(unwind: Unwind, context: &Context<'_>) -> Result<(), VerifyError> {
    match unwind {
        Unwind::Cleanup(block) => context.block(block),
        Unwind::Continue | Unwind::Unreachable | Unwind::Terminate(_) => Ok(()),
    }
}

fn verify_assert_message(
    message: &AssertMessage,
    context: &Context<'_>,
) -> Result<(), VerifyError> {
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
            verify_operand(length, context)?;
            verify_operand(index, context)
        }
        AssertMessage::OverflowNeg(value)
        | AssertMessage::DivisionByZero(value)
        | AssertMessage::RemainderByZero(value)
        | AssertMessage::InvalidEnum(value) => verify_operand(value, context),
        AssertMessage::ResumedAfterReturn(_)
        | AssertMessage::ResumedAfterPanic(_)
        | AssertMessage::ResumedAfterDrop(_)
        | AssertMessage::NullPointer
        | AssertMessage::NullReference => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;
    use crate::jir::origin::SourceFact;
    use crate::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Local, Signature};
    use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};

    fn bool_table() -> (Interns, TypeId) {
        let mut interns = Interns::new();
        let bool_ty = TypeId(1);
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: bool_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        (interns, bool_ty)
    }

    fn assert_body(bool_ty: TypeId, track_caller: CallerLocation) -> Body {
        use crate::index_vec::IndexVec;
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![bool_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: bool_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: bool_ty,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Assert {
                        condition: Operand {
                            ty: bool_ty,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: bool_ty,
                            }),
                        },
                        expected: true,
                        message: AssertMessage::NullPointer,
                        target: BlockId(1),
                        unwind: Unwind::Continue,
                        track_caller,
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
        })
    }

    #[test]
    fn assert_terminator_allows_caller_locations_and_rejects_missing_facts() {
        let (mut interns, bool_ty) = bool_table();
        let file = interns.intern_str("src/lib.rs");
        let valid_fact = interns.intern_source_fact(SourceFact {
            file,
            line: 10,
            col: 2,
        });

        for track_caller in [
            CallerLocation::None,
            CallerLocation::Site(valid_fact),
            CallerLocation::Forward,
            CallerLocation::NotTracked,
        ] {
            assert_body(bool_ty, track_caller)
                .verify(&interns.types, &interns)
                .unwrap_or_else(|err| {
                    panic!("Assert with track_caller={track_caller:?} should verify: {err}")
                });
        }

        let err = assert_body(bool_ty, CallerLocation::Site(SourceFactId(999)))
            .verify(&interns.types, &interns)
            .expect_err("missing source fact must fail verification");
        assert!(err.message.contains("missing source fact"), "{err}");
    }

    fn intern_tuple(interns: &mut Interns, id: TypeId, elements: Vec<TypeId>) -> TypeId {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(elements),
            layout: LayoutFacts::sized(0, NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        id
    }

    #[test]
    fn rejects_mismatched_abi_parameter_count() {
        let (interns, bool_ty) = bool_table();
        let mut body = assert_body(bool_ty, CallerLocation::None);
        body.as_fn_mut().unwrap().signature.abi.parameters = 37;
        let err = body
            .verify(&interns.types, &interns)
            .expect_err("1-arg function declaring abi.parameters = 37 must fail verification");
        assert!(err.message.contains("ABI parameter count 37"), "{err}");

        // `caller_location` accounts for one extra trailing JS parameter.
        let mut tracked = assert_body(bool_ty, CallerLocation::Forward);
        tracked.as_fn_mut().unwrap().signature.abi.caller_location = true;
        let err = tracked
            .verify(&interns.types, &interns)
            .expect_err("caller_location without extra ABI parameter must fail verification");
        assert!(err.message.contains("ABI parameter count 1"), "{err}");

        tracked.as_fn_mut().unwrap().signature.abi.parameters = 2;
        tracked
            .verify(&interns.types, &interns)
            .expect("1-arg function with caller_location and 2 ABI parameters verifies");
    }

    #[test]
    fn validates_spread_argument_local_role_tuple_type_and_abi_parameters() {
        use crate::index_vec::IndexVec;
        use crate::jir::semantic::SpreadArgument;

        let (mut interns, bool_ty) = bool_table();
        let unit_ty = intern_tuple(&mut interns, TypeId(2), Vec::new());
        let pair_ty = intern_tuple(&mut interns, TypeId(3), vec![bool_ty, bool_ty]);

        // Spread naming LocalId(0) (the return local) must be rejected.
        let mut return_spread = assert_body(bool_ty, CallerLocation::None);
        return_spread.as_fn_mut().unwrap().signature.abi.spread = Some(SpreadArgument {
            local: LocalId(0),
            arity: 1,
        });
        let err = return_spread
            .verify(&interns.types, &interns)
            .expect_err("spread naming LocalId(0) return local must fail verification");
        assert!(err.message.contains("must name an argument local"), "{err}");

        // Spread naming a Temporary local must be rejected.
        let mut temp_spread = assert_body(bool_ty, CallerLocation::None);
        temp_spread.as_fn_mut().unwrap().locals.push(Local {
            role: LocalRole::Temporary,
            ty: pair_ty,
        });
        temp_spread.as_fn_mut().unwrap().signature.abi.spread = Some(SpreadArgument {
            local: LocalId(2),
            arity: 2,
        });
        temp_spread.as_fn_mut().unwrap().signature.abi.parameters = 2;
        let err = temp_spread
            .verify(&interns.types, &interns)
            .expect_err("spread naming a Temporary local must fail verification");
        assert!(err.message.contains("must name an argument local"), "{err}");

        // Spread naming a missing local must be rejected.
        let mut missing_spread = assert_body(bool_ty, CallerLocation::None);
        missing_spread.as_fn_mut().unwrap().signature.abi.spread = Some(SpreadArgument {
            local: LocalId(99),
            arity: 1,
        });
        let err = missing_spread
            .verify(&interns.types, &interns)
            .expect_err("spread naming a missing local must fail verification");
        assert!(err.message.contains("missing local"), "{err}");

        // Spread naming a non-tuple argument local must be rejected.
        let mut non_tuple_spread = assert_body(bool_ty, CallerLocation::None);
        non_tuple_spread.as_fn_mut().unwrap().signature.abi.spread = Some(SpreadArgument {
            local: LocalId(1),
            arity: 1,
        });
        let err = non_tuple_spread
            .verify(&interns.types, &interns)
            .expect_err("spread naming a non-tuple local must fail verification");
        assert!(err.message.contains("not a tuple"), "{err}");

        let make_spread_fn =
            |tuple_ty: TypeId, arity: u16, caller_location: bool, parameters: u16| {
                Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![bool_ty, tuple_ty],
                        result: bool_ty,
                        abi: AbiSignature {
                            parameters,
                            spread: Some(SpreadArgument {
                                local: LocalId(2),
                                arity,
                            }),
                            caller_location,
                            ..AbiSignature::default()
                        },
                    },
                    locals: IndexVec::from(vec![
                        Local {
                            role: LocalRole::Return,
                            ty: bool_ty,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: bool_ty,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: tuple_ty,
                        },
                    ]),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    }]),
                })
            };

        // 0-arity spread `()` with 1 normal argument -> 1 JS parameter.
        make_spread_fn(unit_ty, 0, false, 1)
            .verify(&interns.types, &interns)
            .expect("0-arity spread tuple verifies");

        // 2-arity spread `(bool, bool)` + 1 normal argument + caller_location -> 4 JS parameters.
        make_spread_fn(pair_ty, 2, true, 4)
            .verify(&interns.types, &interns)
            .expect("2-arity spread tuple with caller_location verifies");

        // Mismatched spread arity vs tuple length must be rejected.
        let err = make_spread_fn(pair_ty, 1, false, 2)
            .verify(&interns.types, &interns)
            .expect_err("spread arity mismatching tuple length must fail verification");
        assert!(err.message.contains("does not match tuple arity"), "{err}");

        // Mismatched ABI parameter count with valid spread must be rejected.
        let err = make_spread_fn(pair_ty, 2, true, 3)
            .verify(&interns.types, &interns)
            .expect_err("ABI parameter count mismatch with spread + caller_location must fail");
        assert!(err.message.contains("ABI parameter count 3"), "{err}");
    }
}
