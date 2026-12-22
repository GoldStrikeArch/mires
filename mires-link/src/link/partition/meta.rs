//! Per-item and per-function metadata facts cached in `.meta` sidecars and used for Stage 1
//! probes and `BoxSymMode` pre-scanning.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{Func, OpKind, RCallee, RTerm};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, BorrowKind, CallSemantic, CastKind, ConstTree, DropGlue,
    GlobalReference, Terminator,
};
use mires_object::jir::types::{AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable};

use crate::item::LinkItem;
use crate::rt_helper::ShimHelper;

use super::ItemMetaFacts;

// -------------------------------------------------------------------------------------------
// Per-function metadata scanners (shared by Stage 1 & Stage 2)
// -------------------------------------------------------------------------------------------

/// Exact per-function predicate matching `opt::prune_invoke::program_uses_js_panic_error`.
pub(crate) fn func_uses_js_panic_error(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let OpKind::Call { callee, .. } = &op.kind else {
                return false;
            };
            match callee {
                RCallee::Runtime { member, .. } => {
                    interns.str(*member) == Some(ShimHelper::JsPanicError.js_name())
                }
                RCallee::Foreign { symbol, .. } => {
                    interns.str(*symbol) == Some(ShimHelper::JsPanicError.js_name())
                }
                _ => false,
            }
        })
    })
}

/// Whether `func` directly contains a pointer-provenance observing operation.
pub(crate) fn func_has_local_str_prov_op(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| match &op.kind {
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance | CastKind::Transmute,
                ..
            } => true,
            OpKind::Binary { op: bop, ty, .. }
                if matches!(
                    bop,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Cmp
                ) && matches!(
                    types.get(types.peeled(*ty)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) =>
            {
                true
            }
            OpKind::Intrinsic { name, .. } => matches!(
                interns.str(*name),
                Some("ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr" | "transmute")
            ),
            _ => false,
        })
    })
}

fn type_reaches_str_or_raw_ptr(types: &TypeTable, root: TypeId) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root];
    while let Some(ty) = stack.pop() {
        let peeled = types.peeled(ty);
        if !visited.insert(peeled) {
            continue;
        }
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        if desc.candidate() == RepresentationCandidate::String {
            return true;
        }
        match &desc.kind {
            TypeKind::Str | TypeKind::RawPointer { .. } | TypeKind::Dynamic { .. } => return true,
            TypeKind::Slice(elem) => {
                if types.byte_element(*elem) {
                    return true;
                }
                stack.push(*elem);
            }
            TypeKind::Reference { pointee, .. } => stack.push(*pointee),
            TypeKind::Array { element, .. } => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } => stack.extend(upvars.iter().copied()),
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|saved| saved.ty));
            }
            TypeKind::CoroutineClosure { upvars, .. } => stack.extend(upvars.iter().copied()),
            TypeKind::Adt { kind, args, .. } => match kind {
                AdtKind::Opaque => return true,
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    if variants.is_empty() {
                        stack.extend(args.iter().copied());
                    } else {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                }
            },
            _ => {}
        }
    }
    false
}

/// Conservative sound check: returns `false` only when `item`/`func` cannot trigger `&str`
/// pointer/offset provenance under any external callee summary.
pub(crate) fn func_has_non_std_str_prov_sink(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> bool {
    if item.crate_name == "core" || item.crate_name == "alloc" {
        return false;
    }
    if func_has_local_str_prov_op(func, interns) {
        return true;
    }
    let types = &interns.types;
    let mut checked: BTreeSet<TypeId> = BTreeSet::new();
    for val in func.values.iter() {
        let peeled = types.peeled(val.ty);
        if checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled) {
            return true;
        }
    }
    for cell in func.cells.iter() {
        let peeled = types.peeled(cell.ty);
        if checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled) {
            return true;
        }
    }
    false
}

fn const_tree_has_type_id(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Type(_),
                ..
            } => return true,
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            _ => {}
        }
    }
    false
}

/// Whether `func` directly mentions a `TypeId` constant, intrinsic, or comparison helper.
pub(crate) fn func_uses_type_id(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| match &op.kind {
            OpKind::Const(tree) => const_tree_has_type_id(tree),
            OpKind::Intrinsic { name, .. } => {
                matches!(interns.str(*name), Some("type_id" | "type_id_eq"))
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                ..
            } => std_op.is_type_id_cmp(),
            _ => false,
        })
    })
}

/// Whether `func` is a 0-arg candidate that `opt::type_id_fold` can summarize to a constant
/// `TypeId`, `bool` (dependent on `TypeId`), or pure scalar integer.
pub(crate) fn func_is_zero_arg_bool_or_tid(func: &Func, interns: &Interns) -> bool {
    if !func.params().is_empty() || func.blocks.is_empty() {
        return false;
    }
    let peeled = interns.types.peeled(func.sig.result);
    let is_int = interns.types.int_info(peeled).is_some();
    let is_bool_or_adt = matches!(
        interns.types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Adt { .. })
    );
    if !is_int && !is_bool_or_adt {
        return false;
    }
    let mut mentions_tid_or_zero_arg_call = false;
    let mut all_pure_ops = true;
    let mut has_non_linear_term = false;
    for block in &func.blocks {
        if !matches!(block.term, RTerm::Goto(_) | RTerm::Return(Some(_))) {
            has_non_linear_term = true;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) if const_tree_has_type_id(tree) => {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) =>
                {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Call {
                    callee: RCallee::Direct { .. },
                    args,
                    ..
                } if args.is_empty() => {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if std_op.is_type_id_cmp() => {
                    mentions_tid_or_zero_arg_call = true;
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { mutable: false, .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => {
                    all_pure_ops = false;
                }
            }
        }
    }
    if is_bool_or_adt {
        mentions_tid_or_zero_arg_call
    } else {
        (all_pure_ops && !has_non_linear_term) || mentions_tid_or_zero_arg_call
    }
}

/// Computes [`ItemMetaFacts`] for one built function.
pub(crate) fn compute_item_meta_facts(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> ItemMetaFacts {
    let mut facts = ItemMetaFacts::EMPTY;
    facts.set(
        ItemMetaFacts::USES_JS_PANIC_ERROR,
        func_uses_js_panic_error(func, interns),
    );
    facts.set(
        ItemMetaFacts::HAS_NON_STD_STR_PROV_SINK,
        func_has_non_std_str_prov_sink(item, func, interns),
    );
    facts.set(
        ItemMetaFacts::USES_TYPE_ID,
        func_uses_type_id(func, interns),
    );
    facts.set(
        ItemMetaFacts::HAS_ZERO_ARG_BOOL_OR_TID,
        func_is_zero_arg_bool_or_tid(func, interns),
    );
    facts
}

/// Computes [`ItemMetaFacts`] directly from JIR-S [`mires_object::jir::semantic::FnBody`] for
/// functions eligible for `fast_dev` lowering, avoiding SSA construction.
pub(crate) fn compute_fn_body_meta_facts(
    item: &LinkItem,
    body: &mires_object::jir::semantic::FnBody,
    interns: &Interns,
) -> ItemMetaFacts {
    use mires_object::jir::semantic::{
        Callee, Constant, Operand, OperandKind, Rvalue, StatementKind,
    };

    let operand_uses_type_id = |op: &Operand| match &op.kind {
        OperandKind::Constant(Constant::Pointer {
            target: GlobalReference::Type(_),
            ..
        }) => true,
        OperandKind::Constant(Constant::Memory(tree)) => const_tree_has_type_id(tree),
        _ => false,
    };

    let mut uses_js_panic_error = false;
    let mut uses_type_id = false;
    let mut has_zero_arg_direct_call = false;
    let mut all_pure_linear = true;
    for block in &body.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::Assign { value, .. } => match value {
                    Rvalue::Use(op)
                    | Rvalue::Unary { value: op, .. }
                    | Rvalue::Cast { value: op, .. }
                    | Rvalue::Repeat { value: op, .. }
                    | Rvalue::WrapUnsafeBinder(op) => {
                        uses_type_id |= operand_uses_type_id(op);
                    }
                    Rvalue::Binary { left, right, .. } => {
                        uses_type_id |= operand_uses_type_id(left);
                        uses_type_id |= operand_uses_type_id(right);
                    }
                    Rvalue::Aggregate { operands, .. } => {
                        for op in operands {
                            uses_type_id |= operand_uses_type_id(op);
                        }
                    }
                    Rvalue::Reference { kind, .. } => {
                        if matches!(kind, BorrowKind::Mutable | BorrowKind::TwoPhase) {
                            all_pure_linear = false;
                        }
                    }
                    Rvalue::Reborrow { mutable: true, .. } | Rvalue::RawPointer { .. } => {
                        all_pure_linear = false;
                    }
                    Rvalue::Discriminant(_)
                    | Rvalue::CopyForDeref(_)
                    | Rvalue::Reborrow { mutable: false, .. } => {}
                },
                StatementKind::CopyNonOverlapping { .. } => {
                    all_pure_linear = false;
                }
                StatementKind::SetDiscriminant { .. }
                | StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Assume(_)
                | StatementKind::Nop => {}
            }
        }
        match &block.terminator {
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. }
            | Terminator::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            Terminator::Call(call) => {
                all_pure_linear = false;
                match &call.callee {
                    Callee::Direct(_) => {
                        if call.arguments.is_empty() {
                            has_zero_arg_direct_call = true;
                        }
                    }
                    Callee::Runtime { member, .. } => {
                        if interns.str(*member) == Some(ShimHelper::JsPanicError.js_name()) {
                            uses_js_panic_error = true;
                        }
                    }
                    Callee::Foreign { symbol, .. } => {
                        if interns.str(*symbol) == Some(ShimHelper::JsPanicError.js_name()) {
                            uses_js_panic_error = true;
                        }
                    }
                    Callee::Intrinsic { name, .. } => {
                        if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) {
                            uses_type_id = true;
                        }
                    }
                    _ => {}
                }
                if let CallSemantic::Standard(std_op) = call.semantic {
                    uses_type_id |= std_op.is_type_id_cmp();
                }
                for arg in &call.arguments {
                    uses_type_id |= operand_uses_type_id(arg);
                }
            }
            _ => {
                all_pure_linear = false;
            }
        }
    }

    let has_non_std_str_prov_sink = if item.crate_name == "core" || item.crate_name == "alloc" {
        false
    } else {
        let types = &interns.types;
        let mut checked: BTreeSet<TypeId> = BTreeSet::new();
        body.locals.iter().any(|local| {
            let peeled = types.peeled(local.ty);
            checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled)
        })
    };

    let has_zero_arg_bool_or_tid = if body.signature.arguments.is_empty() && !body.blocks.is_empty()
    {
        let peeled = interns.types.peeled(body.signature.result);
        let is_int = interns.types.int_info(peeled).is_some();
        let is_bool_or_adt = matches!(
            interns.types.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Bool | TypeKind::Adt { .. })
        );
        if is_bool_or_adt {
            uses_type_id || has_zero_arg_direct_call
        } else if is_int {
            all_pure_linear || uses_type_id || has_zero_arg_direct_call
        } else {
            false
        }
    } else {
        false
    };

    let mut facts = ItemMetaFacts::EMPTY;
    facts.set(ItemMetaFacts::USES_JS_PANIC_ERROR, uses_js_panic_error);
    facts.set(
        ItemMetaFacts::HAS_NON_STD_STR_PROV_SINK,
        has_non_std_str_prov_sink,
    );
    facts.set(ItemMetaFacts::USES_TYPE_ID, uses_type_id);
    facts.set(
        ItemMetaFacts::HAS_ZERO_ARG_BOOL_OR_TID,
        has_zero_arg_bool_or_tid,
    );
    facts
}

/// Whether `body` forces [`crate::runtime_emit::BoxSymMode::NonEnumerable`] (mirrors
/// `link/emit.rs::select_box_sym_mode`).
pub(crate) fn body_needs_box_sym_non_enum(
    body: Option<&Body>,
    interns: Option<&crate::jir::Interns>,
) -> bool {
    let Some(body) = body else {
        return false;
    };
    if matches!(
        body.semantic(),
        Some(BodySemantic::JsMarshalToJs | BodySemantic::JsExportOut)
    ) {
        return true;
    }
    let types = interns.map(|i| &i.types);
    body.as_fn().is_some_and(|fn_body| {
        fn_body.blocks.iter().any(|block| {
            matches!(
                &block.terminator,
                Terminator::Call(call)
                    if crate::link::emit::host_call_may_expose_box_sym(types, call)
            )
        })
    })
}
