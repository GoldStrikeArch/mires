//! Interprocedural read-only GC aggregate and `VecArr` audits.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::JsOp;
use mires_marker_abi::host::HostIntrinsic;

use crate::analysis::heap::{ty_effectively_needs_drop, HeapPlan};
use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, StandardOperation,
    TypeId, UnaryOp,
};
use crate::jir::types::{TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::callbacks::{
    is_direct_react_element_objlit, unique_block_param_arg, unique_cell_store_val,
};
use super::common::*;
use super::MAX_RO_AUDIT_STATES;

pub(super) fn is_read_only_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecAsSlice
            | StandardOperation::VecIndex
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecIter
            | StandardOperation::VecClone
            | StandardOperation::SliceToVec
            | StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::StringLen
            | StandardOperation::StringCapacity
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity
            | StandardOperation::NativeStrFromStr
            | StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrLen
            | StandardOperation::StrIsCharBoundary
            | StandardOperation::StrStartsWith
            | StandardOperation::StrEndsWith
            | StandardOperation::StrFind
            | StandardOperation::StrRFind
            | StandardOperation::StrContains
            | StandardOperation::StrIndex
            | StandardOperation::StrEq
            | StandardOperation::StrCmp
            | StandardOperation::StrStripPrefix
            | StandardOperation::StrStripSuffix
            | StandardOperation::StrTrim
            | StandardOperation::StrTrimStart
            | StandardOperation::StrTrimEnd
            | StandardOperation::StrGet
            | StandardOperation::StrPartialCmp
            | StandardOperation::StrIsAscii
            | StandardOperation::SliceIsAscii
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase
            | StandardOperation::StrByteAt
            | StandardOperation::StrSliceUnchecked
            | StandardOperation::BstrEq
            | StandardOperation::BstrCmp
            | StandardOperation::BstrStartsWith
            | StandardOperation::BstrEndsWith
            | StandardOperation::BstrContains
            | StandardOperation::BstrFindChar
            | StandardOperation::BstrRfindChar
            | StandardOperation::BstrFindStr
            | StandardOperation::BstrRfindStr
            | StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty
            | StandardOperation::BTreeMapContainsKey
            | StandardOperation::BTreeMapGet
            | StandardOperation::BTreeMapIter
            | StandardOperation::BTreeMapKeys
            | StandardOperation::BTreeMapValues
            | StandardOperation::BTreeMapClone
            | StandardOperation::TypeIdEq
            | StandardOperation::TypeIdPartialEq
            | StandardOperation::TypeIdPartialNe
            | StandardOperation::FormatArgumentNewDisplay
            | StandardOperation::FormatArgumentNewLowerHex
            | StandardOperation::FormatArgumentNewUpperHex
            | StandardOperation::IntToString
            | StandardOperation::F64SpecToString
            | StandardOperation::BoolToString
            | StandardOperation::CharToString
    )
}

pub(super) fn is_only_passed_to_noop_fn(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    if du.term_uses[root] || du.uses[root].is_empty() {
        return false;
    }
    for &(bi, oi) in &du.uses[root] {
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
            ..
        } = &op.kind
        else {
            return false;
        };
        let Some(cname) = interns.str(*link_name) else {
            return false;
        };
        if !funcs
            .get(cname)
            .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
        {
            return false;
        }
    }
    true
}

pub(super) fn place_ty_of(
    func: &Func,
    types: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for step in path {
        match *step {
            Proj::Deref => cur = types.pointee(cur)?,
            Proj::Field { ty, .. } => cur = ty,
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match types.get(types.peeled(cur)).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
        }
    }
    Some(cur)
}

pub(super) fn is_effectively_noop_drop(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: Option<&HeapPlan>,
    root: Root,
    path: &[Proj],
    glue: &DropGlue,
) -> bool {
    if is_noop_drop_glue(glue, funcs, interns) {
        return true;
    }
    let Some(h) = heap else {
        return false;
    };
    let Some(pty) = place_ty_of(func, &interns.types, root, path) else {
        return false;
    };
    !ty_effectively_needs_drop(
        &interns.types,
        pty,
        h.native_string_enabled,
        h.native_vec_enabled && !h.non_rc_raw_alloc_reachable,
    )
}

pub(super) fn traces_to_fresh_objlit(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
) -> Option<ValueId> {
    let types = &interns.types;
    for _ in 0..16 {
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return None;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => v = *s,
            OpKind::CellLoad(c) => v = unique_cell_store_val(func, *c)?,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                ..
            } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                v = unique_cell_store_val(func, *c)?;
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                ..
            } if is_single_field_proj_path(types, func.values[*s].ty, path) => {
                v = *s;
            }
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(types, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ObjLit) => return Some(v),
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

/// Fail-closed forward audit proving a `HostIntrinsic::VecArr` result (which aliases `v.buf`
/// zero-copy via `__rt.nv_to_arr(v)`) flows strictly into read-only React JSX element creation
/// (`ObjLit` / `ArrLit` / `PropSet` on fresh `ObjLit` -> `jsx`/`jsxs`/`jsxDEV`/`createElement`)
/// and never escapes to any mutating JS method, arbitrary extern call, or exported boundary.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed interprocedural forward check on zero-copy VecArr JS array aliases"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "shares live program tables, du_cache, and ItemIndex with are_read_only_gc_values"
)]
pub(super) fn is_read_only_vec_arr_js(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    du_cache: &mut BTreeMap<JsName, DefsAndUses>,
    heap: Option<&HeapPlan>,
    start_fn: &JsName,
    start_val: ValueId,
) -> bool {
    const MAX_VEC_ARR_STATES: usize = 128;
    let mut stacks = CallStackPool::new();
    // `(fname, val, field_path, is_props_obj, stack)`
    let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath, bool, u32)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath, bool, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, SmallFieldPath, bool, u32)> = Vec::new();
    let seed = (
        start_fn.clone(),
        start_val,
        SmallFieldPath::empty(),
        false,
        CallStackPool::EMPTY,
    );
    visited.insert(seed.clone());
    work.push(seed);

    while let Some((fname, val, path, is_props_obj, stack)) = work.pop() {
        if visited.len() > MAX_VEC_ARR_STATES {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        let du = du_cache
            .entry(fname.clone())
            .or_insert_with(|| build_defs_and_uses(func));

        if du.term_uses[val] {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        if let Some((frame, parent_stack)) = stacks.pop(stack) {
                            if let Some(call_res) = frame.call_res {
                                let st = (
                                    frame.caller_fn.clone(),
                                    call_res,
                                    path,
                                    is_props_obj,
                                    parent_stack,
                                );
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            continue;
                        }
                        let Some(item) = table.get(&fname) else {
                            return false;
                        };
                        if !matches!(item.linkage, Linkage::Internal) {
                            return false;
                        }
                        for other_name in live {
                            let Some(other_item) = table.get(other_name) else {
                                continue;
                            };
                            if other_item.kind != ItemKind::Fn {
                                if other_item.refs.contains(&fname) {
                                    return false;
                                }
                                continue;
                            }
                            let (Some(Ok(other_fn)), Some(other_interns)) =
                                (funcs.get(other_name), other_item.jir.interns())
                            else {
                                if other_item.refs.contains(&fname) {
                                    return false;
                                }
                                continue;
                            };
                            for ob in &other_fn.blocks {
                                for oop in ob.all_ops() {
                                    if let OpKind::Const(ConstTree::Global {
                                        target: GlobalReference::Function(f),
                                        ..
                                    }) = &oop.kind
                                    {
                                        if other_interns.str(f.link_name) == Some(fname.as_str()) {
                                            return false;
                                        }
                                    }
                                    if let OpKind::Call {
                                        callee: RCallee::Direct { link_name, .. },
                                        semantic,
                                        ..
                                    } = &oop.kind
                                    {
                                        if other_interns.str(*link_name) == Some(fname.as_str()) {
                                            if !matches!(semantic, CallSemantic::Ordinary) {
                                                return false;
                                            }
                                            if let Some(call_res) = oop.result {
                                                let st = (
                                                    other_name.clone(),
                                                    call_res,
                                                    path,
                                                    is_props_obj,
                                                    CallStackPool::EMPTY,
                                                );
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return false,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                let st = (fname.clone(), param, path, is_props_obj, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return false;
                }
            }
        }

        let uses_copy: Vec<(RBlockId, usize)> = du.uses[val].clone();
        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_props_obj, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, path, is_props_obj, stack)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                OpKind::CellStore { cell: c, v: cv } if *c == *cell => {
                                    if *cv != val {
                                        return false;
                                    }
                                }
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    let st = (fname.clone(), res, path, is_props_obj, stack);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: false,
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: false,
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    match step_field_path_proj(types, func.cells[*c].ty, proj, path)
                                    {
                                        ProjStepResult::Matched(next_path) => {
                                            let st = (
                                                fname.clone(),
                                                res,
                                                next_path,
                                                is_props_obj,
                                                stack,
                                            );
                                            if visited.insert(st.clone()) {
                                                work.push(st);
                                            }
                                        }
                                        ProjStepResult::SiblingField => {}
                                        ProjStepResult::SubFieldOfTarget
                                        | ProjStepResult::Unsupported => return false,
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    path: drop_path,
                                    glue,
                                } if *c == *cell
                                    && !is_effectively_noop_drop(
                                        func,
                                        interns,
                                        funcs,
                                        heap,
                                        Root::Cell(*c),
                                        drop_path,
                                        glue,
                                    ) =>
                                {
                                    return false;
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                } if *c == *cell => return false,
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if let Some((f, _)) = single_non_zst_field(types, res_ty) {
                        if fields.get(f as usize) == Some(&val) {
                            let st = (fname.clone(), res, path, is_props_obj, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == val {
                                let Some(next_path) = path.push(fi as u32) else {
                                    return false;
                                };
                                let st = (fname.clone(), res, next_path, is_props_obj, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        }
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            let st = (fname.clone(), res, path, is_props_obj, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else if let Some((popped, expected)) = path.pop() {
                        if expected == *field {
                            let st = (fname.clone(), res, popped, is_props_obj, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: false,
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                        ProjStepResult::Matched(next_path) => {
                            let st = (fname.clone(), res, next_path, is_props_obj, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                        ProjStepResult::SiblingField => {}
                        ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => {
                            return false
                        }
                    }
                }
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_props_obj, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    to,
                    ..
                } if *s == val && !is_mut_ref_or_mut_ptr(types, *to) => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_props_obj, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Drop {
                    root,
                    path: drop_path,
                    glue,
                } => {
                    if !is_effectively_noop_drop(func, interns, funcs, heap, *root, drop_path, glue)
                    {
                        return false;
                    }
                }
                OpKind::Discriminant(_) if path.is_empty() => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if path.is_empty() && args.as_slice() == [val] =>
                            {
                                let Some(res) = op.result else { return false };
                                let st = (fname.clone(), res, path, is_props_obj, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            HostIntrinsic::ObjLit if path.is_empty() => {
                                if is_direct_react_element_objlit(op, func, interns, &du.defs, val)
                                {
                                    continue;
                                }
                                let Some(res) = op.result else { return false };
                                let st = (fname.clone(), res, SmallFieldPath::empty(), true, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            HostIntrinsic::ArrLit if path.is_empty() => {
                                let Some(res) = op.result else { return false };
                                let st = (fname.clone(), res, SmallFieldPath::empty(), true, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            HostIntrinsic::PropSet if path.is_empty() && args.len() == 3 => {
                                if is_props_obj && args[0] == val && args[2] != val {
                                    // Setting another property on our fresh JSX props object.
                                } else if args[2] == val && args[0] != val {
                                    let Some(obj_root) =
                                        traces_to_fresh_objlit(func, interns, du, args[0])
                                    else {
                                        return false;
                                    };
                                    let st = (
                                        fname.clone(),
                                        obj_root,
                                        SmallFieldPath::empty(),
                                        true,
                                        stack,
                                    );
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                } else {
                                    return false;
                                }
                            }
                            HostIntrinsic::BoxRef
                                if args.len() == 2 && args[1] == val && args[0] != val =>
                            {
                                let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                else {
                                    return false;
                                };
                                let Some(Ok(cf)) = funcs.get(&clos_fn) else {
                                    return false;
                                };
                                let Some(&p0) = cf.params().first() else {
                                    return false;
                                };
                                let Some(next_stack) = stacks.push(
                                    stack,
                                    CallFrame {
                                        caller_fn: fname.clone(),
                                        call_bi: bi,
                                        call_oi: oi,
                                        call_res: op.result,
                                    },
                                ) else {
                                    return false;
                                };
                                let st = (clos_fn, p0, path, is_props_obj, next_stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            _ => return false,
                        }
                        continue;
                    }
                    if path.is_empty() && is_jsx_element_creation_call(op, interns) {
                        // React JSX elements treat `props` and `children` arrays as read-only.
                        continue;
                    }
                    if !matches!(semantic, CallSemantic::Ordinary) {
                        return false;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(callee_s) = interns.str(*link_name) else {
                        return false;
                    };
                    let callee_name = JsName::new(callee_s.to_owned());
                    let Some(Ok(callee_fn)) = funcs.get(&callee_name) else {
                        return false;
                    };
                    if is_empty_noop_fn(callee_fn) {
                        continue;
                    }
                    let Some(next_stack) = stacks.push(
                        stack,
                        CallFrame {
                            caller_fn: fname.clone(),
                            call_bi: bi,
                            call_oi: oi,
                            call_res: op.result,
                        },
                    ) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = callee_fn.params().get(pos) else {
                                return false;
                            };
                            let st = (callee_name.clone(), param, path, is_props_obj, next_stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Fail-closed interprocedural read-only & no-observable-drop audit proving a deeply-`Freeze` GC
/// aggregate/collection `out_val` (e.g., `Vec<Item>`) returned from a custom-hook memo site is
/// never mutably borrowed, never mutated, never dropped with observable glue, and never escapes
/// to an unanalyzed or exported boundary — making zero-copy `RawToJs`/`RawFromJs` caching sound.
#[expect(
    clippy::too_many_arguments,
    reason = "interprocedural read-only GC audit threads program tables, purity set, and HeapPlan"
)]
pub(super) fn is_read_only_gc_result(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    render_pure: &BTreeSet<JsName>,
    heap: Option<&HeapPlan>,
    hook_name: &JsName,
    out_val: ValueId,
) -> bool {
    let empty_ignored = BTreeSet::new();
    are_read_only_gc_values(
        table,
        funcs,
        live,
        items,
        render_pure,
        heap,
        &[(hook_name.clone(), out_val, false)],
        &empty_ignored,
    )
}

/// Whether `Transmute` converts between raw pointer / transparent raw-pointer newtypes
/// (`*mut T`, `*const T`, `NonNull<T>`, `Unique<T>`) with the exact same pointee type `T`.
/// Returns `Some(to_is_mut)` so callers can drop `is_shared_ref` when producing `*mut T`.
pub(super) fn same_pointee_raw_ptr_transmute(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<bool> {
    let from_p = types.peeled(from);
    let to_p = types.peeled(to);
    match (
        types.get(from_p).map(|d| &d.kind),
        types.get(to_p).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::RawPointer { pointee: p1, .. }),
            Some(TypeKind::RawPointer {
                pointee: p2,
                mutable: m2,
            }),
        ) if p1 == p2 => Some(*m2),
        _ => None,
    }
}

/// Audits a local mutable borrow/raw-view (`res: &mut Vec<T>` / `*mut Vec<T>`) created from a
/// tracked read-only container value (e.g., `ManuallyDrop::new(vec)` inside `Vec::into_iter`),
/// verifying EVERY use of `res` is strictly read-only (`VecLen`/`VecCapacity`/`VecIsEmpty`/
/// `NativeVecAsMutPtr`/`NativeVecAsPtr`/`NativeVecAsSlice`/`VecAsSlice`/`NativeStrAsStr`/
/// `StringAsStr`/noop call) and returning every extracted buffer pointer/slice `(val, is_shared)`
/// so the caller audits all downstream pointer/element reads and rejects any mutation.
pub(super) fn audit_local_mut_container_borrow(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    seed: ValueId,
) -> Option<Vec<(ValueId, bool)>> {
    let mut visited = BTreeSet::from([seed]);
    let mut work = vec![seed];
    let mut derived: Vec<(ValueId, bool)> = Vec::new();
    let mut saw_std_read_op = false;
    while let Some(v) = work.pop() {
        if visited.len() > 32 || du.term_uses[v] {
            return None;
        }
        for &(bi, oi) in &du.uses[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let r = op.result?;
                    if visited.insert(r) {
                        work.push(r);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == v => {
                    let r = op.result?;
                    if visited.insert(r) {
                        work.push(r);
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns) => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => match semantic {
                    CallSemantic::Standard(
                        StandardOperation::VecLen
                        | StandardOperation::VecCapacity
                        | StandardOperation::VecIsEmpty
                        | StandardOperation::NativeVecCapacity
                        | StandardOperation::StringLen
                        | StandardOperation::StringCapacity
                        | StandardOperation::NativeStrLen
                        | StandardOperation::NativeStrCapacity,
                    ) if args.as_slice() == [v] => {
                        saw_std_read_op = true;
                    }
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsMutPtr | StandardOperation::NativeVecAsPtr,
                    ) if args.as_slice() == [v] => {
                        let r = op.result?;
                        saw_std_read_op = true;
                        derived.push((r, false));
                    }
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeStrAsStr
                        | StandardOperation::StringAsStr,
                    ) if args.as_slice() == [v] => {
                        let r = op.result?;
                        saw_std_read_op = true;
                        derived.push((r, true));
                    }
                    CallSemantic::Ordinary => {
                        let RCallee::Direct { link_name, .. } = callee else {
                            return None;
                        };
                        let cname = interns.str(*link_name)?;
                        let Ok(cf) = funcs.get(cname)? else {
                            return None;
                        };
                        if !is_empty_noop_fn(cf) {
                            return None;
                        }
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }
    saw_std_read_op.then_some(derived)
}

#[expect(
    clippy::too_many_lines,
    reason = "interprocedural read-only use, cell, return-to-caller, intrinsic, VecArr, and drop audit for GC memo values"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "interprocedural audit threads program tables, purity set, optional HeapPlan, seeds, and ignored rewrite sites"
)]
pub(super) fn are_read_only_gc_values(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    render_pure: &BTreeSet<JsName>,
    heap: Option<&HeapPlan>,
    seeds: &[(JsName, ValueId, bool)],
    ignored_ops: &BTreeSet<(JsName, RBlockId, usize)>,
) -> bool {
    let mut du_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    let mut stacks = CallStackPool::new();
    // State: `(fn_name, val, field_path, is_shared_ref, stack_id)`.
    // `is_shared_ref == true` means the value at `field_path` has already crossed an immutable
    // `&T` borrow of the deeply-`Freeze` root value; mutating a *wrapper* around `&T` (such as
    // `Cell<Option<Closure(&T)>>::take` in `memo_eval_probe`) cannot mutate `*(&T)`.
    let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath, bool, u32)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath, bool, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, SmallFieldPath, bool, u32)> = Vec::new();
    for (fname, val, is_shared_ref) in seeds {
        let seed = (
            fname.clone(),
            *val,
            SmallFieldPath::empty(),
            *is_shared_ref,
            CallStackPool::EMPTY,
        );
        if visited.insert(seed.clone()) {
            work.push(seed);
        }
    }

    while let Some((fname, val, path, is_shared_ref, stack)) = work.pop() {
        if visited.len() > MAX_RO_AUDIT_STATES {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        if !du_cache.contains_key(&fname) {
            du_cache.insert(fname.clone(), build_defs_and_uses(func));
        }

        let term_used = du_cache[&fname].term_uses[val];
        if term_used {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        if let Some((frame, parent_stack)) = stacks.pop(stack) {
                            if let Some(call_res) = frame.call_res {
                                let st = (
                                    frame.caller_fn.clone(),
                                    call_res,
                                    path,
                                    is_shared_ref,
                                    parent_stack,
                                );
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            continue;
                        }
                        let Some(item) = table.get(&fname) else {
                            return false;
                        };
                        if !matches!(item.linkage, Linkage::Internal) {
                            return false;
                        }
                        for other_name in live {
                            let Some(other_item) = table.get(other_name) else {
                                continue;
                            };
                            if other_item.kind != ItemKind::Fn {
                                if other_item.refs.contains(&fname) {
                                    return false;
                                }
                                continue;
                            }
                            let (Some(Ok(other_fn)), Some(other_interns)) =
                                (funcs.get(other_name), other_item.jir.interns())
                            else {
                                if other_item.refs.contains(&fname) {
                                    return false;
                                }
                                continue;
                            };
                            for ob in &other_fn.blocks {
                                for oop in ob.all_ops() {
                                    if let OpKind::Const(ConstTree::Global {
                                        target: GlobalReference::Function(f),
                                        ..
                                    }) = &oop.kind
                                    {
                                        if other_interns.str(f.link_name) == Some(fname.as_str()) {
                                            return false;
                                        }
                                    }
                                    if let OpKind::Cast {
                                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                                        from,
                                        ..
                                    } = &oop.kind
                                    {
                                        if resolve_closure_fn_name(*from, other_interns, items)
                                            .as_ref()
                                            == Some(&fname)
                                        {
                                            return false;
                                        }
                                    }
                                    if let OpKind::Call {
                                        callee,
                                        args,
                                        semantic,
                                        ..
                                    } = &oop.kind
                                    {
                                        if let Some(intr) = call_host_intrinsic(oop, other_interns)
                                        {
                                            let specs = host_closure_arg_specs(intr, args.len());
                                            for (pos, &a) in args.iter().enumerate() {
                                                if resolve_closure_fn_name(
                                                    other_fn.values[a].ty,
                                                    other_interns,
                                                    items,
                                                )
                                                .as_ref()
                                                    == Some(&fname)
                                                {
                                                    let Some(spec) =
                                                        specs.iter().find(|s| s.arg_idx == pos)
                                                    else {
                                                        return false;
                                                    };
                                                    match spec.ret_mode {
                                                        HostClosureReturn::EscapesToJs => {
                                                            return false;
                                                        }
                                                        HostClosureReturn::ToCallResult => {
                                                            if let Some(call_res) = oop.result {
                                                                let st = (
                                                                    other_name.clone(),
                                                                    call_res,
                                                                    path,
                                                                    is_shared_ref,
                                                                    CallStackPool::EMPTY,
                                                                );
                                                                if visited.insert(st.clone()) {
                                                                    work.push(st);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        } else if !matches!(semantic, CallSemantic::Ordinary)
                                            && args.iter().any(|&a| {
                                                resolve_closure_fn_name(
                                                    other_fn.values[a].ty,
                                                    other_interns,
                                                    items,
                                                )
                                                .as_ref()
                                                    == Some(&fname)
                                            })
                                        {
                                            return false;
                                        }
                                        if let RCallee::Direct { link_name, .. } = callee {
                                            if other_interns.str(*link_name) == Some(fname.as_str())
                                            {
                                                if !matches!(semantic, CallSemantic::Ordinary) {
                                                    return false;
                                                }
                                                if let Some(call_res) = oop.result {
                                                    let st = (
                                                        other_name.clone(),
                                                        call_res,
                                                        path,
                                                        is_shared_ref,
                                                        CallStackPool::EMPTY,
                                                    );
                                                    if visited.insert(st.clone()) {
                                                        work.push(st);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return false,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                let st = (fname.clone(), param, path, is_shared_ref, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return false;
                }
            }
        }

        let uses_copy: Vec<(RBlockId, usize)> = du_cache[&fname].uses[val].clone();
        for (bi, oi) in uses_copy {
            if ignored_ops.contains(&(fname.clone(), bi, oi)) {
                continue;
            }
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::SliceView { ptr, len } => {
                    if *ptr == val {
                        if !path.is_empty() {
                            return false;
                        }
                        let Some(res) = op.result else { return false };
                        if is_mut_ref_or_mut_ptr(types, func.values[res].ty) && !is_shared_ref {
                            return false;
                        }
                        let st = (
                            fname.clone(),
                            res,
                            SmallFieldPath::empty(),
                            is_shared_ref,
                            stack,
                        );
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    } else if *len != val || !path.is_empty() {
                        return false;
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } if *v == val && (path.is_empty() || is_shared_ref) => {}
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } if *l == val && path.is_empty() => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                    ..
                } if path.is_empty() => {}
                OpKind::Intrinsic { name, args, .. } => {
                    let Some(iname) = interns.str(*name) else {
                        return false;
                    };
                    match iname {
                        "copy_nonoverlapping" | "copy"
                            if args.len() >= 3
                                && args[0] == val
                                && args[1] != val
                                && is_shared_ref
                                && path.is_empty() => {}
                        "offset" | "arith_offset"
                            if args.len() >= 2 && args[0] == val && path.is_empty() =>
                        {
                            let Some(res) = op.result else { return false };
                            let st = (fname.clone(), res, path, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                        "compare_bytes"
                        | "raw_eq"
                        | "ptr_offset_from"
                        | "ptr_offset_from_unsigned"
                            if path.is_empty() => {}
                        "assume"
                        | "assert_inhabited"
                        | "assert_zero_valid"
                        | "assert_mem_uninitialized_valid" => {}
                        "read_via_copy" if args.len() == 1 && args[0] == val && path.is_empty() => {
                            let Some(res) = op.result else { return false };
                            let res_ty = func.values[res].ty;
                            if !types.is_zst(res_ty) && !is_strict_eq_dep_ty(types, res_ty) {
                                let st =
                                    (fname.clone(), res, SmallFieldPath::empty(), false, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        }
                        _ => return false,
                    }
                }
                OpKind::StoreThrough { ptr, v }
                    if is_shared_ref && !path.is_empty() && *ptr == val && *v != val => {}
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, path, is_shared_ref, stack)) {
                        continue;
                    }
                    let wrapper_only_mut_ok = is_shared_ref && !path.is_empty();
                    let du = &du_cache[&fname];
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                // Overwriting a local stack cell replaces its binding without
                                // mutating any payload previously stored in `c`; every load,
                                // borrow, and drop of `c` is audited below.
                                OpKind::CellStore { cell: c, .. } if *c == *cell => {}
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: false,
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: false,
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if path.is_empty() {
                                        let st = (
                                            fname.clone(),
                                            res,
                                            SmallFieldPath::empty(),
                                            true,
                                            stack,
                                        );
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    } else {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_path) => {
                                                let next_shared =
                                                    is_shared_ref || next_path.is_empty();
                                                let st = (
                                                    fname.clone(),
                                                    res,
                                                    next_path,
                                                    next_shared,
                                                    stack,
                                                );
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                            ProjStepResult::SubFieldOfTarget => {
                                                let st = (
                                                    fname.clone(),
                                                    res,
                                                    SmallFieldPath::empty(),
                                                    true,
                                                    stack,
                                                );
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::Unsupported => return false,
                                        }
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: true,
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: true,
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if !path.is_empty() {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_path)
                                                if wrapper_only_mut_ok || !next_path.is_empty() =>
                                            {
                                                let st = (
                                                    fname.clone(),
                                                    res,
                                                    next_path,
                                                    is_shared_ref,
                                                    stack,
                                                );
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                            ProjStepResult::SiblingField => {}
                                            _ if is_only_passed_to_noop_fn(
                                                func, interns, funcs, du, res,
                                            ) => {}
                                            _ => return false,
                                        }
                                    } else if let Some(derived) = audit_local_mut_container_borrow(
                                        func, interns, funcs, du, res,
                                    ) {
                                        for (dv, dshared) in derived {
                                            let st = (
                                                fname.clone(),
                                                dv,
                                                SmallFieldPath::empty(),
                                                dshared,
                                                stack,
                                            );
                                            if visited.insert(st.clone()) {
                                                work.push(st);
                                            }
                                        }
                                    } else if !is_only_passed_to_noop_fn(
                                        func, interns, funcs, du, res,
                                    ) {
                                        return false;
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    path: drop_path,
                                    glue,
                                } if *c == *cell
                                    && !is_effectively_noop_drop(
                                        func,
                                        interns,
                                        funcs,
                                        heap,
                                        Root::Cell(*c),
                                        drop_path,
                                        glue,
                                    ) =>
                                {
                                    let next_path = if drop_path.is_empty() {
                                        path
                                    } else {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            drop_path,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(np) => np,
                                            ProjStepResult::SiblingField => continue,
                                            ProjStepResult::SubFieldOfTarget
                                            | ProjStepResult::Unsupported => return false,
                                        }
                                    };
                                    let DropGlue::Direct(target) = glue else {
                                        return false;
                                    };
                                    let Some(dname_s) = interns.str(target.link_name) else {
                                        return false;
                                    };
                                    let dname = JsName::new(dname_s.to_owned());
                                    let Some(Ok(df)) = funcs.get(&dname) else {
                                        return false;
                                    };
                                    let Some(&p0) = df.params().first() else {
                                        return false;
                                    };
                                    let Some(next_stack) = stacks.push(
                                        stack,
                                        CallFrame {
                                            caller_fn: fname.clone(),
                                            call_bi: bi,
                                            call_oi: oi,
                                            call_res: None,
                                        },
                                    ) else {
                                        return false;
                                    };
                                    let st = (dname, p0, next_path, is_shared_ref, next_stack);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if let Some((f, _)) = single_non_zst_field(types, res_ty) {
                        if fields.get(f as usize) == Some(&val) {
                            let st = (fname.clone(), res, path, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == val {
                                let Some(next_path) = path.push(fi as u32) else {
                                    return false;
                                };
                                let st = (fname.clone(), res, next_path, is_shared_ref, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        }
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if types.is_zst(res_ty) {
                        continue;
                    }
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field && (!path.is_empty() || !is_strict_eq_dep_ty(types, res_ty))
                        {
                            let st = (fname.clone(), res, path, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else if let Some((popped, expected)) = path.pop() {
                        if expected == *field {
                            let st = (fname.clone(), res, popped, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else if !is_strict_eq_dep_ty(types, res_ty) {
                        let st = (
                            fname.clone(),
                            res,
                            SmallFieldPath::empty(),
                            is_shared_ref,
                            stack,
                        );
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: false,
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    if path.is_empty() {
                        let st = (fname.clone(), res, SmallFieldPath::empty(), true, stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    } else {
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_path) => {
                                let next_shared = is_shared_ref || next_path.is_empty();
                                let st = (fname.clone(), res, next_path, next_shared, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            ProjStepResult::SubFieldOfTarget => {
                                let st = (fname.clone(), res, SmallFieldPath::empty(), true, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::Unsupported => return false,
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: true,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: true,
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    let du = &du_cache[&fname];
                    if !path.is_empty() {
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_path)
                                if is_shared_ref || !next_path.is_empty() =>
                            {
                                let st = (fname.clone(), res, next_path, is_shared_ref, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            ProjStepResult::SiblingField => {}
                            _ if is_only_passed_to_noop_fn(func, interns, funcs, du, res) => {}
                            _ => return false,
                        }
                    } else if let Some(derived) =
                        audit_local_mut_container_borrow(func, interns, funcs, du, res)
                    {
                        for (dv, dshared) in derived {
                            let st = (fname.clone(), dv, SmallFieldPath::empty(), dshared, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else if !is_only_passed_to_noop_fn(func, interns, funcs, du, res) {
                        return false;
                    }
                }
                OpKind::SetField {
                    base,
                    variant: None,
                    field,
                    v,
                } if *base == val
                    && *v != val
                    && path.pop().is_some_and(|(_, expected)| expected != *field) => {}
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if types.is_zst(res_ty) {
                        continue;
                    }
                    if path.is_empty() {
                        if !is_strict_eq_dep_ty(types, res_ty) {
                            let st = (
                                fname.clone(),
                                res,
                                SmallFieldPath::empty(),
                                is_shared_ref,
                                stack,
                            );
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else {
                        let st = (fname.clone(), res, path, is_shared_ref, stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    from,
                    to,
                    ..
                } if *s == val => {
                    let from_is_raw_ptr = matches!(
                        types.get(types.peeled(*from)).map(|d| &d.kind),
                        Some(TypeKind::RawPointer { .. })
                    );
                    if is_mut_ref_or_mut_ptr(types, *to)
                        && !(is_shared_ref && !path.is_empty())
                        && !from_is_raw_ptr
                    {
                        return false;
                    }
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from,
                    to,
                    ..
                } if *s == val => {
                    let Some(to_is_mut) = same_pointee_raw_ptr_transmute(types, *from, *to) else {
                        return false;
                    };
                    let Some(res) = op.result else { return false };
                    let next_shared = is_shared_ref && !to_is_mut;
                    let st = (fname.clone(), res, path, next_shared, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Drop {
                    root,
                    path: drop_path,
                    glue,
                } => {
                    if !is_effectively_noop_drop(func, interns, funcs, heap, *root, drop_path, glue)
                    {
                        let next_path = if drop_path.is_empty() {
                            path
                        } else {
                            let base_ty = match *root {
                                Root::Value(rv) => func.values[rv].ty,
                                Root::Cell(rc) => func.cells[rc].ty,
                            };
                            match step_field_path_proj(types, base_ty, drop_path, path) {
                                ProjStepResult::Matched(np) => np,
                                ProjStepResult::SiblingField => continue,
                                ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => {
                                    return false
                                }
                            }
                        };
                        let DropGlue::Direct(target) = glue else {
                            return false;
                        };
                        let Some(dname_s) = interns.str(target.link_name) else {
                            return false;
                        };
                        let dname = JsName::new(dname_s.to_owned());
                        let Some(Ok(df)) = funcs.get(&dname) else {
                            return false;
                        };
                        let Some(&p0) = df.params().first() else {
                            return false;
                        };
                        let Some(next_stack) = stacks.push(
                            stack,
                            CallFrame {
                                caller_fn: fname.clone(),
                                call_bi: bi,
                                call_oi: oi,
                                call_res: None,
                            },
                        ) else {
                            return false;
                        };
                        let st = (dname, p0, next_path, is_shared_ref, next_stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                }
                OpKind::Discriminant(_) => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::BoxRef if args.len() == 2 && args[1] == val => {
                                let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                else {
                                    return false;
                                };
                                let Some(Ok(cf)) = funcs.get(&clos_fn) else {
                                    return false;
                                };
                                let Some(&p0) = cf.params().first() else {
                                    return false;
                                };
                                let Some(next_stack) = stacks.push(
                                    stack,
                                    CallFrame {
                                        caller_fn: fname.clone(),
                                        call_bi: bi,
                                        call_oi: oi,
                                        call_res: op.result,
                                    },
                                ) else {
                                    return false;
                                };
                                let st = (clos_fn, p0, path, is_shared_ref, next_stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                                continue;
                            }
                            HostIntrinsic::VecArr
                                if path.is_empty() && args.as_slice() == [val] =>
                            {
                                let Some(res) = op.result else { return false };
                                if !is_read_only_vec_arr_js(
                                    table,
                                    funcs,
                                    live,
                                    items,
                                    &mut du_cache,
                                    heap,
                                    &fname,
                                    res,
                                ) {
                                    return false;
                                }
                                continue;
                            }
                            HostIntrinsic::PropGet
                                if path.is_empty()
                                    && args.len() == 2
                                    && args[0] == val
                                    && is_host_handle_like(types, func.values[val].ty) =>
                            {
                                if let Some(res) = op.result {
                                    if !is_strict_eq_dep_ty(types, func.values[res].ty) {
                                        let st = (
                                            fname.clone(),
                                            res,
                                            SmallFieldPath::empty(),
                                            false,
                                            stack,
                                        );
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    }
                                }
                                continue;
                            }
                            _ => return false,
                        }
                    }
                    if path.is_empty() && is_host_handle_like(types, func.values[val].ty) {
                        if let Some(desc) = decode_extern_desc(op, interns) {
                            if matches!(
                                desc.op,
                                JsOp::Get { .. } | JsOp::Index { .. } | JsOp::Has { .. }
                            ) {
                                if let Some(res) = op.result {
                                    if !is_strict_eq_dep_ty(types, func.values[res].ty) {
                                        let st = (
                                            fname.clone(),
                                            res,
                                            SmallFieldPath::empty(),
                                            false,
                                            stack,
                                        );
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        if path.is_empty()
                            && is_read_only_std_op(*std_op)
                            && !is_mut_ref_or_mut_ptr(types, func.values[val].ty)
                        {
                            continue;
                        }
                        if matches!(
                            std_op,
                            StandardOperation::VecDrop
                                | StandardOperation::StringDrop
                                | StandardOperation::BTreeMapDrop
                                | StandardOperation::BoxDrop
                        ) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                if interns
                                    .str(*link_name)
                                    .and_then(|s| funcs.get(s))
                                    .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
                                {
                                    continue;
                                }
                            }
                            if let Some(h) = heap {
                                let drop_target_ty = types
                                    .pointee(func.values[val].ty)
                                    .unwrap_or(func.values[val].ty);
                                if !ty_effectively_needs_drop(
                                    types,
                                    drop_target_ty,
                                    h.native_string_enabled,
                                    h.native_vec_enabled && !h.non_rc_raw_alloc_reachable,
                                ) {
                                    continue;
                                }
                            }
                        }
                        return false;
                    }
                    if !matches!(semantic, CallSemantic::Ordinary) {
                        return false;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(callee_s) = interns.str(*link_name) else {
                        return false;
                    };
                    let callee_name = JsName::new(callee_s.to_owned());
                    let (Some(Ok(callee_fn)), Some(callee_interns)) = (
                        funcs.get(&callee_name),
                        table.get(&callee_name).and_then(|it| it.jir.interns()),
                    ) else {
                        return false;
                    };
                    if is_empty_noop_fn(callee_fn) {
                        continue;
                    }
                    // Require `is_shared_ref` before shortcutting via `render_pure`: an owned
                    // `Vec<T>` passed by value to a render-pure callee (`fn f(mut v: Vec<T>)`)
                    // may mutate its own parameter buffer, so owned values must be audited inside
                    // the callee body.
                    if is_shared_ref
                        && path.is_empty()
                        && render_pure.contains(&callee_name)
                        && !contains_reference(&callee_interns.types, callee_fn.sig.result, 3)
                        && args.iter().enumerate().all(|(pos, &a)| {
                            a != val
                                || callee_fn.params().get(pos).is_some_and(|&p| {
                                    !contains_mut_ref_or_mut_ptr(
                                        &callee_interns.types,
                                        callee_fn.values[p].ty,
                                        3,
                                    )
                                })
                        })
                    {
                        continue;
                    }
                    let Some(next_stack) = stacks.push(
                        stack,
                        CallFrame {
                            caller_fn: fname.clone(),
                            call_bi: bi,
                            call_oi: oi,
                            call_res: op.result,
                        },
                    ) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = callee_fn.params().get(pos) else {
                                return false;
                            };
                            let st = (callee_name.clone(), param, path, is_shared_ref, next_stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    true
}
