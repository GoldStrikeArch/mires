//! Shared value-peeling, alias, and JS/React descriptor helpers for callback & private-cache audits.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp, MemberRoot, ReturnKind};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, CastKind, ConstTree, DropGlue, TypeId};
use crate::jir::types::{PointerForm, RepresentationCandidate, TypeKind, TypeTable};
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::common::*;

/// Returns `true` iff `ty` is a callable `HostBox` payload (`Closure`, `FnPtr`, or `Box<dyn Fn*>` /
/// `FatDyn` trait object wrapper). Never matches plain data structs/collections like `Vec<T>`.
pub(in super::super) fn is_callable_box_payload(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.js.pointer_form() == Some(PointerForm::FatDyn) {
            return true;
        }
        match &desc.kind {
            TypeKind::Closure { .. } | TypeKind::FnPtr { .. } | TypeKind::Dynamic { .. } => {
                return true;
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = *pointee;
            }
            TypeKind::Adt { args, .. } => {
                if desc.candidate() == RepresentationCandidate::Box {
                    if let Some(&inner) = args.first() {
                        if inner != cur {
                            cur = inner;
                            continue;
                        }
                    }
                }
                if let Some(tf) = desc.js.transparent {
                    cur = tf.ty;
                    continue;
                }
                let fields_slice = desc.aggregate_fields();
                // `alloc::boxed::Box<dyn Fn(...)>` / `Unique<dyn ...>` has 1 non-ZST pointer field.
                let non_zst: Vec<TypeId> = fields_slice
                    .iter()
                    .map(|f| f.ty)
                    .filter(|&ft| !table.is_zst(ft))
                    .collect();
                if non_zst.len() == 1 && non_zst[0] != cur {
                    cur = non_zst[0];
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn is_js_callback_wrapper(intrinsic: HostIntrinsic) -> bool {
    matches!(
        intrinsic,
        HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackDisposable
    )
}

pub(in super::super) fn static_str_of(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<String> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Const(ConstTree::Str(id)) => return interns.str(*id).map(str::to_owned),
            OpKind::Const(ConstTree::Reference(inner)) => {
                if let ConstTree::Str(id) = inner.as_ref() {
                    return interns.str(*id).map(str::to_owned);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `key` is a React DOM event handler prop name (`onClick`, `onChange`,
/// `onClickCapture`, etc.: `"on"` followed by an ASCII uppercase letter).
pub(in super::super) fn is_dom_event_prop_key(key: &str) -> bool {
    key.starts_with("on") && key.as_bytes().get(2).is_some_and(u8::is_ascii_uppercase)
}

/// Peels trivial copies, moves, casts, single-field wrappers (`JsString`, `JsValue`), and
/// pass-through host intrinsics to recover a compile-time string literal (e.g. an intrinsic
/// HTML/SVG element tag like `"button"` or a DOM event prop key like `"onClick"`).
pub(in super::super) fn static_tag_str_of(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<String> {
    let types = &interns.types;
    for _ in 0..16 {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Const(ConstTree::Str(id)) => return interns.str(*id).map(str::to_owned),
            OpKind::Const(ConstTree::Reference(inner)) => {
                if let ConstTree::Str(id) = inner.as_ref() {
                    return interns.str(*id).map(str::to_owned);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) | OpKind::Cast { v: src, .. } => v = *src,
            OpKind::Aggregate { fields, .. } => {
                let (fi, _) = single_non_zst_field(types, func.values[v].ty)?;
                v = *fields.get(fi as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. }
                if args.len() == 1
                    && matches!(
                        call_host_intrinsic(op, interns),
                        Some(
                            HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                                | HostIntrinsic::OpaqueToJs
                                | HostIntrinsic::OpaqueFromJs
                        )
                    ) =>
            {
                v = args[0];
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff every occurrence of `val` in an `ObjLit` argument list is a property value
/// whose static string key is a React DOM event handler prop (`onClick`, `onChange`, etc.).
pub(in super::super) fn objlit_stores_val_only_in_dom_event_props(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    args: &[ValueId],
    val: ValueId,
) -> bool {
    if !args.len().is_multiple_of(2) {
        return false;
    }
    let mut saw_val = false;
    for pair in args.as_chunks::<2>().0 {
        if pair[0] == val {
            return false;
        }
        if pair[1] == val {
            saw_val = true;
            if !static_tag_str_of(func, interns, defs, pair[0])
                .is_some_and(|k| is_dom_event_prop_key(&k))
            {
                return false;
            }
        }
    }
    saw_val
}

/// Returns `true` iff `op` constructs a React 19 direct element literal for an **intrinsic DOM
/// tag** (`{ $$typeof: ..., type: "<tag>", key: ..., ref: ..., props: val }`) and `val` appears
/// ONLY in the `"props"` value slot.
pub(in super::super) fn is_intrinsic_react_element_objlit(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    if !is_direct_react_element_objlit(op, func, interns, defs, val) {
        return false;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    for pair in args.as_chunks::<2>().0 {
        if static_str_of(func, interns, defs, pair[0]).as_deref() == Some("type") {
            return static_tag_str_of(func, interns, defs, pair[1]).is_some();
        }
    }
    false
}

/// Returns `true` iff `op` constructs a React 19 direct element literal
/// (`{ $$typeof: ..., type: ..., key: ..., ref: ..., props: val }`) via `HostIntrinsic::ObjLit`
/// and `val` appears ONLY in the `"props"` value slot.
pub(in super::super) fn is_direct_react_element_objlit(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::ObjLit) {
        return false;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if args.len() != 10 {
        return false;
    }
    let mut has_typeof = false;
    let mut has_type = false;
    let mut has_key = false;
    let mut has_ref = false;
    let mut has_props = false;
    let mut val_in_props = false;
    for pair in args.as_chunks::<2>().0 {
        let Some(k) = static_str_of(func, interns, defs, pair[0]) else {
            return false;
        };
        if pair[0] == val {
            return false;
        }
        match k.as_str() {
            "$$typeof" => {
                has_typeof = true;
                if pair[1] == val {
                    return false;
                }
            }
            "type" => {
                has_type = true;
                if pair[1] == val {
                    return false;
                }
            }
            "key" => {
                has_key = true;
                if pair[1] == val {
                    return false;
                }
            }
            "ref" => {
                has_ref = true;
                if pair[1] == val {
                    return false;
                }
            }
            "props" => {
                has_props = true;
                if pair[1] == val {
                    val_in_props = true;
                }
            }
            _ => return false,
        }
    }
    has_typeof && has_type && has_key && has_ref && has_props && val_in_props
}

pub(super) fn is_new_js_global_call(op: &Op, interns: &Interns, ctor: &str) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::New {
            root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
            return_kind: ReturnKind::Plain,
            variadic: false,
        } if desc.name == ctor
    )
}

pub(in super::super) fn is_new_js_map_call(op: &Op, interns: &Interns) -> bool {
    is_new_js_global_call(op, interns, "Map")
}

pub(in super::super) fn js_arg_method_name(op: &Op, interns: &Interns) -> Option<String> {
    let desc = decode_extern_desc(op, interns)?;
    match desc.op {
        JsOp::Method {
            root: MemberRoot::Argument,
            variadic: false,
            ..
        } => Some(desc.name),
        _ => None,
    }
}

pub(in super::super) fn is_js_arg_prop_get(op: &Op, interns: &Interns, prop: &str) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Get {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
        } if desc.name == prop
    )
}

/// If `v` is a non-entry block parameter fed by a single unique incoming argument across all
/// predecessor edges (e.g., normal return edge of `RTerm::Invoke`), returns that argument.
pub(in super::super) fn unique_block_param_arg(func: &Func, v: ValueId) -> Option<ValueId> {
    for (bbi, bblk) in func.blocks.iter_enumerated() {
        if let Some(pos) = bblk.params.iter().position(|&p| p == v) {
            if bbi == RBlockId(0) {
                return None;
            }
            let mut unique: Option<ValueId> = None;
            let mut multi = false;
            for pblk in &func.blocks {
                pblk.term.for_each_target(|t| {
                    if t.block == bbi {
                        if let Some(&arg) = t.args.get(pos) {
                            if unique.is_some_and(|u| u != arg) {
                                multi = true;
                            } else {
                                unique = Some(arg);
                            }
                        }
                    }
                });
            }
            return (!multi).then_some(unique).flatten();
        }
    }
    None
}

pub(in super::super) fn is_fresh_detached_array_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..12 {
        let Some((bi, oi)) = defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((f, _)) = single_non_zst_field(&interns.types, func.values[v].ty) else {
                    return false;
                };
                let Some(&inner) = fields.get(f as usize) else {
                    return false;
                };
                v = inner;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if single_non_zst_field(&interns.types, func.values[*base].ty)
                    .is_some_and(|(f, _)| f == *field)
                {
                    v = *base;
                } else {
                    return false;
                }
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ArrLit) => return true,
                _ if is_new_js_global_call(op, interns, "Array") => return true,
                _ if js_arg_method_name(op, interns).as_deref() == Some("fill")
                    && !args.is_empty() =>
                {
                    v = args[0];
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CacheInitPropKind {
    Scalar,
    Arr,
    NullableMap,
}

pub(super) fn is_pure_cache_init_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<CacheInitPropKind> {
    for _ in 0..12 {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Const(ConstTree::Scalar { .. } | ConstTree::Unit) => {
                return Some(CacheInitPropKind::Scalar);
            }
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(&interns.types, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ArrLit) if args.is_empty() => {
                    return Some(CacheInitPropKind::Arr);
                }
                Some(HostIntrinsic::Null | HostIntrinsic::Undefined) => {
                    return Some(CacheInitPropKind::NullableMap);
                }
                _ if is_new_js_map_call(op, interns) => {
                    return Some(CacheInitPropKind::NullableMap);
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

pub(in super::super) fn unique_cell_store_val(func: &Func, cell: CellId) -> Option<ValueId> {
    let mut found: Option<ValueId> = None;
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(*v);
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
                } if *c == cell => return None,
                _ => {}
            }
        }
    }
    found
}

pub(super) fn is_purely_returned_in_fn(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    let types = &interns.types;
    let mut visited: BTreeSet<ValueId> = BTreeSet::from([root]);
    let mut work: Vec<ValueId> = vec![root];
    let mut saw_return = false;
    while let Some(v) = work.pop() {
        if visited.len() > 32 {
            return false;
        }
        if du.term_uses[v] {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == v => {
                        saw_return = true;
                    }
                    RTerm::Throw(Some(rv)) if *rv == v => return false,
                    RTerm::Switch { scrut, .. } if *scrut == v => return false,
                    _ => {}
                }
                let mut ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                if visited.insert(param) {
                                    work.push(param);
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                    {
                        if visited.insert(res) {
                            work.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if visited.insert(res) {
                            work.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.as_slice() == [v] =>
                {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return false,
            }
        }
    }
    saw_return
}

/// Peels trivial single-field wrapper ops (`Copy`, `Move`, single-non-ZST `Aggregate`/`Field`,
/// `Erase`, `Read`, unique block param) backwards until an `ObjLit` is reached, returning its value.
fn peel_to_objlit_val(
    cf: &Func,
    ci: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut obj_v: ValueId,
) -> Option<ValueId> {
    for _ in 0..12 {
        let Some((obi, ooi)) = defs[obj_v] else {
            obj_v = unique_block_param_arg(cf, obj_v)?;
            continue;
        };
        let oop = cf.blocks[obi].op(ooi)?;
        match &oop.kind {
            OpKind::Copy(s) | OpKind::Move(s) => obj_v = *s,
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let (f, _) = single_non_zst_field(&ci.types, cf.values[*base].ty)?;
                if f != *field {
                    return None;
                }
                obj_v = *base;
            }
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(&ci.types, cf.values[obj_v].ty)?;
                obj_v = *fields.get(f as usize)?;
            }
            OpKind::Call { args: oargs, .. }
                if matches!(
                    call_host_intrinsic(oop, ci),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && oargs.len() == 1 =>
            {
                obj_v = oargs[0];
            }
            OpKind::Call { .. } if call_host_intrinsic(oop, ci) == Some(HostIntrinsic::ObjLit) => {
                return Some(obj_v);
            }
            _ => return None,
        }
    }
    Some(obj_v)
}

pub(super) fn collect_cache_obj_prop_schema(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
    allow_ctor_hop: bool,
) -> Option<BTreeMap<String, CacheInitPropKind>> {
    let types = &interns.types;
    for _ in 0..12 {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        if let Some(prev) = step_backward_trivial_with_cells(func, interns, op, v) {
            v = prev?;
            continue;
        }
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return None;
        };
        match call_host_intrinsic(op, interns) {
            Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                v = args[0];
            }
            Some(HostIntrinsic::ObjLit) if args.len().is_multiple_of(2) && !args.is_empty() => {
                let mut schema = BTreeMap::new();
                for pair in args.as_chunks::<2>().0 {
                    let key = static_str_of(func, interns, defs, pair[0])?;
                    let kind = is_pure_cache_init_val(func, interns, defs, pair[1])?;
                    schema.insert(key, kind);
                }
                return Some(schema);
            }
            None if allow_ctor_hop
                && matches!(semantic, CallSemantic::Ordinary)
                && args.is_empty() =>
            {
                let RCallee::Direct { link_name, .. } = callee else {
                    return None;
                };
                let cname = JsName::new(interns.str(*link_name)?.to_owned());
                let (Some(Ok(cf)), Some(ci)) = (
                    funcs.get(&cname),
                    table.get(&cname).and_then(|it| it.jir.interns()),
                ) else {
                    return None;
                };
                let cdu = build_defs_and_uses(cf);
                let mut ctor_schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
                for blk in &cf.blocks {
                    match &blk.term {
                        RTerm::Return(Some(rv)) => {
                            let s = collect_cache_obj_prop_schema(
                                table, funcs, cf, ci, &cdu.defs, *rv, false,
                            )?;
                            // Verify the fresh `ObjLit` inside the 0-arg constructor does not
                            // escape anywhere inside `cf` before being returned.
                            let obj_v = peel_to_objlit_val(cf, ci, &cdu.defs, *rv)?;
                            if !is_purely_returned_in_fn(cf, ci, &cdu, obj_v) {
                                return None;
                            }
                            if let Some(prev) = &ctor_schema {
                                if prev != &s {
                                    return None;
                                }
                            } else {
                                ctor_schema = Some(s);
                            }
                        }
                        RTerm::Return(None) => return None,
                        _ => {}
                    }
                }
                return ctor_schema;
            }
            _ => return None,
        }
        let _ = types;
    }
    None
}

pub(in super::super) fn unwrap_trivial_value(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
    stop_when: impl Fn(ValueId) -> bool,
) -> ValueId {
    let types = &interns.types;
    for _ in 0..12 {
        if stop_when(v) {
            return v;
        }
        let Some((bi, oi)) = defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            break;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                if let Some((f, _)) = single_non_zst_field(types, func.values[v].ty) {
                    if let Some(&inner) = fields.get(f as usize) {
                        v = inner;
                        continue;
                    }
                }
                break;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if single_non_zst_field(types, func.values[*base].ty)
                    .is_some_and(|(f, _)| f == *field)
                {
                    v = *base;
                    continue;
                }
                break;
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                v = args[0];
            }
            _ => break,
        }
    }
    v
}

/// Steps one trivial backward alias op (including `CellLoad` and single-field `BorrowView`/`RawView`
/// on cells/values). Returns `None` if `op` is not a recognized trivial wrapper op; returns
/// `Some(None)` if the op matched a trivial wrapper family but failed a precondition (e.g. non-unique
/// cell store or mismatched field); returns `Some(Some(prev))` on success.
pub(super) fn step_backward_trivial_with_cells(
    func: &Func,
    interns: &Interns,
    op: &Op,
    v: ValueId,
) -> Option<Option<ValueId>> {
    let types = &interns.types;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => Some(Some(*s)),
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
            v: s,
            ..
        } => Some(Some(*s)),
        OpKind::CellLoad(c) => Some(unique_cell_store_val(func, *c)),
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
            Some(unique_cell_store_val(func, *c))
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
        } if is_single_field_proj_path(types, func.values[*s].ty, path) => Some(Some(*s)),
        OpKind::Aggregate { fields, .. } => {
            let Some((f, _)) = single_non_zst_field(types, func.values[v].ty) else {
                return Some(None);
            };
            Some(fields.get(f as usize).copied())
        }
        OpKind::Field {
            base,
            variant: None,
            field,
        } => {
            let Some((f, _)) = single_non_zst_field(types, func.values[*base].ty) else {
                return Some(None);
            };
            Some((f == *field).then_some(*base))
        }
        _ => None,
    }
}

/// Returns `op.result` iff `op` forwards `v` through a trivial value-preserving alias (`Copy`,
/// `Move`, `Deref`, pointer `Cast`, single-field `BorrowView`/`RawView`/`Aggregate`/`Field`,
/// `Erase`, `Read`).
pub(super) fn forward_trivial_alias_result(
    func: &Func,
    interns: &Interns,
    op: &Op,
    v: ValueId,
) -> Option<ValueId> {
    let types = &interns.types;
    let res = op.result?;
    let inherits = match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => *s == v,
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
            v: s,
            ..
        } => *s == v,
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => *s == v && is_single_field_proj_path(types, func.values[*s].ty, path),
        OpKind::Aggregate { fields, .. } => single_non_zst_field(types, func.values[res].ty)
            .and_then(|(f, _)| fields.get(f as usize))
            .is_some_and(|&fv| fv == v),
        OpKind::Field {
            base,
            variant: None,
            field,
        } => {
            *base == v
                && single_non_zst_field(types, func.values[*base].ty)
                    .is_some_and(|(f, _)| f == *field)
        }
        OpKind::Call { args, .. } => {
            matches!(
                call_host_intrinsic(op, interns),
                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
            ) && args.as_slice() == [v]
        }
        _ => false,
    };
    inherits.then_some(res)
}

/// Visits every `CellLoad(cell)` and single-field `BorrowView`/`RawView` on `Root::Cell(cell)`
/// in `func`, calling `on_res` with each produced `ValueId`.
pub(super) fn for_each_cell_trivial_alias(
    func: &Func,
    types: &TypeTable,
    cell: CellId,
    mut on_res: impl FnMut(ValueId),
) {
    for cblk in &func.blocks {
        for cop in cblk.all_ops() {
            match &cop.kind {
                OpKind::CellLoad(c) if *c == cell => {
                    if let Some(res) = cop.result {
                        on_res(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell && is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                    if let Some(res) = cop.result {
                        on_res(res);
                    }
                }
                _ => {}
            }
        }
    }
}
