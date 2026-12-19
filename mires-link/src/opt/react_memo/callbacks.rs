//! Pass 5.3: Whole-program verified event-only `Callback` stabilization and private cache discovery.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp, MemberRoot, ReturnKind};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    Carrier, CellId, Func, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, CastKind, ConstTree, DropGlue, TypeId};
use crate::jir::types::{AdtKind, PointerForm, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;

use super::common::*;
use super::MAX_INTERPROC_CALLBACK_STATES;

// =================================================================================================
// Pass 5.3: Whole-Program Verified Event-Only `Callback` Stabilization
// =================================================================================================

/// Returns `true` iff `ty` is a callable `HostBox` payload (`Closure`, `FnPtr`, or `Box<dyn Fn*>` /
/// `FatDyn` trait object wrapper). Never matches plain data structs/collections like `Vec<T>`.
pub(super) fn is_callable_box_payload(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.js.pointer_form == Some(PointerForm::FatDyn) {
            return true;
        }
        match &desc.kind {
            TypeKind::Closure { .. } | TypeKind::FnPtr { .. } | TypeKind::Dynamic { .. } => {
                return true;
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = *pointee;
            }
            TypeKind::Adt {
                args, kind, meta, ..
            } => {
                if meta.candidate == RepresentationCandidate::Box {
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
                let fields_slice = if !desc.js.fields.is_empty() {
                    desc.js.fields.as_slice()
                } else if let AdtKind::Struct { fields, .. } = kind {
                    fields.as_slice()
                } else {
                    &[]
                };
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

pub(super) fn static_str_of(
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

/// Returns `true` iff `op` constructs a React 19 direct element literal
/// (`{ $$typeof: ..., type: ..., key: ..., ref: ..., props: val }`) via `HostIntrinsic::ObjLit`
/// and `val` appears ONLY in the `"props"` value slot.
pub(super) fn is_direct_react_element_objlit(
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

#[derive(Default)]
pub(super) struct PrivateCacheIndex {
    pub(super) array_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    pub(super) map_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    pub(super) boxed_entry_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    pub(super) retrieved_entries: BTreeMap<(usize, u32), BTreeSet<(JsName, ValueId)>>,
    pub(super) call_site_kc_slots: BTreeMap<(JsName, RBlockId, usize), BTreeSet<usize>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum CacheObjRole {
    /// The cache object itself (possibly packed inside a Rust wrapper struct at `path`).
    Obj(SmallFieldPath),
    /// An array property `prop_id` extracted from the cache object, possibly packed at `path`.
    ArrProp(u32, SmallFieldPath),
    /// A JS `Map` property `prop_id` extracted from the cache object (or fresh `new Map()` stored
    /// into it), possibly packed at `path`.
    MapProp(u32, SmallFieldPath),
    /// A `[gen, entry]` wrapper returned by `Map.get(map, key)` on `prop_id`.
    MapBoxed(u32, SmallFieldPath),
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

pub(super) fn is_new_js_map_call(op: &Op, interns: &Interns) -> bool {
    is_new_js_global_call(op, interns, "Map")
}

pub(super) fn js_arg_method_name(op: &Op, interns: &Interns) -> Option<String> {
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

pub(super) fn is_js_arg_prop_get(op: &Op, interns: &Interns, prop: &str) -> bool {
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
pub(super) fn unique_block_param_arg(func: &Func, v: ValueId) -> Option<ValueId> {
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

pub(super) fn is_fresh_detached_array_val(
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CacheInitPropKind {
    Scalar,
    Arr,
    NullableMap,
}

pub(super) fn unique_cell_store_val(func: &Func, cell: CellId) -> Option<ValueId> {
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
            } => {
                let (f, _) = single_non_zst_field(types, func.values[*base].ty)?;
                if f != *field {
                    return None;
                }
                v = *base;
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => match call_host_intrinsic(op, interns) {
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
                                let mut obj_v = *rv;
                                for _ in 0..12 {
                                    let Some((obi, ooi)) = cdu.defs[obj_v] else {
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
                                            let (f, _) = single_non_zst_field(
                                                &ci.types,
                                                cf.values[*base].ty,
                                            )?;
                                            if f != *field {
                                                return None;
                                            }
                                            obj_v = *base;
                                        }
                                        OpKind::Aggregate { fields, .. } => {
                                            let (f, _) = single_non_zst_field(
                                                &ci.types,
                                                cf.values[obj_v].ty,
                                            )?;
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
                                        OpKind::Call { .. }
                                            if call_host_intrinsic(oop, ci)
                                                == Some(HostIntrinsic::ObjLit) =>
                                        {
                                            break;
                                        }
                                        _ => return None,
                                    }
                                }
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
            },
            _ => return None,
        }
    }
    None
}

pub(super) fn unwrap_trivial_value(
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

/// Audits a `c(N)` cache slot storing a fresh `ObjLit` container (such as a parent-owned
/// `KeyedCache`), proving fail-closed that the container, its array properties, and its `Map`
/// properties never escape `owner_fn` (or its verified direct helpers), and collecting all
/// storage sites and all retrieved entry values per `(kc_slot, prop_id)`.
#[expect(
    clippy::too_many_arguments,
    reason = "context-sensitive interprocedural escape audit over private c(N)-owned keyed cache containers"
)]
pub(super) fn analyze_private_cache_slot(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    kc_slot: usize,
    writes: &[(RBlockId, usize, ValueId)],
    reads: &[ValueId],
    index: &mut PrivateCacheIndex,
) {
    let (Some(Ok(owner_f)), Some(owner_interns)) = (
        funcs.get(owner_fn),
        table.get(owner_fn).and_then(|it| it.jir.interns()),
    ) else {
        return;
    };
    let owner_du = build_defs_and_uses(owner_f);
    let mut schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
    for &(_, _, wv) in writes {
        let Some(s) = collect_cache_obj_prop_schema(
            table,
            funcs,
            owner_f,
            owner_interns,
            &owner_du.defs,
            wv,
            true,
        ) else {
            return;
        };
        if let Some(prev) = &schema {
            if prev != &s {
                return;
            }
        } else {
            schema = Some(s);
        }
    }
    let Some(schema) = schema else {
        return;
    };
    let mut seeds: Vec<(JsName, ValueId)> = Vec::with_capacity(writes.len() + reads.len());
    for &(_, _, wv) in writes {
        seeds.push((owner_fn.clone(), wv));
    }
    for &rv in reads {
        seeds.push((owner_fn.clone(), rv));
    }
    let empty_indirect = BTreeSet::new();
    analyze_private_cache_seeds(
        table,
        funcs,
        items,
        owner_fn,
        owner_cache_aliases,
        kc_slot,
        schema,
        &seeds,
        &empty_indirect,
        index,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "context-sensitive interprocedural escape audit over private c(N)-owned keyed cache containers"
)]
pub(super) fn analyze_private_cache_seeds(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    kc_slot: usize,
    schema: BTreeMap<String, CacheInitPropKind>,
    seeds: &[(JsName, ValueId)],
    allowed_indirect_slot_sets: &BTreeSet<(JsName, RBlockId, usize)>,
    index: &mut PrivateCacheIndex,
) {
    if !schema.values().any(|k| matches!(k, CacheInitPropKind::Arr)) || seeds.is_empty() {
        return;
    }
    let prop_ids: BTreeMap<String, u32> = schema
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i as u32))
        .collect();

    let mut du_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();

    let mut stacks = CallStackPool::new();
    let mut visited: BTreeSet<(JsName, ValueId, CacheObjRole, u32)> = BTreeSet::new();
    let mut visited_roles: BTreeSet<(JsName, ValueId, CacheObjRole)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, CacheObjRole, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, CacheObjRole, u32)> = Vec::new();
    // Tracks scoped-callback `scope` parameter values (`CallbackScoped` arg 1's first JS param)
    // whose callback body has already been audited with `MapBoxed(pid)` on its first JS argument.
    let mut verified_scoped_cbs: BTreeSet<(JsName, ValueId)> = BTreeSet::new();

    let push_state = |visited: &mut BTreeSet<(JsName, ValueId, CacheObjRole, u32)>,
                      visited_roles: &mut BTreeSet<(JsName, ValueId, CacheObjRole)>,
                      work: &mut Vec<(JsName, ValueId, CacheObjRole, u32)>,
                      fname: JsName,
                      v: ValueId,
                      role: CacheObjRole,
                      stack: u32| {
        visited_roles.insert((fname.clone(), v, role));
        let st = (fname, v, role, stack);
        if visited.insert(st.clone()) {
            work.push(st);
        }
    };

    for (seed_fn, seed_v) in seeds {
        push_state(
            &mut visited,
            &mut visited_roles,
            &mut work,
            seed_fn.clone(),
            *seed_v,
            CacheObjRole::Obj(SmallFieldPath::empty()),
            CallStackPool::EMPTY,
        );
    }

    let mut local_arr_stores: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut local_map_stores: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut local_boxed_stores: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut local_retrieved: Vec<(u32, JsName, ValueId)> = Vec::new();
    let mut local_call_sites: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();
    let mut pending_map_prop_sets: Vec<(JsName, ValueId)> = Vec::new();
    let mut pending_map_cell_ptrs: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut pending_map_cell_vals: Vec<(JsName, ValueId, u32)> = Vec::new();

    let push_field_role = |role: CacheObjRole, f: u32| -> Option<CacheObjRole> {
        match role {
            CacheObjRole::Obj(p) => p.push(f).map(CacheObjRole::Obj),
            CacheObjRole::ArrProp(pid, p) => p.push(f).map(|np| CacheObjRole::ArrProp(pid, np)),
            CacheObjRole::MapProp(pid, p) => p.push(f).map(|np| CacheObjRole::MapProp(pid, np)),
            CacheObjRole::MapBoxed(pid, p) => p.push(f).map(|np| CacheObjRole::MapBoxed(pid, np)),
        }
    };

    let pop_field_role = |role: CacheObjRole, f: u32| -> Option<Option<CacheObjRole>> {
        match role {
            CacheObjRole::Obj(p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::Obj(popped)))
            }
            CacheObjRole::ArrProp(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::ArrProp(pid, popped)))
            }
            CacheObjRole::MapProp(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::MapProp(pid, popped)))
            }
            CacheObjRole::MapBoxed(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::MapBoxed(pid, popped)))
            }
            _ => None,
        }
    };

    let role_path = |role: CacheObjRole| -> Option<SmallFieldPath> {
        match role {
            CacheObjRole::Obj(p)
            | CacheObjRole::ArrProp(_, p)
            | CacheObjRole::MapProp(_, p)
            | CacheObjRole::MapBoxed(_, p) => Some(p),
        }
    };

    let with_role_path = |role: CacheObjRole, p: SmallFieldPath| -> CacheObjRole {
        match role {
            CacheObjRole::Obj(_) => CacheObjRole::Obj(p),
            CacheObjRole::ArrProp(pid, _) => CacheObjRole::ArrProp(pid, p),
            CacheObjRole::MapProp(pid, _) => CacheObjRole::MapProp(pid, p),
            CacheObjRole::MapBoxed(pid, _) => CacheObjRole::MapBoxed(pid, p),
        }
    };

    let is_direct_role = |role: CacheObjRole| -> bool {
        matches!(
            role,
            CacheObjRole::Obj(p)
                | CacheObjRole::ArrProp(_, p)
                | CacheObjRole::MapProp(_, p)
                | CacheObjRole::MapBoxed(_, p)
                if p.is_empty()
        )
    };

    while let Some((fname, val, role, stack)) = work.pop() {
        if visited.len() > MAX_INTERPROC_CALLBACK_STATES * 2 {
            return;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return;
        };
        let types = &interns.types;
        if !du_cache.contains_key(&fname) {
            du_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let du_ref = &du_cache[&fname];
        let defs_ref = &du_ref.defs;
        let uses_copy: Vec<(RBlockId, usize)> = du_ref.uses[val].clone();
        let has_term_use = du_ref.term_uses[val];
        let is_owner = fname == *owner_fn;

        match role {
            CacheObjRole::ArrProp(pid, p) if p.is_empty() => {
                local_arr_stores.push((fname.clone(), val, pid));
            }
            CacheObjRole::MapProp(pid, p) if p.is_empty() => {
                local_map_stores.push((fname.clone(), val, pid));
            }
            CacheObjRole::MapBoxed(pid, p) if p.is_empty() => {
                local_boxed_stores.push((fname.clone(), val, pid));
            }
            _ => {}
        }

        if has_term_use {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        let Some((frame, parent_stack)) = stacks.pop(stack) else {
                            return;
                        };
                        if let Some(res) = frame.call_res {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                frame.caller_fn.clone(),
                                res,
                                role,
                                parent_stack,
                            );
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return,
                    RTerm::Switch { scrut, .. } if *scrut == val => return,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    param,
                                    role,
                                    stack,
                                );
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return;
                }
            }
        }

        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return };
                    push_state(
                        &mut visited,
                        &mut visited_roles,
                        &mut work,
                        fname.clone(),
                        res,
                        role,
                        stack,
                    );
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::Subtype
                        | CastKind::PointerCoercion
                        | CastKind::Transmute,
                    v: s,
                    ..
                } if *s == val => {
                    let Some(res) = op.result else { return };
                    push_state(
                        &mut visited,
                        &mut visited_roles,
                        &mut work,
                        fname.clone(),
                        res,
                        role,
                        stack,
                    );
                }
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return };
                    push_state(
                        &mut visited,
                        &mut visited_roles,
                        &mut work,
                        fname.clone(),
                        res,
                        role,
                        stack,
                    );
                }
                OpKind::Discriminant(_) if !is_direct_role(role) => {}
                OpKind::SetDiscriminant { base, .. } if *base == val && !is_direct_role(role) => {}
                OpKind::SetField { base, v, .. }
                    if *base == val && *v != val && !is_direct_role(role) => {}
                OpKind::StoreThrough { ptr, v } => match role {
                    CacheObjRole::MapProp(pid, p) if p.is_empty() => {
                        if *ptr == val {
                            if is_pure_cache_init_val(func, interns, defs_ref, *v)
                                == Some(CacheInitPropKind::NullableMap)
                            {
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    *v,
                                    CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                                    stack,
                                );
                            } else {
                                pending_map_cell_vals.push((fname.clone(), *v, pid));
                            }
                        } else if *v == val {
                            pending_map_cell_ptrs.push((fname.clone(), *ptr, pid));
                        } else {
                            return;
                        }
                    }
                    _ if !is_direct_role(role) && *ptr == val && *v != val => {}
                    _ => return,
                },
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, role, stack)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                OpKind::CellStore { cell: c, .. } if *c == *cell => {}
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return };
                                    push_state(
                                        &mut visited,
                                        &mut visited_roles,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        role,
                                        stack,
                                    );
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return };
                                    if proj.is_empty() {
                                        push_state(
                                            &mut visited,
                                            &mut visited_roles,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            role,
                                            stack,
                                        );
                                    } else if let Some(cur_p) = role_path(role) {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            cur_p,
                                        ) {
                                            ProjStepResult::Matched(next_p) => {
                                                push_state(
                                                    &mut visited,
                                                    &mut visited_roles,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    with_role_path(role, next_p),
                                                    stack,
                                                );
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::SubFieldOfTarget
                                            | ProjStepResult::Unsupported => return,
                                        }
                                    } else {
                                        return;
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    glue,
                                    ..
                                } if *c == *cell => match glue {
                                    DropGlue::None => {}
                                    DropGlue::Direct(r) => {
                                        let Some(ds) = interns.str(r.link_name) else {
                                            return;
                                        };
                                        let dname = JsName::new(ds.to_owned());
                                        let Some(Ok(df)) = funcs.get(&dname) else {
                                            return;
                                        };
                                        if !is_empty_noop_fn(df) {
                                            let Some(&p0) = df.params().first() else {
                                                return;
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
                                                return;
                                            };
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                dname,
                                                p0,
                                                role,
                                                next_stack,
                                            );
                                        }
                                    }
                                    DropGlue::Dynamic => return,
                                },
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                } if *v == val => {
                    let Some(res) = op.result else { return };
                    if proj.is_empty() {
                        push_state(
                            &mut visited,
                            &mut visited_roles,
                            &mut work,
                            fname.clone(),
                            res,
                            role,
                            stack,
                        );
                    } else if let Some(cur_p) = role_path(role) {
                        match step_field_path_proj(types, func.values[*v].ty, proj, cur_p) {
                            ProjStepResult::Matched(next_p) => {
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    with_role_path(role, next_p),
                                    stack,
                                );
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => {
                                return
                            }
                        }
                    } else {
                        return;
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => {}
                    DropGlue::Direct(r) => {
                        let Some(ds) = interns.str(r.link_name) else {
                            return;
                        };
                        let dname = JsName::new(ds.to_owned());
                        let Some(Ok(df)) = funcs.get(&dname) else {
                            return;
                        };
                        if !is_empty_noop_fn(df) {
                            let Some(&p0) = df.params().first() else {
                                return;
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
                                return;
                            };
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                dname,
                                p0,
                                role,
                                next_stack,
                            );
                        }
                    }
                    DropGlue::Dynamic => return,
                },
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                fname.clone(),
                                res,
                                role,
                                stack,
                            );
                        }
                    } else if let Some(maybe_next) = pop_field_role(role, *field) {
                        if let Some(next_role) = maybe_next {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                fname.clone(),
                                res,
                                next_role,
                                stack,
                            );
                        }
                    } else {
                        return;
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return };
                    if let Some((f, _)) = single_non_zst_field(types, func.values[res].ty) {
                        if fields.get(f as usize) == Some(&val) {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                fname.clone(),
                                res,
                                role,
                                stack,
                            );
                        }
                    } else {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == val {
                                let Some(next_role) = push_field_role(role, fi as u32) else {
                                    return;
                                };
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    next_role,
                                    stack,
                                );
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                        match intrinsic {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] && is_direct_role(role) =>
                            {
                                let Some(res) = op.result else { return };
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    role,
                                    stack,
                                );
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull
                                if is_direct_role(role) => {}
                            HostIntrinsic::SlotSet if args.len() == 3 => match role {
                                CacheObjRole::Obj(p) if p.is_empty() && args[2] == val => {
                                    let same = (is_owner
                                        && owner_cache_aliases.contains(&args[0])
                                        && const_u32_val(func, types, defs_ref, args[1])
                                            == Some(kc_slot))
                                        || allowed_indirect_slot_sets.contains(&(
                                            fname.clone(),
                                            bi,
                                            oi,
                                        ));
                                    if !same {
                                        return;
                                    }
                                }
                                CacheObjRole::ArrProp(_, p) if p.is_empty() && args[0] == val => {}
                                CacheObjRole::MapBoxed(_, p) if p.is_empty() && args[0] == val => {
                                    if !matches!(
                                        const_u32_val(func, types, defs_ref, args[1]),
                                        Some(0 | 1)
                                    ) {
                                        return;
                                    }
                                }
                                _ => return,
                            },
                            HostIntrinsic::SlotGet if args.len() == 2 && args[0] == val => {
                                match role {
                                    CacheObjRole::ArrProp(pid, p) if p.is_empty() => {
                                        if let Some(res) = op.result {
                                            if let Some(frame) = stacks.top(stack).filter(|_| {
                                                is_purely_returned_in_fn(func, interns, du_ref, res)
                                            }) {
                                                if let Some(cres) = frame.call_res {
                                                    local_retrieved.push((
                                                        pid,
                                                        frame.caller_fn.clone(),
                                                        cres,
                                                    ));
                                                }
                                            } else {
                                                local_retrieved.push((pid, fname.clone(), res));
                                            }
                                        }
                                    }
                                    CacheObjRole::MapBoxed(pid, p) if p.is_empty() => {
                                        match const_u32_val(func, types, defs_ref, args[1]) {
                                            Some(0) => {}
                                            Some(1) => {
                                                if let Some(res) = op.result {
                                                    if let Some(frame) =
                                                        stacks.top(stack).filter(|_| {
                                                            is_purely_returned_in_fn(
                                                                func, interns, du_ref, res,
                                                            )
                                                        })
                                                    {
                                                        if let Some(cres) = frame.call_res {
                                                            local_retrieved.push((
                                                                pid,
                                                                frame.caller_fn.clone(),
                                                                cres,
                                                            ));
                                                        }
                                                    } else {
                                                        local_retrieved.push((
                                                            pid,
                                                            fname.clone(),
                                                            res,
                                                        ));
                                                    }
                                                }
                                            }
                                            _ => return,
                                        }
                                    }
                                    _ => return,
                                }
                            }
                            HostIntrinsic::PropGet if args.len() == 2 && args[0] == val => {
                                let Some(key) = static_str_of(func, interns, defs_ref, args[1])
                                else {
                                    return;
                                };
                                match role {
                                    CacheObjRole::Obj(p) if p.is_empty() => {
                                        let Some(&kind) = schema.get(&key) else {
                                            return;
                                        };
                                        let Some(&pid) = prop_ids.get(&key) else {
                                            return;
                                        };
                                        match kind {
                                            CacheInitPropKind::Scalar => {}
                                            CacheInitPropKind::Arr => {
                                                let Some(res) = op.result else { return };
                                                push_state(
                                                    &mut visited,
                                                    &mut visited_roles,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    CacheObjRole::ArrProp(
                                                        pid,
                                                        SmallFieldPath::empty(),
                                                    ),
                                                    stack,
                                                );
                                            }
                                            CacheInitPropKind::NullableMap => {
                                                let Some(res) = op.result else { return };
                                                push_state(
                                                    &mut visited,
                                                    &mut visited_roles,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    CacheObjRole::MapProp(
                                                        pid,
                                                        SmallFieldPath::empty(),
                                                    ),
                                                    stack,
                                                );
                                            }
                                        }
                                    }
                                    CacheObjRole::ArrProp(_, p)
                                        if p.is_empty() && key == "length" => {}
                                    _ => return,
                                }
                            }
                            HostIntrinsic::PropSet if args.len() == 3 => match role {
                                CacheObjRole::Obj(p) if p.is_empty() && args[0] == val => {
                                    let Some(key) = static_str_of(func, interns, defs_ref, args[1])
                                    else {
                                        return;
                                    };
                                    let Some(&kind) = schema.get(&key) else {
                                        return;
                                    };
                                    let Some(&pid) = prop_ids.get(&key) else {
                                        return;
                                    };
                                    match kind {
                                        CacheInitPropKind::Scalar => {}
                                        CacheInitPropKind::Arr => {
                                            if is_pure_cache_init_val(
                                                func, interns, defs_ref, args[2],
                                            ) != Some(CacheInitPropKind::Arr)
                                            {
                                                return;
                                            }
                                        }
                                        CacheInitPropKind::NullableMap => {
                                            if is_pure_cache_init_val(
                                                func, interns, defs_ref, args[2],
                                            ) != Some(CacheInitPropKind::NullableMap)
                                            {
                                                return;
                                            }
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                fname.clone(),
                                                args[2],
                                                CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                                                stack,
                                            );
                                        }
                                    }
                                }
                                CacheObjRole::MapProp(_, p) if p.is_empty() && args[2] == val => {
                                    // Defer verifying `args[0]` is a tracked `Obj([])` alias until
                                    // the fixpoint finishes (eliminating LIFO visit-order bias).
                                    pending_map_prop_sets.push((fname.clone(), args[0]));
                                }
                                CacheObjRole::ArrProp(_, p)
                                    if p.is_empty()
                                        && args[0] == val
                                        && static_str_of(func, interns, defs_ref, args[1])
                                            .as_deref()
                                            == Some("length") => {}
                                _ => return,
                            },
                            HostIntrinsic::BoxRef
                                if args.len() == 2 && args[1] == val && args[0] != val =>
                            {
                                let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                else {
                                    return;
                                };
                                let Some(Ok(cf)) = funcs.get(&clos_fn) else {
                                    return;
                                };
                                let Some(&p0) = cf.params().first() else {
                                    return;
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
                                    return;
                                };
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    clos_fn,
                                    p0,
                                    role,
                                    next_stack,
                                );
                            }
                            HostIntrinsic::CallbackScoped
                            | HostIntrinsic::CallbackScopedMut
                            | HostIntrinsic::CallbackScopedOnce
                                if args.len() == 2 =>
                            {
                                let Some(f_fn) = resolve_closure_fn_name(
                                    func.values[args[0]].ty,
                                    interns,
                                    items,
                                ) else {
                                    return;
                                };
                                let Some(s_fn) = resolve_closure_fn_name(
                                    func.values[args[1]].ty,
                                    interns,
                                    items,
                                ) else {
                                    return;
                                };
                                let (Some(Ok(ff)), Some(Ok(sf))) =
                                    (funcs.get(&f_fn), funcs.get(&s_fn))
                                else {
                                    return;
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
                                    return;
                                };
                                let f_a0_idx = usize::from(!types.is_zst(func.values[args[0]].ty));
                                let s_a0_idx = usize::from(!types.is_zst(func.values[args[1]].ty));
                                if args[0] == val {
                                    let Some(&fp0) = ff.params().first() else {
                                        return;
                                    };
                                    push_state(
                                        &mut visited,
                                        &mut visited_roles,
                                        &mut work,
                                        f_fn.clone(),
                                        fp0,
                                        role,
                                        next_stack,
                                    );
                                }
                                if args[1] == val {
                                    let Some(&sp0) = sf.params().first() else {
                                        return;
                                    };
                                    push_state(
                                        &mut visited,
                                        &mut visited_roles,
                                        &mut work,
                                        s_fn.clone(),
                                        sp0,
                                        role,
                                        next_stack,
                                    );
                                    if let CacheObjRole::MapProp(pid, _) = role {
                                        if let Some(&fp1) = ff.params().get(f_a0_idx) {
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                f_fn,
                                                fp1,
                                                CacheObjRole::MapBoxed(
                                                    pid,
                                                    SmallFieldPath::empty(),
                                                ),
                                                next_stack,
                                            );
                                        }
                                    }
                                    if let Some(&sp1) = sf.params().get(s_a0_idx) {
                                        verified_scoped_cbs.insert((s_fn, sp1));
                                    }
                                }
                            }
                            _ => return,
                        }
                        continue;
                    }
                    if semantic.is_host() {
                        match role {
                            CacheObjRole::ArrProp(_, p)
                                if p.is_empty()
                                    && args.as_slice() == [val]
                                    && is_js_arg_prop_get(op, interns, "length") => {}
                            CacheObjRole::MapProp(pid, p)
                                if p.is_empty() && args.first() == Some(&val) =>
                            {
                                if is_js_arg_prop_get(op, interns, "size") {
                                    continue;
                                }
                                let Some(mname) = js_arg_method_name(op, interns) else {
                                    return;
                                };
                                match mname.as_str() {
                                    "clear" | "delete" | "has" | "set" => {}
                                    "get" => {
                                        if let Some(res) = op.result {
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                fname.clone(),
                                                res,
                                                CacheObjRole::MapBoxed(
                                                    pid,
                                                    SmallFieldPath::empty(),
                                                ),
                                                stack,
                                            );
                                        }
                                    }
                                    "forEach" if args.len() == 2 => {
                                        let cb_v = unwrap_trivial_value(
                                            func,
                                            interns,
                                            defs_ref,
                                            args[1],
                                            |u| verified_scoped_cbs.contains(&(fname.clone(), u)),
                                        );
                                        if !verified_scoped_cbs.contains(&(fname.clone(), cb_v)) {
                                            return;
                                        }
                                    }
                                    _ => return,
                                }
                            }
                            _ => return,
                        }
                        continue;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        return;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let Some(Ok(cf)) = funcs.get(&cname) else {
                        return;
                    };
                    if is_empty_noop_fn(cf) {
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
                        return;
                    };
                    local_call_sites.insert((fname.clone(), bi, oi));
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = cf.params().get(pos) else {
                                return;
                            };
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                cname.clone(),
                                param,
                                role,
                                next_stack,
                            );
                        }
                    }
                    // Propagate `verified_scoped_cbs` through direct calls (e.g., `scope_slot`
                    // adapter wrapping `raw` in `JsFn(raw)` before calling `scope`).
                    for (pos, &arg) in args.iter().enumerate() {
                        let unwrapped = unwrap_trivial_value(func, interns, defs_ref, arg, |u| {
                            verified_scoped_cbs.contains(&(fname.clone(), u))
                        });
                        if verified_scoped_cbs.contains(&(fname.clone(), unwrapped)) {
                            if let Some(&param) = cf.params().get(pos) {
                                verified_scoped_cbs.insert((cname.clone(), param));
                            }
                        }
                    }
                }
                _ => return,
            }
        }
    }

    // Verify all deferred `Map` property & cell-store obligations against the complete fixpoint.
    for (f, obj_v) in pending_map_prop_sets {
        if !visited_roles.contains(&(f, obj_v, CacheObjRole::Obj(SmallFieldPath::empty()))) {
            return;
        }
    }
    for (f, ptr_v, pid) in pending_map_cell_ptrs {
        if !visited_roles.contains(&(
            f,
            ptr_v,
            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
        )) {
            return;
        }
    }
    for (f, val_v, pid) in pending_map_cell_vals {
        if !visited_roles.contains(&(
            f,
            val_v,
            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
        )) {
            return;
        }
    }

    // Slot passed fail-closed non-escape verification: install all storage sites, call sites, and
    // retrieved entry values into `index`.
    for (f, v, pid) in local_arr_stores {
        index
            .array_stores
            .entry((f, v))
            .or_default()
            .insert((kc_slot, pid));
    }
    for (f, v, pid) in local_map_stores {
        index
            .map_stores
            .entry((f, v))
            .or_default()
            .insert((kc_slot, pid));
    }
    for (f, v, pid) in local_boxed_stores {
        index
            .boxed_entry_stores
            .entry((f, v))
            .or_default()
            .insert((kc_slot, pid));
    }
    for (pid, rf, rv) in local_retrieved {
        index
            .retrieved_entries
            .entry((kc_slot, pid))
            .or_default()
            .insert((rf, rv));
    }
    for site in local_call_sites {
        index
            .call_site_kc_slots
            .entry(site)
            .or_default()
            .insert(kc_slot);
    }
}

/// Recognizes a lazy-init `KeyedCache::from_slot(cache, slot) -> KeyedCache` helper that reads
/// `cache[slot]`, lazily initializes it with a fresh `ObjLit` cache container on sentinel, and
/// returns the container without escaping `cache` or the container.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed audit of lazy-init KeyedCache::from_slot helper"
)]
pub(super) fn detect_private_cache_from_slot(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    cf: &Func,
    ci: &Interns,
) -> Option<BTreeMap<String, CacheInitPropKind>> {
    if cf.params().len() != 2 {
        return None;
    }
    let types = &ci.types;
    let du = build_defs_and_uses(cf);
    let collect_param_aliases = |seed: ValueId| -> BTreeSet<ValueId> {
        let mut set = BTreeSet::from([seed]);
        let mut q = vec![seed];
        while let Some(v) = q.pop() {
            if set.len() > 32 {
                break;
            }
            for &(bi, oi) in &du.uses[v] {
                let Some(op) = cf.blocks[bi].op(oi) else {
                    continue;
                };
                let Some(res) = op.result else { continue };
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
                    } => *s == v && is_single_field_proj_path(types, cf.values[*s].ty, path),
                    OpKind::Aggregate { fields, .. } => {
                        single_non_zst_field(types, cf.values[res].ty)
                            .and_then(|(f, _)| fields.get(f as usize))
                            .is_some_and(|&fv| fv == v)
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        *base == v
                            && single_non_zst_field(types, cf.values[*base].ty)
                                .is_some_and(|(f, _)| f == *field)
                    }
                    OpKind::Call { args, .. } => {
                        matches!(
                            call_host_intrinsic(op, ci),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) && args.as_slice() == [v]
                    }
                    _ => false,
                };
                if inherits && set.insert(res) {
                    q.push(res);
                }
            }
        }
        set
    };

    let cache_aliases = collect_param_aliases(cf.params()[0]);
    let slot_aliases = collect_param_aliases(cf.params()[1]);
    let mut schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
    let mut obj_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut obj_q: Vec<ValueId> = Vec::new();

    for &ca in &cache_aliases {
        if du.term_uses[ca] {
            return None;
        }
        for &(bi, oi) in &du.uses[ca] {
            let op = cf.blocks[bi].op(oi)?;
            if op.result.is_some_and(|r| cache_aliases.contains(&r)) {
                continue;
            }
            match &op.kind {
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, ci) {
                    Some(HostIntrinsic::SlotGet)
                        if args.len() == 2 && args[0] == ca && slot_aliases.contains(&args[1]) =>
                    {
                        let res = op.result?;
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && args[0] == ca
                            && slot_aliases.contains(&args[1])
                            && args[2] != ca =>
                    {
                        let s = collect_cache_obj_prop_schema(
                            table, funcs, cf, ci, &du.defs, args[2], true,
                        )?;
                        if !s.values().any(|k| matches!(k, CacheInitPropKind::Arr)) {
                            return None;
                        }
                        if let Some(prev) = &schema {
                            if prev != &s {
                                return None;
                            }
                        } else {
                            schema = Some(s);
                        }
                        if obj_vals.insert(args[2]) {
                            obj_q.push(args[2]);
                        }
                        // Also seed the pre-projection wrapper (e.g., `fresh: KeyedCache` whose
                        // `.0` field was passed to `SlotSet`, and which `from_slot` returns).
                        let mut back = args[2];
                        for _ in 0..12 {
                            let Some((dbi, doi)) = du.defs[back] else {
                                let Some(arg) = unique_block_param_arg(cf, back) else {
                                    break;
                                };
                                if obj_vals.insert(arg) {
                                    obj_q.push(arg);
                                }
                                back = arg;
                                continue;
                            };
                            let Some(dop) = cf.blocks[dbi].op(doi) else {
                                break;
                            };
                            let prev = match &dop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) => Some(*s),
                                OpKind::Field {
                                    base,
                                    variant: None,
                                    field,
                                } if single_non_zst_field(types, cf.values[*base].ty)
                                    .is_some_and(|(f, _)| f == *field) =>
                                {
                                    Some(*base)
                                }
                                OpKind::Aggregate { fields, .. } => {
                                    single_non_zst_field(types, cf.values[back].ty)
                                        .and_then(|(f, _)| fields.get(f as usize).copied())
                                }
                                OpKind::Call { args: cargs, .. }
                                    if matches!(
                                        call_host_intrinsic(dop, ci),
                                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                                    ) && cargs.len() == 1 =>
                                {
                                    Some(cargs[0])
                                }
                                _ => None,
                            };
                            let Some(p) = prev else { break };
                            if obj_vals.insert(p) {
                                obj_q.push(p);
                            }
                            back = p;
                        }
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }
    let schema = schema?;

    while let Some(v) = obj_q.pop() {
        if obj_vals.len() > 64 {
            return None;
        }
        if du.term_uses[v] {
            for blk in &cf.blocks {
                match &blk.term {
                    RTerm::Return(Some(_)) => {}
                    RTerm::Throw(Some(rv)) if *rv == v => return None,
                    RTerm::Switch { scrut, .. } if *scrut == v => return None,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = cf.blocks[t.block].params.get(pos) {
                                if obj_vals.insert(param) {
                                    obj_q.push(param);
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return None;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let op = cf.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let res = op.result?;
                    if obj_vals.insert(res) {
                        obj_q.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let res = op.result?;
                    if single_non_zst_field(types, cf.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                    {
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    } else {
                        return None;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let res = op.result?;
                    if single_non_zst_field(types, cf.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    } else {
                        return None;
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, ci) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [v] => {
                        let res = op.result?;
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    }
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && cache_aliases.contains(&args[0])
                            && slot_aliases.contains(&args[1])
                            && args[2] == v => {}
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    let mut saw_ret = false;
    for blk in &cf.blocks {
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if !obj_vals.contains(&rv) {
                return None;
            }
        }
    }
    saw_ret.then_some(schema)
}

/// Discovers `KeyedCache` slots belonging to `owner_fn`'s `c(N)` that are lazily initialized via
/// a nested closure or helper (e.g. `KeyedCache::from_slot(&__mires_cache, slot)` inside
/// `items.with(|list| ...)`), and indexes them into `private_caches` using the same fail-closed
/// `analyze_private_cache_seeds` audit.
#[expect(
    clippy::too_many_lines,
    reason = "bounded interprocedural discovery of nested c(N)-owned KeyedCache::from_slot sites"
)]
pub(super) fn discover_indirect_private_caches(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    direct_kc_slots: &BTreeSet<usize>,
    private_caches: &mut PrivateCacheIndex,
) {
    let mut du_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, SmallFieldPath)> = Vec::new();
    type CacheObjSchema = BTreeMap<String, CacheInitPropKind>;
    type IndirectSlotSets = BTreeMap<usize, BTreeSet<(JsName, RBlockId, usize)>>;
    let mut found: BTreeMap<usize, (CacheObjSchema, Vec<(JsName, ValueId)>)> = BTreeMap::new();
    let mut indirect_slot_sets: IndirectSlotSets = BTreeMap::new();
    let mut indirect_slot_gets: BTreeMap<usize, Vec<(JsName, ValueId)>> = BTreeMap::new();
    let mut invalid_slots: BTreeSet<usize> = BTreeSet::new();

    for &av in owner_cache_aliases {
        let st = (owner_fn.clone(), av, SmallFieldPath::empty());
        if visited.insert(st.clone()) {
            work.push(st);
        }
    }

    let push = |visited: &mut BTreeSet<(JsName, ValueId, SmallFieldPath)>,
                work: &mut Vec<(JsName, ValueId, SmallFieldPath)>,
                f: JsName,
                v: ValueId,
                p: SmallFieldPath| {
        let st = (f, v, p);
        if visited.insert(st.clone()) {
            work.push(st);
        }
    };

    while let Some((fname, val, path)) = work.pop() {
        if visited.len() > MAX_INTERPROC_CALLBACK_STATES {
            break;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let types = &interns.types;
        if !du_cache.contains_key(&fname) {
            du_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let uses_copy = du_cache[&fname].uses[val].clone();
        let has_term_use = du_cache[&fname].term_uses[val];

        if has_term_use {
            for blk in &func.blocks {
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                push(&mut visited, &mut work, fname.clone(), param, path);
                            }
                        }
                    }
                });
            }
        }

        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == val => {
                    if let Some(res) = op.result {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == val => {
                    if let Some(res) = op.result {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    }
                }
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, path)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellLoad(c) if *c == *cell => {
                                    if let Some(res) = cop.result {
                                        push(&mut visited, &mut work, fname.clone(), res, path);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { continue };
                                    if proj.is_empty() {
                                        push(&mut visited, &mut work, fname.clone(), res, path);
                                    } else if let ProjStepResult::Matched(np) =
                                        step_field_path_proj(types, func.cells[*c].ty, proj, path)
                                    {
                                        push(&mut visited, &mut work, fname.clone(), res, np);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                } if *v == val => {
                    let Some(res) = op.result else { continue };
                    if proj.is_empty() {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    } else if let ProjStepResult::Matched(np) =
                        step_field_path_proj(types, func.values[*v].ty, proj, path)
                    {
                        push(&mut visited, &mut work, fname.clone(), res, np);
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { continue };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            push(&mut visited, &mut work, fname.clone(), res, path);
                        }
                    } else if let Some((popped, exp)) = path.pop() {
                        if exp == *field {
                            push(&mut visited, &mut work, fname.clone(), res, popped);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { continue };
                    if let Some((f, _)) = single_non_zst_field(types, func.values[res].ty) {
                        if fields.get(f as usize) == Some(&val) {
                            push(&mut visited, &mut work, fname.clone(), res, path);
                        }
                    } else {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == val {
                                if let Some(np) = path.push(fi as u32) {
                                    push(&mut visited, &mut work, fname.clone(), res, np);
                                }
                            }
                        }
                    }
                }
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
                                if let Some(res) = op.result {
                                    push(&mut visited, &mut work, fname.clone(), res, path);
                                }
                            }
                            HostIntrinsic::BoxRef
                                if args.len() == 2
                                    && args[1] == val
                                    && args[0] != val
                                    && !path.is_empty() =>
                            {
                                if let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                {
                                    if let Some(Ok(cf)) = funcs.get(&clos_fn) {
                                        if let Some(&p0) = cf.params().first() {
                                            push(&mut visited, &mut work, clos_fn, p0, path);
                                        }
                                    }
                                }
                            }
                            HostIntrinsic::SlotSet
                                if path.is_empty()
                                    && fname != *owner_fn
                                    && args.len() == 3
                                    && args[0] == val
                                    && args[2] != val =>
                            {
                                let defs_ref = &du_cache[&fname].defs;
                                if let Some(kc_slot) = const_u32_val(func, types, defs_ref, args[1])
                                {
                                    if !direct_kc_slots.contains(&kc_slot) {
                                        if let Some(s) = collect_cache_obj_prop_schema(
                                            table, funcs, func, interns, defs_ref, args[2], true,
                                        ) {
                                            indirect_slot_sets
                                                .entry(kc_slot)
                                                .or_default()
                                                .insert((fname.clone(), bi, oi));
                                            match found.get_mut(&kc_slot) {
                                                Some((prev_s, seeds)) => {
                                                    if prev_s != &s {
                                                        invalid_slots.insert(kc_slot);
                                                    } else {
                                                        seeds.push((fname.clone(), args[2]));
                                                    }
                                                }
                                                None => {
                                                    found.insert(
                                                        kc_slot,
                                                        (s, vec![(fname.clone(), args[2])]),
                                                    );
                                                }
                                            }
                                        } else {
                                            invalid_slots.insert(kc_slot);
                                        }
                                    }
                                }
                            }
                            HostIntrinsic::SlotGet
                                if path.is_empty() && args.len() == 2 && args[0] == val =>
                            {
                                let defs_ref = &du_cache[&fname].defs;
                                if let (Some(kc_slot), Some(res)) =
                                    (const_u32_val(func, types, defs_ref, args[1]), op.result)
                                {
                                    if !direct_kc_slots.contains(&kc_slot) {
                                        indirect_slot_gets
                                            .entry(kc_slot)
                                            .or_default()
                                            .push((fname.clone(), res));
                                    }
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }
                    if !matches!(semantic, CallSemantic::Ordinary) {
                        continue;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        continue;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        continue;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let (Some(Ok(cf)), Some(ci)) = (
                        funcs.get(&cname),
                        table.get(&cname).and_then(|it| it.jir.interns()),
                    ) else {
                        continue;
                    };
                    if path.is_empty() && args.len() == 2 && args[0] == val {
                        let defs_ref = &du_cache[&fname].defs;
                        if let Some(kc_slot) = const_u32_val(func, types, defs_ref, args[1]) {
                            if !direct_kc_slots.contains(&kc_slot) {
                                if let (Some(res), Some(s)) = (
                                    op.result,
                                    detect_private_cache_from_slot(table, funcs, cf, ci),
                                ) {
                                    match found.get_mut(&kc_slot) {
                                        Some((prev_s, seeds)) => {
                                            if prev_s != &s {
                                                invalid_slots.insert(kc_slot);
                                            } else {
                                                seeds.push((fname.clone(), res));
                                            }
                                        }
                                        None => {
                                            found.insert(kc_slot, (s, vec![(fname.clone(), res)]));
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = cf.params().get(pos) {
                                push(&mut visited, &mut work, cname.clone(), param, path);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let empty_sets = BTreeSet::new();
    for (kc_slot, (schema, mut seeds)) in found {
        if invalid_slots.contains(&kc_slot) {
            continue;
        }
        if let Some(gets) = indirect_slot_gets.remove(&kc_slot) {
            seeds.extend(gets);
        }
        let allowed_sets = indirect_slot_sets.get(&kc_slot).unwrap_or(&empty_sets);
        analyze_private_cache_seeds(
            table,
            funcs,
            items,
            owner_fn,
            owner_cache_aliases,
            kc_slot,
            schema,
            &seeds,
            allowed_sets,
            private_caches,
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum CallbackTrack {
    /// Tracking the callback handle itself (`path.is_empty()`), or packed inside a Rust `Aggregate`
    /// (struct, props, tuple, `Option::Some`, `Closure` env) at `path`.
    Direct(SmallFieldPath),
    /// Tracking a JS array literal (`entry_arr`) storing the callback handle ONLY at constant
    /// element index `idx`.
    ArrSlot(usize),
    /// Tracking a JS event-handler `JsFn` (created by `Callback0..4 | CallbackMut | CallbackOnce |
    /// CallbackDisposable`) or a JSX props object/array wrapping it: safe once it reaches JSX
    /// element creation (`jsx`/`jsxs`/`createElement` or React 19 direct element `ObjLit`) or a
    /// verified private cache slot.
    EventJsVal,
}

pub(super) fn is_retrieved_sub_cache_slot(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    private_caches: &PrivateCacheIndex,
    fname: &JsName,
    v: ValueId,
) -> bool {
    let types = &interns.types;
    let u = unwrap_trivial_value(func, interns, defs, v, |_| false);
    let Some((bi, oi)) = defs[u] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::SlotGet) || args.len() != 2 {
        return false;
    }
    if const_u32_val(func, types, defs, args[1]).is_none() {
        return false;
    }
    // `subs = SlotGet(prev_entry, 1)` where `(fname, prev_entry)` is in `private_caches.retrieved_entries`.
    let subs_u = unwrap_trivial_value(func, interns, defs, args[0], |_| false);
    let Some((sbi, soi)) = defs[subs_u] else {
        return false;
    };
    let Some(sop) = func.blocks[sbi].op(soi) else {
        return false;
    };
    let OpKind::Call { args: sargs, .. } = &sop.kind else {
        return false;
    };
    if call_host_intrinsic(sop, interns) != Some(HostIntrinsic::SlotGet) || sargs.len() != 2 {
        return false;
    }
    if const_u32_val(func, types, defs, sargs[1]) != Some(1) {
        return false;
    }
    let prev_u = unwrap_trivial_value(func, interns, defs, sargs[0], |cand| {
        private_caches
            .retrieved_entries
            .values()
            .any(|set| set.contains(&(fname.clone(), cand)))
    });
    private_caches
        .retrieved_entries
        .values()
        .any(|set| set.contains(&(fname.clone(), prev_u)))
}

/// Recognizes an uninlined `KeyedCache::entry_inner_cache(prev_entry, sub_idx, size) -> MemoCache`
/// helper call whose `prev_entry` is a verified retrieved entry from `private_caches` and whose
/// body returns ONLY `prev_entry[1][sub_idx]` or a freshly allocated detached `new Array(size)`.
#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed interprocedural audit of KeyedCache::entry_inner_cache helper calls"
)]
pub(super) fn is_entry_inner_cache_helper_call(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    caller_f: &Func,
    caller_interns: &Interns,
    caller_defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    private_caches: &PrivateCacheIndex,
    caller_fn: &JsName,
    v: ValueId,
) -> bool {
    let u = unwrap_trivial_value(caller_f, caller_interns, caller_defs, v, |_| false);
    let Some((bi, oi)) = caller_defs[u] else {
        return false;
    };
    let Some(op) = caller_f.blocks[bi].op(oi) else {
        return false;
    };
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return false;
    };
    if args.len() != 3
        || const_u32_val(caller_f, &caller_interns.types, caller_defs, args[1]).is_none()
    {
        return false;
    }
    let prev_u = unwrap_trivial_value(caller_f, caller_interns, caller_defs, args[0], |cand| {
        private_caches
            .retrieved_entries
            .values()
            .any(|set| set.contains(&(caller_fn.clone(), cand)))
    });
    if !private_caches
        .retrieved_entries
        .values()
        .any(|set| set.contains(&(caller_fn.clone(), prev_u)))
    {
        return false;
    }
    let Some(cs) = caller_interns.str(*link_name) else {
        return false;
    };
    let cname = JsName::new(cs.to_owned());
    let (Some(Ok(cf)), Some(ci)) = (
        funcs.get(&cname),
        table.get(&cname).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    if cf.params().len() != 3 {
        return false;
    }
    let types = &ci.types;
    let du = build_defs_and_uses(cf);
    let p0 = cf.params()[0];
    let p1 = cf.params()[1];

    // Verify no side-effecting / escaping ops exist in the helper body.
    for blk in &cf.blocks {
        for cop in blk.all_ops() {
            match &cop.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. }
                | OpKind::Cast { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::Deref(_)
                | OpKind::Discriminant(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. } => {}
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call {
                    callee,
                    args: cargs,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(cop, ci) {
                        if !matches!(
                            intr,
                            HostIntrinsic::SlotGet
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::Once
                                | HostIntrinsic::Init
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::Undefined
                                | HostIntrinsic::Null
                        ) {
                            return false;
                        }
                    } else if is_new_js_global_call(cop, ci, "Array")
                        || js_arg_method_name(cop, ci).as_deref() == Some("fill")
                    {
                    } else if matches!(semantic, CallSemantic::Ordinary)
                        && cargs.iter().all(|&a| types.is_zst(cf.values[a].ty))
                    {
                        // Allow zero-arg/ZST-arg sentinel helper calls (`memo_sentinel()`).
                        if !matches!(callee, RCallee::Direct { .. }) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }

    // Collect every value that is `SlotGet(SlotGet(p0, 1), p1)`.
    let is_p0 = |val: ValueId| unwrap_trivial_value(cf, ci, &du.defs, val, |x| x == p0) == p0;
    let is_p1 = |val: ValueId| unwrap_trivial_value(cf, ci, &du.defs, val, |x| x == p1) == p1;
    let is_subs_slot = |val: ValueId| -> bool {
        let su = unwrap_trivial_value(cf, ci, &du.defs, val, |_| false);
        let Some((sbi, soi)) = du.defs[su] else {
            return false;
        };
        let Some(sop) = cf.blocks[sbi].op(soi) else {
            return false;
        };
        let OpKind::Call { args: sargs, .. } = &sop.kind else {
            return false;
        };
        call_host_intrinsic(sop, ci) == Some(HostIntrinsic::SlotGet)
            && sargs.len() == 2
            && is_p0(sargs[0])
            && const_u32_val(cf, types, &du.defs, sargs[1]) == Some(1)
    };
    let is_existing_inner = |val: ValueId| -> bool {
        let eu = unwrap_trivial_value(cf, ci, &du.defs, val, |_| false);
        let Some((ebi, eoi)) = du.defs[eu] else {
            return false;
        };
        let Some(eop) = cf.blocks[ebi].op(eoi) else {
            return false;
        };
        let OpKind::Call { args: eargs, .. } = &eop.kind else {
            return false;
        };
        call_host_intrinsic(eop, ci) == Some(HostIntrinsic::SlotGet)
            && eargs.len() == 2
            && is_subs_slot(eargs[0])
            && is_p1(eargs[1])
    };

    // Walk backwards from every `Return(Some(rv))` through trivial ops & block params, proving
    // every root is either `existing_inner` (`p0[1][p1]`) or `is_fresh_detached_array_val`.
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = Vec::new();
    let mut saw_ret = false;
    for blk in &cf.blocks {
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if visited.insert(rv) {
                work.push(rv);
            }
        }
    }
    if !saw_ret {
        return false;
    }
    while let Some(cur) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        let ucur = unwrap_trivial_value(cf, ci, &du.defs, cur, |_| false);
        if is_fresh_detached_array_val(cf, ci, &du.defs, ucur) || is_existing_inner(ucur) {
            continue;
        }
        // Check if `ucur` is a block parameter: follow all incoming edge args.
        let mut found_bp = false;
        for (bbi, bblk) in cf.blocks.iter_enumerated() {
            if let Some(pos) = bblk.params.iter().position(|&p| p == ucur) {
                found_bp = true;
                if bbi == RBlockId(0) {
                    return false;
                }
                let mut any_edge = false;
                for pblk in &cf.blocks {
                    pblk.term.for_each_target(|t| {
                        if t.block == bbi {
                            if let Some(&arg) = t.args.get(pos) {
                                any_edge = true;
                                if visited.insert(arg) {
                                    work.push(arg);
                                }
                            }
                        }
                    });
                }
                if !any_edge {
                    return false;
                }
                break;
            }
        }
        if !found_bp {
            return false;
        }
    }
    true
}

#[expect(
    clippy::too_many_lines,
    reason = "bidirectional local alias and cell provenance walk for detached MemoCache slot arrays"
)]
pub(super) fn collect_local_slot_array_aliases(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    seed: ValueId,
) -> Option<(BTreeSet<ValueId>, BTreeSet<usize>, BTreeSet<ValueId>)> {
    let types = &interns.types;
    let mut aliases: BTreeSet<ValueId> = BTreeSet::from([seed]);
    let mut visited_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut q: Vec<ValueId> = vec![seed];
    let mut param_roots: BTreeSet<usize> = BTreeSet::new();
    let mut non_param_roots: BTreeSet<ValueId> = BTreeSet::new();

    while let Some(v) = q.pop() {
        if aliases.len() > 64 {
            return None;
        }
        // Walk backwards to discover every source feeding `v`.
        if let Some((bi, oi)) = du.defs[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                    if aliases.insert(*s) {
                        q.push(*s);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } => {
                    if aliases.insert(*s) {
                        q.push(*s);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    if let Some((f, _)) = single_non_zst_field(types, func.values[v].ty) {
                        if let Some(&inner) = fields.get(f as usize) {
                            if aliases.insert(inner) {
                                q.push(inner);
                            }
                        } else {
                            return None;
                        }
                    } else {
                        non_param_roots.insert(v);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if aliases.insert(*base) {
                            q.push(*base);
                        }
                    } else {
                        non_param_roots.insert(v);
                    }
                }
                OpKind::CellLoad(c) => {
                    let sv = unique_cell_store_val(func, *c)?;
                    if aliases.insert(sv) {
                        q.push(sv);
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
                } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                    let sv = unique_cell_store_val(func, *c)?;
                    if aliases.insert(sv) {
                        q.push(sv);
                    }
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
                    if aliases.insert(*s) {
                        q.push(*s);
                    }
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.len() == 1 =>
                {
                    if aliases.insert(args[0]) {
                        q.push(args[0]);
                    }
                }
                _ => {
                    non_param_roots.insert(v);
                }
            }
        } else if let Some(pos) = func.params().iter().position(|&p| p == v) {
            param_roots.insert(pos);
        } else {
            // Non-entry block param: pull in every predecessor edge argument.
            let mut found_bp = false;
            for (bi, blk) in func.blocks.iter_enumerated() {
                if let Some(pidx) = blk.params.iter().position(|&p| p == v) {
                    found_bp = true;
                    for pred in &func.blocks {
                        pred.term.for_each_target(|t| {
                            if t.block == bi {
                                if let Some(&arg) = t.args.get(pidx) {
                                    if aliases.insert(arg) {
                                        q.push(arg);
                                    }
                                }
                            }
                        });
                    }
                }
            }
            if !found_bp {
                return None;
            }
        }

        // Walk forwards through trivial aliases and block-param edges.
        if du.term_uses[v] {
            for blk in &func.blocks {
                blk.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                if aliases.insert(param) {
                                    q.push(param);
                                }
                            }
                        }
                    }
                });
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            match &op.kind {
                OpKind::CellStore { cell, v: value } if *value == v => {
                    if !visited_cells.insert(*cell) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellLoad(c) if *c == *cell => {
                                    if let Some(res) = cop.result {
                                        if aliases.insert(res) {
                                            q.push(res);
                                        }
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
                                } if *c == *cell
                                    && is_single_field_proj_path(
                                        types,
                                        func.cells[*c].ty,
                                        path,
                                    ) =>
                                {
                                    if let Some(res) = cop.result {
                                        if aliases.insert(res) {
                                            q.push(res);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == v => {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == v => {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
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
                } if *s == v && is_single_field_proj_path(types, func.values[*s].ty, path) => {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    if let Some(res) = op.result {
                        if single_non_zst_field(types, func.values[res].ty)
                            .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                            && aliases.insert(res)
                        {
                            q.push(res);
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    if let Some(res) = op.result {
                        if single_non_zst_field(types, func.values[*base].ty)
                            .is_some_and(|(f, _)| f == *field)
                            && aliases.insert(res)
                        {
                            q.push(res);
                        }
                    }
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.as_slice() == [v] =>
                {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    Some((aliases, param_roots, non_param_roots))
}

pub(super) fn verify_entry_stored_only_in_private_cache(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func_cache: &mut BTreeMap<JsName, DefsAndUses>,
    private_caches: &PrivateCacheIndex,
    start_fn: &JsName,
    entry_val: ValueId,
) -> bool {
    let mut visited: BTreeSet<(JsName, ValueId)> = BTreeSet::from([(start_fn.clone(), entry_val)]);
    let mut work: Vec<(JsName, ValueId)> = vec![(start_fn.clone(), entry_val)];
    while let Some((fname, val)) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        if !func_cache.contains_key(&fname) {
            func_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let du = &func_cache[&fname];
        if du.term_uses[val] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == val => return false,
                    RTerm::Switch { scrut, .. } if *scrut == val => return false,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if visited.insert((fname.clone(), param)) {
                                    work.push((fname.clone(), param));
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
        let uses_copy: Vec<(RBlockId, usize)> = du.uses[val].clone();
        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    if visited.insert((fname.clone(), res)) {
                        work.push((fname.clone(), res));
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        if visited.insert((fname.clone(), res)) {
                            work.push((fname.clone(), res));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if visited.insert((fname.clone(), res)) {
                            work.push((fname.clone(), res));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return false;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] =>
                            {
                                let Some(res) = op.result else { return false };
                                if visited.insert((fname.clone(), res)) {
                                    work.push((fname.clone(), res));
                                }
                            }
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == val => {
                                let ok = private_caches
                                    .array_stores
                                    .contains_key(&(fname.clone(), args[0]))
                                    || (private_caches
                                        .boxed_entry_stores
                                        .contains_key(&(fname.clone(), args[0]))
                                        && const_u32_val(
                                            func,
                                            types,
                                            &func_cache[&fname].defs,
                                            args[1],
                                        ) == Some(1));
                                if !ok {
                                    return false;
                                }
                            }
                            HostIntrinsic::ArrLit if args.contains(&val) => {
                                let Some(res) = op.result else { return false };
                                let du_now = &func_cache[&fname];
                                if !du_now.term_uses[res]
                                    && !du_now.uses[res].is_empty()
                                    && args.len() == 2
                                    && args[1] == val
                                    && args[0] != val
                                    && du_now.uses[res].iter().all(|&(mbi, moi)| {
                                        func.blocks[mbi].op(moi).is_some_and(|mop| {
                                            let OpKind::Call { args: margs, .. } = &mop.kind else {
                                                return false;
                                            };
                                            margs.len() == 3
                                                && margs[2] == res
                                                && js_arg_method_name(mop, interns).as_deref()
                                                    == Some("set")
                                                && private_caches
                                                    .map_stores
                                                    .contains_key(&(fname.clone(), margs[0]))
                                        })
                                    })
                                {
                                    continue;
                                }
                                if visited.insert((fname.clone(), res)) {
                                    work.push((fname.clone(), res));
                                }
                            }
                            _ => return false,
                        }
                        continue;
                    }
                    if semantic.is_host() {
                        return false;
                    }
                    if !private_caches
                        .call_site_kc_slots
                        .contains_key(&(fname.clone(), bi, oi))
                    {
                        return false;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        return false;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let Some(Ok(cf)) = funcs.get(&cname) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = cf.params().get(pos) else {
                                return false;
                            };
                            if visited.insert((cname.clone(), param)) {
                                work.push((cname.clone(), param));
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

type InnerSlotGets = BTreeMap<usize, Vec<(JsName, ValueId)>>;
type InnerCacheMemo = BTreeMap<(JsName, ValueId, u32), Option<InnerSlotGets>>;

/// Fail-closed audit proving that a JS slot-array `arr_val` used in `fname` (such as a flattened
/// component's per-key detached `MemoCache` stored inside `owner_fn`'s `KeyedCache` `entry[1]`)
/// never escapes, is only read inside `fname`, and returns every `(fname, SlotGet_result)` per
/// constant slot index.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "fail-closed provenance and non-escape audit over detached per-key MemoCache slot arrays"
)]
pub(super) fn audit_private_inner_slot_array(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func_cache: &mut BTreeMap<JsName, DefsAndUses>,
    private_caches: &PrivateCacheIndex,
    stacks: &CallStackPool,
    stack: u32,
    fname: &JsName,
    arr_val: ValueId,
    memo: &mut InnerCacheMemo,
) -> Option<InnerSlotGets> {
    let key = (fname.clone(), arr_val, stack);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    // Insert `None` eagerly to prevent cycles.
    memo.insert(key.clone(), None);

    let (Some(Ok(func)), Some(interns)) = (
        funcs.get(fname),
        table.get(fname).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    let types = &interns.types;
    if !func_cache.contains_key(fname) {
        func_cache.insert(fname.clone(), build_defs_and_uses(func));
    }
    let (aliases, param_roots, non_param_roots) = {
        let du = &func_cache[fname];
        collect_local_slot_array_aliases(func, interns, du, arr_val)?
    };
    {
        let du = &func_cache[fname];
        for &r in &non_param_roots {
            if !is_fresh_detached_array_val(func, interns, &du.defs, r)
                && !is_retrieved_sub_cache_slot(func, interns, &du.defs, private_caches, fname, r)
                && !is_entry_inner_cache_helper_call(
                    table,
                    funcs,
                    func,
                    interns,
                    &du.defs,
                    private_caches,
                    fname,
                    r,
                )
            {
                return None;
            }
        }
    }

    // Verify every forward use of every alias in `fname` is strictly private slot access or alias
    // forwarding, and collect all `SlotGet(a, const_idx)` results.
    let mut slot_gets: BTreeMap<usize, Vec<(JsName, ValueId)>> = BTreeMap::new();
    let du = &func_cache[fname];
    for &a in &aliases {
        if du.term_uses[a] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == a => return None,
                    RTerm::Switch { scrut, .. } if *scrut == a => return None,
                    _ => {}
                }
            }
        }
        for &(bi, oi) in &du.uses[a] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) | OpKind::CellStore { .. } => {
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    ..
                } => {}
                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                    if !is_single_field_proj_path(types, func.values[a].ty, path) {
                        return None;
                    }
                }
                OpKind::Aggregate { .. } | OpKind::Field { .. } => {
                    if !op.result.is_some_and(|r| aliases.contains(&r)) {
                        return None;
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return None;
                    }
                }
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [a] => {}
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == a => {
                        let idx = const_u32_val(func, types, &du.defs, args[1])?;
                        if let Some(res) = op.result {
                            slot_gets.entry(idx).or_default().push((fname.clone(), res));
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3 && args[0] == a && args[2] != a =>
                    {
                        const_u32_val(func, types, &du.defs, args[1])?;
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    // For every parameter root of `fname`, verify at the caller frame (`stacks.top(stack)`) that
    // the argument is a fresh detached cache array or retrieved from `KeyedCache` `entry[1]`, and
    // is ONLY passed to `fname` at `param_pos` or saved back into `KeyedCache` `entry[1]`.
    if !param_roots.is_empty() {
        let frame = stacks.top(stack)?.clone();
        let (Some(Ok(caller_f)), Some(caller_interns)) = (
            funcs.get(&frame.caller_fn),
            table.get(&frame.caller_fn).and_then(|it| it.jir.interns()),
        ) else {
            return None;
        };
        let caller_types = &caller_interns.types;
        if !func_cache.contains_key(&frame.caller_fn) {
            func_cache.insert(frame.caller_fn.clone(), build_defs_and_uses(caller_f));
        }
        let call_op = caller_f.blocks[frame.call_bi].op(frame.call_oi)?;
        let OpKind::Call {
            args: call_args, ..
        } = &call_op.kind
        else {
            return None;
        };

        for param_pos in param_roots {
            let &arg_val = call_args.get(param_pos)?;
            let (c_aliases, c_param_roots, c_non_param_roots) = {
                let cdu = &func_cache[&frame.caller_fn];
                collect_local_slot_array_aliases(caller_f, caller_interns, cdu, arg_val)?
            };
            if !c_param_roots.is_empty() {
                return None;
            }
            let mut entries_to_verify: Vec<ValueId> = Vec::new();
            {
                let cdu = &func_cache[&frame.caller_fn];
                for &r in &c_non_param_roots {
                    if !is_fresh_detached_array_val(caller_f, caller_interns, &cdu.defs, r)
                        && !is_retrieved_sub_cache_slot(
                            caller_f,
                            caller_interns,
                            &cdu.defs,
                            private_caches,
                            &frame.caller_fn,
                            r,
                        )
                        && !is_entry_inner_cache_helper_call(
                            table,
                            funcs,
                            caller_f,
                            caller_interns,
                            &cdu.defs,
                            private_caches,
                            &frame.caller_fn,
                            r,
                        )
                    {
                        return None;
                    }
                }
                for &ca in &c_aliases {
                    if cdu.term_uses[ca] {
                        for blk in &caller_f.blocks {
                            match &blk.term {
                                RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == ca => {
                                    return None;
                                }
                                RTerm::Switch { scrut, .. } if *scrut == ca => return None,
                                _ => {}
                            }
                        }
                    }
                    for &(cbi, coi) in &cdu.uses[ca] {
                        let cop = caller_f.blocks[cbi].op(coi)?;
                        match &cop.kind {
                            OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Deref(_)
                            | OpKind::CellStore { .. } => {}
                            OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                                ..
                            } => {}
                            OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                                if !is_single_field_proj_path(
                                    caller_types,
                                    caller_f.values[ca].ty,
                                    path,
                                ) {
                                    return None;
                                }
                            }
                            OpKind::Aggregate { .. } | OpKind::Field { .. } => {
                                if !cop.result.is_some_and(|r| c_aliases.contains(&r)) {
                                    return None;
                                }
                            }
                            OpKind::Drop { glue, .. } => {
                                if !is_noop_drop_glue(glue, funcs, caller_interns) {
                                    return None;
                                }
                            }
                            OpKind::Call {
                                callee,
                                args,
                                semantic,
                                ..
                            } => {
                                if let Some(intr) = call_host_intrinsic(cop, caller_interns) {
                                    match intr {
                                        HostIntrinsic::Erase | HostIntrinsic::Read
                                            if args.as_slice() == [ca] => {}
                                        HostIntrinsic::StrictEq
                                        | HostIntrinsic::IsUndefined
                                        | HostIntrinsic::IsNull => {}
                                        HostIntrinsic::ArrLit => {
                                            // `subs = ArrLit([..., inner_c, ...])` -> used ONLY in
                                            // `entry = ArrLit([el, subs, ...])` stored into
                                            // `private_caches`!
                                            let subs_res = cop.result?;
                                            if cdu.term_uses[subs_res]
                                                || cdu.uses[subs_res].is_empty()
                                            {
                                                return None;
                                            }
                                            for &(sbi, soi) in &cdu.uses[subs_res] {
                                                let sop = caller_f.blocks[sbi].op(soi)?;
                                                match &sop.kind {
                                                    OpKind::Drop { glue, .. } => {
                                                        if !is_noop_drop_glue(
                                                            glue,
                                                            funcs,
                                                            caller_interns,
                                                        ) {
                                                            return None;
                                                        }
                                                    }
                                                    OpKind::Call { args: sargs, .. }
                                                        if call_host_intrinsic(
                                                            sop,
                                                            caller_interns,
                                                        ) == Some(HostIntrinsic::ArrLit)
                                                            && sargs.get(1) == Some(&subs_res) =>
                                                    {
                                                        entries_to_verify.push(sop.result?);
                                                    }
                                                    _ => return None,
                                                }
                                            }
                                        }
                                        _ => return None,
                                    }
                                    continue;
                                }
                                if semantic.is_host() {
                                    return None;
                                }
                                let RCallee::Direct { link_name, .. } = callee else {
                                    return None;
                                };
                                if caller_interns.str(*link_name) != Some(fname.as_str()) {
                                    return None;
                                }
                                if args
                                    .iter()
                                    .enumerate()
                                    .any(|(p, &a)| a == ca && p != param_pos)
                                {
                                    return None;
                                }
                            }
                            _ => return None,
                        }
                    }
                }
            }
            for entry_v in entries_to_verify {
                if !verify_entry_stored_only_in_private_cache(
                    table,
                    funcs,
                    func_cache,
                    private_caches,
                    &frame.caller_fn,
                    entry_v,
                ) {
                    return None;
                }
            }
        }
    }

    memo.insert(key, Some(slot_gets.clone()));
    Some(slot_gets)
}

/// Fail-closed interprocedural escape audit proving that a `Callback` `HostBox` stored in
/// `(owner_fn, cache_aliases, slot)` is strictly event-only (never passed to any React hook, never
/// invoked synchronously during render, never stored into statics or unknown externals).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "context-sensitive interprocedural field-path and KeyedCache escape audit for event-only Callback stabilization"
)]
pub(super) fn is_strictly_event_only_callback(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    owner_slot_gets: &BTreeMap<usize, Vec<ValueId>>,
    private_caches: &PrivateCacheIndex,
    owner_slot: usize,
    seeds: &[ValueId],
) -> bool {
    let mut func_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    let mut inner_cache_memo: InnerCacheMemo = BTreeMap::new();
    let mut stacks = CallStackPool::new();
    let mut visited: BTreeSet<(JsName, ValueId, CallbackTrack, u32)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, CallbackTrack, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, CallbackTrack, u32)> = Vec::new();

    let push_st = |visited: &mut BTreeSet<(JsName, ValueId, CallbackTrack, u32)>,
                   work: &mut Vec<(JsName, ValueId, CallbackTrack, u32)>,
                   fname: JsName,
                   v: ValueId,
                   track: CallbackTrack,
                   stack: u32| {
        let st = (fname, v, track, stack);
        if visited.insert(st.clone()) {
            work.push(st);
        }
    };

    for &seed in seeds {
        push_st(
            &mut visited,
            &mut work,
            owner_fn.clone(),
            seed,
            CallbackTrack::Direct(SmallFieldPath::empty()),
            CallStackPool::EMPTY,
        );
    }

    while let Some((fname, val, track, stack)) = work.pop() {
        if visited.len() > MAX_INTERPROC_CALLBACK_STATES {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        if !func_cache.contains_key(&fname) {
            func_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let uses_copy: Vec<(RBlockId, usize)> = func_cache[&fname].uses[val].clone();
        let has_term_use = func_cache[&fname].term_uses[val];
        let local_cache_aliases = (fname == *owner_fn).then_some(owner_cache_aliases);

        if has_term_use {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        let Some((frame, parent_stack)) = stacks.pop(stack) else {
                            return false;
                        };
                        if let Some(call_res) = frame.call_res {
                            push_st(
                                &mut visited,
                                &mut work,
                                frame.caller_fn.clone(),
                                call_res,
                                track,
                                parent_stack,
                            );
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return false,
                    RTerm::Switch { scrut, .. } if *scrut == val => return false,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    param,
                                    track,
                                    stack,
                                );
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

        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == val => {
                    let Some(res) = op.result else { return false };
                    push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                }
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return false };
                    push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                }
                OpKind::Discriminant(_) if matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) =>
                    {}
                OpKind::SetDiscriminant { base, .. }
                    if *base == val
                        && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) => {}
                OpKind::StoreThrough { ptr, v }
                    if *ptr == val
                        && *v != val
                        && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) => {}
                OpKind::SetField { base, v, .. }
                    if *base == val
                        && *v != val
                        && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) => {}
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return false;
                    }
                }
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, track, stack)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                OpKind::CellStore { cell: c, .. } if *c == *cell => {}
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        track,
                                        stack,
                                    );
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if proj.is_empty() {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            track,
                                            stack,
                                        );
                                    } else if let CallbackTrack::Direct(path) = track {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_p) => {
                                                push_st(
                                                    &mut visited,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    CallbackTrack::Direct(next_p),
                                                    stack,
                                                );
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::SubFieldOfTarget
                                            | ProjStepResult::Unsupported => return false,
                                        }
                                    } else if is_single_field_proj_path(
                                        types,
                                        func.cells[*c].ty,
                                        proj,
                                    ) {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            track,
                                            stack,
                                        );
                                    } else {
                                        return false;
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    glue,
                                    ..
                                } if *c == *cell && !is_noop_drop_glue(glue, funcs, interns) => {
                                    return false;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    if proj.is_empty() {
                        push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                    } else if let CallbackTrack::Direct(path) = track {
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_p) => {
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    CallbackTrack::Direct(next_p),
                                    stack,
                                );
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => {
                                return false
                            }
                        }
                    } else if is_single_field_proj_path(types, func.values[*v].ty, proj) {
                        push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                    } else {
                        return false;
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                        }
                    } else if let CallbackTrack::Direct(path) = track {
                        let Some((popped, exp)) = path.pop() else {
                            return false;
                        };
                        if exp == *field {
                            push_st(
                                &mut visited,
                                &mut work,
                                fname.clone(),
                                res,
                                CallbackTrack::Direct(popped),
                                stack,
                            );
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if let Some((f, _)) = single_non_zst_field(types, res_ty) {
                        if fields.get(f as usize) == Some(&val) {
                            push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                        }
                        continue;
                    }
                    match track {
                        CallbackTrack::Direct(path) => {
                            for (fi, &fv) in fields.iter().enumerate() {
                                if fv == val {
                                    let Some(next_path) = path.push(fi as u32) else {
                                        return false;
                                    };
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        CallbackTrack::Direct(next_path),
                                        stack,
                                    );
                                }
                            }
                        }
                        CallbackTrack::ArrSlot(_) | CallbackTrack::EventJsVal => return false,
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                        let is_direct_empty =
                            matches!(track, CallbackTrack::Direct(p) if p.is_empty());
                        let is_flat_js = is_direct_empty
                            || matches!(
                                track,
                                CallbackTrack::ArrSlot(_) | CallbackTrack::EventJsVal
                            );
                        match intrinsic {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] && is_flat_js =>
                            {
                                let Some(res) = op.result else { return false };
                                push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull
                                if is_flat_js => {}
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == val => {
                                let defs_ref = &func_cache[&fname].defs;
                                match track {
                                    CallbackTrack::Direct(p) if p.is_empty() => {
                                        let Some(slot_idx) =
                                            const_u32_val(func, types, defs_ref, args[1])
                                        else {
                                            return false;
                                        };
                                        if local_cache_aliases
                                            .is_some_and(|ca| ca.contains(&args[0]))
                                        {
                                            if slot_idx != owner_slot {
                                                if let Some(other_reads) =
                                                    owner_slot_gets.get(&slot_idx)
                                                {
                                                    for &rv in other_reads {
                                                        push_st(
                                                            &mut visited,
                                                            &mut work,
                                                            owner_fn.clone(),
                                                            rv,
                                                            CallbackTrack::Direct(
                                                                SmallFieldPath::empty(),
                                                            ),
                                                            CallStackPool::EMPTY,
                                                        );
                                                    }
                                                }
                                            }
                                        } else if let Some(inner_gets) =
                                            audit_private_inner_slot_array(
                                                table,
                                                funcs,
                                                &mut func_cache,
                                                private_caches,
                                                &stacks,
                                                stack,
                                                &fname,
                                                args[0],
                                                &mut inner_cache_memo,
                                            )
                                        {
                                            if let Some(reads) = inner_gets.get(&slot_idx) {
                                                for (rfn, rv) in reads {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        rfn.clone(),
                                                        *rv,
                                                        CallbackTrack::Direct(
                                                            SmallFieldPath::empty(),
                                                        ),
                                                        stack,
                                                    );
                                                }
                                            }
                                        } else {
                                            return false;
                                        }
                                    }
                                    CallbackTrack::EventJsVal => {
                                        let Some(slot_idx) =
                                            const_u32_val(func, types, defs_ref, args[1])
                                        else {
                                            return false;
                                        };
                                        if local_cache_aliases
                                            .is_some_and(|ca| ca.contains(&args[0]))
                                        {
                                            if let Some(other_reads) =
                                                owner_slot_gets.get(&slot_idx)
                                            {
                                                for &rv in other_reads {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        owner_fn.clone(),
                                                        rv,
                                                        CallbackTrack::EventJsVal,
                                                        CallStackPool::EMPTY,
                                                    );
                                                }
                                            }
                                        } else if let Some(inner_gets) =
                                            audit_private_inner_slot_array(
                                                table,
                                                funcs,
                                                &mut func_cache,
                                                private_caches,
                                                &stacks,
                                                stack,
                                                &fname,
                                                args[0],
                                                &mut inner_cache_memo,
                                            )
                                        {
                                            if let Some(reads) = inner_gets.get(&slot_idx) {
                                                for (rfn, rv) in reads {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        rfn.clone(),
                                                        *rv,
                                                        CallbackTrack::EventJsVal,
                                                        stack,
                                                    );
                                                }
                                            }
                                        } else {
                                            return false;
                                        }
                                    }
                                    CallbackTrack::ArrSlot(k) => {
                                        let keys = if let Some(set) = private_caches
                                            .array_stores
                                            .get(&(fname.clone(), args[0]))
                                        {
                                            Some(set)
                                        } else if let Some(set) = private_caches
                                            .boxed_entry_stores
                                            .get(&(fname.clone(), args[0]))
                                        {
                                            (const_u32_val(func, types, defs_ref, args[1])
                                                == Some(1))
                                            .then_some(set)
                                        } else {
                                            None
                                        };
                                        let Some(keys) = keys else {
                                            return false;
                                        };
                                        let site_filter = stacks.top(stack).and_then(|f| {
                                            private_caches.call_site_kc_slots.get(&(
                                                f.caller_fn.clone(),
                                                f.call_bi,
                                                f.call_oi,
                                            ))
                                        });
                                        let mut matched_any = false;
                                        for &(kc_slot, pid) in keys {
                                            if site_filter
                                                .is_some_and(|allowed| !allowed.contains(&kc_slot))
                                            {
                                                continue;
                                            }
                                            matched_any = true;
                                            if let Some(entries) = private_caches
                                                .retrieved_entries
                                                .get(&(kc_slot, pid))
                                            {
                                                for (r_fn, r_val) in entries {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        r_fn.clone(),
                                                        *r_val,
                                                        CallbackTrack::ArrSlot(k),
                                                        CallStackPool::EMPTY,
                                                    );
                                                }
                                            }
                                        }
                                        if !matched_any {
                                            return false;
                                        }
                                    }
                                    _ => return false,
                                }
                            }
                            HostIntrinsic::SlotGet if args.len() == 2 && args[0] == val => {
                                let CallbackTrack::ArrSlot(k) = track else {
                                    return false;
                                };
                                let defs_ref = &func_cache[&fname].defs;
                                let Some(read_idx) = const_u32_val(func, types, defs_ref, args[1])
                                else {
                                    return false;
                                };
                                if read_idx == k {
                                    if let Some(res) = op.result {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::Direct(SmallFieldPath::empty()),
                                            stack,
                                        );
                                    }
                                }
                            }
                            HostIntrinsic::ArrLit => match track {
                                CallbackTrack::Direct(p) if p.is_empty() => {
                                    let Some(res) = op.result else { return false };
                                    let matches_indices: Vec<usize> = args
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(i, &a)| (a == val).then_some(i))
                                        .collect();
                                    if let [k] = matches_indices.as_slice() {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::ArrSlot(*k),
                                            stack,
                                        );
                                    } else {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::EventJsVal,
                                            stack,
                                        );
                                    }
                                }
                                CallbackTrack::ArrSlot(k) => {
                                    let Some(res) = op.result else { return false };
                                    let du_now = &func_cache[&fname];
                                    let stored_only_in_private_map = args.len() == 2
                                        && args[1] == val
                                        && args[0] != val
                                        && !du_now.term_uses[res]
                                        && !du_now.uses[res].is_empty()
                                        && du_now.uses[res].iter().all(|&(mbi, moi)| {
                                            func.blocks[mbi].op(moi).is_some_and(|mop| {
                                                let OpKind::Call { args: margs, .. } = &mop.kind
                                                else {
                                                    return false;
                                                };
                                                margs.len() == 3
                                                    && margs[2] == res
                                                    && js_arg_method_name(mop, interns).as_deref()
                                                        == Some("set")
                                                    && private_caches
                                                        .map_stores
                                                        .contains_key(&(fname.clone(), margs[0]))
                                            })
                                        });
                                    if stored_only_in_private_map {
                                        let site_filter = stacks.top(stack).and_then(|f| {
                                            private_caches.call_site_kc_slots.get(&(
                                                f.caller_fn.clone(),
                                                f.call_bi,
                                                f.call_oi,
                                            ))
                                        });
                                        let map_uses: Vec<(RBlockId, usize)> =
                                            du_now.uses[res].clone();
                                        let mut matched_any = false;
                                        for (mbi, moi) in map_uses {
                                            if let Some(mop) = func.blocks[mbi].op(moi) {
                                                if let OpKind::Call { args: margs, .. } = &mop.kind
                                                {
                                                    if let Some(keys) = private_caches
                                                        .map_stores
                                                        .get(&(fname.clone(), margs[0]))
                                                    {
                                                        for &(kc_slot, pid) in keys {
                                                            if site_filter.is_some_and(|allowed| {
                                                                !allowed.contains(&kc_slot)
                                                            }) {
                                                                continue;
                                                            }
                                                            matched_any = true;
                                                            if let Some(entries) = private_caches
                                                                .retrieved_entries
                                                                .get(&(kc_slot, pid))
                                                            {
                                                                for (r_fn, r_val) in entries {
                                                                    push_st(
                                                                        &mut visited,
                                                                        &mut work,
                                                                        r_fn.clone(),
                                                                        *r_val,
                                                                        CallbackTrack::ArrSlot(k),
                                                                        CallStackPool::EMPTY,
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if !matched_any {
                                            return false;
                                        }
                                    } else {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::EventJsVal,
                                            stack,
                                        );
                                    }
                                }
                                CallbackTrack::EventJsVal => {
                                    let Some(res) = op.result else { return false };
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        CallbackTrack::EventJsVal,
                                        stack,
                                    );
                                }
                                _ => return false,
                            },
                            HostIntrinsic::ObjLit if is_flat_js => {
                                if is_direct_react_element_objlit(
                                    op,
                                    func,
                                    interns,
                                    &func_cache[&fname].defs,
                                    val,
                                ) {
                                    continue;
                                }
                                let Some(res) = op.result else { return false };
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    CallbackTrack::EventJsVal,
                                    stack,
                                );
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3 && args[2] == val && is_flat_js =>
                            {
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    args[0],
                                    CallbackTrack::EventJsVal,
                                    stack,
                                );
                            }
                            intr if is_js_callback_wrapper(intr)
                                && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) =>
                            {
                                if let Some(jsfn_res) = op.result {
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        jsfn_res,
                                        CallbackTrack::EventJsVal,
                                        stack,
                                    );
                                }
                            }
                            // Synchronous `BoxRef` on a DIFFERENT `HostBox` (e.g., `items.with`)
                            // whose closure captures `on_bump` at non-empty `path`: trace into the
                            // closure body! Calling `BoxRef` on `on_bump`'s own handle (`args[0]`)
                            // is ALWAYS rejected below.
                            HostIntrinsic::BoxRef
                                if args.len() == 2
                                    && args[1] == val
                                    && args[0] != val
                                    && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) =>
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
                                push_st(&mut visited, &mut work, clos_fn, p0, track, next_stack);
                            }
                            // Synchronous `BoxRef`/`BoxMut`/`BoxVal`/`BoxTake`/`BoxDrop` on the
                            // callback itself or any other host intrinsic -> REJECT!
                            _ => return false,
                        }
                        continue;
                    }
                    if is_jsx_element_creation_call(op, interns)
                        && (matches!(track, CallbackTrack::Direct(p) if p.is_empty())
                            || matches!(
                                track,
                                CallbackTrack::ArrSlot(_) | CallbackTrack::EventJsVal
                            ))
                    {
                        continue;
                    }
                    // Any React hook or other `HostPayload::Extern` / `Block` -> REJECT!
                    if semantic.is_host() {
                        return false;
                    }
                    // Direct Rust callee (e.g., `ActionRow::__mires_render_keyed_cached`,
                    // `ActionRow__cached`, `ActiveKeyedList::put_next`, `IntoEventHandler`,
                    // `Iterator::map`, `from_iter`): follow context-sensitively!
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(callee_s) = interns.str(*link_name) else {
                        return false;
                    };
                    let callee_name = JsName::new(callee_s.to_owned());
                    let Some(Ok(callee_func)) = funcs.get(&callee_name) else {
                        return false;
                    };
                    if is_empty_noop_fn(callee_func) {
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
                            let Some(&callee_param) = callee_func.params().get(pos) else {
                                return false;
                            };
                            push_st(
                                &mut visited,
                                &mut work,
                                callee_name.clone(),
                                callee_param,
                                track,
                                next_stack,
                            );
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    true
}

pub(super) struct CallbackStabilizeEdit {
    pub(super) cache_arr: ValueId,
    pub(super) slot: usize,
    pub(super) box_block: RBlockId,
    pub(super) box_oi: usize,
    pub(super) replace_wrapper_payload: Option<ValueId>,
}

/// Checks whether `cf` is a pure 1-block, 1-arg wrapper around `HostIntrinsic::BoxNew([param0])`
/// (e.g., uninlined `HostBox::<Box<dyn Fn(T)>>::new`), returning `true` iff replacing a call
/// `cf(payload)` with `BoxNew([payload, prev])` preserves exact semantics and result type.
pub(super) fn is_pure_box_new_wrapper(cf: &Func, ci: &Interns) -> bool {
    if cf.blocks.len() != 1 || cf.params().len() != 1 {
        return false;
    }
    let blk = &cf.blocks[RBlockId(0)];
    let RTerm::Return(Some(rv)) = blk.term else {
        return false;
    };
    let p0 = cf.params()[0];
    let mut alias_of_p0: BTreeSet<ValueId> = BTreeSet::from([p0]);
    let mut box_res: Option<ValueId> = None;
    for op in &blk.plain_ops {
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                if let Some(res) = op.result {
                    if alias_of_p0.contains(s) {
                        alias_of_p0.insert(res);
                    } else if box_res == Some(*s) {
                        box_res = Some(res);
                    } else {
                        return false;
                    }
                }
            }
            OpKind::Call { args, .. }
                if call_host_intrinsic(op, ci) == Some(HostIntrinsic::BoxNew)
                    && args.len() == 1
                    && alias_of_p0.contains(&args[0])
                    && box_res.is_none() =>
            {
                let Some(res) = op.result else { return false };
                if cf.values[res].ty != cf.sig.result {
                    return false;
                }
                box_res = Some(res);
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return false,
        }
    }
    box_res == Some(rv)
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program c(N) alias discovery, private cache indexing, and transactional BoxReplace rewrite"
)]
pub(super) fn stabilize_event_only_callbacks_with_counts(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    let mut planned: BTreeMap<JsName, Vec<CallbackStabilizeEdit>> = BTreeMap::new();

    for fname in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fname),
            table.get(fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        // Locate all `c(N)` cache allocations in `func` before building def/use maps.
        let mut cache_roots: Vec<ValueId> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                if is_memo_cache_alloc(op, interns).is_some() {
                    if let Some(res) = op.result {
                        cache_roots.push(res);
                    }
                }
            }
        }
        if cache_roots.is_empty() {
            continue;
        }
        let types = &interns.types;
        let DefsAndUses {
            defs,
            uses,
            term_uses,
        } = build_defs_and_uses(func);

        let mut fn_edits: Vec<CallbackStabilizeEdit> = Vec::new();
        for arr_root in cache_roots {
            // Collect aliases of `arr_root` across `Copy`, `Move`, single-non-ZST wrappers
            // (`MemoCache(JsValue)`), cells/borrows/derefs (`&MemoCache`), `Erase`/`Read`, and
            // block params.
            let mut arr_aliases: BTreeSet<ValueId> = BTreeSet::from([arr_root]);
            let mut visited_cells: BTreeSet<CellId> = BTreeSet::new();
            let mut q = vec![arr_root];
            while let Some(v) = q.pop() {
                if term_uses[v] {
                    for blk in &func.blocks {
                        blk.term.for_each_target(|target| {
                            for (pos, &arg) in target.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&param) = func.blocks[target.block].params.get(pos)
                                    {
                                        if arr_aliases.insert(param) {
                                            q.push(param);
                                        }
                                    }
                                }
                            }
                        });
                    }
                }
                for &(bi, oi) in &uses[v] {
                    let Some(op) = func.blocks[bi].op(oi) else {
                        continue;
                    };
                    if let OpKind::CellStore { cell, v: value } = &op.kind {
                        if *value == v && visited_cells.insert(*cell) {
                            for cblk in &func.blocks {
                                for cop in cblk.all_ops() {
                                    match &cop.kind {
                                        OpKind::CellLoad(c) if *c == *cell => {
                                            if let Some(res) = cop.result {
                                                if arr_aliases.insert(res) {
                                                    q.push(res);
                                                }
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
                                        } if *c == *cell
                                            && is_single_field_proj_path(
                                                types,
                                                func.cells[*c].ty,
                                                path,
                                            ) =>
                                        {
                                            if let Some(res) = cop.result {
                                                if arr_aliases.insert(res) {
                                                    q.push(res);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let Some(res) = op.result else { continue };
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
                        OpKind::Aggregate { fields, .. } => {
                            single_non_zst_field(types, func.values[res].ty)
                                .and_then(|(f, _)| fields.get(f as usize))
                                .is_some_and(|&fv| fv == v)
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            *base == v
                                && single_non_zst_field(types, func.values[*base].ty)
                                    .is_some_and(|(f, _)| f == *field)
                        }
                        OpKind::Call { args, .. }
                            if matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                            ) && args.as_slice() == [v] =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if inherits && arr_aliases.insert(res) {
                        q.push(res);
                    }
                }
            }

            // Collect `SlotSet` writes and `SlotGet` reads per constant slot index.
            let mut slot_sets: BTreeMap<usize, Vec<(RBlockId, usize, ValueId)>> = BTreeMap::new();
            let mut slot_gets: BTreeMap<usize, Vec<ValueId>> = BTreeMap::new();
            for &av in &arr_aliases {
                for &(bi, oi) in &uses[av] {
                    let Some(op) = func.blocks[bi].op(oi) else {
                        continue;
                    };
                    let OpKind::Call { args, .. } = &op.kind else {
                        continue;
                    };
                    match call_host_intrinsic(op, interns) {
                        Some(HostIntrinsic::SlotSet) if args.len() == 3 && args[0] == av => {
                            if let Some(idx) = const_u32_val(func, types, &defs, args[1]) {
                                slot_sets.entry(idx).or_default().push((bi, oi, args[2]));
                            }
                        }
                        Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == av => {
                            if let (Some(idx), Some(res)) =
                                (const_u32_val(func, types, &defs, args[1]), op.result)
                            {
                                slot_gets.entry(idx).or_default().push(res);
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Index any private `c(N)`-owned keyed cache containers (e.g., `KeyedCache`) before
            // auditing callback slots — both direct `owner_fn` slots and indirect `from_slot`
            // initializations reached through nested closures (such as `items.with(...)`).
            let mut private_caches = PrivateCacheIndex::default();
            let mut direct_kc_slots: BTreeSet<usize> = BTreeSet::new();
            for (&kc_slot, writes) in &slot_sets {
                let reads_slice = slot_gets.get(&kc_slot).map_or(&[][..], Vec::as_slice);
                let prev_count = private_caches.array_stores.len();
                analyze_private_cache_slot(
                    table,
                    funcs,
                    items,
                    fname,
                    &arr_aliases,
                    kc_slot,
                    writes,
                    reads_slice,
                    &mut private_caches,
                );
                if private_caches.array_stores.len() > prev_count {
                    direct_kc_slots.insert(kc_slot);
                }
            }
            discover_indirect_private_caches(
                table,
                funcs,
                items,
                fname,
                &arr_aliases,
                &direct_kc_slots,
                &mut private_caches,
            );

            for (slot, writes) in slot_sets {
                // Require exactly 1 `SlotSet` writing a freshly created callable `BoxNew` (1-arg,
                // not already stabilized!) and at least 1 `SlotGet` reading `slot`.
                if writes.len() != 1 {
                    continue;
                }
                let Some(reads) = slot_gets.get(&slot) else {
                    continue;
                };
                if reads.is_empty() {
                    continue;
                }
                let (_, _, written_val) = writes[0];

                // Trace `written_val` back through `Copy`/`Move`/cells/borrows/single-non-ZST
                // wrappers (`Callback(HostHandle, PhantomData)`)/`Erase`/`Read` to a single 1-arg
                // `HostIntrinsic::BoxNew([payload])` (or a pure 1-op `HostBox::new` wrapper call).
                let mut cur = written_val;
                let mut box_site: Option<(RBlockId, usize, ValueId, Option<ValueId>)> = None;
                for _ in 0..20 {
                    let Some((bi, oi)) = defs[cur] else {
                        if let Some(arg) = unique_block_param_arg(func, cur) {
                            cur = arg;
                            continue;
                        }
                        break;
                    };
                    let Some(op) = func.blocks[bi].op(oi) else {
                        break;
                    };
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => cur = *s,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                            v: s,
                            ..
                        } => cur = *s,
                        OpKind::CellLoad(c) => {
                            let Some(sv) = unique_cell_store_val(func, *c) else {
                                break;
                            };
                            cur = sv;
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
                        } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                            let Some(sv) = unique_cell_store_val(func, *c) else {
                                break;
                            };
                            cur = sv;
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
                            cur = *s;
                        }
                        OpKind::Aggregate { fields, .. } => {
                            let Some((f, _)) = single_non_zst_field(types, func.values[cur].ty)
                            else {
                                break;
                            };
                            let Some(&inner) = fields.get(f as usize) else {
                                break;
                            };
                            cur = inner;
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            if single_non_zst_field(types, func.values[*base].ty)
                                .is_some_and(|(f, _)| f == *field)
                            {
                                cur = *base;
                            } else {
                                break;
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => match call_host_intrinsic(op, interns) {
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                                cur = args[0];
                            }
                            Some(HostIntrinsic::BoxNew) if args.len() == 1 => {
                                if is_callable_box_payload(types, func.values[args[0]].ty) {
                                    box_site = Some((bi, oi, cur, None));
                                }
                                break;
                            }
                            None if matches!(semantic, CallSemantic::Ordinary)
                                && args.len() == 1
                                && is_callable_box_payload(types, func.values[args[0]].ty) =>
                            {
                                if let RCallee::Direct { link_name, .. } = callee {
                                    if let Some(cs) = interns.str(*link_name) {
                                        let cname = JsName::new(cs.to_owned());
                                        if let (Some(Ok(cf)), Some(ci)) = (
                                            funcs.get(&cname),
                                            table.get(&cname).and_then(|it| it.jir.interns()),
                                        ) {
                                            if is_pure_box_new_wrapper(cf, ci) {
                                                box_site = Some((bi, oi, cur, Some(args[0])));
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                            _ => break,
                        },
                        _ => break,
                    }
                }
                let Some((box_block, box_oi, box_val, replace_wrapper_payload)) = box_site else {
                    continue;
                };

                let mut seeds = Vec::with_capacity(1 + reads.len());
                seeds.push(box_val);
                seeds.extend_from_slice(reads);
                if is_strictly_event_only_callback(
                    table,
                    funcs,
                    items,
                    fname,
                    &arr_aliases,
                    &slot_gets,
                    &private_caches,
                    slot,
                    &seeds,
                ) {
                    fn_edits.push(CallbackStabilizeEdit {
                        cache_arr: arr_root,
                        slot,
                        box_block,
                        box_oi,
                        replace_wrapper_payload,
                    });
                }
            }
        }

        if !fn_edits.is_empty() {
            planned.insert(fname.clone(), fn_edits);
        }
    }

    let mut touched = BTreeSet::new();
    let mut counts = BTreeMap::new();
    for (fname, edits) in planned {
        let edit_count = edits.len() as u32;
        let Some(orig_interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_memo_interns(&mut next_interns);
        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };

        let outcome = try_rewrite_func(
            func,
            &next_interns.types,
            |candidate| {
                let mut by_block: BTreeMap<RBlockId, BTreeMap<usize, &CallbackStabilizeEdit>> =
                    BTreeMap::new();
                for edit in &edits {
                    by_block
                        .entry(edit.box_block)
                        .or_default()
                        .insert(edit.box_oi, edit);
                }
                for (bi, block_edits) in by_block {
                    let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
                    let inv_oi = old_ops.len();
                    let mut new_ops = Vec::with_capacity(old_ops.len() + block_edits.len() * 2);
                    for (oi, mut op) in old_ops.into_iter().enumerate() {
                        if let Some(&edit) = block_edits.get(&oi) {
                            let origin = op.origin;
                            let idx_val =
                                candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                            let prev_val =
                                candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                            new_ops.push(Op {
                                result: Some(idx_val),
                                origin,
                                kind: OpKind::Const(ConstTree::Scalar {
                                    bits: edit.slot as u128,
                                    bytes: 4,
                                }),
                            });
                            new_ops.push(host_marker_op(
                                Some(prev_val),
                                origin,
                                ids.s_slotget,
                                ids.s_memo_synth,
                                vec![edit.cache_arr, idx_val],
                                8,
                            ));
                            if let Some(payload) = edit.replace_wrapper_payload {
                                op = host_marker_op(
                                    op.result,
                                    origin,
                                    ids.s_boxnew,
                                    ids.s_memo_synth,
                                    vec![payload, prev_val],
                                    9,
                                );
                            } else if let OpKind::Call { args, .. } = &mut op.kind {
                                args.push(prev_val);
                            }
                        }
                        new_ops.push(op);
                    }
                    if let Some(&edit) = block_edits.get(&inv_oi) {
                        let inv_origin = candidate.blocks[bi]
                            .invoke_op()
                            .map_or(OriginId(0), |inv| inv.origin);
                        let idx_val =
                            candidate.push_value(ids.u32_ty, Carrier::Baseline, inv_origin);
                        let prev_val =
                            candidate.push_value(ids.js_val_ty, Carrier::Baseline, inv_origin);
                        new_ops.push(Op {
                            result: Some(idx_val),
                            origin: inv_origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: edit.slot as u128,
                                bytes: 4,
                            }),
                        });
                        new_ops.push(host_marker_op(
                            Some(prev_val),
                            inv_origin,
                            ids.s_slotget,
                            ids.s_memo_synth,
                            vec![edit.cache_arr, idx_val],
                            8,
                        ));
                        if let RTerm::Invoke { op: inv, .. } = &mut candidate.blocks[bi].term {
                            let mut inner_op = inv.clone().into_op();
                            if let Some(payload) = edit.replace_wrapper_payload {
                                inner_op = host_marker_op(
                                    inner_op.result,
                                    inv_origin,
                                    ids.s_boxnew,
                                    ids.s_memo_synth,
                                    vec![payload, prev_val],
                                    9,
                                );
                            } else if let OpKind::Call { args, .. } = &mut inner_op.kind {
                                args.push(prev_val);
                            }
                            if let Ok(next_inv) = crate::jir::repr::InvokeOp::try_from_op(inner_op)
                            {
                                **inv = next_inv;
                            }
                        }
                    }
                    candidate.blocks[bi].plain_ops = new_ops;
                }
                Some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&fname) {
                item.jir.use_interns(next_interns);
            }
            *func = updated;
            counts.insert(fname.clone(), edit_count);
            touched.insert(fname);
        }
    }
    (touched, counts)
}
