//! Whole-program unboxed `Copy`-scalar `HostBox<T>` pass.
//!
//! Identifies plain JS-primitive scalar types (`bool`, `char`, `i8`/`u8`/`i16`/`u16`/`i32`/`u32`,
//! `f32`/`f64`) whose `HostBox<T>` handles are never mutably borrowed (`BoxMut`), taken
//! (`BoxTake`), explicitly dropped (`BoxDrop`), liveness-probed (`BoxAlive`), or replaced in place
//! (2-arg `BoxNew`) anywhere in the live program, and atomically rewrites every remaining site for
//! each eligible scalar `T`:
//! - `BoxNew(v)` -> `RawToJs(v)` (direct JS primitive, zero `{ $v, $b }` wrapper allocation)
//! - `BoxVal(cell)` -> `RawFromJs(cell)` (direct read, zero `__rt.box_val`)
//! - `BoxRef(cell, clos)` -> `RawFromJs(cell)` + local cell `&T` borrow + direct call to `clos`

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::StrId;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    Carrier, CellDef, Dominators, Func, InvokeOp, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm,
    Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, ItemId, TypeId};
use crate::jir::types::{AdtKind, FieldKey, FloatWidth, IntWidth, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::common::{host_marker_op, is_host_handle_like, is_plain_primitive_scalar};
use super::eq_synth::{ensure_synth_interns, SynthIds};

/// Canonical structural key for a JS-primitive `Copy` scalar eligible for unboxed `HostBox<T>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnboxableScalar {
    Bool,
    Char,
    Int { signed: bool, width: IntWidth },
    Float(FloatWidth),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedInner {
    Unknown,
    NonScalar,
    Scalar(UnboxableScalar),
}

#[derive(Clone, Copy, Debug)]
enum EnvPass {
    NoneFnDef,
    ByValue,
    ByRef { env_ref_ty: TypeId, mutable: bool },
}

#[derive(Clone, Copy, Debug)]
enum RefArgPass {
    DirectRef {
        ref_ty: TypeId,
        scalar_ty: TypeId,
    },
    Tuple1Ref {
        tuple_ty: TypeId,
        ref_ty: TypeId,
        scalar_ty: TypeId,
    },
}

struct BoxRefPlan {
    cell: ValueId,
    clos: ValueId,
    clos_ty: TypeId,
    clos_fn: JsName,
    callee_item: ItemId,
    env_pass: EnvPass,
    ref_pass: RefArgPass,
}

enum SitePlan {
    New { val: ValueId },
    Val { cell: ValueId },
    Ref(BoxRefPlan),
}

struct PreparedBoxRef {
    plan: BoxRefPlan,
    link_name: StrId,
}

enum PreparedSite {
    New { val: ValueId },
    Val { cell: ValueId },
    Ref(PreparedBoxRef),
}

fn classify_unboxable_scalar(types: &TypeTable, ty: TypeId) -> Option<UnboxableScalar> {
    if !is_plain_primitive_scalar(types, ty) {
        return None;
    }
    match types.get(ty)?.kind {
        TypeKind::Bool => Some(UnboxableScalar::Bool),
        TypeKind::Char => Some(UnboxableScalar::Char),
        TypeKind::Integer {
            signed,
            width: width @ (IntWidth::W8 | IntWidth::W16 | IntWidth::W32),
        } => Some(UnboxableScalar::Int { signed, width }),
        TypeKind::Float(width @ (FloatWidth::F32 | FloatWidth::F64)) => {
            Some(UnboxableScalar::Float(width))
        }
        _ => None,
    }
}

fn classify_resolved_inner(types: &TypeTable, ty: TypeId) -> ResolvedInner {
    if types.get(ty).is_none() {
        return ResolvedInner::Unknown;
    }
    match classify_unboxable_scalar(types, ty) {
        Some(k) => ResolvedInner::Scalar(k),
        None => ResolvedInner::NonScalar,
    }
}

fn host_box_adt_inner_ty(types: &TypeTable, cell_ty: TypeId) -> Option<TypeId> {
    let unwrapped = match types.get(cell_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => *pointee,
        _ => cell_ty,
    };
    if let Some(TypeKind::Adt { args, .. }) = types.get(unwrapped).map(|d| &d.kind) {
        if let Some(&inner) = args.first() {
            return Some(inner);
        }
    }
    None
}

fn option_some_payload_ty(types: &TypeTable, interns: &Interns, ty: TypeId) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    if let Some(TypeKind::Adt { args, kind, .. }) = types.get(peeled).map(|d| &d.kind) {
        if let AdtKind::Enum { variants, .. } = kind {
            if let Some(some_variant) = variants
                .iter()
                .find(|v| interns.str(v.name) == Some("Some"))
            {
                if let Some(field) = some_variant.fields.first() {
                    return Some(field.ty);
                }
            }
        }
        if let Some(&first_arg) = args.first() {
            return Some(first_arg);
        }
    }
    None
}

fn extract_pointee_resolved(ref_types: &TypeTable, arg_ty: TypeId) -> ResolvedInner {
    let arg_peeled = ref_types.peeled(arg_ty);
    let ref_ty = match ref_types.get(arg_peeled).map(|d| &d.kind) {
        Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
        _ => arg_ty,
    };
    match ref_types.get(ref_types.peeled(ref_ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => classify_resolved_inner(ref_types, *pointee),
        _ => ResolvedInner::Unknown,
    }
}

fn resolve_closure_param_inner(
    types: &TypeTable,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    clos_ty: TypeId,
) -> ResolvedInner {
    let peeled = types.peeled(clos_ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Closure { def, .. }) => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let Some(entry) = items.get(&item) else {
                return ResolvedInner::Unknown;
            };
            let cname = JsName::new(entry.name.clone());
            let callee_types = table
                .get(&cname)
                .and_then(|it| it.jir.interns())
                .map(|i| &i.types)
                .unwrap_or(types);
            let user_end = entry
                .arguments
                .len()
                .saturating_sub(usize::from(entry.caller_location));
            if let Some(user_args) = entry.arguments.get(1..user_end) {
                if user_args.len() == 1 {
                    let res = extract_pointee_resolved(callee_types, user_args[0]);
                    if !matches!(res, ResolvedInner::Unknown) {
                        return res;
                    }
                    if !std::ptr::eq(callee_types, types) {
                        let fallback = extract_pointee_resolved(types, user_args[0]);
                        if !matches!(fallback, ResolvedInner::Unknown) {
                            return fallback;
                        }
                    }
                }
            }
            if let Some(Ok(callee_fn)) = funcs.get(&cname) {
                let end = callee_fn
                    .sig
                    .arguments
                    .len()
                    .saturating_sub(usize::from(callee_fn.sig.abi.caller_location));
                if let Some(user_args) = callee_fn.sig.arguments.get(1..end) {
                    if user_args.len() == 1 {
                        return extract_pointee_resolved(callee_types, user_args[0]);
                    }
                }
            }
            ResolvedInner::Unknown
        }
        Some(TypeKind::FnDef { def, sig, instance }) => {
            if let Some(input) = interns
                .sigs
                .get(*sig)
                .and_then(|s| s.inputs.first().copied())
            {
                let res = extract_pointee_resolved(types, input);
                if !matches!(res, ResolvedInner::Unknown) {
                    return res;
                }
            }
            let item = instance.map(|d| d.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled.0,
            });
            let cname = items
                .get(&item)
                .map(|e| JsName::new(e.name.clone()))
                .or_else(|| {
                    instance
                        .and_then(|d| interns.str(d.link_name))
                        .map(|s| JsName::new(s.to_owned()))
                });
            if let Some(cname) = cname {
                let callee_types = table
                    .get(&cname)
                    .and_then(|it| it.jir.interns())
                    .map(|i| &i.types)
                    .unwrap_or(types);
                if let Some(first) = items.get(&item).and_then(|e| e.arguments.first().copied()) {
                    let res = extract_pointee_resolved(callee_types, first);
                    if !matches!(res, ResolvedInner::Unknown) {
                        return res;
                    }
                }
                if let Some(Ok(callee_fn)) = funcs.get(&cname) {
                    if let Some(&first) = callee_fn.sig.arguments.first() {
                        return extract_pointee_resolved(callee_types, first);
                    }
                }
            }
            ResolvedInner::Unknown
        }
        _ => ResolvedInner::Unknown,
    }
}

fn resolve_borrow_inner(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    args: &[ValueId],
) -> ResolvedInner {
    let [cell, clos] = args else {
        return ResolvedInner::Unknown;
    };
    let types = &interns.types;
    if let Some(inner_ty) = host_box_adt_inner_ty(types, func.values[*cell].ty) {
        return classify_resolved_inner(types, inner_ty);
    }
    resolve_closure_param_inner(types, interns, table, funcs, items, func.values[*clos].ty)
}

#[derive(Clone, Copy)]
struct UnboxProgramCtx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &'a BTreeSet<JsName>,
    items: &'a ItemIndex,
}

fn plan_box_ref_site(
    op: &Op,
    args: &[ValueId],
    scalar: UnboxableScalar,
    func: &Func,
    interns: &Interns,
    prog: UnboxProgramCtx<'_>,
) -> Option<BoxRefPlan> {
    let UnboxProgramCtx {
        table,
        funcs,
        live,
        items,
    } = prog;
    let [cell, clos] = args else {
        return None;
    };
    let types = &interns.types;
    let clos_ty = func.values[*clos].ty;
    let peeled_clos = types.peeled(clos_ty);
    let (is_closure, clos_fn) = match types.get(peeled_clos).map(|d| &d.kind)? {
        TypeKind::Closure { def, .. } => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled_clos.0,
            };
            let entry = items.get(&item)?;
            (true, JsName::new(entry.name.clone()))
        }
        TypeKind::FnDef { def, instance, .. } => {
            let item = instance.map(|d| d.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled_clos.0,
            });
            let name = items
                .get(&item)
                .map(|e| JsName::new(e.name.clone()))
                .or_else(|| {
                    instance
                        .and_then(|d| interns.str(d.link_name))
                        .map(|s| JsName::new(s.to_owned()))
                })?;
            (false, name)
        }
        _ => return None,
    };

    if !live.contains(&clos_fn) {
        return None;
    }
    let (Some(Ok(callee_func)), Some(callee_interns)) = (
        funcs.get(&clos_fn),
        table.get(&clos_fn).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    let callee_types = &callee_interns.types;

    if callee_func.sig.abi.caller_location || callee_func.sig.abi.spread.is_some() {
        return None;
    }

    // Verify result type agrees (or both ZST).
    match op.result {
        Some(res) => {
            let res_ty = func.values[res].ty;
            if callee_func.sig.result != res_ty
                && !(types.is_zst(res_ty) && callee_types.is_zst(callee_func.sig.result))
            {
                return None;
            }
        }
        None => {
            if !callee_types.is_zst(callee_func.sig.result) {
                return None;
            }
        }
    }

    let (env_pass, ref_pass) = if is_closure {
        if callee_func.sig.arguments.len() != 2 || callee_func.params().len() != 2 {
            return None;
        }
        let arg0 = callee_func.sig.arguments[0];
        let arg1 = callee_func.sig.arguments[1];
        if callee_func.values[callee_func.params()[0]].ty != arg0
            || callee_func.values[callee_func.params()[1]].ty != arg1
        {
            return None;
        }
        let env_pass = if arg0 == clos_ty {
            EnvPass::ByValue
        } else if let Some(TypeKind::Reference { pointee, mutable }) =
            callee_types.get(arg0).map(|d| &d.kind)
        {
            if *pointee != clos_ty {
                return None;
            }
            EnvPass::ByRef {
                env_ref_ty: arg0,
                mutable: *mutable,
            }
        } else {
            return None;
        };
        let ref_pass = match callee_types.get(arg1).map(|d| &d.kind)? {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if classify_unboxable_scalar(callee_types, *pointee) == Some(scalar) => {
                RefArgPass::DirectRef {
                    ref_ty: arg1,
                    scalar_ty: *pointee,
                }
            }
            TypeKind::Tuple(elems) if elems.len() == 1 => {
                let ref_ty = elems[0];
                let TypeKind::Reference {
                    pointee,
                    mutable: false,
                } = callee_types.get(ref_ty).map(|d| &d.kind)?
                else {
                    return None;
                };
                if classify_unboxable_scalar(callee_types, *pointee) != Some(scalar) {
                    return None;
                }
                RefArgPass::Tuple1Ref {
                    tuple_ty: arg1,
                    ref_ty,
                    scalar_ty: *pointee,
                }
            }
            _ => return None,
        };
        (env_pass, ref_pass)
    } else {
        if callee_func.sig.arguments.len() != 1 || callee_func.params().len() != 1 {
            return None;
        }
        let arg0 = callee_func.sig.arguments[0];
        if callee_func.values[callee_func.params()[0]].ty != arg0 {
            return None;
        }
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = callee_types.get(arg0).map(|d| &d.kind)?
        else {
            return None;
        };
        if classify_unboxable_scalar(callee_types, *pointee) != Some(scalar) {
            return None;
        }
        (
            EnvPass::NoneFnDef,
            RefArgPass::DirectRef {
                ref_ty: arg0,
                scalar_ty: *pointee,
            },
        )
    };

    // Dry-check that all required type descriptors are compatible with the caller's `TypeTable`.
    let scalar_ty = match ref_pass {
        RefArgPass::DirectRef { scalar_ty, .. } | RefArgPass::Tuple1Ref { scalar_ty, .. } => {
            scalar_ty
        }
    };
    if types.get(scalar_ty).is_some() && classify_unboxable_scalar(types, scalar_ty) != Some(scalar)
    {
        return None;
    }
    if let EnvPass::ByRef {
        env_ref_ty,
        mutable,
    } = env_pass
    {
        if !can_ensure_ref_ty(types, callee_types, env_ref_ty, clos_ty, mutable) {
            return None;
        }
    }
    match ref_pass {
        RefArgPass::DirectRef { ref_ty, scalar_ty } => {
            if !can_ensure_ref_ty(types, callee_types, ref_ty, scalar_ty, false) {
                return None;
            }
        }
        RefArgPass::Tuple1Ref {
            tuple_ty,
            ref_ty,
            scalar_ty,
        } => {
            if !can_ensure_ref_ty(types, callee_types, ref_ty, scalar_ty, false)
                || !can_ensure_tuple1_ty(types, callee_types, tuple_ty, ref_ty)
            {
                return None;
            }
        }
    }

    Some(BoxRefPlan {
        cell: *cell,
        clos: *clos,
        clos_ty,
        clos_fn,
        callee_item: callee_func.item,
        env_pass,
        ref_pass,
    })
}

fn can_ensure_ref_ty(
    caller_types: &TypeTable,
    callee_types: &TypeTable,
    ref_ty: TypeId,
    expected_pointee: TypeId,
    expected_mutable: bool,
) -> bool {
    if let Some(existing) = caller_types.get(ref_ty) {
        return matches!(
            existing.kind,
            TypeKind::Reference { pointee, mutable }
                if pointee == expected_pointee && mutable == expected_mutable
        ) && existing.js.transparent.is_none();
    }
    let Some(desc) = callee_types.get(ref_ty) else {
        return false;
    };
    matches!(
        desc.kind,
        TypeKind::Reference { pointee, mutable }
            if pointee == expected_pointee && mutable == expected_mutable
    ) && desc.js.transparent.is_none()
        && desc.js.peeled == ref_ty
}

fn can_ensure_tuple1_ty(
    caller_types: &TypeTable,
    callee_types: &TypeTable,
    tuple_ty: TypeId,
    expected_elem: TypeId,
) -> bool {
    if let Some(existing) = caller_types.get(tuple_ty) {
        return matches!(&existing.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]);
    }
    let Some(desc) = callee_types.get(tuple_ty) else {
        return false;
    };
    if !matches!(&desc.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]) {
        return false;
    }
    let ty_available =
        |t: TypeId| t == tuple_ty || t == expected_elem || caller_types.get(t).is_some();
    ty_available(desc.js.peeled)
        && desc.js.transparent.is_none_or(|tf| ty_available(tf.ty))
        && desc.aggregate_fields().iter().all(|f| ty_available(f.ty))
}

fn ensure_scalar_ty_in_interns(
    next_interns: &mut Interns,
    callee_interns: &Interns,
    scalar_ty: TypeId,
    expected: UnboxableScalar,
) -> bool {
    if next_interns.types.get(scalar_ty).is_some() {
        return classify_unboxable_scalar(&next_interns.types, scalar_ty) == Some(expected);
    }
    let Some(desc) = callee_interns.types.get(scalar_ty) else {
        return false;
    };
    if classify_unboxable_scalar(&callee_interns.types, scalar_ty) != Some(expected) {
        return false;
    }
    let mut cloned = desc.clone();
    cloned.name = cloned
        .name
        .and_then(|s| callee_interns.str(s))
        .map(|s| next_interns.intern_str(s));
    next_interns.intern_type(cloned);
    true
}

fn ensure_ref_ty_in_interns(
    next_interns: &mut Interns,
    callee_interns: &Interns,
    ref_ty: TypeId,
    expected_pointee: TypeId,
    expected_mutable: bool,
) -> bool {
    if next_interns.types.get(expected_pointee).is_none() {
        return false;
    }
    if let Some(existing) = next_interns.types.get(ref_ty) {
        return matches!(
            existing.kind,
            TypeKind::Reference { pointee, mutable }
                if pointee == expected_pointee && mutable == expected_mutable
        ) && existing.js.transparent.is_none();
    }
    let Some(desc) = callee_interns.types.get(ref_ty) else {
        return false;
    };
    if !matches!(
        desc.kind,
        TypeKind::Reference { pointee, mutable }
            if pointee == expected_pointee && mutable == expected_mutable
    ) || desc.js.transparent.is_some()
        || desc.js.peeled != ref_ty
    {
        return false;
    }
    let mut cloned = desc.clone();
    cloned.name = cloned
        .name
        .and_then(|s| callee_interns.str(s))
        .map(|s| next_interns.intern_str(s));
    next_interns.intern_type(cloned);
    true
}

fn ensure_tuple1_ty_in_interns(
    next_interns: &mut Interns,
    callee_interns: &Interns,
    tuple_ty: TypeId,
    expected_elem: TypeId,
) -> bool {
    if next_interns.types.get(expected_elem).is_none() {
        return false;
    }
    if let Some(existing) = next_interns.types.get(tuple_ty) {
        return matches!(&existing.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]);
    }
    let Some(desc) = callee_interns.types.get(tuple_ty) else {
        return false;
    };
    if !matches!(&desc.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]) {
        return false;
    }
    if desc.js.peeled != tuple_ty && next_interns.types.get(desc.js.peeled).is_none() {
        return false;
    }
    if desc
        .js
        .transparent
        .is_some_and(|tf| tf.ty != tuple_ty && next_interns.types.get(tf.ty).is_none())
    {
        return false;
    }
    if !desc
        .aggregate_fields()
        .iter()
        .all(|f| f.ty == expected_elem || next_interns.types.get(f.ty).is_some())
    {
        return false;
    }
    let mut cloned = desc.clone();
    cloned.name = cloned
        .name
        .and_then(|s| callee_interns.str(s))
        .map(|s| next_interns.intern_str(s));
    if let Some(fields) = cloned.js.positional_fields_mut() {
        for f in fields.iter_mut() {
            if let FieldKey::Name(s) = f.key {
                let Some(name) = callee_interns.str(s) else {
                    return false;
                };
                f.key = FieldKey::Name(next_interns.intern_str(name));
            }
        }
    }
    next_interns.intern_type(cloned);
    true
}

fn build_box_ref_direct_call(
    candidate: &mut Func,
    types: &TypeTable,
    ids: &SynthIds,
    prepared: &PreparedBoxRef,
    orig_result: Option<ValueId>,
    origin: OriginId,
) -> (Vec<Op>, Op) {
    let plan = &prepared.plan;
    let (scalar_ty, ref_ty, tuple_ty) = match plan.ref_pass {
        RefArgPass::DirectRef { ref_ty, scalar_ty } => (scalar_ty, ref_ty, None),
        RefArgPass::Tuple1Ref {
            tuple_ty,
            ref_ty,
            scalar_ty,
        } => (scalar_ty, ref_ty, Some(tuple_ty)),
    };

    let mut prefix = Vec::with_capacity(8);
    let raw = candidate.push_value(scalar_ty, Carrier::Baseline, origin);
    prefix.push(host_marker_op(
        Some(raw),
        origin,
        ids.base.s_rawfromjs,
        ids.base.s_memo_synth,
        vec![plan.cell],
        10,
    ));

    let tmp_cell = candidate.cells.push(CellDef {
        ty: scalar_ty,
        boxed: true,
        origin,
    });
    prefix.push(Op {
        result: None,
        origin,
        kind: OpKind::CellAlloc(tmp_cell),
    });
    prefix.push(Op {
        result: None,
        origin,
        kind: OpKind::CellStore {
            cell: tmp_cell,
            v: raw,
        },
    });
    let ref_v = candidate.push_value(ref_ty, Carrier::Baseline, origin);
    prefix.push(Op {
        result: Some(ref_v),
        origin,
        kind: OpKind::BorrowView {
            root: Root::Cell(tmp_cell),
            path: Vec::new(),
            mutable: false,
        },
    });

    let second_arg = if let Some(tuple_ty) = tuple_ty {
        let tup = candidate.push_value(tuple_ty, Carrier::Baseline, origin);
        prefix.push(Op {
            result: Some(tup),
            origin,
            kind: OpKind::Aggregate {
                ty: tuple_ty,
                variant: 0,
                active_field: None,
                fields: vec![ref_v],
            },
        });
        tup
    } else {
        ref_v
    };

    let mut call_args = Vec::with_capacity(2);
    match plan.env_pass {
        EnvPass::NoneFnDef => {}
        EnvPass::ByValue => call_args.push(plan.clos),
        EnvPass::ByRef {
            env_ref_ty,
            mutable,
        } => {
            let env_ref = candidate.push_value(env_ref_ty, Carrier::Baseline, origin);
            if types.is_indirect(plan.clos_ty) {
                prefix.push(Op {
                    result: Some(env_ref),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Value(plan.clos),
                        path: Vec::new(),
                        mutable,
                    },
                });
            } else {
                let c = candidate.cells.push(CellDef {
                    ty: plan.clos_ty,
                    boxed: !types.is_zst(plan.clos_ty),
                    origin,
                });
                prefix.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellAlloc(c),
                });
                prefix.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellStore {
                        cell: c,
                        v: plan.clos,
                    },
                });
                prefix.push(Op {
                    result: Some(env_ref),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: Vec::new(),
                        mutable,
                    },
                });
            }
            call_args.push(env_ref);
        }
    }
    call_args.push(second_arg);

    let call_op = Op {
        result: orig_result,
        origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: plan.callee_item,
                link_name: prepared.link_name,
            },
            args: call_args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
    };
    (prefix, call_op)
}

fn collect_fn_sites_for_scalar(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    scalar: UnboxableScalar,
) -> Option<BTreeMap<(RBlockId, usize), SitePlan>> {
    let types = &interns.types;
    let doms = Dominators::of(func);
    let mut sites: BTreeMap<(RBlockId, usize), SitePlan> = BTreeMap::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.all_ops().enumerate() {
            let Some(intr) = call_host_intrinsic(op, interns) else {
                continue;
            };
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            match intr {
                HostIntrinsic::BoxNew
                    if args.len() == 1
                        && classify_unboxable_scalar(types, func.values[args[0]].ty)
                            == Some(scalar) =>
                {
                    let res = op.result?;
                    if !is_host_handle_like(types, func.values[res].ty) {
                        return None;
                    }
                    sites.insert((bi, oi), SitePlan::New { val: args[0] });
                }
                HostIntrinsic::BoxVal if args.len() == 1 => {
                    if let Some(res) = op.result {
                        if classify_unboxable_scalar(types, func.values[res].ty) == Some(scalar) {
                            sites.insert((bi, oi), SitePlan::Val { cell: args[0] });
                        }
                    }
                }
                HostIntrinsic::BoxRef
                    if resolve_borrow_inner(func, interns, table, funcs, items, args)
                        == ResolvedInner::Scalar(scalar) =>
                {
                    let plan = plan_box_ref_site(
                        op,
                        args,
                        scalar,
                        func,
                        interns,
                        UnboxProgramCtx {
                            table,
                            funcs,
                            live,
                            items,
                        },
                    )?;
                    sites.insert((bi, oi), SitePlan::Ref(plan));
                }
                _ => {}
            }
        }
    }

    Some(sites)
}

#[cfg(test)]
pub(super) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    run_with_count(table, funcs, live, items).0
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program fail-closed audit across all live functions followed by atomic per-scalar transactional rewrite"
)]
pub(super) fn run_with_count(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeSet<JsName>, u32) {
    let mut seen_scalars: BTreeSet<UnboxableScalar> = BTreeSet::new();
    let mut disqualified: BTreeSet<UnboxableScalar> = BTreeSet::new();
    let mut scalar_fns: BTreeMap<UnboxableScalar, BTreeSet<JsName>> = BTreeMap::new();

    // Phase 1: Whole-program fail-closed audit across ALL `live` functions.
    for fname in live {
        let Some(item) = table.get(fname) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        let Some(func_res) = funcs.get(fname) else {
            continue;
        };
        // A declined live function cannot be audited or rewritten -> fail closed globally.
        let Ok(func) = func_res else {
            return (BTreeSet::new(), 0);
        };
        let Some(interns) = item.jir.interns() else {
            return (BTreeSet::new(), 0);
        };
        let types = &interns.types;
        let doms = Dominators::of(func);

        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in blk.all_ops() {
                let Some(intr) = call_host_intrinsic(op, interns) else {
                    continue;
                };
                if !matches!(
                    intr,
                    HostIntrinsic::BoxNew
                        | HostIntrinsic::BoxVal
                        | HostIntrinsic::BoxRef
                        | HostIntrinsic::BoxMut
                        | HostIntrinsic::BoxTake
                        | HostIntrinsic::BoxDrop
                        | HostIntrinsic::BoxAlive
                ) {
                    continue;
                }
                let OpKind::Call { args, .. } = &op.kind else {
                    return (BTreeSet::new(), 0);
                };

                match intr {
                    HostIntrinsic::BoxNew => {
                        if args.len() == 1 {
                            match classify_resolved_inner(types, func.values[args[0]].ty) {
                                ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                                ResolvedInner::NonScalar => {}
                                ResolvedInner::Scalar(k) => {
                                    seen_scalars.insert(k);
                                    scalar_fns.entry(k).or_default().insert(fname.clone());
                                    let res_ok = op.result.is_some_and(|res| {
                                        let rty = func.values[res].ty;
                                        let adt_agrees = host_box_adt_inner_ty(types, rty)
                                            .is_none_or(|u| {
                                                classify_unboxable_scalar(types, u) == Some(k)
                                            });
                                        is_host_handle_like(types, rty) && adt_agrees
                                    });
                                    if !res_ok {
                                        disqualified.insert(k);
                                    }
                                }
                            }
                        } else if let Some(&first) = args.first() {
                            // 2-arg `box_replace` or non-standard `BoxNew`: disqualify its scalar.
                            match classify_resolved_inner(types, func.values[first].ty) {
                                ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                                ResolvedInner::NonScalar => {}
                                ResolvedInner::Scalar(k) => {
                                    disqualified.insert(k);
                                }
                            }
                            if let Some(&prev) = args.get(1) {
                                if let Some(u) = host_box_adt_inner_ty(types, func.values[prev].ty)
                                {
                                    if let Some(k2) = classify_unboxable_scalar(types, u) {
                                        disqualified.insert(k2);
                                    }
                                }
                            }
                        } else {
                            return (BTreeSet::new(), 0);
                        }
                    }
                    HostIntrinsic::BoxVal => {
                        if args.len() != 1 {
                            return (BTreeSet::new(), 0);
                        }
                        let adt_inner = host_box_adt_inner_ty(types, func.values[args[0]].ty)
                            .map(|u| classify_resolved_inner(types, u));
                        let Some(res) = op.result else {
                            match adt_inner {
                                Some(ResolvedInner::Scalar(k)) => {
                                    disqualified.insert(k);
                                }
                                Some(ResolvedInner::NonScalar) => {}
                                Some(ResolvedInner::Unknown) | None => return (BTreeSet::new(), 0),
                            }
                            continue;
                        };
                        match classify_resolved_inner(types, func.values[res].ty) {
                            ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                            ResolvedInner::NonScalar => {
                                if let Some(ResolvedInner::Scalar(k)) = adt_inner {
                                    disqualified.insert(k);
                                }
                            }
                            ResolvedInner::Scalar(k) => {
                                seen_scalars.insert(k);
                                scalar_fns.entry(k).or_default().insert(fname.clone());
                                match adt_inner {
                                    None => {}
                                    Some(ResolvedInner::Scalar(ak)) if ak == k => {}
                                    Some(ResolvedInner::Scalar(ak)) => {
                                        disqualified.insert(k);
                                        disqualified.insert(ak);
                                    }
                                    Some(ResolvedInner::NonScalar | ResolvedInner::Unknown) => {
                                        disqualified.insert(k);
                                    }
                                }
                            }
                        }
                    }
                    HostIntrinsic::BoxRef => {
                        match resolve_borrow_inner(func, interns, table, funcs, items, args) {
                            ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                            ResolvedInner::NonScalar => {}
                            ResolvedInner::Scalar(k) => {
                                seen_scalars.insert(k);
                                scalar_fns.entry(k).or_default().insert(fname.clone());
                                if plan_box_ref_site(
                                    op,
                                    args,
                                    k,
                                    func,
                                    interns,
                                    UnboxProgramCtx {
                                        table,
                                        funcs,
                                        live,
                                        items,
                                    },
                                )
                                .is_none()
                                {
                                    disqualified.insert(k);
                                }
                            }
                        }
                    }
                    HostIntrinsic::BoxMut => {
                        match resolve_borrow_inner(func, interns, table, funcs, items, args) {
                            ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                            ResolvedInner::NonScalar => {
                                if let Some(&clos) = args.get(1) {
                                    if let ResolvedInner::Scalar(k) = resolve_closure_param_inner(
                                        types,
                                        interns,
                                        table,
                                        funcs,
                                        items,
                                        func.values[clos].ty,
                                    ) {
                                        disqualified.insert(k);
                                    }
                                }
                            }
                            ResolvedInner::Scalar(k) => {
                                disqualified.insert(k);
                            }
                        }
                    }
                    HostIntrinsic::BoxTake => {
                        if args.len() != 1 {
                            return (BTreeSet::new(), 0);
                        }
                        let from_adt = host_box_adt_inner_ty(types, func.values[args[0]].ty)
                            .map(|u| classify_resolved_inner(types, u));
                        let from_opt = op
                            .result
                            .and_then(|res| {
                                option_some_payload_ty(types, interns, func.values[res].ty)
                            })
                            .map(|u| classify_resolved_inner(types, u));
                        let mut resolved_any = false;
                        for r in [from_adt, from_opt].into_iter().flatten() {
                            match r {
                                ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                                ResolvedInner::NonScalar => resolved_any = true,
                                ResolvedInner::Scalar(k) => {
                                    resolved_any = true;
                                    disqualified.insert(k);
                                }
                            }
                        }
                        if !resolved_any {
                            return (BTreeSet::new(), 0);
                        }
                    }
                    HostIntrinsic::BoxDrop | HostIntrinsic::BoxAlive => {
                        if args.len() != 1 {
                            return (BTreeSet::new(), 0);
                        }
                        let Some(inner) = host_box_adt_inner_ty(types, func.values[args[0]].ty)
                        else {
                            return (BTreeSet::new(), 0);
                        };
                        match classify_resolved_inner(types, inner) {
                            ResolvedInner::Unknown => return (BTreeSet::new(), 0),
                            ResolvedInner::NonScalar => {}
                            ResolvedInner::Scalar(k) => {
                                disqualified.insert(k);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let eligible: BTreeSet<UnboxableScalar> =
        seen_scalars.difference(&disqualified).copied().collect();
    if eligible.is_empty() {
        return (BTreeSet::new(), 0);
    }

    // Phase 2: Atomic per-scalar transactional rewriting.
    let mut touched: BTreeSet<JsName> = BTreeSet::new();
    let mut unboxed_count = 0u32;
    for scalar in eligible {
        let Some(target_fns) = scalar_fns.get(&scalar) else {
            continue;
        };
        if target_fns.is_empty() {
            continue;
        }

        let mut staged: BTreeMap<JsName, (VerifiedFunc<PreAbi>, Interns, BTreeSet<JsName>)> =
            BTreeMap::new();
        let mut all_ok = true;

        for fname in target_fns {
            let (Some(Ok(func)), Some(orig_interns)) = (
                funcs.get(fname),
                table.get(fname).and_then(|it| it.jir.interns()),
            ) else {
                all_ok = false;
                break;
            };
            let Some(sites) =
                collect_fn_sites_for_scalar(func, orig_interns, table, funcs, live, items, scalar)
            else {
                all_ok = false;
                break;
            };
            if sites.is_empty() {
                continue;
            }

            let mut next_interns = orig_interns.clone();
            let ids = ensure_synth_interns(&mut next_interns);
            let mut prepared: BTreeMap<(RBlockId, usize), PreparedSite> = BTreeMap::new();
            let mut extra_refs: BTreeSet<JsName> = BTreeSet::new();
            let mut prep_ok = true;

            for (loc, site) in sites {
                match site {
                    SitePlan::New { val } => {
                        prepared.insert(loc, PreparedSite::New { val });
                    }
                    SitePlan::Val { cell } => {
                        prepared.insert(loc, PreparedSite::Val { cell });
                    }
                    SitePlan::Ref(plan) => {
                        let Some(callee_interns) =
                            table.get(&plan.clos_fn).and_then(|it| it.jir.interns())
                        else {
                            prep_ok = false;
                            break;
                        };
                        let types_ok = match plan.ref_pass {
                            RefArgPass::DirectRef { ref_ty, scalar_ty } => {
                                ensure_scalar_ty_in_interns(
                                    &mut next_interns,
                                    callee_interns,
                                    scalar_ty,
                                    scalar,
                                ) && ensure_ref_ty_in_interns(
                                    &mut next_interns,
                                    callee_interns,
                                    ref_ty,
                                    scalar_ty,
                                    false,
                                )
                            }
                            RefArgPass::Tuple1Ref {
                                tuple_ty,
                                ref_ty,
                                scalar_ty,
                            } => {
                                ensure_scalar_ty_in_interns(
                                    &mut next_interns,
                                    callee_interns,
                                    scalar_ty,
                                    scalar,
                                ) && ensure_ref_ty_in_interns(
                                    &mut next_interns,
                                    callee_interns,
                                    ref_ty,
                                    scalar_ty,
                                    false,
                                ) && ensure_tuple1_ty_in_interns(
                                    &mut next_interns,
                                    callee_interns,
                                    tuple_ty,
                                    ref_ty,
                                )
                            }
                        };
                        let env_ok = match plan.env_pass {
                            EnvPass::NoneFnDef | EnvPass::ByValue => true,
                            EnvPass::ByRef {
                                env_ref_ty,
                                mutable,
                            } => ensure_ref_ty_in_interns(
                                &mut next_interns,
                                callee_interns,
                                env_ref_ty,
                                plan.clos_ty,
                                mutable,
                            ),
                        };
                        if !types_ok || !env_ok {
                            prep_ok = false;
                            break;
                        }
                        let link_name = next_interns.intern_str(plan.clos_fn.as_str());
                        extra_refs.insert(plan.clos_fn.clone());
                        prepared.insert(loc, PreparedSite::Ref(PreparedBoxRef { plan, link_name }));
                    }
                }
            }
            if !prep_ok {
                all_ok = false;
                break;
            }

            let outcome = try_rewrite_func_with_interns(func, &next_interns, |candidate| {
                let n_blocks = candidate.blocks.len();
                for bi_raw in 0..n_blocks {
                    let bi = RBlockId(bi_raw as u32);
                    let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
                    let inv_oi = old_ops.len();
                    let mut new_ops = Vec::with_capacity(old_ops.len() + 4);

                    for (oi, op) in old_ops.into_iter().enumerate() {
                        match prepared.get(&(bi, oi)) {
                            Some(PreparedSite::New { val }) => {
                                new_ops.push(host_marker_op(
                                    op.result,
                                    op.origin,
                                    ids.base.s_rawtojs,
                                    ids.base.s_memo_synth,
                                    vec![*val],
                                    9,
                                ));
                            }
                            Some(PreparedSite::Val { cell }) => {
                                new_ops.push(host_marker_op(
                                    op.result,
                                    op.origin,
                                    ids.base.s_rawfromjs,
                                    ids.base.s_memo_synth,
                                    vec![*cell],
                                    10,
                                ));
                            }
                            Some(PreparedSite::Ref(prep)) => {
                                let (prefix, call_op) = build_box_ref_direct_call(
                                    candidate,
                                    &next_interns.types,
                                    &ids,
                                    prep,
                                    op.result,
                                    op.origin,
                                );
                                new_ops.extend(prefix);
                                new_ops.push(call_op);
                            }
                            None => new_ops.push(op),
                        }
                    }

                    if let Some(site) = prepared.get(&(bi, inv_oi)) {
                        match site {
                            PreparedSite::New { val } => {
                                let RTerm::Invoke {
                                    op: inv, normal, ..
                                } = std::mem::replace(
                                    &mut candidate.blocks[bi].term,
                                    RTerm::Unreachable,
                                )
                                else {
                                    return None;
                                };
                                new_ops.push(host_marker_op(
                                    inv.result,
                                    inv.origin,
                                    ids.base.s_rawtojs,
                                    ids.base.s_memo_synth,
                                    vec![*val],
                                    9,
                                ));
                                candidate.blocks[bi].term = RTerm::Goto(normal);
                            }
                            PreparedSite::Val { cell } => {
                                let RTerm::Invoke {
                                    op: inv, normal, ..
                                } = std::mem::replace(
                                    &mut candidate.blocks[bi].term,
                                    RTerm::Unreachable,
                                )
                                else {
                                    return None;
                                };
                                new_ops.push(host_marker_op(
                                    inv.result,
                                    inv.origin,
                                    ids.base.s_rawfromjs,
                                    ids.base.s_memo_synth,
                                    vec![*cell],
                                    10,
                                ));
                                candidate.blocks[bi].term = RTerm::Goto(normal);
                            }
                            PreparedSite::Ref(prep) => {
                                let (res, origin) = candidate.blocks[bi]
                                    .invoke_op()
                                    .map(|inv| (inv.result, inv.origin))?;
                                let (prefix, call_op) = build_box_ref_direct_call(
                                    candidate,
                                    &next_interns.types,
                                    &ids,
                                    prep,
                                    res,
                                    origin,
                                );
                                new_ops.extend(prefix);
                                let next_inv = InvokeOp::try_from_op(call_op).ok()?;
                                if let RTerm::Invoke { op: inv, .. } =
                                    &mut candidate.blocks[bi].term
                                {
                                    **inv = next_inv;
                                } else {
                                    return None;
                                }
                            }
                        }
                    }

                    candidate.blocks[bi].plain_ops = new_ops;
                }
                Some((
                    (),
                    Evidence::StructuralOnly(
                        "React HostBox scalar unboxing rewrite; structural SSA transformation",
                    ),
                ))
            });

            match outcome {
                TxOutcome::Committed { func: updated, .. } => {
                    staged.insert(fname.clone(), (updated, next_interns, extra_refs));
                }
                TxOutcome::Unchanged | TxOutcome::InvalidIr(_) | TxOutcome::WitnessRejected => {
                    all_ok = false;
                    break;
                }
            }
        }

        if all_ok {
            unboxed_count = unboxed_count.saturating_add(1);
            for (fname, (updated, next_interns, extra_refs)) in staged {
                if let Some(item) = table.get_mut(&fname) {
                    item.jir.use_interns(next_interns);
                    item.refs.extend(extra_refs);
                }
                if let Some(slot) = funcs.get_mut(&fname) {
                    *slot = Ok(updated);
                }
                touched.insert(fname);
            }
        }
    }

    (touched, unboxed_count)
}
