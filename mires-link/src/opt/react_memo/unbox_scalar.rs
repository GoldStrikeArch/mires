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
pub(crate) enum UnboxableScalar {
    Bool,
    Char,
    Int { signed: bool, width: IntWidth },
    Float(FloatWidth),
}

/// Cached whole-program Phase-1 discovery result for scalar `HostBox<T>` unboxing.
#[derive(Clone, Debug, Default)]
pub(crate) struct UnboxScalarPhase1Plan {
    pub(super) eligible: BTreeSet<UnboxableScalar>,
    pub(super) scalar_fns: BTreeMap<UnboxableScalar, BTreeSet<JsName>>,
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

#[cfg(test)]
pub(super) fn run_with_count(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeSet<JsName>, u32) {
    let (touched, count, _) = run_with_count_cached(table, funcs, live, items, None, None);
    (touched, count)
}

#[derive(Clone, Copy)]
pub(super) struct UnboxCacheCtx<'a> {
    pub(super) cache: &'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache,
    pub(super) program_react_equiv: mires_object::jir::hash::Hash128,
    pub(super) items_digest: mires_object::jir::hash::Hash128,
    pub(super) live_digest: mires_object::jir::hash::Hash128,
}

fn hash_unboxable_scalar(h: &mut mires_object::jir::hash::Hasher128, scalar: UnboxableScalar) {
    match scalar {
        UnboxableScalar::Bool => h.write(&[0]),
        UnboxableScalar::Char => h.write(&[1]),
        UnboxableScalar::Int { signed, width } => {
            let w = match width {
                IntWidth::W8 => 0u8,
                IntWidth::W16 => 1,
                IntWidth::W32 => 2,
                IntWidth::W64 => 3,
                IntWidth::W128 => 4,
            };
            h.write(&[2, u8::from(signed), w]);
        }
        UnboxableScalar::Float(fw) => {
            let w = match fw {
                FloatWidth::F16 => 0u8,
                FloatWidth::F32 => 1,
                FloatWidth::F64 => 2,
                FloatWidth::F128 => 3,
            };
            h.write(&[3, w]);
        }
    }
}

enum Phase1FnAudit {
    FailClosed,
    Ok {
        seen: Vec<UnboxableScalar>,
        disq: Vec<UnboxableScalar>,
    },
}

fn audit_phase1_one_fn(
    fname: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> Phase1FnAudit {
    let Some(item) = table.get(fname) else {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    };
    if item.kind != ItemKind::Fn {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    }
    let Some(func_res) = funcs.get(fname) else {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    };
    let Ok(func) = func_res else {
        return Phase1FnAudit::FailClosed;
    };
    let Some(interns) = item.jir.interns() else {
        return Phase1FnAudit::FailClosed;
    };
    let has_box_intr = func.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                call_host_intrinsic(op, interns),
                Some(
                    HostIntrinsic::BoxNew
                        | HostIntrinsic::BoxVal
                        | HostIntrinsic::BoxRef
                        | HostIntrinsic::BoxMut
                        | HostIntrinsic::BoxTake
                        | HostIntrinsic::BoxDrop
                        | HostIntrinsic::BoxAlive
                )
            )
        })
    });
    if !has_box_intr {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    }
    let types = &interns.types;
    let doms = Dominators::of(func);
    let mut seen: Vec<UnboxableScalar> = Vec::new();
    let mut disq: Vec<UnboxableScalar> = Vec::new();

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
                return Phase1FnAudit::FailClosed;
            };
            match intr {
                HostIntrinsic::BoxNew => {
                    if args.len() == 1 {
                        match classify_resolved_inner(types, func.values[args[0]].ty) {
                            ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                            ResolvedInner::NonScalar => {}
                            ResolvedInner::Scalar(k) => {
                                seen.push(k);
                                let res_ok = op.result.is_some_and(|res| {
                                    let rty = func.values[res].ty;
                                    let adt_agrees =
                                        host_box_adt_inner_ty(types, rty).is_none_or(|u| {
                                            classify_unboxable_scalar(types, u) == Some(k)
                                        });
                                    is_host_handle_like(types, rty) && adt_agrees
                                });
                                if !res_ok {
                                    disq.push(k);
                                }
                            }
                        }
                    } else if let Some(&first) = args.first() {
                        match classify_resolved_inner(types, func.values[first].ty) {
                            ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                            ResolvedInner::NonScalar => {}
                            ResolvedInner::Scalar(k) => disq.push(k),
                        }
                        if let Some(&prev) = args.get(1) {
                            if let Some(u) = host_box_adt_inner_ty(types, func.values[prev].ty) {
                                if let Some(k2) = classify_unboxable_scalar(types, u) {
                                    disq.push(k2);
                                }
                            }
                        }
                    } else {
                        return Phase1FnAudit::FailClosed;
                    }
                }
                HostIntrinsic::BoxVal => {
                    if args.len() != 1 {
                        return Phase1FnAudit::FailClosed;
                    }
                    let adt_inner = host_box_adt_inner_ty(types, func.values[args[0]].ty)
                        .map(|u| classify_resolved_inner(types, u));
                    let Some(res) = op.result else {
                        match adt_inner {
                            Some(ResolvedInner::Scalar(k)) => disq.push(k),
                            Some(ResolvedInner::NonScalar) => {}
                            Some(ResolvedInner::Unknown) | None => {
                                return Phase1FnAudit::FailClosed;
                            }
                        }
                        continue;
                    };
                    match classify_resolved_inner(types, func.values[res].ty) {
                        ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                        ResolvedInner::NonScalar => {
                            if let Some(ResolvedInner::Scalar(k)) = adt_inner {
                                disq.push(k);
                            }
                        }
                        ResolvedInner::Scalar(k) => {
                            seen.push(k);
                            match adt_inner {
                                None => {}
                                Some(ResolvedInner::Scalar(ak)) if ak == k => {}
                                Some(ResolvedInner::Scalar(ak)) => {
                                    disq.push(k);
                                    disq.push(ak);
                                }
                                Some(ResolvedInner::NonScalar | ResolvedInner::Unknown) => {
                                    disq.push(k);
                                }
                            }
                        }
                    }
                }
                HostIntrinsic::BoxRef => {
                    match resolve_borrow_inner(func, interns, table, funcs, items, args) {
                        ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                        ResolvedInner::NonScalar => {}
                        ResolvedInner::Scalar(k) => {
                            seen.push(k);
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
                                disq.push(k);
                            }
                        }
                    }
                }
                HostIntrinsic::BoxMut => {
                    match resolve_borrow_inner(func, interns, table, funcs, items, args) {
                        ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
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
                                    disq.push(k);
                                }
                            }
                        }
                        ResolvedInner::Scalar(k) => disq.push(k),
                    }
                }
                HostIntrinsic::BoxTake => {
                    if args.len() != 1 {
                        return Phase1FnAudit::FailClosed;
                    }
                    let from_adt = host_box_adt_inner_ty(types, func.values[args[0]].ty)
                        .map(|u| classify_resolved_inner(types, u));
                    let from_opt = op
                        .result
                        .and_then(|res| option_some_payload_ty(types, interns, func.values[res].ty))
                        .map(|u| classify_resolved_inner(types, u));
                    let mut resolved_any = false;
                    for r in [from_adt, from_opt].into_iter().flatten() {
                        match r {
                            ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                            ResolvedInner::NonScalar => resolved_any = true,
                            ResolvedInner::Scalar(k) => {
                                resolved_any = true;
                                disq.push(k);
                            }
                        }
                    }
                    if !resolved_any {
                        return Phase1FnAudit::FailClosed;
                    }
                }
                HostIntrinsic::BoxDrop | HostIntrinsic::BoxAlive => {
                    if args.len() != 1 {
                        return Phase1FnAudit::FailClosed;
                    }
                    let Some(inner) = host_box_adt_inner_ty(types, func.values[args[0]].ty) else {
                        return Phase1FnAudit::FailClosed;
                    };
                    match classify_resolved_inner(types, inner) {
                        ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                        ResolvedInner::NonScalar => {}
                        ResolvedInner::Scalar(k) => disq.push(k),
                    }
                }
                _ => {}
            }
        }
    }
    Phase1FnAudit::Ok { seen, disq }
}

fn compute_phase1_plan(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> UnboxScalarPhase1Plan {
    let live_vec: Vec<&JsName> = live.iter().collect();
    let results: Vec<(&JsName, Phase1FnAudit)> =
        if live_vec.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&live_vec, |&fname| {
                (fname, audit_phase1_one_fn(fname, table, funcs, live, items))
            })
        } else {
            live_vec
                .iter()
                .map(|&fname| (fname, audit_phase1_one_fn(fname, table, funcs, live, items)))
                .collect()
        };
    let mut seen_scalars: BTreeSet<UnboxableScalar> = BTreeSet::new();
    let mut disqualified: BTreeSet<UnboxableScalar> = BTreeSet::new();
    let mut scalar_fns: BTreeMap<UnboxableScalar, BTreeSet<JsName>> = BTreeMap::new();
    for (fname, res) in results {
        match res {
            Phase1FnAudit::FailClosed => return UnboxScalarPhase1Plan::default(),
            Phase1FnAudit::Ok { seen, disq } => {
                for k in seen {
                    seen_scalars.insert(k);
                    scalar_fns.entry(k).or_default().insert(fname.clone());
                }
                for k in disq {
                    disqualified.insert(k);
                }
            }
        }
    }
    let eligible: BTreeSet<UnboxableScalar> =
        seen_scalars.difference(&disqualified).copied().collect();
    if eligible.is_empty() {
        return UnboxScalarPhase1Plan::default();
    }
    scalar_fns.retain(|k, _| eligible.contains(k));
    UnboxScalarPhase1Plan {
        eligible,
        scalar_fns,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program fail-closed audit across all live functions followed by atomic per-scalar transactional rewrite with optional daemon cache"
)]
pub(super) fn run_with_count_cached(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    cache_ctx: Option<UnboxCacheCtx<'_>>,
    mut digest_state: Option<&mut super::ReactDigestState<'_>>,
) -> (BTreeSet<JsName>, u32, BTreeMap<JsName, BTreeSet<JsName>>) {
    use crate::link::thin_lto::stage2::post_o_cache::CachedReactUnboxFnResult;
    use mires_object::jir::hash::{Hash128, Hasher128};
    use std::sync::Arc;

    // Phase 1: Whole-program fail-closed audit across ALL `live` functions (parallel + cached).
    let plan: Arc<UnboxScalarPhase1Plan> = if let Some(ctx) = cache_ctx {
        let mut kh = Hasher128::new();
        kh.write(b"mires.react.unbox_plan.v1\0");
        kh.write(&ctx.program_react_equiv.to_bytes());
        kh.write(&ctx.items_digest.to_bytes());
        kh.write(&ctx.live_digest.to_bytes());
        let plan_key = kh.finish();
        if let Some(hit) = ctx.cache.get_react_unbox_plan(plan_key) {
            hit
        } else {
            let computed = Arc::new(compute_phase1_plan(table, funcs, live, items));
            ctx.cache
                .insert_react_unbox_plan(plan_key, Arc::clone(&computed));
            computed
        }
    } else {
        Arc::new(compute_phase1_plan(table, funcs, live, items))
    };

    if plan.eligible.is_empty() {
        return (BTreeSet::new(), 0, BTreeMap::new());
    }

    // Phase 2: Atomic per-scalar transactional rewriting with per-function caching.
    let mut touched: BTreeSet<JsName> = BTreeSet::new();
    let mut extra_refs_added: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    let mut unboxed_count = 0u32;
    for &scalar in &plan.eligible {
        let Some(target_fns) = plan.scalar_fns.get(&scalar) else {
            continue;
        };
        if target_fns.is_empty() {
            continue;
        }

        type StagedUnboxFn = (VerifiedFunc<PreAbi>, Arc<Interns>, BTreeSet<JsName>);
        let mut staged: BTreeMap<JsName, StagedUnboxFn> = BTreeMap::new();
        let mut all_ok = true;
        let mut to_cache: Vec<(Hash128, CachedReactUnboxFnResult)> = Vec::new();

        let target_vec: Vec<&JsName> = target_fns.iter().collect();
        let fn_keys: Vec<Option<Hash128>> =
            if let (Some(ctx), Some(ds)) = (cache_ctx, digest_state.as_deref()) {
                target_vec
                    .iter()
                    .map(|&fname| {
                        let local_raw = ds.local_raw_of(fname)?;
                        let policy = funcs
                            .get(fname)
                            .and_then(|r| r.as_ref().ok())
                            .map(VerifiedFunc::carrier_policy)?;
                        let mut kh = Hasher128::new();
                        kh.write(b"mires.react.unbox_fn.v3\0");
                        kh.write(&local_raw.to_bytes());
                        crate::link::thin_lto::stage2::post_o_cache::hash_carrier_policy(
                            &mut kh, policy,
                        );
                        hash_unboxable_scalar(&mut kh, scalar);
                        kh.write(&ctx.items_digest.to_bytes());
                        kh.write(&ctx.program_react_equiv.to_bytes());
                        kh.write(&ctx.live_digest.to_bytes());
                        Some(kh.finish())
                    })
                    .collect()
            } else {
                vec![None; target_vec.len()]
            };
        let cached_hits = if let Some(ctx) = cache_ctx {
            let probe: Vec<Hash128> = fn_keys.iter().copied().flatten().collect();
            ctx.cache.get_react_unbox_fn_batch(&probe)
        } else {
            Vec::new()
        };
        let mut hit_iter = cached_hits.into_iter();

        for (&fname, key_opt) in target_vec.iter().zip(fn_keys) {
            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
            if let Some(entry) = hit {
                match entry {
                    CachedReactUnboxFnResult::NoSites => continue,
                    CachedReactUnboxFnResult::Failed => {
                        all_ok = false;
                        break;
                    }
                    CachedReactUnboxFnResult::Rewritten {
                        func: cached_fn,
                        interns: cached_ins,
                        extra_refs,
                        input_raw_hash,
                    } => {
                        let ins_safe = table.get(fname).is_some_and(|item| {
                            if matches!(item.jir, crate::item::LinkJir::Decoded { .. }) {
                                return digest_state
                                    .as_deref()
                                    .and_then(|ds| ds.raw_of(fname, table, funcs))
                                    == Some(input_raw_hash);
                            }
                            if let Some(origins) = item.jir.origins() {
                                let Some(cur_ins) = item.jir.interns() else {
                                    return false;
                                };
                                return mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                    Some(origins),
                                    &cached_ins,
                                ) == mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                    Some(origins),
                                    cur_ins,
                                );
                            }
                            true
                        });
                        if ins_safe {
                            staged.insert(
                                fname.clone(),
                                ((*cached_fn).clone(), cached_ins, extra_refs),
                            );
                            continue;
                        }
                    }
                }
            }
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
                if let Some(k) = key_opt {
                    to_cache.push((k, CachedReactUnboxFnResult::Failed));
                }
                all_ok = false;
                break;
            };
            if sites.is_empty() {
                if let Some(k) = key_opt {
                    to_cache.push((k, CachedReactUnboxFnResult::NoSites));
                }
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
                    let ins_arc = Arc::new(next_interns);
                    if let (Some(k), Some(input_raw_hash)) = (
                        key_opt,
                        digest_state
                            .as_deref()
                            .and_then(|ds| ds.raw_of(fname, table, funcs)),
                    ) {
                        to_cache.push((
                            k,
                            CachedReactUnboxFnResult::Rewritten {
                                func: Arc::new(updated.clone()),
                                interns: Arc::clone(&ins_arc),
                                extra_refs: extra_refs.clone(),
                                input_raw_hash,
                            },
                        ));
                    }
                    staged.insert(fname.clone(), (updated, ins_arc, extra_refs));
                }
                TxOutcome::Unchanged | TxOutcome::InvalidIr(_) | TxOutcome::WitnessRejected => {
                    if let Some(k) = key_opt {
                        to_cache.push((k, CachedReactUnboxFnResult::Failed));
                    }
                    all_ok = false;
                    break;
                }
            }
        }
        if let Some(ctx) = cache_ctx {
            if !to_cache.is_empty() {
                ctx.cache.insert_react_unbox_fn_batch(to_cache);
            }
        }

        if all_ok {
            unboxed_count = unboxed_count.saturating_add(1);
            let mut scalar_touched = BTreeSet::new();
            for (fname, (updated, next_interns, extra_refs)) in staged {
                if !extra_refs.is_empty() {
                    extra_refs_added
                        .entry(fname.clone())
                        .or_default()
                        .extend(extra_refs.iter().cloned());
                }
                if let Some(item) = table.get_mut(&fname) {
                    item.jir.use_shared_interns(next_interns);
                    item.refs.extend(extra_refs);
                }
                if let Some(slot) = funcs.get_mut(&fname) {
                    *slot = Ok(updated);
                }
                scalar_touched.insert(fname.clone());
                touched.insert(fname);
            }
            if let Some(ds) = digest_state.as_deref_mut() {
                ds.update_touched_local(&scalar_touched, table, funcs);
            }
        }
    }

    (touched, unboxed_count, extra_refs_added)
}
