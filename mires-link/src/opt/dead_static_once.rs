//! Whole-program constant folding for never-written scalar `static`s and non-escaping
//! `js_once` cells (write-only `WeakMap`/`Map` elimination and constant-property folding).
//!
//! Runs in Stage 2 after Phase O inlining so inlined atomic loads (`AtomicBool::load` ->
//! `atomic_load_*`) and `js_once` call sites are visible in JIR-R SSA. Every transformation
//! is strictly fail-closed: any static or `js_once` cell with an unanalyzed, escaping, or
//! mutating/reading use is disqualified.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::block::{slot_name, Block};
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
use mires_marker_abi::host::{HostIntrinsic, HOST_PREFIX};
use mires_object::index_vec::IndexVec;
use mires_object::item::ItemKind;
use mires_object::jir::semantic::{
    BinaryOp, Body, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, GlobalReference,
    HostPayload, ItemId, StaticPath, StaticRef, StaticStep, TypeId, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, EnumTagLayout, FieldKey, TypeDescriptor, TypeKind, TypeTable,
};

use crate::item::{JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::dce;
use crate::opt::dynamic_witness::{self, StaticFoldShadowSite};
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;
use crate::opts::Opts;
use crate::plan::flat_i64_array::compute_post_o_ir_live_set;

/// Runs whole-program never-written scalar static folding followed by non-escaping `js_once`
/// write-only `WeakMap`/`Map` and constant-property elimination. Returns the set of modified
/// function names.
pub(crate) fn run(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    let empty_bodies = BTreeMap::new();
    let mut touched = BTreeSet::new();

    // Round 1: fold loads from never-written scalar statics (including `AtomicBool` / `AtomicUsize`
    // / `UnsafeCell`-wrapped scalar statics) so guarded branches collapse before `js_once` analysis.
    let live_r1 = compute_post_o_ir_live_set(table, funcs, &empty_bodies, live, opts);
    let static_touched = fold_never_written_scalar_statics(table, funcs, &live_r1, opts);
    touched.extend(static_touched);

    // Round 2: recompute live set after dead branches collapse, then eliminate write-only
    // `js_once` `WeakMap`/`Map` registrations and fold constant-property `js_once` objects.
    let live_r2 = if touched.is_empty() {
        live_r1
    } else {
        compute_post_o_ir_live_set(table, funcs, &empty_bodies, live, opts)
    };
    let once_touched = optimize_js_once_cells(table, funcs, &live_r2, opts, items);
    touched.extend(once_touched);

    touched
}

// -------------------------------------------------------------------------------------------------
// Part 1: Never-written scalar static constant-folding
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ScalarStaticCandidate {
    bits: u128,
    bytes: u8,
}

fn is_scalar_kind(kind: &TypeKind) -> bool {
    matches!(
        kind,
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_)
    )
}

fn single_non_zst_zero_offset_field(types: &TypeTable, ty: TypeId) -> Option<(u32, TypeId)> {
    if let Some(tf) = types.transparent_field(ty) {
        if tf.ty != ty
            && types.get(ty).and_then(|d| d.layout.size())
                == types.get(tf.ty).and_then(|d| d.layout.size())
        {
            return Some((tf.field, tf.ty));
        }
        return None;
    }
    let desc = types.get(ty)?;
    let root_size = desc.layout.size()?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut single: Option<(u32, TypeId, u64)> = None;
            for (idx, f) in fields.iter().enumerate() {
                if types.is_zst(f.ty) {
                    continue;
                }
                if single.is_some() {
                    return None;
                }
                single = Some((idx as u32, f.ty, f.offset));
            }
            let (idx, fty, offset) = single?;
            if offset == 0
                && fty != ty
                && types.get(fty).and_then(|d| d.layout.size()) == Some(root_size)
            {
                Some((idx, fty))
            } else {
                None
            }
        }
        TypeKind::Tuple(elems) => {
            if !desc.js.fields.is_empty() {
                let mut single: Option<(u32, TypeId, u64)> = None;
                for (idx, f) in desc.js.fields.iter().enumerate() {
                    if types.is_zst(f.ty) {
                        continue;
                    }
                    if single.is_some() {
                        return None;
                    }
                    single = Some((idx as u32, f.ty, f.offset));
                }
                let (idx, fty, offset) = single?;
                if offset == 0
                    && fty != ty
                    && types.get(fty).and_then(|d| d.layout.size()) == Some(root_size)
                {
                    Some((idx, fty))
                } else {
                    None
                }
            } else if elems.len() == 1
                && elems[0] != ty
                && types.get(elems[0]).and_then(|d| d.layout.size()) == Some(root_size)
            {
                Some((0, elems[0]))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_scalar_static_init(
    types: &TypeTable,
    mut ty: TypeId,
    mut tree: &ConstTree,
) -> Option<(u128, u8)> {
    let root_size = types.get(ty).and_then(|d| d.layout.size())?;
    for _ in 0..8 {
        match tree {
            ConstTree::Scalar { bits, bytes } => {
                // Step through both transparent wrappers and single-non-ZST zero-offset
                // wrappers (e.g. `#[repr(C)] Align1<u8>`) when `ConstTree` already collapsed
                // inner wrapper layers down to a scalar.
                let mut cur = ty;
                for _ in 0..8 {
                    let peeled = types.peeled(cur);
                    let desc = types.get(peeled)?;
                    if is_scalar_kind(&desc.kind)
                        && desc.layout.size() == Some(u64::from(*bytes))
                        && root_size == u64::from(*bytes)
                    {
                        return Some((*bits, *bytes));
                    }
                    let (_, next_ty) = single_non_zst_zero_offset_field(types, peeled)?;
                    if next_ty == cur || next_ty == peeled {
                        return None;
                    }
                    cur = next_ty;
                }
                return None;
            }
            ConstTree::Aggregate(fields) => {
                // `ConstTree` peels `#[repr(transparent)]` wrappers (such as `UnsafeCell<T>`
                // inside `core::sync::atomic::Atomic<T> { v: UnsafeCell<Align1<u8>> }`) before
                // emitting an inner `Aggregate`, so prefer stepping from `types.peeled(ty)` when
                // it has a single-non-ZST zero-offset field, falling back to `ty` when a wrapper
                // itself emitted an explicit `Aggregate`.
                let peeled = types.peeled(ty);
                let (field_idx, next_ty) = if peeled != ty {
                    single_non_zst_zero_offset_field(types, peeled)
                        .or_else(|| single_non_zst_zero_offset_field(types, ty))?
                } else {
                    single_non_zst_zero_offset_field(types, ty)?
                };
                let next = fields.get(field_idx as usize)?;
                ty = next_ty;
                tree = next;
            }
            _ => return None,
        }
    }
    None
}

fn is_atomic_load_intrinsic(name: &str) -> bool {
    name == "atomic_load" || name.starts_with("atomic_load_")
}

fn is_thin_ptr_ty(types: &TypeTable, ty: TypeId) -> bool {
    let desc = match types.get(types.peeled(ty)) {
        Some(d) => d,
        None => return false,
    };
    let pointee = match desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => pointee,
        _ => return false,
    };
    types
        .get(types.peeled(pointee))
        .is_some_and(|pt| pt.layout.is_sized())
}

/// Whether `path` is `[Proj::Deref, Proj::Field*]` stepping strictly through zero-offset
/// single-non-ZST wrapper fields (`AtomicBool -> UnsafeCell<u8> -> u8`).
fn is_zero_offset_transparent_deref_path(
    types: &TypeTable,
    base_ptr_ty: TypeId,
    path: &[Proj],
) -> bool {
    let [Proj::Deref, rest @ ..] = path else {
        return false;
    };
    let Some(mut cur_ty) = types.pointee(base_ptr_ty) else {
        return false;
    };
    for step in rest {
        let Proj::Field { field, ty } = *step else {
            return false;
        };
        let Some((tf_field, tf_ty)) = single_non_zst_zero_offset_field(types, cur_ty) else {
            return false;
        };
        if tf_field != field || tf_ty != ty {
            return false;
        }
        cur_ty = ty;
    }
    true
}

fn match_zero_offset_single_static_step(
    s_interns: &Interns,
    cur_ty: TypeId,
    caller_interns: &Interns,
    step: StaticStep,
) -> Option<TypeId> {
    let (field_idx, next_ty) = single_non_zst_zero_offset_field(&s_interns.types, cur_ty)?;
    let desc = s_interns.types.get(cur_ty)?;
    match step {
        StaticStep::Field(step_name_id) => {
            let wanted = caller_interns.str(step_name_id)?;
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                    ..
                } => fields.as_slice(),
                _ => return None,
            };
            let f = fields.get(field_idx as usize)?;
            if f.offset != 0 {
                return None;
            }
            let name_matches = match f.key {
                FieldKey::Name(id) => s_interns.str(id) == Some(wanted),
                FieldKey::Index(i) => wanted == format!("_{i}"),
                FieldKey::Transparent => false,
            };
            name_matches.then_some(next_ty)
        }
        StaticStep::Index(idx) => match &desc.kind {
            TypeKind::Tuple(_) => (field_idx == idx).then_some(next_ty),
            TypeKind::Array { length: 1, element } => (idx == 0).then_some(*element),
            _ => None,
        },
    }
}

fn is_zero_offset_transparent_static_field_path(
    table: &BTreeMap<JsName, LinkItem>,
    cname: &JsName,
    caller_interns: &Interns,
    path: &StaticPath,
    res_ty: TypeId,
    expected_bytes: u8,
) -> bool {
    let Some(static_item) = table.get(cname) else {
        return false;
    };
    let (Some(s_body), Some(s_interns)) = (
        static_item.jir.body().and_then(Body::as_static),
        static_item.jir.interns(),
    ) else {
        return false;
    };
    let mut cur_ty = s_body.ty;
    for &step in path.iter() {
        let mut matched = None;
        for _ in 0..4 {
            if let Some(next_ty) =
                match_zero_offset_single_static_step(s_interns, cur_ty, caller_interns, step)
            {
                matched = Some(next_ty);
                break;
            }
            if !s_interns.types.crosses_transparent_union(cur_ty) {
                if let Some(tf) = s_interns.types.transparent_field(cur_ty) {
                    if tf.ty != cur_ty {
                        cur_ty = tf.ty;
                        continue;
                    }
                }
            }
            break;
        }
        let Some(next_ty) = matched else {
            return false;
        };
        cur_ty = next_ty;
    }
    let expected_size = Some(u64::from(expected_bytes));
    is_thin_ptr_ty(&caller_interns.types, res_ty)
        && caller_interns
            .types
            .pointee(res_ty)
            .and_then(|pt| caller_interns.types.get(pt))
            .and_then(|d| d.layout.size())
            == expected_size
        && s_interns.types.get(cur_ty).and_then(|d| d.layout.size()) == expected_size
}

fn mask_scalar_bits(bits: u128, bytes: u8) -> u128 {
    let bit_width = u32::from(bytes) * 8;
    if bit_width >= 128 {
        bits
    } else {
        bits & ((1u128 << bit_width) - 1)
    }
}

fn scalar_variant_from_desc(table: &TypeTable, desc: &TypeDescriptor, bits: u128) -> Option<u32> {
    let peeled_desc = if desc.js.peeled == desc.id {
        desc
    } else {
        table.get(desc.js.peeled)?
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum {
            variants,
            tag_layout,
            ..
        },
        ..
    } = &peeled_desc.kind
    else {
        return None;
    };
    match tag_layout {
        EnumTagLayout::Niche(niche) => Some(crate::lower::js::value::niche_variant(
            table, variants, niche, bits,
        )),
        EnumTagLayout::Direct(width) => variants
            .iter()
            .position(|variant| width.truncate(variant.logical_discr as u128) == bits)
            .map(|pos| pos as u32),
        EnumTagLayout::None => None,
    }
}

#[derive(Clone, Copy, Debug)]
enum ConstArg {
    Scalar { bits: u128, bytes: u8 },
    EnumVariant { logical_discr: u128 },
}

fn const_arg_from_op(types: &TypeTable, ty: TypeId, kind: &OpKind) -> Option<ConstArg> {
    match kind {
        OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
            let desc = types.get(ty)?;
            let peeled = types.get(types.peeled(ty))?;
            if is_scalar_kind(&peeled.kind) && peeled.layout.size() == Some(u64::from(*bytes)) {
                return Some(ConstArg::Scalar {
                    bits: *bits,
                    bytes: *bytes,
                });
            }
            if desc.js.transparent.is_none() {
                if let Some(variant) = scalar_variant_from_desc(types, desc, *bits) {
                    if let Some(discr) = types.logical_discriminant(types.peeled(ty), variant) {
                        return Some(ConstArg::EnumVariant {
                            logical_discr: discr as u128,
                        });
                    }
                }
            }
            None
        }
        OpKind::Const(ConstTree::Variant { variant, fields }) if fields.is_empty() => {
            let discr = types.logical_discriminant(types.peeled(ty), *variant)?;
            Some(ConstArg::EnumVariant {
                logical_discr: discr as u128,
            })
        }
        OpKind::Aggregate {
            variant, fields, ..
        } if fields.is_empty() => {
            let discr = types.logical_discriminant(types.peeled(ty), *variant)?;
            Some(ConstArg::EnumVariant {
                logical_discr: discr as u128,
            })
        }
        _ => None,
    }
}

fn const_arg_of(
    func: &Func,
    types: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<ConstArg> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = &func.blocks[bi].plain_ops[oi];
        if let Some(carg) = const_arg_from_op(types, func.values[v].ty, &op.kind) {
            return Some(carg);
        }
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let tf = types.transparent_field(func.values[v].ty)?;
                v = *fields.get(tf.field as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let tf = types.transparent_field(func.values[*base].ty)?;
                if tf.field != *field {
                    return None;
                }
                v = *base;
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `callee_func` is a single-block pure transparent pointer projector
/// (e.g., `UnsafeCell::get` / `as_ptr`) that returns a zero-offset thin pointer derived solely
/// from `ptr_param_idx` without reading, writing, or escaping it.
fn is_transparent_ptr_projector(
    callee_func: &Func,
    callee_interns: &Interns,
    ptr_param_idx: usize,
) -> bool {
    if callee_func.blocks.len() != 1 {
        return false;
    }
    let block = &callee_func.blocks[RBlockId(0)];
    let RTerm::Return(Some(ret_val)) = block.term else {
        return false;
    };
    let Some(&ptr_param) = callee_func.params().get(ptr_param_idx) else {
        return false;
    };
    let types = &callee_interns.types;
    let param_ty = callee_func.values[ptr_param].ty;
    let ret_ty = callee_func.values[ret_val].ty;
    if !is_thin_ptr_ty(types, param_ty) || !is_thin_ptr_ty(types, ret_ty) {
        return false;
    }
    let param_pt_size = types
        .pointee(param_ty)
        .and_then(|pt| types.get(pt))
        .and_then(|d| d.layout.size());
    let ret_pt_size = types
        .pointee(ret_ty)
        .and_then(|pt| types.get(pt))
        .and_then(|d| d.layout.size());
    if param_pt_size.is_none() || param_pt_size != ret_pt_size {
        return false;
    }

    let mut is_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, callee_func.values.len());
    is_ptr[ptr_param] = true;

    for op in &block.plain_ops {
        let mut uses_ptr = false;
        op.kind.for_each_use(|v| {
            if is_ptr[v] {
                uses_ptr = true;
            }
        });
        if !uses_ptr {
            let pure_non_ptr = matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Field { .. }
                    | OpKind::Cast {
                        kind: CastKind::PtrToPtr
                            | CastKind::Transmute
                            | CastKind::Subtype
                            | CastKind::PointerCoercion,
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            );
            if !pure_non_ptr {
                return false;
            }
            continue;
        }
        let Some(res) = op.result else {
            return false;
        };
        let propagates = match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => is_ptr[*src],
            OpKind::BorrowView {
                root: Root::Value(src),
                mutable: false,
                path,
            }
            | OpKind::RawView {
                root: Root::Value(src),
                path,
                ..
            } => {
                is_ptr[*src]
                    && is_zero_offset_transparent_deref_path(
                        types,
                        callee_func.values[*src].ty,
                        path,
                    )
            }
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::Subtype
                    | CastKind::PointerCoercion,
                v: src,
                from,
                to,
            } => is_ptr[*src] && is_thin_ptr_ty(types, *from) && is_thin_ptr_ty(types, *to),
            OpKind::Aggregate { fields, .. } => types
                .transparent_field(callee_func.values[res].ty)
                .and_then(|tf| fields.get(tf.field as usize).copied())
                .is_some_and(|v| is_ptr[v]),
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                is_ptr[*base]
                    && types
                        .transparent_field(callee_func.values[*base].ty)
                        .is_some_and(|tf| tf.field == *field)
            }
            _ => false,
        };
        if !propagates {
            return false;
        }
        is_ptr[res] = true;
    }

    is_ptr[ret_val]
}

#[derive(Clone, Copy, Debug)]
enum ReaderAbsVal {
    Unknown,
    StaticPtr,
    Scalar { bits: u128, bytes: u8 },
    EnumVariant { logical_discr: u128 },
}

fn scalar_matches_ty(types: &TypeTable, ty: TypeId, bits: u128, bytes: u8) -> bool {
    let Some(desc) = types.get(types.peeled(ty)) else {
        return false;
    };
    is_scalar_kind(&desc.kind)
        && desc.layout.size() == Some(u64::from(bytes))
        && (!matches!(desc.kind, TypeKind::Bool) || bits <= 1)
}

/// Abstractly evaluates a direct call to `callee_name` passing a thin pointer to a candidate
/// never-written scalar static at `ptr_param_idx` and known constant arguments `const_args`.
///
/// Strictly fail-closed: follows only deterministic acyclic paths decided by `const_args`,
/// proving every executed op is pure and read-only (never writes, escapes, panics, or unwinds)
/// and returns a constant scalar `(bits, bytes)`.
fn eval_pure_scalar_reader_call(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    callee_name: &JsName,
    ptr_param_idx: usize,
    static_cand: ScalarStaticCandidate,
    const_args: &[(usize, ConstArg)],
    depth: u8,
) -> Option<(u128, u8)> {
    const MAX_BLOCKS: usize = 16;
    const MAX_OPS: usize = 128;

    let (Some(Ok(func)), Some(interns)) = (
        funcs.get(callee_name),
        table.get(callee_name).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    let types = &interns.types;
    let &ptr_param = func.params().get(ptr_param_idx)?;
    if !is_thin_ptr_ty(types, func.values[ptr_param].ty) {
        return None;
    }

    let mut abs: IndexVec<ValueId, ReaderAbsVal> =
        IndexVec::from_elem(ReaderAbsVal::Unknown, func.values.len());
    abs[ptr_param] = ReaderAbsVal::StaticPtr;
    for &(idx, carg) in const_args {
        if idx != ptr_param_idx {
            if let Some(&param) = func.params().get(idx) {
                abs[param] = match carg {
                    ConstArg::Scalar { bits, bytes } => ReaderAbsVal::Scalar { bits, bytes },
                    ConstArg::EnumVariant { logical_discr } => {
                        ReaderAbsVal::EnumVariant { logical_discr }
                    }
                };
            }
        }
    }

    let mut cur_bb = RBlockId(0);
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut ops_executed = 0usize;

    while visited.len() < MAX_BLOCKS {
        if !visited.insert(cur_bb) {
            return None;
        }
        let block = &func.blocks[cur_bb];
        for op in &block.plain_ops {
            ops_executed += 1;
            if ops_executed > MAX_OPS {
                return None;
            }
            let next_val =
                eval_reader_op(table, funcs, func, interns, op, &abs, static_cand, depth)?;
            if let Some(res) = op.result {
                abs[res] = next_val;
            }
        }

        match &block.term {
            RTerm::Return(Some(rv)) => {
                let ReaderAbsVal::Scalar { bits, bytes } = abs[*rv] else {
                    return None;
                };
                if func.values[*rv].carrier != Carrier::Baseline
                    || !scalar_matches_ty(types, func.sig.result, bits, bytes)
                {
                    return None;
                }
                return Some((bits, bytes));
            }
            RTerm::Goto(target) => {
                let next_params = &func.blocks[target.block].params;
                if target.args.len() != next_params.len() {
                    return None;
                }
                let incoming: Vec<ReaderAbsVal> = target.args.iter().map(|&a| abs[a]).collect();
                for (&p, v) in next_params.iter().zip(incoming) {
                    abs[p] = v;
                }
                cur_bb = target.block;
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let ReaderAbsVal::Scalar { bits, .. } = abs[*scrut] else {
                    return None;
                };
                let target = cases
                    .iter()
                    .find(|c| c.value == bits)
                    .map_or(default, |c| &c.target);
                let next_params = &func.blocks[target.block].params;
                if target.args.len() != next_params.len() {
                    return None;
                }
                let incoming: Vec<ReaderAbsVal> = target.args.iter().map(|&a| abs[a]).collect();
                for (&p, v) in next_params.iter().zip(incoming) {
                    abs[p] = v;
                }
                cur_bb = target.block;
            }
            RTerm::Invoke { op, normal, .. } => {
                ops_executed += 1;
                if ops_executed > MAX_OPS {
                    return None;
                }
                let next_val =
                    eval_reader_op(table, funcs, func, interns, op, &abs, static_cand, depth)?;
                if let Some(res) = op.result {
                    abs[res] = next_val;
                }
                let next_params = &func.blocks[normal.block].params;
                if normal.args.len() != next_params.len() {
                    return None;
                }
                let incoming: Vec<ReaderAbsVal> = normal.args.iter().map(|&a| abs[a]).collect();
                for (&p, v) in next_params.iter().zip(incoming) {
                    abs[p] = v;
                }
                cur_bb = normal.block;
            }
            RTerm::Return(None) | RTerm::Unreachable | RTerm::Throw(_) => return None,
        }
    }

    None
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-op step of the fail-closed scalar-reader abstract interpreter"
)]
fn eval_reader_op(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func: &Func,
    interns: &Interns,
    op: &Op,
    abs: &IndexVec<ValueId, ReaderAbsVal>,
    static_cand: ScalarStaticCandidate,
    depth: u8,
) -> Option<ReaderAbsVal> {
    let types = &interns.types;
    match &op.kind {
        OpKind::Const(_) => {
            if let Some(res) = op.result {
                if let Some(carg) = const_arg_from_op(types, func.values[res].ty, &op.kind) {
                    return Some(match carg {
                        ConstArg::Scalar { bits, bytes } => ReaderAbsVal::Scalar { bits, bytes },
                        ConstArg::EnumVariant { logical_discr } => {
                            ReaderAbsVal::EnumVariant { logical_discr }
                        }
                    });
                }
            }
            Some(ReaderAbsVal::Unknown)
        }
        OpKind::Copy(src) | OpKind::Move(src) => Some(abs[*src]),
        OpKind::BorrowView {
            root: Root::Value(src),
            mutable: false,
            path,
        }
        | OpKind::RawView {
            root: Root::Value(src),
            path,
            ..
        } => {
            if matches!(abs[*src], ReaderAbsVal::StaticPtr) {
                is_zero_offset_transparent_deref_path(types, func.values[*src].ty, path)
                    .then_some(ReaderAbsVal::StaticPtr)
            } else {
                Some(ReaderAbsVal::Unknown)
            }
        }
        OpKind::Cast {
            kind,
            v: src,
            from,
            to,
        } => match abs[*src] {
            ReaderAbsVal::StaticPtr => (matches!(
                kind,
                CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::Subtype
                    | CastKind::PointerCoercion
            ) && is_thin_ptr_ty(types, *from)
                && is_thin_ptr_ty(types, *to))
            .then_some(ReaderAbsVal::StaticPtr),
            ReaderAbsVal::Scalar { bits, bytes } => match kind {
                CastKind::Subtype | CastKind::Transmute => {
                    if scalar_matches_ty(types, *to, bits, bytes) {
                        Some(ReaderAbsVal::Scalar { bits, bytes })
                    } else {
                        Some(ReaderAbsVal::Unknown)
                    }
                }
                CastKind::IntToInt => {
                    let from_desc = types.get(types.peeled(*from))?;
                    let to_desc = types.get(types.peeled(*to))?;
                    let from_unsigned = matches!(
                        from_desc.kind,
                        TypeKind::Bool | TypeKind::Integer { signed: false, .. }
                    );
                    if from_unsigned && matches!(to_desc.kind, TypeKind::Integer { .. }) {
                        if let Some(to_bytes) =
                            to_desc.layout.size().and_then(|s| u8::try_from(s).ok())
                        {
                            return Some(ReaderAbsVal::Scalar {
                                bits: mask_scalar_bits(bits, to_bytes),
                                bytes: to_bytes,
                            });
                        }
                    }
                    Some(ReaderAbsVal::Unknown)
                }
                _ => None,
            },
            _ => matches!(
                kind,
                CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::Subtype
                    | CastKind::PointerCoercion
                    | CastKind::IntToInt
            )
            .then_some(ReaderAbsVal::Unknown),
        },
        OpKind::Aggregate { fields, .. } => {
            let uses_ptr = fields
                .iter()
                .any(|&v| matches!(abs[v], ReaderAbsVal::StaticPtr));
            if uses_ptr {
                let res = op.result?;
                let tf = types.transparent_field(func.values[res].ty)?;
                let inner = *fields.get(tf.field as usize)?;
                let only_tf = fields.iter().enumerate().all(|(i, &v)| {
                    !matches!(abs[v], ReaderAbsVal::StaticPtr) || i == tf.field as usize
                });
                (only_tf && matches!(abs[inner], ReaderAbsVal::StaticPtr))
                    .then_some(ReaderAbsVal::StaticPtr)
            } else if let Some(res) = op.result {
                if let Some(ConstArg::EnumVariant { logical_discr }) =
                    const_arg_from_op(types, func.values[res].ty, &op.kind)
                {
                    Some(ReaderAbsVal::EnumVariant { logical_discr })
                } else {
                    Some(ReaderAbsVal::Unknown)
                }
            } else {
                Some(ReaderAbsVal::Unknown)
            }
        }
        OpKind::Field {
            base,
            variant: None,
            field,
        } => {
            if matches!(abs[*base], ReaderAbsVal::StaticPtr) {
                types
                    .transparent_field(func.values[*base].ty)
                    .is_some_and(|tf| tf.field == *field)
                    .then_some(ReaderAbsVal::StaticPtr)
            } else {
                Some(ReaderAbsVal::Unknown)
            }
        }
        OpKind::Discriminant(base) => {
            if matches!(abs[*base], ReaderAbsVal::StaticPtr) {
                return None;
            }
            let res = op.result?;
            let (_, bit_width) = types.int_info(func.values[res].ty)?;
            let bytes = (bit_width / 8).max(1) as u8;
            match abs[*base] {
                ReaderAbsVal::EnumVariant { logical_discr } => Some(ReaderAbsVal::Scalar {
                    bits: mask_scalar_bits(logical_discr, bytes),
                    bytes,
                }),
                ReaderAbsVal::Scalar { bits, .. } => {
                    let base_ty = func.values[*base].ty;
                    let base_desc = types.get(base_ty)?;
                    if base_desc.js.transparent.is_some() {
                        Some(ReaderAbsVal::Scalar { bits: 0, bytes })
                    } else if let Some(variant) = scalar_variant_from_desc(types, base_desc, bits) {
                        let discr = types.logical_discriminant(types.peeled(base_ty), variant)?;
                        Some(ReaderAbsVal::Scalar {
                            bits: mask_scalar_bits(discr as u128, bytes),
                            bytes,
                        })
                    } else {
                        Some(ReaderAbsVal::Unknown)
                    }
                }
                _ => {
                    if types.transparent_field(func.values[*base].ty).is_some() {
                        Some(ReaderAbsVal::Scalar { bits: 0, bytes })
                    } else {
                        Some(ReaderAbsVal::Unknown)
                    }
                }
            }
        }
        OpKind::Deref(p) => {
            if !matches!(abs[*p], ReaderAbsVal::StaticPtr) {
                return None;
            }
            let res = op.result?;
            let res_def = func.values[res];
            (res_def.carrier == Carrier::Baseline
                && scalar_matches_ty(types, res_def.ty, static_cand.bits, static_cand.bytes))
            .then_some(ReaderAbsVal::Scalar {
                bits: static_cand.bits,
                bytes: static_cand.bytes,
            })
        }
        OpKind::Intrinsic { name, args, .. } => {
            let [p] = args.as_slice() else {
                return None;
            };
            if !interns.str(*name).is_some_and(is_atomic_load_intrinsic)
                || !matches!(abs[*p], ReaderAbsVal::StaticPtr)
            {
                return None;
            }
            let res = op.result?;
            let res_def = func.values[res];
            (res_def.carrier == Carrier::Baseline
                && scalar_matches_ty(types, res_def.ty, static_cand.bits, static_cand.bytes))
            .then_some(ReaderAbsVal::Scalar {
                bits: static_cand.bits,
                bytes: static_cand.bytes,
            })
        }
        OpKind::Binary {
            op: bin_op, l, r, ..
        } => {
            if matches!(abs[*l], ReaderAbsVal::StaticPtr)
                || matches!(abs[*r], ReaderAbsVal::StaticPtr)
                || matches!(bin_op, BinaryOp::Div | BinaryOp::Rem)
            {
                return None;
            }
            if let (
                Some(res),
                ReaderAbsVal::Scalar {
                    bits: lb,
                    bytes: lbytes,
                },
                ReaderAbsVal::Scalar {
                    bits: rb,
                    bytes: rbytes,
                },
            ) = (op.result, abs[*l], abs[*r])
            {
                if lbytes == rbytes
                    && matches!(
                        types
                            .get(types.peeled(func.values[res].ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    )
                {
                    match bin_op {
                        BinaryOp::Eq => {
                            return Some(ReaderAbsVal::Scalar {
                                bits: u128::from(lb == rb),
                                bytes: 1,
                            });
                        }
                        BinaryOp::Ne => {
                            return Some(ReaderAbsVal::Scalar {
                                bits: u128::from(lb != rb),
                                bytes: 1,
                            });
                        }
                        _ => {}
                    }
                }
            }
            Some(ReaderAbsVal::Unknown)
        }
        OpKind::Unary {
            op: UnaryOp::Not,
            v,
            ..
        } => {
            if matches!(abs[*v], ReaderAbsVal::StaticPtr) {
                return None;
            }
            if let (Some(res), ReaderAbsVal::Scalar { bits, .. }) = (op.result, abs[*v]) {
                if matches!(
                    types
                        .get(types.peeled(func.values[res].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Bool)
                ) {
                    return Some(ReaderAbsVal::Scalar {
                        bits: u128::from(bits == 0),
                        bytes: 1,
                    });
                }
            }
            Some(ReaderAbsVal::Unknown)
        }
        OpKind::Assert { cond, expected, .. } => {
            let ReaderAbsVal::Scalar { bits, .. } = abs[*cond] else {
                return None;
            };
            ((bits != 0) == *expected).then_some(ReaderAbsVal::Unknown)
        }
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => Some(ReaderAbsVal::Unknown),
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
            ..
        } if depth > 0 => {
            let mut ptr_arg_idx = None;
            for (idx, &a) in args.iter().enumerate() {
                if matches!(abs[a], ReaderAbsVal::StaticPtr) {
                    if ptr_arg_idx.is_some() {
                        return None;
                    }
                    ptr_arg_idx = Some(idx);
                }
            }
            let ptr_idx = ptr_arg_idx?;
            let sub_name = JsName::new(interns.str(*link_name)?.to_owned());
            let res = op.result?;
            if let (Some(Ok(sub_fn)), Some(sub_interns)) = (
                funcs.get(&sub_name),
                table.get(&sub_name).and_then(|it| it.jir.interns()),
            ) {
                if is_thin_ptr_ty(types, func.values[res].ty)
                    && is_transparent_ptr_projector(sub_fn, sub_interns, ptr_idx)
                {
                    return Some(ReaderAbsVal::StaticPtr);
                }
            }
            let mut sub_const_args = Vec::new();
            for (idx, &a) in args.iter().enumerate() {
                if idx == ptr_idx {
                    continue;
                }
                match abs[a] {
                    ReaderAbsVal::Scalar { bits, bytes } => {
                        sub_const_args.push((idx, ConstArg::Scalar { bits, bytes }));
                    }
                    ReaderAbsVal::EnumVariant { logical_discr } => {
                        sub_const_args.push((idx, ConstArg::EnumVariant { logical_discr }));
                    }
                    ReaderAbsVal::Unknown | ReaderAbsVal::StaticPtr => {}
                }
            }
            let (bits, bytes) = eval_pure_scalar_reader_call(
                table,
                funcs,
                &sub_name,
                ptr_idx,
                static_cand,
                &sub_const_args,
                depth - 1,
            )?;
            let res_def = func.values[res];
            (res_def.carrier == Carrier::Baseline
                && scalar_matches_ty(types, res_def.ty, bits, bytes))
            .then_some(ReaderAbsVal::Scalar { bits, bytes })
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
enum StaticReadSite {
    PlainOp { block: RBlockId, op_idx: usize },
    InvokeTerm { block: RBlockId },
}

#[derive(Clone, Debug)]
struct FoldableStaticRead {
    site: StaticReadSite,
    static_name: JsName,
    bits: u128,
    bytes: u8,
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks whether a plain or invoke op is a pure foldable read of a candidate static"
)]
fn try_fold_static_read_op(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    ptr_static: &IndexVec<ValueId, Option<JsName>>,
    candidates: &BTreeMap<JsName, ScalarStaticCandidate>,
    op: &Op,
    site: StaticReadSite,
) -> Option<FoldableStaticRead> {
    let types = &interns.types;
    let res = op.result?;
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline {
        return None;
    }
    match &op.kind {
        OpKind::Deref(p) => {
            let s = ptr_static[*p].as_ref()?;
            let cand = *candidates.get(s)?;
            scalar_matches_ty(types, res_def.ty, cand.bits, cand.bytes).then(|| {
                FoldableStaticRead {
                    site,
                    static_name: s.clone(),
                    bits: cand.bits,
                    bytes: cand.bytes,
                }
            })
        }
        OpKind::Intrinsic {
            name: intr_name,
            args,
            ..
        } => {
            let [p] = args.as_slice() else {
                return None;
            };
            if !interns
                .str(*intr_name)
                .is_some_and(is_atomic_load_intrinsic)
            {
                return None;
            }
            let s = ptr_static[*p].as_ref()?;
            let cand = *candidates.get(s)?;
            scalar_matches_ty(types, res_def.ty, cand.bits, cand.bytes).then(|| {
                FoldableStaticRead {
                    site,
                    static_name: s.clone(),
                    bits: cand.bits,
                    bytes: cand.bytes,
                }
            })
        }
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
            ..
        } => {
            let mut ptr_arg: Option<(usize, &JsName)> = None;
            for (idx, &a) in args.iter().enumerate() {
                if let Some(s) = ptr_static[a].as_ref() {
                    if ptr_arg.is_some() {
                        return None;
                    }
                    ptr_arg = Some((idx, s));
                }
            }
            let (ptr_idx, s) = ptr_arg?;
            let cand = *candidates.get(s)?;
            let callee_name = JsName::new(interns.str(*link_name)?.to_owned());
            let mut const_args = Vec::new();
            for (idx, &a) in args.iter().enumerate() {
                if idx == ptr_idx {
                    continue;
                }
                if let Some(carg) = const_arg_of(func, types, defs, a) {
                    const_args.push((idx, carg));
                }
            }
            let (bits, bytes) = eval_pure_scalar_reader_call(
                table,
                funcs,
                &callee_name,
                ptr_idx,
                cand,
                &const_args,
                3,
            )?;
            scalar_matches_ty(types, res_def.ty, bits, bytes).then(|| FoldableStaticRead {
                site,
                static_name: s.clone(),
                bits,
                bytes,
            })
        }
        _ => None,
    }
}

fn collect_static_refs_in_const(tree: &ConstTree, interns: &Interns, out: &mut BTreeSet<String>) {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            ..
        }
        | ConstTree::StaticField { target: stat, .. }
        | ConstTree::StaticSlice { target: stat, .. } => {
            if let Some(name) = interns.str(stat.link_name) {
                out.insert(name.to_owned());
            }
        }
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for f in fields {
                collect_static_refs_in_const(f, interns, out);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            collect_static_refs_in_const(inner, interns, out);
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Global { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
    }
}

fn static_ref_candidate_name(
    stat: &StaticRef,
    interns: &Interns,
    candidates: &BTreeMap<JsName, ScalarStaticCandidate>,
    def_to_name: &BTreeMap<DefinitionId, JsName>,
) -> Option<JsName> {
    if let Some(name) = interns
        .str(stat.link_name)
        .and_then(|s| candidates.get_key_value(s).map(|(k, _)| k.clone()))
    {
        return Some(name);
    }
    def_to_name.get(&stat.definition).cloned()
}

fn is_externally_visible(linkage: &Linkage, name: &JsName, opts: &Opts) -> bool {
    matches!(linkage, Linkage::Exported { .. } | Linkage::Rooted { .. })
        || opts.roots.iter().any(|r| r == name.as_str())
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program never-written static discovery, escape audit, and transactional constant folding"
)]
fn fold_never_written_scalar_statics(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
) -> BTreeSet<JsName> {
    let mut candidates: BTreeMap<JsName, ScalarStaticCandidate> = BTreeMap::new();
    let mut def_to_name: BTreeMap<DefinitionId, JsName> = BTreeMap::new();

    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Static || is_externally_visible(&item.linkage, name, opts) {
            continue;
        }
        let (Some(static_body), Some(interns)) = (
            item.jir.body().and_then(Body::as_static),
            item.jir.interns(),
        ) else {
            continue;
        };
        if let Some((bits, bytes)) =
            extract_scalar_static_init(&interns.types, static_body.ty, &static_body.init)
        {
            candidates.insert(name.clone(), ScalarStaticCandidate { bits, bytes });
            def_to_name.insert(static_body.item.definition, name.clone());
        }
    }

    if candidates.is_empty() {
        return BTreeSet::new();
    }

    let mut disqualified: BTreeSet<JsName> = BTreeSet::new();
    let mut foldable_reads: BTreeMap<JsName, Vec<FoldableStaticRead>> = BTreeMap::new();
    let mut pure_projectors: BTreeSet<JsName> = BTreeSet::new();

    // Audit every live item. Any reference from a non-analyzed item (other static, vtable,
    // declined function, etc.) disqualifies the static.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            for r in &item.refs {
                if r != name && candidates.contains_key(r) {
                    disqualified.insert(r.clone());
                }
            }
            if let (Some(sb), Some(interns)) = (
                item.jir.body().and_then(Body::as_static),
                item.jir.interns(),
            ) {
                let mut referenced = BTreeSet::new();
                collect_static_refs_in_const(&sb.init, interns, &mut referenced);
                for s in referenced {
                    if let Some((k, _)) = candidates.get_key_value(s.as_str()) {
                        if k != name {
                            disqualified.insert(k.clone());
                        }
                    }
                }
            }
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
            for r in &item.refs {
                if candidates.contains_key(r) {
                    disqualified.insert(r.clone());
                }
            }
            continue;
        };

        let types = &interns.types;
        let n_values = func.values.len();
        let mut ptr_static: IndexVec<ValueId, Option<JsName>> = IndexVec::from_elem(None, n_values);
        let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, n_values);
        let mut any_static_ptr = false;

        // Pass 1: find direct root or zero-offset single-field references to candidate statics
        // and disqualify any non-zero-offset or nested/compound static references.
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((bi, oi));
                }
            }
            for op in block.all_ops() {
                if let OpKind::Const(tree) = &op.kind {
                    match tree {
                        ConstTree::Global {
                            target: GlobalReference::Static(stat),
                            offset: 0,
                        } => {
                            if let Some(cname) =
                                static_ref_candidate_name(stat, interns, &candidates, &def_to_name)
                            {
                                if let Some(res) = op.result {
                                    ptr_static[res] = Some(cname);
                                    any_static_ptr = true;
                                } else {
                                    disqualified.insert(cname);
                                }
                            }
                        }
                        ConstTree::StaticField { target: stat, path } => {
                            if let Some(cname) =
                                static_ref_candidate_name(stat, interns, &candidates, &def_to_name)
                            {
                                let cand = candidates[&cname];
                                let ok = op.result.is_some_and(|res| {
                                    is_zero_offset_transparent_static_field_path(
                                        table,
                                        &cname,
                                        interns,
                                        path,
                                        func.values[res].ty,
                                        cand.bytes,
                                    )
                                });
                                if ok {
                                    if let Some(res) = op.result {
                                        ptr_static[res] = Some(cname);
                                        any_static_ptr = true;
                                    }
                                } else {
                                    disqualified.insert(cname);
                                }
                            }
                        }
                        other => {
                            let mut referenced = BTreeSet::new();
                            collect_static_refs_in_const(other, interns, &mut referenced);
                            for s in referenced {
                                if let Some((k, _)) = candidates.get_key_value(s.as_str()) {
                                    disqualified.insert(k.clone());
                                }
                            }
                        }
                    }
                }
            }
        }

        if !any_static_ptr {
            continue;
        }

        // Pass 2: propagate static-pointer provenance through read/address-preserving ops,
        // transparent pointer-projection helpers (e.g., `UnsafeCell::get`), and uniform CFG
        // block-parameter merges.
        let mut incoming_param_args: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
        for blk in &func.blocks {
            blk.term.for_each_target(|t| {
                for (pos, &arg) in t.args.iter().enumerate() {
                    incoming_param_args
                        .entry((t.block, pos))
                        .or_default()
                        .push(arg);
                }
            });
        }
        for _ in 0..8 {
            let mut progress = false;
            for (bi, block) in func.blocks.iter_enumerated() {
                if bi != RBlockId(0) {
                    for (pos, &param) in block.params.iter().enumerate() {
                        if ptr_static[param].is_some() {
                            continue;
                        }
                        if let Some(in_args) = incoming_param_args.get(&(bi, pos)) {
                            if let Some((&first, rest)) = in_args.split_first() {
                                if let Some(s) = &ptr_static[first] {
                                    if rest.iter().all(|&a| ptr_static[a].as_ref() == Some(s)) {
                                        ptr_static[param] = Some(s.clone());
                                        progress = true;
                                    }
                                }
                            }
                        }
                    }
                }
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if ptr_static[res].is_some() {
                        continue;
                    }
                    let propagated = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) => ptr_static[*src].clone(),
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            mutable: false,
                            path,
                        }
                        | OpKind::RawView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if is_zero_offset_transparent_deref_path(
                            types,
                            func.values[*src].ty,
                            path,
                        ) =>
                        {
                            ptr_static[*src].clone()
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr
                                | CastKind::Transmute
                                | CastKind::Subtype
                                | CastKind::PointerCoercion,
                            v: src,
                            from,
                            to,
                        } if is_thin_ptr_ty(types, *from) && is_thin_ptr_ty(types, *to) => {
                            ptr_static[*src].clone()
                        }
                        OpKind::Aggregate { fields, .. } => types
                            .transparent_field(func.values[res].ty)
                            .and_then(|tf| fields.get(tf.field as usize).copied())
                            .and_then(|v| ptr_static[v].clone()),
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => types
                            .transparent_field(func.values[*base].ty)
                            .filter(|tf| tf.field == *field)
                            .and_then(|_| ptr_static[*base].clone()),
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                            ..
                        } if is_thin_ptr_ty(types, func.values[res].ty) => {
                            let mut single_ptr: Option<(usize, JsName)> = None;
                            let mut multiple = false;
                            for (idx, &a) in args.iter().enumerate() {
                                if let Some(s) = &ptr_static[a] {
                                    if single_ptr.is_some() {
                                        multiple = true;
                                        break;
                                    }
                                    single_ptr = Some((idx, s.clone()));
                                }
                            }
                            if multiple {
                                None
                            } else {
                                single_ptr.and_then(|(ptr_idx, sname)| {
                                    let cand = candidates.get(&sname)?;
                                    let pt_size = types
                                        .pointee(func.values[res].ty)
                                        .and_then(|pt| types.get(pt))
                                        .and_then(|d| d.layout.size());
                                    if pt_size != Some(u64::from(cand.bytes)) {
                                        return None;
                                    }
                                    let cname = JsName::new(interns.str(*link_name)?.to_owned());
                                    let (Some(Ok(callee_fn)), Some(callee_interns)) = (
                                        funcs.get(&cname),
                                        table.get(&cname).and_then(|it| it.jir.interns()),
                                    ) else {
                                        return None;
                                    };
                                    let ok = is_transparent_ptr_projector(
                                        callee_fn,
                                        callee_interns,
                                        ptr_idx,
                                    );
                                    if ok {
                                        pure_projectors.insert(cname);
                                        Some(sname)
                                    } else {
                                        None
                                    }
                                })
                            }
                        }
                        _ => None,
                    };
                    if propagated.is_some() {
                        ptr_static[res] = propagated;
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }

        // Pass 3: audit EVERY use of every tracked static pointer; any non-read / escaping use
        // disqualifies that static globally.
        let mut fn_reads: Vec<FoldableStaticRead> = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                let mut used_statics: Vec<JsName> = Vec::new();
                op.kind.for_each_use(|v| {
                    if let Some(s) = &ptr_static[v] {
                        used_statics.push(s.clone());
                    }
                });
                if used_statics.is_empty() {
                    continue;
                }
                // Tracked propagation op whose result is itself tracked -> allowed.
                if let Some(res) = op.result {
                    if let Some(res_s) = &ptr_static[res] {
                        if used_statics.iter().all(|s| s == res_s) {
                            continue;
                        }
                    }
                }
                // Check read-only `Deref(p)`, `Intrinsic("atomic_load*")`, or pure scalar-reader
                // direct call.
                let allowed_read = try_fold_static_read_op(
                    table,
                    funcs,
                    func,
                    interns,
                    &defs,
                    &ptr_static,
                    &candidates,
                    op,
                    StaticReadSite::PlainOp {
                        block: bi,
                        op_idx: oi,
                    },
                )
                .filter(|r| used_statics.iter().all(|s| s == &r.static_name));
                if let Some(read) = allowed_read {
                    fn_reads.push(read);
                } else {
                    for s in used_statics {
                        disqualified.insert(s);
                    }
                }
            }
            if let Some(inv) = block.invoke_op() {
                let mut used_statics: Vec<JsName> = Vec::new();
                inv.kind.for_each_use(|v| {
                    if let Some(s) = &ptr_static[v] {
                        used_statics.push(s.clone());
                    }
                });
                let inv_tracked_prop = !used_statics.is_empty()
                    && inv.result.is_some_and(|res| {
                        ptr_static[res]
                            .as_ref()
                            .is_some_and(|res_s| used_statics.iter().all(|s| s == res_s))
                    });
                if !used_statics.is_empty() && !inv_tracked_prop {
                    let allowed_read = try_fold_static_read_op(
                        table,
                        funcs,
                        func,
                        interns,
                        &defs,
                        &ptr_static,
                        &candidates,
                        inv,
                        StaticReadSite::InvokeTerm { block: bi },
                    )
                    .filter(|r| used_statics.iter().all(|s| s == &r.static_name));
                    if let Some(read) = allowed_read {
                        fn_reads.push(read);
                    } else {
                        for s in used_statics {
                            disqualified.insert(s);
                        }
                    }
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    if let Some(s) = &ptr_static[*v] {
                        disqualified.insert(s.clone());
                    }
                }
                RTerm::Switch { scrut, .. } => {
                    if let Some(s) = &ptr_static[*scrut] {
                        disqualified.insert(s.clone());
                    }
                }
                _ => {}
            }
            block.term.for_each_target(|t| {
                for (pos, &arg) in t.args.iter().enumerate() {
                    if let Some(s) = &ptr_static[arg] {
                        let forwarded = func.blocks[t.block]
                            .params
                            .get(pos)
                            .is_some_and(|&p| ptr_static[p].as_ref() == Some(s));
                        if !forwarded {
                            disqualified.insert(s.clone());
                        }
                    }
                }
            });
        }
        if !fn_reads.is_empty() {
            foldable_reads.insert(name.clone(), fn_reads);
        }
    }

    let mut touched = BTreeSet::new();
    for (fname, reads) in foldable_reads {
        let live_reads: Vec<FoldableStaticRead> = reads
            .into_iter()
            .filter(|r| !disqualified.contains(&r.static_name))
            .collect();
        if live_reads.is_empty() {
            continue;
        }
        let Some(interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };
        let emit_dw = dynamic_witness::enabled();
        let outcome = try_rewrite_func(
            func,
            &interns.types,
            |candidate| {
                let mut shadow_sites: Vec<StaticFoldShadowSite> = Vec::new();
                for read in &live_reads {
                    match read.site {
                        StaticReadSite::PlainOp { block, op_idx } => {
                            let op = &mut candidate.blocks[block].plain_ops[op_idx];
                            let orig_kind = std::mem::replace(
                                &mut op.kind,
                                OpKind::Const(ConstTree::Scalar {
                                    bits: read.bits,
                                    bytes: read.bytes,
                                }),
                            );
                            if emit_dw {
                                if let Some(res) = op.result {
                                    let res_def = candidate.values[res];
                                    if res_def.carrier == Carrier::Baseline
                                        && dynamic_witness::is_checkable_scalar_ty(
                                            &interns.types,
                                            res_def.ty,
                                        )
                                    {
                                        shadow_sites.push(StaticFoldShadowSite {
                                            block,
                                            anchor_val: res,
                                            live_read_kind: orig_kind,
                                            expected: res,
                                            ty: res_def.ty,
                                            origin: op.origin,
                                        });
                                    }
                                }
                            }
                        }
                        StaticReadSite::InvokeTerm { block } => {
                            let blk = &mut candidate.blocks[block];
                            if let RTerm::Invoke { op, normal, .. } = &blk.term {
                                let target = normal.clone();
                                let orig_kind = emit_dw.then(|| op.kind.clone());
                                let origin = op.origin;
                                let res_opt = op.result;
                                if let Some(res) = res_opt {
                                    blk.plain_ops.push(Op {
                                        result: Some(res),
                                        origin,
                                        kind: OpKind::Const(ConstTree::Scalar {
                                            bits: read.bits,
                                            bytes: read.bytes,
                                        }),
                                    });
                                }
                                blk.term = RTerm::Goto(target);
                                if let (Some(live_read_kind), Some(res)) = (orig_kind, res_opt) {
                                    let res_def = candidate.values[res];
                                    if res_def.carrier == Carrier::Baseline
                                        && dynamic_witness::is_checkable_scalar_ty(
                                            &interns.types,
                                            res_def.ty,
                                        )
                                    {
                                        shadow_sites.push(StaticFoldShadowSite {
                                            block,
                                            anchor_val: res,
                                            live_read_kind,
                                            expected: res,
                                            ty: res_def.ty,
                                            origin,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                if !shadow_sites.is_empty() {
                    let _ = dynamic_witness::materialize_static_fold_checks(
                        candidate,
                        &interns.types,
                        Some(interns),
                        shadow_sites,
                    );
                }
                let is_pure_proj = |callee: &RCallee| -> bool {
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    interns
                        .str(*link_name)
                        .is_some_and(|s| pure_projectors.contains(s))
                };
                let dce_opts = dce::Options {
                    pure_call: (!pure_projectors.is_empty())
                        .then_some(&is_pure_proj as &dyn Fn(&RCallee) -> bool),
                    ..dce::Options::default()
                };
                let mut witnesses = Vec::new();
                let _ = dce::run_with_interns(
                    candidate,
                    &interns.types,
                    interns,
                    &dce_opts,
                    &mut witnesses,
                );
                Some(witnesses)
            },
            |verified, witnesses| witness::check_all(witnesses, verified, &interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            *func = updated;
            touched.insert(fname);
        }
    }
    touched
}

// -------------------------------------------------------------------------------------------------
// Part 2: Non-escaping `js_once` write-only `WeakMap`/`Map` & constant-property folding
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
enum OnceConstVal {
    Scalar { bits: u128, bytes: u8 },
    Undefined,
    Null,
}

#[derive(Clone, Debug)]
enum OnceCellKind {
    /// Initializer constructs a fresh `new WeakMap()` or `new Map()` with zero side effects.
    WriteOnlyMap,
    /// Initializer constructs a plain JS object literal `{ k: const_val, ... }` with zero side
    /// effects.
    ConstProps(BTreeMap<String, OnceConstVal>),
}

fn call_host_intrinsic(op: &Op, interns: &Interns) -> Option<HostIntrinsic> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    match semantic.host_payload() {
        Some(HostPayload::Marker { section, .. }) => {
            interns.str(*section).and_then(HostIntrinsic::from_section)
        }
        None => {
            let RCallee::Direct { link_name, .. } = callee else {
                return None;
            };
            interns
                .str(*link_name)?
                .strip_prefix(HOST_PREFIX)
                .and_then(HostIntrinsic::from_host_marker)
        }
        _ => None,
    }
}

/// Resolves the canonical initializer function `JsName` for `mires.host.once(init)`, mirroring
/// `lower::js::module_ops::resolve_zero_capture_init`.
fn resolve_once_init_fn_name(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
) -> Option<JsName> {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::Once) {
        return None;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    let &[init_arg] = args.as_slice() else {
        return None;
    };
    let peeled = interns.types.peeled(func.values[init_arg].ty);
    let desc = interns.types.get(peeled)?;
    match &desc.kind {
        TypeKind::Closure { def, upvars, .. } => {
            if !upvars.iter().all(|&u| interns.types.is_zst(u)) {
                return None;
            }
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let entry = items.get(&item)?;
            if entry.caller_location || entry.params.is_some_and(|p| p != 1) {
                return None;
            }
            Some(JsName::new(entry.name.clone()))
        }
        TypeKind::FnDef { def, instance, .. } => {
            let item = instance.map(|d| d.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled.0,
            });
            let entry = items.get(&item);
            if let Some(entry) = entry {
                let expected = usize::from(entry.is_zst_closure_receiver);
                if entry.caller_location || entry.params.is_some_and(|p| p != expected) {
                    return None;
                }
            }
            let name = entry
                .map(|e| e.name.as_str())
                .or_else(|| instance.and_then(|d| interns.str(d.link_name)))
                .filter(|s| !s.is_empty())?;
            Some(JsName::new(name.to_owned()))
        }
        _ => None,
    }
}

fn is_new_weakmap_or_map_call(op: &Op, interns: &Interns) -> bool {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return false;
    };
    match semantic.host_payload() {
        Some(HostPayload::Extern(bytes_id)) => {
            if !args.is_empty() {
                return false;
            }
            let Some(text) = interns
                .bytes(*bytes_id)
                .and_then(|b| std::str::from_utf8(b).ok())
            else {
                return false;
            };
            let Ok(desc) = Descriptor::decode(text) else {
                return false;
            };
            matches!(
                desc.op,
                JsOp::New {
                    root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                } if desc.name == "WeakMap" || desc.name == "Map"
            )
        }
        Some(HostPayload::Block(bytes_id)) => {
            if !args.is_empty() {
                return false;
            }
            let Some(text) = interns
                .bytes(*bytes_id)
                .and_then(|b| std::str::from_utf8(b).ok())
            else {
                return false;
            };
            let Ok(block) = Block::decode(text) else {
                return false;
            };
            block.slots == 0
                && matches!(
                    block.text.trim(),
                    "new WeakMap()" | "new Map()" | "new WeakMap" | "new Map"
                )
        }
        _ => false,
    }
}

fn is_map_set_call(op: &Op, interns: &Interns) -> Option<ValueId> {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return None;
    };
    if args.len() != 3 {
        return None;
    }
    match semantic.host_payload() {
        Some(HostPayload::Extern(bytes_id)) => {
            let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
            let desc = Descriptor::decode(text).ok()?;
            match desc.op {
                JsOp::Method {
                    root: MemberRoot::Argument,
                    variadic: false,
                    ..
                } if desc.name == "set" => Some(args[0]),
                _ => None,
            }
        }
        Some(HostPayload::Block(bytes_id)) => {
            let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
            let block = Block::decode(text).ok()?;
            if block.slots != 3 {
                return None;
            }
            let expected = format!("{}.set({}, {})", slot_name(0), slot_name(1), slot_name(2));
            let trimmed = block.text.trim();
            let compact: String = trimmed
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            let expected_compact: String = expected
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            (compact == expected_compact).then_some(args[0])
        }
        _ => None,
    }
}

fn static_str_of(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<String> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = &func.blocks[bi].plain_ops[oi];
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

fn const_val_of(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<OnceConstVal> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = &func.blocks[bi].plain_ops[oi];
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                let ty = func.values[v].ty;
                // Refuse transparent wrappers over scalars (like `JsValue(HostHandle(u32))`).
                if is_scalar_kind(&interns.types.get(ty)?.kind) {
                    return Some(OnceConstVal::Scalar {
                        bits: *bits,
                        bytes: *bytes,
                    });
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns)? {
                HostIntrinsic::Undefined => return Some(OnceConstVal::Undefined),
                HostIntrinsic::Null => return Some(OnceConstVal::Null),
                HostIntrinsic::Erase => {
                    let &[arg] = args.as_slice() else {
                        return None;
                    };
                    v = arg;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

fn is_pure_init_helper_op(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. } => true,
        OpKind::Call { .. } => matches!(
            call_host_intrinsic(op, interns),
            Some(
                HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::Erase
                    | HostIntrinsic::Read
            )
        ),
        _ => false,
    }
}

/// Classifies a side-effect-free `js_once` initializer closure (single-block or linear single-path
/// `Goto`/`Invoke` chain such as `#[js(new = "WeakMap", global)]`) as either `WriteOnlyMap`
/// (`new WeakMap()` / `new Map()`) or `ConstProps` (plain JS object literal with constant scalar /
/// `undefined` / `null` properties).
fn classify_once_initializer(func: &Func, interns: &Interns) -> Option<OnceCellKind> {
    // Walk the unique normal-execution path from `RBlockId(0)` to `Return(Some(ret_val))`,
    // collecting all executed ops (including `RTerm::Invoke` ops) and block-param arg copies.
    let mut path_ops: Vec<&Op> = Vec::new();
    let mut param_alias: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut cur_bb = RBlockId(0);
    let ret_val = loop {
        if !visited.insert(cur_bb) || visited.len() > 8 {
            return None;
        }
        let blk = &func.blocks[cur_bb];
        for op in &blk.plain_ops {
            path_ops.push(op);
        }
        match &blk.term {
            RTerm::Return(Some(rv)) => break *rv,
            RTerm::Goto(target) => {
                let next_params = &func.blocks[target.block].params;
                if target.args.len() != next_params.len() {
                    return None;
                }
                for (&p, &a) in next_params.iter().zip(target.args.iter()) {
                    param_alias.insert(p, a);
                }
                cur_bb = target.block;
            }
            RTerm::Invoke { op, normal, .. } => {
                path_ops.push(op);
                let next_params = &func.blocks[normal.block].params;
                if normal.args.len() != next_params.len() {
                    return None;
                }
                for (&p, &a) in next_params.iter().zip(normal.args.iter()) {
                    param_alias.insert(p, a);
                }
                cur_bb = normal.block;
            }
            _ => return None,
        }
    };

    let mut path_defs: IndexVec<ValueId, Option<usize>> =
        IndexVec::from_elem(None, func.values.len());
    let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bi, oi));
            }
        }
    }
    for (idx, op) in path_ops.iter().enumerate() {
        if let Some(res) = op.result {
            path_defs[res] = Some(idx);
        }
    }

    // Peel `ret_val` through block-param copies, `Copy`/`Move`, transparent wrappers, and
    // `Erase`/`Read`.
    let mut root = ret_val;
    for _ in 0..12 {
        if let Some(&arg) = param_alias.get(&root) {
            root = arg;
            continue;
        }
        let Some(idx) = path_defs[root] else { break };
        let op = path_ops[idx];
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => root = *src,
            OpKind::Aggregate { fields, .. } => {
                let Some(tf) = interns.types.transparent_field(func.values[root].ty) else {
                    break;
                };
                let Some(&inner) = fields.get(tf.field as usize) else {
                    break;
                };
                root = inner;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let Some(tf) = interns.types.transparent_field(func.values[*base].ty) else {
                    break;
                };
                if tf.field != *field {
                    break;
                }
                root = *base;
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                root = args[0];
            }
            _ => break,
        }
    }

    let root_idx = path_defs[root]?;
    let root_op = path_ops[root_idx];

    if is_new_weakmap_or_map_call(root_op, interns) {
        // Ensure zero other side-effecting ops exist along the initializer path.
        for (idx, op) in path_ops.iter().enumerate() {
            if idx != root_idx && !is_pure_init_helper_op(op, interns) {
                return None;
            }
        }
        return Some(OnceCellKind::WriteOnlyMap);
    }

    if call_host_intrinsic(root_op, interns) == Some(HostIntrinsic::ObjLit) {
        let OpKind::Call { args, .. } = &root_op.kind else {
            return None;
        };
        if !args.len().is_multiple_of(2) {
            return None;
        }
        let mut props: BTreeMap<String, OnceConstVal> = BTreeMap::new();
        for pair in args.as_chunks::<2>().0 {
            let key = static_str_of(func, interns, &defs, pair[0])?;
            let val = const_val_of(func, interns, &defs, pair[1])?;
            props.insert(key, val);
        }
        // Track aliases of `root` so `JsObject::new().with_prop("k", const_val)` patterns also
        // fold cleanly if the initializer only performs static `PropSet`s on the fresh object.
        let mut aliases: BTreeSet<ValueId> = BTreeSet::from([root]);
        for (idx, op) in path_ops.iter().enumerate() {
            if idx == root_idx {
                continue;
            }
            if is_pure_init_helper_op(op, interns) {
                if let Some(res) = op.result {
                    let inherits = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => aliases.contains(s),
                        OpKind::Aggregate { fields, .. } => interns
                            .types
                            .transparent_field(func.values[res].ty)
                            .and_then(|tf| fields.get(tf.field as usize))
                            .is_some_and(|v| aliases.contains(v)),
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => interns
                            .types
                            .transparent_field(func.values[*base].ty)
                            .is_some_and(|tf| tf.field == *field && aliases.contains(base)),
                        OpKind::Call { args, .. } => args.len() == 1 && aliases.contains(&args[0]),
                        _ => false,
                    };
                    if inherits {
                        aliases.insert(res);
                    }
                }
                continue;
            }
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropSet) {
                let OpKind::Call { args, .. } = &op.kind else {
                    return None;
                };
                if args.len() == 3 && aliases.contains(&args[0]) {
                    let key = static_str_of(func, interns, &defs, args[1])?;
                    let val = const_val_of(func, interns, &defs, args[2])?;
                    props.insert(key, val);
                    continue;
                }
            }
            return None;
        }
        if !props.is_empty() {
            return Some(OnceCellKind::ConstProps(props));
        }
    }

    None
}

/// Detects a trivial zero-arg (or ZST-arg) wrapper function whose sole effect is returning
/// `mires.host.once(init)`.
fn detect_once_forwarder(func: &Func, interns: &Interns, items: &ItemIndex) -> Option<JsName> {
    if func.blocks.len() != 1 {
        return None;
    }
    if !func
        .params()
        .iter()
        .all(|&p| interns.types.is_zst(func.values[p].ty))
    {
        return None;
    }
    let block = &func.blocks[RBlockId(0)];
    let RTerm::Return(Some(ret_val)) = block.term else {
        return None;
    };
    let mut once_site: Option<(usize, ValueId, JsName)> = None;
    for (oi, op) in block.plain_ops.iter().enumerate() {
        if let Some(init_name) = resolve_once_init_fn_name(op, func, interns, items) {
            if once_site.is_some() {
                return None;
            }
            let res = op.result?;
            once_site = Some((oi, res, init_name));
            continue;
        }
        if !is_pure_init_helper_op(op, interns) {
            return None;
        }
    }
    let (once_oi, once_val, init_name) = once_site?;
    let mut derived: BTreeSet<ValueId> = BTreeSet::from([once_val]);
    for (oi, op) in block.plain_ops.iter().enumerate() {
        if oi <= once_oi {
            continue;
        }
        if let Some(res) = op.result {
            let inherits = match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => derived.contains(s),
                OpKind::Aggregate { fields, .. } => interns
                    .types
                    .transparent_field(func.values[res].ty)
                    .and_then(|tf| fields.get(tf.field as usize))
                    .is_some_and(|v| derived.contains(v)),
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => interns
                    .types
                    .transparent_field(func.values[*base].ty)
                    .is_some_and(|tf| tf.field == *field && derived.contains(base)),
                OpKind::Call { args, .. } => args.len() == 1 && derived.contains(&args[0]),
                _ => false,
            };
            if inherits {
                derived.insert(res);
            }
        }
    }
    derived.contains(&ret_val).then_some(init_name)
}

fn match_prop_get_static_key(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> Option<(ValueId, String)> {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return None;
    };
    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropGet) {
        let &[recv, key_val] = args.as_slice() else {
            return None;
        };
        let key = static_str_of(func, interns, defs, key_val)?;
        return Some((recv, key));
    }
    if let Some(HostPayload::Extern(bytes_id)) = semantic.host_payload() {
        let &[recv] = args.as_slice() else {
            return None;
        };
        let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
        let desc = Descriptor::decode(text).ok()?;
        if matches!(
            desc.op,
            JsOp::Get {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
            }
        ) {
            return Some((recv, desc.name));
        }
    }
    None
}

enum OnceRewriteAction {
    DeletePlainOp(RBlockId, usize),
    ElideInvokeToGoto(RBlockId),
    ReplaceConstScalar {
        block: RBlockId,
        op_idx: usize,
        bits: u128,
        bytes: u8,
    },
    ReplaceHostMarker {
        block: RBlockId,
        op_idx: usize,
        is_undefined: bool,
    },
}

fn can_replace_prop_get_with(
    func: &Func,
    interns: &Interns,
    op: &Op,
    val: &OnceConstVal,
) -> Option<OnceRewriteAction> {
    let res = op.result?;
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline {
        return None;
    }
    match val {
        OnceConstVal::Scalar { bits, bytes } => {
            let desc = interns.types.get(res_def.ty)?;
            if is_scalar_kind(&desc.kind) && desc.layout.size() == Some(u64::from(*bytes)) {
                Some(OnceRewriteAction::ReplaceConstScalar {
                    block: RBlockId(0),
                    op_idx: 0,
                    bits: *bits,
                    bytes: *bytes,
                })
            } else {
                None
            }
        }
        OnceConstVal::Undefined | OnceConstVal::Null => {
            // Only replace with `Undefined`/`Null` host marker when `op` already carries a
            // `HostPayload::Marker` whose section/def can be replaced, or skip safely.
            let is_undefined = matches!(val, OnceConstVal::Undefined);
            let target_sec = if is_undefined {
                "mires.host.undefined"
            } else {
                "mires.host.null"
            };
            // Only rewrite when the intern table already has the marker string so we never
            // mutate `Interns` from Stage 2.
            let has_str = interns.strings.iter().any(|s| s == target_sec);
            let peeled = interns.types.peeled(res_def.ty);
            let is_host_handle_like = !is_scalar_kind(&interns.types.get(res_def.ty)?.kind)
                && matches!(
                    interns.types.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                );
            (has_str && is_host_handle_like).then_some(OnceRewriteAction::ReplaceHostMarker {
                block: RBlockId(0),
                op_idx: 0,
                is_undefined,
            })
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program js_once cell classification, escape audit, and transactional rewrite"
)]
fn optimize_js_once_cells(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    // 1. Identify trivial `once` forwarder functions (`fn reg() -> T { js_once(init) }`).
    let mut forwarders: BTreeMap<JsName, JsName> = BTreeMap::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || is_externally_visible(&item.linkage, name, opts) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
            continue;
        };
        if let Some(init_name) = detect_once_forwarder(func, interns, items) {
            forwarders.insert(name.clone(), init_name);
        }
    }

    // 2. Discover candidate `js_once` cells referenced by live functions and classify their
    //    initializers.
    let mut cell_kinds: BTreeMap<JsName, OnceCellKind> = BTreeMap::new();
    let mut checked_inits: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(init_name) = resolve_once_init_fn_name(op, func, interns, items) else {
                    continue;
                };
                if !checked_inits.insert(init_name.clone()) {
                    continue;
                }
                let Some(init_item) = table.get(&init_name) else {
                    continue;
                };
                if is_externally_visible(&init_item.linkage, &init_name, opts) {
                    continue;
                }
                let (Some(Ok(init_func)), Some(init_interns)) =
                    (funcs.get(&init_name), init_item.jir.interns())
                else {
                    continue;
                };
                if let Some(kind) = classify_once_initializer(init_func, init_interns) {
                    cell_kinds.insert(init_name, kind);
                }
            }
        }
    }

    if cell_kinds.is_empty() {
        return BTreeSet::new();
    }

    let mut disqualified: BTreeSet<JsName> = BTreeSet::new();
    // Planned per-function rewrites keyed by `(func_name, cell_name)`.
    let mut planned: BTreeMap<JsName, Vec<(JsName, OnceRewriteAction)>> = BTreeMap::new();

    // 3. Audit every live item. Any reference from a non-analyzed item to an initializer or
    //    forwarder disqualifies that cell.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            for r in &item.refs {
                if cell_kinds.contains_key(r) {
                    disqualified.insert(r.clone());
                }
                if let Some(cell) = forwarders.get(r) {
                    disqualified.insert(cell.clone());
                }
            }
            continue;
        }
        // Skip the initializer functions themselves and pure forwarders when auditing callers.
        if cell_kinds.contains_key(name) || forwarders.contains_key(name) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
            for r in &item.refs {
                if cell_kinds.contains_key(r) {
                    disqualified.insert(r.clone());
                }
                if let Some(cell) = forwarders.get(r) {
                    disqualified.insert(cell.clone());
                }
            }
            continue;
        };

        let types = &interns.types;
        let n_values = func.values.len();
        let mut cell_of: IndexVec<ValueId, Option<JsName>> = IndexVec::from_elem(None, n_values);
        let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, n_values);
        let mut use_count: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_values);
        let mut once_producer_ops: Vec<(RBlockId, usize, JsName, bool)> = Vec::new();
        let mut any_cell = false;

        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((bi, oi));
                }
                op.kind.for_each_use(|v| {
                    use_count[v] = use_count[v].saturating_add(1);
                });
                // Disqualify any address-taken reference to an initializer or forwarder.
                if let OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(f),
                    ..
                }) = &op.kind
                {
                    if let Some(s) = interns.str(f.link_name) {
                        if let Some((k, _)) = cell_kinds.get_key_value(s) {
                            disqualified.insert(k.clone());
                        }
                        if let Some(cell) = forwarders.get(s) {
                            disqualified.insert(cell.clone());
                        }
                    }
                }
                let cell_hit = resolve_once_init_fn_name(op, func, interns, items)
                    .filter(|c| cell_kinds.contains_key(c))
                    .or_else(|| {
                        let OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            semantic: CallSemantic::Ordinary,
                            ..
                        } = &op.kind
                        else {
                            return None;
                        };
                        let callee_s = interns.str(*link_name)?;
                        forwarders
                            .get(callee_s)
                            .filter(|c| cell_kinds.contains_key(*c))
                            .cloned()
                    });
                if let Some(cell) = cell_hit {
                    if let Some(res) = op.result {
                        cell_of[res] = Some(cell.clone());
                        once_producer_ops.push((bi, oi, cell, false));
                        any_cell = true;
                    } else {
                        disqualified.insert(cell);
                    }
                }
            }
            if let Some(inv) = block.invoke_op() {
                inv.kind.for_each_use(|v| {
                    use_count[v] = use_count[v].saturating_add(1);
                });
                let cell_hit = resolve_once_init_fn_name(inv, func, interns, items)
                    .filter(|c| cell_kinds.contains_key(c))
                    .or_else(|| {
                        let OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            semantic: CallSemantic::Ordinary,
                            ..
                        } = &inv.kind
                        else {
                            return None;
                        };
                        let callee_s = interns.str(*link_name)?;
                        forwarders
                            .get(callee_s)
                            .filter(|c| cell_kinds.contains_key(*c))
                            .cloned()
                    });
                if let Some(cell) = cell_hit {
                    if let Some(res) = inv.result {
                        cell_of[res] = Some(cell.clone());
                        once_producer_ops.push((bi, usize::MAX, cell, true));
                        any_cell = true;
                    } else {
                        disqualified.insert(cell);
                    }
                }
            }
            block.term.for_each_use(|v| {
                use_count[v] = use_count[v].saturating_add(1);
            });
        }

        if !any_cell {
            continue;
        }

        // Propagate `cell_of` through copies, moves, transparent newtypes, and `Erase`/`Read`.
        for _ in 0..4 {
            let mut progress = false;
            for block in &func.blocks {
                for op in &block.plain_ops {
                    let Some(res) = op.result else { continue };
                    if cell_of[res].is_some() {
                        continue;
                    }
                    let propagated = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) => cell_of[*src].clone(),
                        OpKind::Aggregate { fields, .. } => types
                            .transparent_field(func.values[res].ty)
                            .and_then(|tf| fields.get(tf.field as usize).copied())
                            .and_then(|v| cell_of[v].clone()),
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => types
                            .transparent_field(func.values[*base].ty)
                            .filter(|tf| tf.field == *field)
                            .and_then(|_| cell_of[*base].clone()),
                        OpKind::Call { args, .. }
                            if matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                            ) && args.len() == 1 =>
                        {
                            cell_of[args[0]].clone()
                        }
                        _ => None,
                    };
                    if propagated.is_some() {
                        cell_of[res] = propagated;
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }

        // Audit every use of every tracked `once` value.
        let mut fn_actions: Vec<(JsName, OnceRewriteAction)> = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                let mut used_cells: Vec<(ValueId, JsName)> = Vec::new();
                op.kind.for_each_use(|v| {
                    if let Some(c) = &cell_of[v] {
                        used_cells.push((v, c.clone()));
                    }
                });
                if used_cells.is_empty() {
                    continue;
                }
                if let Some(res) = op.result {
                    if let Some(res_c) = &cell_of[res] {
                        if used_cells.iter().all(|(_, c)| c == res_c) {
                            continue;
                        }
                    }
                }
                // Check whether all uses belong to one cell and are allowed by its kind.
                let first_cell = &used_cells[0].1;
                if !used_cells.iter().all(|(_, c)| c == first_cell) {
                    for (_, c) in used_cells {
                        disqualified.insert(c);
                    }
                    continue;
                }
                match cell_kinds.get(first_cell) {
                    Some(OnceCellKind::WriteOnlyMap) => {
                        let is_only_set_recv = is_map_set_call(op, interns).is_some_and(|recv| {
                            used_cells.len() == 1
                                && used_cells[0].0 == recv
                                && op.result.is_none_or(|r| {
                                    use_count[r] == 0 || types.is_zst(func.values[r].ty)
                                })
                        });
                        if is_only_set_recv {
                            fn_actions.push((
                                first_cell.clone(),
                                OnceRewriteAction::DeletePlainOp(bi, oi),
                            ));
                        } else {
                            disqualified.insert(first_cell.clone());
                        }
                    }
                    Some(OnceCellKind::ConstProps(props)) => {
                        let folded = match_prop_get_static_key(op, func, interns, &defs)
                            .filter(|(recv, _)| used_cells.len() == 1 && used_cells[0].0 == *recv)
                            .and_then(|(_, key)| props.get(&key))
                            .and_then(|val| can_replace_prop_get_with(func, interns, op, val));
                        if let Some(mut action) = folded {
                            match &mut action {
                                OnceRewriteAction::ReplaceConstScalar { block, op_idx, .. }
                                | OnceRewriteAction::ReplaceHostMarker { block, op_idx, .. } => {
                                    *block = bi;
                                    *op_idx = oi;
                                }
                                _ => {}
                            }
                            fn_actions.push((first_cell.clone(), action));
                        } else {
                            disqualified.insert(first_cell.clone());
                        }
                    }
                    None => {
                        disqualified.insert(first_cell.clone());
                    }
                }
            }

            if let Some(inv) = block.invoke_op() {
                let mut used_cells: Vec<(ValueId, JsName)> = Vec::new();
                inv.kind.for_each_use(|v| {
                    if let Some(c) = &cell_of[v] {
                        used_cells.push((v, c.clone()));
                    }
                });
                if !used_cells.is_empty() {
                    let first_cell = &used_cells[0].1;
                    let ok = used_cells.iter().all(|(_, c)| c == first_cell)
                        && matches!(cell_kinds.get(first_cell), Some(OnceCellKind::WriteOnlyMap))
                        && is_map_set_call(inv, interns).is_some_and(|recv| {
                            used_cells.len() == 1
                                && used_cells[0].0 == recv
                                && inv.result.is_none_or(|r| {
                                    use_count[r] == 0 || types.is_zst(func.values[r].ty)
                                })
                        });
                    if ok {
                        fn_actions
                            .push((first_cell.clone(), OnceRewriteAction::ElideInvokeToGoto(bi)));
                    } else {
                        for (_, c) in used_cells {
                            disqualified.insert(c);
                        }
                    }
                }
            }

            block.term.for_each_use(|v| {
                if let Some(c) = &cell_of[v] {
                    disqualified.insert(c.clone());
                }
            });
        }

        // Also schedule removal of the `js_once` producer calls themselves when their cell
        // survives disqualification (all uses will be eliminated/folded!).
        for (bi, oi, cell, is_invoke) in once_producer_ops {
            if is_invoke {
                fn_actions.push((cell, OnceRewriteAction::ElideInvokeToGoto(bi)));
            } else {
                fn_actions.push((cell, OnceRewriteAction::DeletePlainOp(bi, oi)));
            }
        }
        if !fn_actions.is_empty() {
            planned.insert(name.clone(), fn_actions);
        }
    }

    // 4. Commit transactional rewrites for every surviving cell.
    let mut touched = BTreeSet::new();
    let emit_dw = dynamic_witness::enabled();
    for (fname, actions) in planned {
        let live_actions: Vec<(JsName, OnceRewriteAction)> = actions
            .into_iter()
            .filter(|(cell, _)| !disqualified.contains(cell))
            .collect();
        if live_actions.is_empty() {
            continue;
        }
        let checked_cells: BTreeSet<JsName> = if emit_dw {
            live_actions
                .iter()
                .filter(|(_, act)| matches!(act, OnceRewriteAction::ReplaceConstScalar { .. }))
                .map(|(cell, _)| cell.clone())
                .collect()
        } else {
            BTreeSet::new()
        };
        let Some(interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func,
            &interns.types,
            |candidate| {
                // Collect plain op deletions by block so indices don't shift mid-loop.
                let mut delete_plain: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
                let mut shadow_sites: Vec<StaticFoldShadowSite> = Vec::new();
                for (cell, act) in &live_actions {
                    match act {
                        OnceRewriteAction::DeletePlainOp(bi, oi) => {
                            if emit_dw && checked_cells.contains(cell) {
                                continue;
                            }
                            let op = &mut candidate.blocks[*bi].plain_ops[*oi];
                            if let Some(res) = op.result {
                                if interns.types.is_zst(candidate.values[res].ty) {
                                    op.kind = OpKind::Const(ConstTree::Unit);
                                } else {
                                    // Replace producer/dead call with a dummy pure scalar zero /
                                    // `Const(Unit)` only when unused after sibling edits; mark for
                                    // removal if unused, else replace with `Const(Scalar)` so
                                    // downstream dead chains sweep cleanly in DCE.
                                    delete_plain.entry(*bi).or_default().insert(*oi);
                                }
                            } else {
                                delete_plain.entry(*bi).or_default().insert(*oi);
                            }
                        }
                        OnceRewriteAction::ElideInvokeToGoto(bi) => {
                            if emit_dw && checked_cells.contains(cell) {
                                continue;
                            }
                            let block = &mut candidate.blocks[*bi];
                            if let RTerm::Invoke { op, normal, .. } = &block.term {
                                let target = normal.clone();
                                if let Some(res) = op.result {
                                    if interns.types.is_zst(candidate.values[res].ty) {
                                        block.plain_ops.push(Op {
                                            result: Some(res),
                                            origin: op.origin,
                                            kind: OpKind::Const(ConstTree::Unit),
                                        });
                                    } else {
                                        // Materialize a dummy zero value for the soon-to-be-dead
                                        // `once` handle so intermediate `Copy`/`Erase` ops verify
                                        // before DCE sweeps them.
                                        let size = interns
                                            .types
                                            .get(candidate.values[res].ty)
                                            .and_then(|d| d.layout.size())
                                            .and_then(|s| u8::try_from(s).ok())
                                            .filter(|&s| matches!(s, 1 | 2 | 4 | 8 | 16))
                                            .unwrap_or(4);
                                        block.plain_ops.push(Op {
                                            result: Some(res),
                                            origin: op.origin,
                                            kind: OpKind::Const(ConstTree::Scalar {
                                                bits: 0,
                                                bytes: size,
                                            }),
                                        });
                                    }
                                }
                                block.term = RTerm::Goto(target);
                            }
                        }
                        OnceRewriteAction::ReplaceConstScalar {
                            block,
                            op_idx,
                            bits,
                            bytes,
                        } => {
                            let op = &mut candidate.blocks[*block].plain_ops[*op_idx];
                            let orig_kind = std::mem::replace(
                                &mut op.kind,
                                OpKind::Const(ConstTree::Scalar {
                                    bits: *bits,
                                    bytes: *bytes,
                                }),
                            );
                            if emit_dw {
                                if let Some(res) = op.result {
                                    let res_def = candidate.values[res];
                                    if res_def.carrier == Carrier::Baseline
                                        && dynamic_witness::is_checkable_scalar_ty(
                                            &interns.types,
                                            res_def.ty,
                                        )
                                    {
                                        shadow_sites.push(StaticFoldShadowSite {
                                            block: *block,
                                            anchor_val: res,
                                            live_read_kind: orig_kind,
                                            expected: res,
                                            ty: res_def.ty,
                                            origin: op.origin,
                                        });
                                    }
                                }
                            }
                        }
                        OnceRewriteAction::ReplaceHostMarker {
                            block,
                            op_idx,
                            is_undefined,
                        } => {
                            let target_sec = if *is_undefined {
                                "mires.host.undefined"
                            } else {
                                "mires.host.null"
                            };
                            let sec_idx = interns.strings.iter().position(|s| s == target_sec)?;
                            let sec_id = mires_object::jir::StrId(sec_idx as u32);
                            let op = &mut candidate.blocks[*block].plain_ops[*op_idx];
                            if let OpKind::Call { args, semantic, .. } = &mut op.kind {
                                args.clear();
                                *semantic = CallSemantic::Host(HostPayload::Marker {
                                    section: sec_id,
                                    def: DefinitionId {
                                        crate_id: 0,
                                        local_hash: 0,
                                    },
                                    helpers: Vec::new(),
                                });
                            }
                        }
                    }
                }
                for (bi, indices) in delete_plain {
                    let block = &mut candidate.blocks[bi];
                    for &oi in indices.iter().rev() {
                        if let Some(res) = block.plain_ops[oi].result {
                            // Keep a pure placeholder const so any trailing dead `Copy`/`Erase`
                            // ops verify cleanly until DCE sweeps the whole dead chain.
                            let size = interns
                                .types
                                .get(candidate.values[res].ty)
                                .and_then(|d| d.layout.size())
                                .and_then(|s| u8::try_from(s).ok())
                                .filter(|&s| matches!(s, 1 | 2 | 4 | 8 | 16));
                            if let Some(bytes) = size {
                                block.plain_ops[oi].kind =
                                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes });
                            } else {
                                block.plain_ops.remove(oi);
                            }
                        } else {
                            block.plain_ops.remove(oi);
                        }
                    }
                }
                if !shadow_sites.is_empty() {
                    let _ = dynamic_witness::materialize_static_fold_checks(
                        candidate,
                        &interns.types,
                        Some(interns),
                        shadow_sites,
                    );
                }
                let mut witnesses = Vec::new();
                let _ = dce::run_with_interns(
                    candidate,
                    &interns.types,
                    interns,
                    &dce::Options::default(),
                    &mut witnesses,
                );
                Some(witnesses)
            },
            |verified, witnesses| witness::check_all(witnesses, verified, &interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            *func = updated;
            touched.insert(fname);
        }
    }
    touched
}

// -------------------------------------------------------------------------------------------------
// Part 3: Pure `Symbol.for("<literal>")` `js_once -> js_init` eager hoisting promotion
// -------------------------------------------------------------------------------------------------

enum SymbolOnceSite {
    PlainOp { block: RBlockId, op_idx: usize },
    InvokeTerm { block: RBlockId },
}

fn is_pure_symbol_init_const(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Str(_) => true,
        ConstTree::Reference(inner) => is_pure_symbol_init_const(inner),
        ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
            fields.iter().all(is_pure_symbol_init_const)
        }
        _ => false,
    }
}

fn is_pure_symbol_init_helper_op(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Const(tree) => is_pure_symbol_init_const(tree),
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. }
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Call { semantic, .. } => {
            matches!(
                call_host_intrinsic(op, interns),
                Some(HostIntrinsic::Undefined | HostIntrinsic::Null | HostIntrinsic::Erase)
            ) && !matches!(
                semantic.host_payload(),
                Some(HostPayload::Marker { helpers, .. }) if !helpers.is_empty()
            )
        }
        _ => false,
    }
}

fn static_str_on_path<'a>(
    interns: &'a Interns,
    path_ops: &[&Op],
    path_defs: &IndexVec<ValueId, Option<usize>>,
    param_alias: &BTreeMap<ValueId, ValueId>,
    mut v: ValueId,
) -> Option<&'a str> {
    for _ in 0..12 {
        if let Some(&arg) = param_alias.get(&v) {
            v = arg;
            continue;
        }
        let idx = path_defs[v]?;
        match &path_ops[idx].kind {
            OpKind::Const(ConstTree::Str(id)) => return interns.str(*id),
            OpKind::Const(ConstTree::Reference(inner)) => {
                if let ConstTree::Str(id) = inner.as_ref() {
                    return interns.str(*id);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

fn is_symbol_safe_return_ty(types: &TypeTable, ty: TypeId) -> bool {
    !crate::lower::bstr::reaches_str(types, ty)
        && !matches!(
            types.get(types.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Float(_))
        )
}

fn is_pure_symbol_for_call(
    op: &Op,
    func: &Func,
    interns: &Interns,
    path_ops: &[&Op],
    path_defs: &IndexVec<ValueId, Option<usize>>,
    param_alias: &BTreeMap<ValueId, ValueId>,
) -> bool {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return false;
    };
    let &[key_arg] = args.as_slice() else {
        return false;
    };
    let Some(res) = op.result else {
        return false;
    };
    let Some(HostPayload::Extern(bytes_id)) = semantic.host_payload() else {
        return false;
    };
    let Some(text) = interns
        .bytes(*bytes_id)
        .and_then(|b| std::str::from_utf8(b).ok())
    else {
        return false;
    };
    let Ok(desc) = Descriptor::decode(text) else {
        return false;
    };
    let is_global_symbol_for = desc.name == "Symbol.for"
        && matches!(
            desc.op,
            JsOp::Call {
                root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
                return_kind: ReturnKind::Plain,
                variadic: false,
            } | JsOp::Method {
                root: MemberRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            }
        );
    if !is_global_symbol_for {
        return false;
    }
    static_str_on_path(interns, path_ops, path_defs, param_alias, key_arg).is_some()
        && is_symbol_safe_return_ty(&interns.types, func.values[res].ty)
        && is_symbol_safe_return_ty(&interns.types, func.sig.result)
}

fn is_pure_symbol_for_initializer(func: &Func, interns: &Interns) -> bool {
    if !func
        .params()
        .iter()
        .all(|&p| interns.types.is_zst(func.values[p].ty))
    {
        return false;
    }

    let mut path_ops: Vec<&Op> = Vec::new();
    let mut param_alias: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut cur_bb = RBlockId(0);
    let ret_val = loop {
        if !visited.insert(cur_bb) || visited.len() > 8 {
            return false;
        }
        let blk = &func.blocks[cur_bb];
        for op in &blk.plain_ops {
            path_ops.push(op);
        }
        match &blk.term {
            RTerm::Return(Some(rv)) => break *rv,
            RTerm::Goto(target) => {
                let next_params = &func.blocks[target.block].params;
                if target.args.len() != next_params.len() {
                    return false;
                }
                for (&p, &a) in next_params.iter().zip(target.args.iter()) {
                    param_alias.insert(p, a);
                }
                cur_bb = target.block;
            }
            RTerm::Invoke { op, normal, .. } => {
                path_ops.push(op);
                let next_params = &func.blocks[normal.block].params;
                if normal.args.len() != next_params.len() {
                    return false;
                }
                for (&p, &a) in next_params.iter().zip(normal.args.iter()) {
                    param_alias.insert(p, a);
                }
                cur_bb = normal.block;
            }
            _ => return false,
        }
    };

    let mut path_defs: IndexVec<ValueId, Option<usize>> =
        IndexVec::from_elem(None, func.values.len());
    for (idx, op) in path_ops.iter().enumerate() {
        if let Some(res) = op.result {
            path_defs[res] = Some(idx);
        }
    }

    let mut root = ret_val;
    for _ in 0..12 {
        if let Some(&arg) = param_alias.get(&root) {
            root = arg;
            continue;
        }
        let Some(idx) = path_defs[root] else { break };
        let op = path_ops[idx];
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => root = *src,
            OpKind::Aggregate { fields, .. } => {
                let Some(tf) = interns.types.transparent_field(func.values[root].ty) else {
                    break;
                };
                let Some(&inner) = fields.get(tf.field as usize) else {
                    break;
                };
                root = inner;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let Some(tf) = interns.types.transparent_field(func.values[*base].ty) else {
                    break;
                };
                if tf.field != *field {
                    break;
                }
                root = *base;
            }
            OpKind::Call { args, semantic, .. }
                if call_host_intrinsic(op, interns) == Some(HostIntrinsic::Erase)
                    && args.len() == 1
                    && !matches!(
                        semantic.host_payload(),
                        Some(HostPayload::Marker { helpers, .. }) if !helpers.is_empty()
                    ) =>
            {
                root = args[0];
            }
            _ => break,
        }
    }

    let Some(root_idx) = path_defs[root] else {
        return false;
    };
    let root_op = path_ops[root_idx];
    if !is_pure_symbol_for_call(root_op, func, interns, &path_ops, &path_defs, &param_alias) {
        return false;
    }

    for (idx, op) in path_ops.iter().enumerate() {
        if idx != root_idx && !is_pure_symbol_init_helper_op(op, interns) {
            return false;
        }
    }
    true
}

fn is_rewritable_once_call(op: &Op, interns: &Interns) -> bool {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::Once) {
        return false;
    }
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return false;
    };
    match semantic.host_payload() {
        Some(HostPayload::Marker { helpers, .. }) => helpers.is_empty(),
        None => matches!(callee, RCallee::Direct { .. }),
        _ => false,
    }
}

fn rewrite_once_op_to_init(op: &mut Op, init_sec_id: mires_object::jir::StrId) -> bool {
    let OpKind::Call {
        callee, semantic, ..
    } = &mut op.kind
    else {
        return false;
    };
    match semantic {
        CallSemantic::Host(HostPayload::Marker {
            section, helpers, ..
        }) if helpers.is_empty() => {
            *section = init_sec_id;
            true
        }
        other if other.host_payload().is_none() => {
            let RCallee::Direct { item, .. } = callee else {
                return false;
            };
            *other = CallSemantic::Host(HostPayload::Marker {
                section: init_sec_id,
                def: item.definition,
                helpers: Vec::new(),
            });
            true
        }
        _ => false,
    }
}

fn apply_symbol_once_promotion(
    func: &mut VerifiedFunc<PreAbi>,
    sites: &[SymbolOnceSite],
    interns: &Interns,
    init_sec_id: mires_object::jir::StrId,
) -> bool {
    let outcome = try_rewrite_func(
        func,
        &interns.types,
        |candidate| {
            let mut elided_invoke = false;
            for site in sites {
                match *site {
                    SymbolOnceSite::PlainOp { block, op_idx } => {
                        let op = candidate.blocks[block].plain_ops.get_mut(op_idx)?;
                        if !rewrite_once_op_to_init(op, init_sec_id) {
                            return None;
                        }
                    }
                    SymbolOnceSite::InvokeTerm { block } => {
                        let blk = &mut candidate.blocks[block];
                        let old_term = std::mem::replace(&mut blk.term, RTerm::Unreachable);
                        let RTerm::Invoke { op, normal, .. } = old_term else {
                            return None;
                        };
                        let mut plain_op = op.into_op();
                        if !rewrite_once_op_to_init(&mut plain_op, init_sec_id) {
                            return None;
                        }
                        blk.plain_ops.push(plain_op);
                        blk.term = RTerm::Goto(normal);
                        elided_invoke = true;
                    }
                }
            }
            let mut witnesses = Vec::new();
            if elided_invoke {
                let _ = dce::run_with_interns(
                    candidate,
                    &interns.types,
                    interns,
                    &dce::Options::default(),
                    &mut witnesses,
                );
            }
            Some(witnesses)
        },
        |verified, witnesses| witness::check_all(witnesses, verified, &interns.types).is_ok(),
    );
    if let TxOutcome::Committed { func: updated, .. } = outcome {
        *func = updated;
        true
    } else {
        false
    }
}

/// Promotes live `mires.host.once(init)` calls whose zero-capture initializer is provably a pure
/// `Symbol.for("<static string literal>")` into eager module-level `mires.host.init(init)` cells.
/// Returns the set of modified function names.
pub(crate) fn promote_pure_symbol_once(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    let empty_bodies = BTreeMap::new();
    let effective_live = compute_post_o_ir_live_set(table, funcs, &empty_bodies, live, opts);

    let mut pure_symbol_inits: BTreeMap<JsName, bool> = BTreeMap::new();
    let mut planned: BTreeMap<JsName, Vec<SymbolOnceSite>> = BTreeMap::new();

    for name in &effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
            continue;
        };
        let mut sites = Vec::new();
        let mut check_site = |op: &Op, site: SymbolOnceSite| {
            if !is_rewritable_once_call(op, interns) {
                return;
            }
            let Some(init_name) = resolve_once_init_fn_name(op, func, interns, items) else {
                return;
            };
            let is_pure = *pure_symbol_inits
                .entry(init_name.clone())
                .or_insert_with(|| {
                    let (Some(Ok(init_func)), Some(init_interns)) = (
                        funcs.get(&init_name),
                        table.get(&init_name).and_then(|it| it.jir.interns()),
                    ) else {
                        return false;
                    };
                    is_pure_symbol_for_initializer(init_func, init_interns)
                });
            if is_pure {
                sites.push(site);
            }
        };
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                check_site(
                    op,
                    SymbolOnceSite::PlainOp {
                        block: bi,
                        op_idx: oi,
                    },
                );
            }
            if let Some(inv) = block.invoke_op() {
                check_site(inv, SymbolOnceSite::InvokeTerm { block: bi });
            }
        }
        if !sites.is_empty() {
            planned.insert(name.clone(), sites);
        }
    }

    let mut touched = BTreeSet::new();
    let init_section = HostIntrinsic::Init.section_name();
    for (fname, sites) in planned {
        let existing_sec = table
            .get(&fname)
            .and_then(|it| it.jir.interns())
            .and_then(|interns| interns.str_id(init_section));
        if let Some(init_sec_id) = existing_sec {
            let Some(interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
                continue;
            };
            let Some(Ok(func)) = funcs.get_mut(&fname) else {
                continue;
            };
            if apply_symbol_once_promotion(func, &sites, interns, init_sec_id) {
                touched.insert(fname);
            }
        } else {
            let Some(mut next_interns) = table.get(&fname).and_then(|it| it.jir.interns()).cloned()
            else {
                continue;
            };
            let init_sec_id = next_interns.intern_str(init_section);
            let Some(Ok(func)) = funcs.get_mut(&fname) else {
                continue;
            };
            if apply_symbol_once_promotion(func, &sites, &next_interns, init_sec_id) {
                if let Some(item) = table.get_mut(&fname) {
                    item.jir.use_interns(next_interns);
                }
                touched.insert(fname);
            }
        }
    }
    touched
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::item::{AllocatorProvider, ItemMap, LinkJir, OptimizationInfo};
    use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, BodySemantic, FnBody, Signature, StaticBody, Terminator,
    };
    use crate::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        PointerForm, TransparentField, TypeDescriptor,
    };
    use crate::lower::js::host::ItemEntry;
    use mires_object::jir::StrId;

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const U32: TypeId = TypeId(4);
    const ATOMIC_BOOL: TypeId = TypeId(5);
    const REF_ATOMIC: TypeId = TypeId(6);
    const PTR_MUT_U8: TypeId = TypeId(7);
    const JS_VAL: TypeId = TypeId(8);
    const STR_TY: TypeId = TypeId(9);
    const REF_STR: TypeId = TypeId(10);
    const INIT_CLOSURE: TypeId = TypeId(11);

    fn base_interns() -> Interns {
        let mut interns = Interns::new();
        let mut add = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js,
            });
        };
        let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            int,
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
        };
        add(
            UNIT,
            TypeKind::Tuple(Vec::new()),
            LayoutFacts::zst(),
            plain_js(UNIT, None),
        );
        add(
            BOOL,
            TypeKind::Bool,
            LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            plain_js(BOOL, None),
        );
        add(
            U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            plain_js(
                U8,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
            ),
        );
        add(
            U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        );
        add(
            ATOMIC_BOOL,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U8,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U8 }),
                peeled: U8,
                ..plain_js(U8, None)
            },
        );
        add(
            REF_ATOMIC,
            TypeKind::Reference {
                pointee: ATOMIC_BOOL,
                mutable: false,
            },
            LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(REF_ATOMIC, None)
            },
        );
        add(
            PTR_MUT_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(PTR_MUT_U8, None)
            },
        );
        add(
            JS_VAL,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 51,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U32 }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        );
        add(
            STR_TY,
            TypeKind::Str,
            LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            plain_js(STR_TY, None),
        );
        add(
            REF_STR,
            TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            plain_js(REF_STR, None),
        );
        add(
            INIT_CLOSURE,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 60,
                },
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            LayoutFacts::zst(),
            plain_js(INIT_CLOSURE, None),
        );
        interns
    }

    fn mk_link_item(
        name: &str,
        kind: ItemKind,
        linkage: Linkage,
        mut interns: Interns,
        body: Option<Body>,
        refs: Vec<JsName>,
    ) -> LinkItem {
        let path_id = interns.intern_str("test.rs");
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let body = body.unwrap_or_else(|| {
            Body::Function(FnBody {
                item: item_id,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
                locals: IndexVec::new(),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
            })
        });
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind,
            js: String::new(),
            refs: refs.into_iter().collect(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::new(name.to_owned()),
                    Some(item_id),
                ),
                body,
                OriginTable::empty(path_id),
                Arc::new(interns),
            ),
        }
    }

    #[test]
    fn folds_never_written_atomic_bool_static_and_preserves_written_static() {
        let mut interns = base_interns();
        let s_flag = interns.intern_str("SSR_ACTIVE");
        let s_load = interns.intern_str("atomic_load_relaxed");
        let s_store = interns.intern_str("atomic_store_relaxed");

        let static_def = DefinitionId {
            crate_id: 0,
            local_hash: 70,
        };
        let static_body = Body::Static(StaticBody {
            item: ItemId {
                definition: static_def,
                instantiation: 0,
            },
            mutable: false,
            ty: ATOMIC_BOOL,
            init: ConstTree::Aggregate(vec![ConstTree::Scalar { bits: 0, bytes: 1 }]),
        });

        // Reader function: `atomic_load_relaxed(&SSR_ACTIVE as *mut u8)`
        let mut rb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 71,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: U8,
            },
        );
        let e = FuncBuilder::ENTRY;
        let ptr = rb.op(
            e,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: static_def,
                    link_name: s_flag,
                }),
                offset: 0,
            }),
            REF_ATOMIC,
            O,
        );
        let raw = rb.op(
            e,
            OpKind::RawView {
                root: Root::Value(ptr),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U8 }],
                mutable: true,
            },
            PTR_MUT_U8,
            O,
        );
        let loaded = rb.op(
            e,
            OpKind::Intrinsic {
                name: s_load,
                types: vec![U8],
                args: vec![raw],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            U8,
            O,
        );
        rb.terminate(e, RTerm::Return(Some(loaded)));
        let reader_func = rb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("reader verifies");

        // Positive case: no writer reachable -> folds to constant `0u8`.
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("SSR_ACTIVE".to_owned()),
            mk_link_item(
                "SSR_ACTIVE",
                ItemKind::Static,
                Linkage::Internal,
                interns.clone(),
                Some(static_body),
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("is_ssr_active".to_owned()),
            mk_link_item(
                "is_ssr_active",
                ItemKind::Fn,
                Linkage::exported(JsName::new("is_ssr_active".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("SSR_ACTIVE".to_owned())],
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(
            JsName::new("is_ssr_active".to_owned()),
            Ok(reader_func.clone()),
        );
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut opts = Opts::default();
        opts.roots.push("is_ssr_active".to_owned());

        let touched = run(&table, &mut funcs, &live, &opts, &ItemIndex::new());
        assert!(touched.contains(&JsName::new("is_ssr_active".to_owned())));
        let folded = funcs
            .get(&JsName::new("is_ssr_active".to_owned()))
            .unwrap()
            .as_ref()
            .unwrap();
        assert!(
            folded.blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .any(|op| matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 })
                )),
            "expected folded scalar 0"
        );
        assert!(
            !folded.blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Intrinsic { .. })),
            "expected atomic_load removed"
        );

        // Negative case: add a reachable writer (`atomic_store_relaxed`) -> MUST NOT fold!
        let mut wb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 72,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: UNIT,
            },
        );
        let we = FuncBuilder::ENTRY;
        let wptr = wb.op(
            we,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: static_def,
                    link_name: s_flag,
                }),
                offset: 0,
            }),
            REF_ATOMIC,
            O,
        );
        let wraw = wb.op(
            we,
            OpKind::RawView {
                root: Root::Value(wptr),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U8 }],
                mutable: true,
            },
            PTR_MUT_U8,
            O,
        );
        let one = wb.op(
            we,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
            U8,
            O,
        );
        wb.effect(
            we,
            OpKind::Intrinsic {
                name: s_store,
                types: vec![U8],
                args: vec![wraw, one],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            O,
        );
        wb.terminate(we, RTerm::Return(None));
        let writer_func = wb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("writer verifies");

        table.insert(
            JsName::new("enable_ssr".to_owned()),
            mk_link_item(
                "enable_ssr",
                ItemKind::Fn,
                Linkage::exported(JsName::new("enable_ssr".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("SSR_ACTIVE".to_owned())],
            ),
        );
        funcs.insert(JsName::new("is_ssr_active".to_owned()), Ok(reader_func));
        funcs.insert(JsName::new("enable_ssr".to_owned()), Ok(writer_func));
        let live2: BTreeSet<JsName> = table.keys().cloned().collect();
        opts.roots.push("enable_ssr".to_owned());

        let touched2 = run(&table, &mut funcs, &live2, &opts, &ItemIndex::new());
        assert!(touched2.is_empty(), "written static must never fold");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end positive and negative WeakMap js_once IR fixture"
    )]
    fn eliminates_write_only_js_once_weakmap_and_keeps_when_get_is_reachable() {
        let mut interns = base_interns();
        let s_once = interns.intern_str("mires.host.once");
        let s_dummy = interns.intern_str("dummy");
        let encode_extern = |desc: Descriptor| -> Vec<u8> {
            desc.encode()
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .expect("descriptor starts with prefix")
                .as_bytes()
                .to_vec()
        };
        let new_wm_bytes = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::New {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "WeakMap".to_owned(),
            slots: BTreeMap::new(),
        }));
        let set_bytes = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "set".to_owned(),
            slots: BTreeMap::new(),
        }));
        let get_bytes = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "get".to_owned(),
            slots: BTreeMap::new(),
        }));

        let init_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 60,
            },
            instantiation: INIT_CLOSURE.0,
        };
        let mut ib = FuncBuilder::new(
            init_item_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![INIT_CLOSURE],
                result: JS_VAL,
            },
        );
        let ie = FuncBuilder::ENTRY;
        let _env = ib.param(INIT_CLOSURE, O);
        let wm = ib.op(
            ie,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 80,
                        },
                        instantiation: 0,
                    },
                    link_name: s_dummy,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(new_wm_bytes)),
            },
            JS_VAL,
            O,
        );
        ib.terminate(ie, RTerm::Return(Some(wm)));
        let init_func = ib
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("init verifies");

        // Caller doing `js_once(init).set(k, v)` only.
        let mut cb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 81,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, JS_VAL],
                result: UNIT,
            },
        );
        let ce = FuncBuilder::ENTRY;
        let pk = cb.param(JS_VAL, O);
        let pv = cb.param(JS_VAL, O);
        let clos = cb.op(ce, OpKind::Const(ConstTree::Unit), INIT_CLOSURE, O);
        let map = cb.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 82,
                        },
                        instantiation: 0,
                    },
                    link_name: s_dummy,
                },
                args: vec![clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_once,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 82,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let _set_res = cb.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 83,
                        },
                        instantiation: 0,
                    },
                    link_name: s_dummy,
                },
                args: vec![map, pk, pv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(set_bytes)),
            },
            UNIT,
            O,
        );
        cb.terminate(ce, RTerm::Return(None));
        let register_func = cb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("register verifies");

        let mut items = ItemIndex::new();
        items.insert(
            init_item_id,
            ItemEntry {
                name: "wm_init".to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![INIT_CLOSURE],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: true,
                standard: None,
            },
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("wm_init".to_owned()),
            mk_link_item(
                "wm_init",
                ItemKind::Fn,
                Linkage::Internal,
                interns.clone(),
                None,
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("register".to_owned()),
            mk_link_item(
                "register",
                ItemKind::Fn,
                Linkage::exported(JsName::new("register".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("wm_init".to_owned())],
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("wm_init".to_owned()), Ok(init_func));
        funcs.insert(
            JsName::new("register".to_owned()),
            Ok(register_func.clone()),
        );
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut opts = Opts::default();
        opts.roots.push("register".to_owned());

        // Positive case: write-only WeakMap -> `.set` and `js_once` both eliminated!
        let touched = run(&table, &mut funcs, &live, &opts, &items);
        assert!(touched.contains(&JsName::new("register".to_owned())));
        let opt_reg = funcs
            .get(&JsName::new("register".to_owned()))
            .unwrap()
            .as_ref()
            .unwrap();
        assert!(
            opt_reg.blocks[RBlockId(0)].plain_ops.is_empty(),
            "expected write-only WeakMap.set and js_once completely removed, got: {:?}",
            opt_reg.blocks[RBlockId(0)].plain_ops
        );

        // Negative case: add a live reader calling `js_once(init).get(k)` -> MUST NOT delete `.set`!
        let mut gb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 84,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL],
                result: JS_VAL,
            },
        );
        let ge = FuncBuilder::ENTRY;
        let gk = gb.param(JS_VAL, O);
        let gclos = gb.op(ge, OpKind::Const(ConstTree::Unit), INIT_CLOSURE, O);
        let gmap = gb.op(
            ge,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 82,
                        },
                        instantiation: 0,
                    },
                    link_name: s_dummy,
                },
                args: vec![gclos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_once,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 82,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let got = gb.op(
            ge,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 85,
                        },
                        instantiation: 0,
                    },
                    link_name: s_dummy,
                },
                args: vec![gmap, gk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(get_bytes)),
            },
            JS_VAL,
            O,
        );
        gb.terminate(ge, RTerm::Return(Some(got)));
        let reader_func = gb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("reader verifies");

        table.insert(
            JsName::new("lookup".to_owned()),
            mk_link_item(
                "lookup",
                ItemKind::Fn,
                Linkage::exported(JsName::new("lookup".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("wm_init".to_owned())],
            ),
        );
        funcs.insert(JsName::new("register".to_owned()), Ok(register_func));
        funcs.insert(JsName::new("lookup".to_owned()), Ok(reader_func));
        let live2: BTreeSet<JsName> = table.keys().cloned().collect();
        opts.roots.push("lookup".to_owned());

        let touched2 = run(&table, &mut funcs, &live2, &opts, &items);
        assert!(
            touched2.is_empty(),
            "WeakMap with reachable .get() must NOT be eliminated"
        );
    }

    #[test]
    fn folds_const_prop_js_once_object_and_rejects_when_mutated() {
        let mut interns = base_interns();
        let s_once = interns.intern_str("mires.host.once");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_erase = interns.intern_str("mires.host.erase");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_propset = interns.intern_str("mires.host.propset");
        let s_key = interns.intern_str("mode");
        let s_dummy = interns.intern_str("dummy");

        let mk_marker = |sec: StrId, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 90,
                    },
                    instantiation: 0,
                },
                link_name: s_dummy,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: sec,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 90,
                },
                helpers: Vec::new(),
            }),
        };

        let init_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 60,
            },
            instantiation: INIT_CLOSURE.0,
        };
        let mut ib = FuncBuilder::new(
            init_item_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![INIT_CLOSURE],
                result: JS_VAL,
            },
        );
        let ie = FuncBuilder::ENTRY;
        let _env = ib.param(INIT_CLOSURE, O);
        let k = ib.op(ie, OpKind::Const(ConstTree::Str(s_key)), REF_STR, O);
        let c42 = ib.op(
            ie,
            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 }),
            U32,
            O,
        );
        let c42_js = ib.op(ie, mk_marker(s_erase, vec![c42]), JS_VAL, O);
        let obj = ib.op(ie, mk_marker(s_objlit, vec![k, c42_js]), JS_VAL, O);
        ib.terminate(ie, RTerm::Return(Some(obj)));
        let init_func = ib
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("init verifies");

        let mut rb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 91,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: U32,
            },
        );
        let re = FuncBuilder::ENTRY;
        let clos = rb.op(re, OpKind::Const(ConstTree::Unit), INIT_CLOSURE, O);
        let once_obj = rb.op(re, mk_marker(s_once, vec![clos]), JS_VAL, O);
        let rk = rb.op(re, OpKind::Const(ConstTree::Str(s_key)), REF_STR, O);
        let got = rb.op(re, mk_marker(s_propget, vec![once_obj, rk]), U32, O);
        rb.terminate(re, RTerm::Return(Some(got)));
        let reader_func = rb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("reader verifies");

        let mut items = ItemIndex::new();
        items.insert(
            init_item_id,
            ItemEntry {
                name: "cfg_init".to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![INIT_CLOSURE],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: true,
                standard: None,
            },
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("cfg_init".to_owned()),
            mk_link_item(
                "cfg_init",
                ItemKind::Fn,
                Linkage::Internal,
                interns.clone(),
                None,
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("read_mode".to_owned()),
            mk_link_item(
                "read_mode",
                ItemKind::Fn,
                Linkage::exported(JsName::new("read_mode".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("cfg_init".to_owned())],
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("cfg_init".to_owned()), Ok(init_func));
        funcs.insert(JsName::new("read_mode".to_owned()), Ok(reader_func.clone()));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut opts = Opts::default();
        opts.roots.push("read_mode".to_owned());

        // Positive case: no PropSet -> PropGet folds to `42u32` and `js_once` disappears.
        let touched = run(&table, &mut funcs, &live, &opts, &items);
        assert!(touched.contains(&JsName::new("read_mode".to_owned())));
        let opt_r = funcs
            .get(&JsName::new("read_mode".to_owned()))
            .unwrap()
            .as_ref()
            .unwrap();
        assert_eq!(opt_r.blocks[RBlockId(0)].plain_ops.len(), 1);
        assert!(matches!(
            opt_r.blocks[RBlockId(0)].plain_ops[0].kind,
            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 })
        ));

        // Negative case: add a writer calling `PropSet(js_once(init), "mode", 99)` -> MUST NOT fold!
        let mut wb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 92,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: UNIT,
            },
        );
        let we = FuncBuilder::ENTRY;
        let wclos = wb.op(we, OpKind::Const(ConstTree::Unit), INIT_CLOSURE, O);
        let wobj = wb.op(we, mk_marker(s_once, vec![wclos]), JS_VAL, O);
        let wk = wb.op(we, OpKind::Const(ConstTree::Str(s_key)), REF_STR, O);
        let c99 = wb.op(
            we,
            OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
            U32,
            O,
        );
        let c99_js = wb.op(we, mk_marker(s_erase, vec![c99]), JS_VAL, O);
        let _ = wb.op(we, mk_marker(s_propset, vec![wobj, wk, c99_js]), UNIT, O);
        wb.terminate(we, RTerm::Return(None));
        let writer_func = wb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("writer verifies");

        table.insert(
            JsName::new("write_mode".to_owned()),
            mk_link_item(
                "write_mode",
                ItemKind::Fn,
                Linkage::exported(JsName::new("write_mode".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("cfg_init".to_owned())],
            ),
        );
        funcs.insert(JsName::new("read_mode".to_owned()), Ok(reader_func));
        funcs.insert(JsName::new("write_mode".to_owned()), Ok(writer_func));
        let live2: BTreeSet<JsName> = table.keys().cloned().collect();
        opts.roots.push("write_mode".to_owned());

        let touched2 = run(&table, &mut funcs, &live2, &opts, &items);
        assert!(touched2.is_empty(), "mutated js_once object must NOT fold");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end positive (plain_op + Invoke) and negative (panic arm + writer) scalar-reader static folding fixture"
    )]
    fn folds_switch_scalar_reader_plain_and_invoke_and_refuses_panic_or_written() {
        use crate::jir::repr::{BlockTarget, InvokeOp, SwitchCase};

        let mut interns = base_interns();
        let s_flag = interns.intern_str("SSR_ACTIVE_C");
        let s_v = interns.intern_str("v");
        let s_cell_get = interns.intern_str("unsafe_cell_get");
        let s_atomic_load = interns.intern_str("core_atomic_load");
        let s_load_relaxed = interns.intern_str("atomic_load_relaxed");
        let s_store_relaxed = interns.intern_str("atomic_store_relaxed");

        const UNSAFE_CELL_U8: TypeId = TypeId(20);
        const NON_TRANSPARENT_ATOMIC_BOOL: TypeId = TypeId(21);
        const REF_UNSAFE_CELL_U8: TypeId = TypeId(22);
        const PTR_CONST_U8: TypeId = TypeId(23);

        let plain_js = |id: TypeId| JsFacts {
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
        };
        interns.intern_type(TypeDescriptor {
            id: UNSAFE_CELL_U8,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 201,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_v,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U8,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U8 }),
                peeled: U8,
                ..plain_js(U8)
            },
        });
        // Non-transparent `#[repr(C)] struct AtomicBool { v: UnsafeCell<u8> }`.
        interns.intern_type(TypeDescriptor {
            id: NON_TRANSPARENT_ATOMIC_BOOL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 202,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_flag,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_v),
                        ty: UNSAFE_CELL_U8,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(s_v),
                    ty: UNSAFE_CELL_U8,
                    offset: 0,
                }],
                ..plain_js(NON_TRANSPARENT_ATOMIC_BOOL)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_UNSAFE_CELL_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: UNSAFE_CELL_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(REF_UNSAFE_CELL_U8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_CONST_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(PTR_CONST_U8)
            },
        });

        let static_def = DefinitionId {
            crate_id: 0,
            local_hash: 210,
        };
        let static_body = Body::Static(StaticBody {
            item: ItemId {
                definition: static_def,
                instantiation: 0,
            },
            mutable: false,
            ty: NON_TRANSPARENT_ATOMIC_BOOL,
            init: ConstTree::Aggregate(vec![ConstTree::Scalar { bits: 0, bytes: 1 }]),
        });

        // 1. Uninlined transparent pointer projector: `unsafe_cell_get(&UnsafeCell<u8>) -> *const u8`.
        let get_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 211,
            },
            instantiation: 0,
        };
        let mut gb = FuncBuilder::new(
            get_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_UNSAFE_CELL_U8],
                result: PTR_CONST_U8,
            },
        );
        let ge = FuncBuilder::ENTRY;
        let gp = gb.param(REF_UNSAFE_CELL_U8, O);
        let gcast = gb.op(
            ge,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: gp,
                from: REF_UNSAFE_CELL_U8,
                to: PTR_CONST_U8,
            },
            PTR_CONST_U8,
            O,
        );
        gb.terminate(ge, RTerm::Return(Some(gcast)));
        let get_func = gb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("unsafe_cell_get verifies");

        // 2. Uninlined `atomic_load(ptr: *const u8, order: u8) -> u8`:
        //    `switch(order) { 0 => atomic_load_relaxed(ptr), _ => throw }`.
        let load_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 212,
            },
            instantiation: 0,
        };
        let mut lb = FuncBuilder::new(
            load_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![PTR_CONST_U8, U8],
                result: U8,
            },
        );
        let le = FuncBuilder::ENTRY;
        let lp_ptr = lb.param(PTR_CONST_U8, O);
        let lp_ord = lb.param(U8, O);
        let bb_relaxed = lb.block();
        let bb_panic = lb.block();
        lb.terminate(
            le,
            RTerm::Switch {
                scrut: lp_ord,
                scrut_ty: U8,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(bb_relaxed),
                }],
                default: BlockTarget::bare(bb_panic),
            },
        );
        let lval = lb.op(
            bb_relaxed,
            OpKind::Intrinsic {
                name: s_load_relaxed,
                types: vec![U8],
                args: vec![lp_ptr],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            U8,
            O,
        );
        lb.terminate(bb_relaxed, RTerm::Return(Some(lval)));
        lb.terminate(bb_panic, RTerm::Throw(None));
        let load_func = lb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("atomic_load verifies");

        let build_caller =
            |use_invoke: bool, order_bits: u128, hash: u64| -> VerifiedFunc<PreAbi> {
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: hash,
                        },
                        instantiation: 0,
                    },
                    Signature {
                        abi: AbiSignature::default(),
                        arguments: Vec::new(),
                        result: U8,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let cell_ref = b.op(
                    e,
                    OpKind::Const(ConstTree::StaticField {
                        target: StaticRef {
                            definition: static_def,
                            link_name: s_flag,
                        },
                        path: StaticPath::single(StaticStep::Field(s_v)),
                    }),
                    REF_UNSAFE_CELL_U8,
                    O,
                );
                let raw_ptr = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: get_id,
                            link_name: s_cell_get,
                        },
                        args: vec![cell_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    PTR_CONST_U8,
                    O,
                );
                let ord = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: order_bits,
                        bytes: 1,
                    }),
                    U8,
                    O,
                );
                let call_kind = OpKind::Call {
                    callee: RCallee::Direct {
                        item: load_id,
                        link_name: s_atomic_load,
                    },
                    args: vec![raw_ptr, ord],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                };
                if use_invoke {
                    let normal_bb = b.block();
                    let unwind_bb = b.block();
                    let res = b.value(U8, O);
                    let inv = InvokeOp::try_from_op(Op {
                        result: Some(res),
                        origin: O,
                        kind: call_kind,
                    })
                    .expect("call is invokable");
                    b.terminate(
                        e,
                        RTerm::Invoke {
                            op: Box::new(inv),
                            normal: BlockTarget::bare(normal_bb),
                            unwind: BlockTarget::bare(unwind_bb),
                        },
                    );
                    b.terminate(normal_bb, RTerm::Return(Some(res)));
                    b.terminate(unwind_bb, RTerm::Throw(None));
                } else {
                    let res = b.op(e, call_kind, U8, O);
                    b.terminate(e, RTerm::Return(Some(res)));
                }
                b.finish()
                    .into_verified::<PreAbi>(&interns.types)
                    .expect("caller verifies")
            };

        let plain_caller = build_caller(false, 0, 213);
        let invoke_caller = build_caller(true, 0, 214);
        let panic_caller = build_caller(true, 1, 215);

        // Two branches each project `&SSR_ACTIVE_C.v` and merge via a `Goto` block param into a
        // shared `core_atomic_load` call (mirrors inlined JSX text reads).
        let merge_caller = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 216,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U8],
                    result: U8,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(U8, O);
            let left = b.block();
            let right = b.block();
            let merge = b.block();
            let merged_ptr = b.block_param(merge, PTR_CONST_U8, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: U8,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(left),
                    }],
                    default: BlockTarget::bare(right),
                },
            );
            for branch in [left, right] {
                let cell_ref = b.op(
                    branch,
                    OpKind::Const(ConstTree::StaticField {
                        target: StaticRef {
                            definition: static_def,
                            link_name: s_flag,
                        },
                        path: StaticPath::single(StaticStep::Field(s_v)),
                    }),
                    REF_UNSAFE_CELL_U8,
                    O,
                );
                let raw_ptr = b.op(
                    branch,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: get_id,
                            link_name: s_cell_get,
                        },
                        args: vec![cell_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    PTR_CONST_U8,
                    O,
                );
                b.terminate(
                    branch,
                    RTerm::Goto(BlockTarget {
                        block: merge,
                        args: vec![raw_ptr],
                    }),
                );
            }
            let ord = b.op(
                merge,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                U8,
                O,
            );
            let res = b.op(
                merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: load_id,
                        link_name: s_atomic_load,
                    },
                    args: vec![merged_ptr, ord],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U8,
                O,
            );
            b.terminate(merge, RTerm::Return(Some(res)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("merge caller verifies")
        };

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("SSR_ACTIVE_C".to_owned()),
            mk_link_item(
                "SSR_ACTIVE_C",
                ItemKind::Static,
                Linkage::Internal,
                interns.clone(),
                Some(static_body),
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("unsafe_cell_get".to_owned()),
            mk_link_item(
                "unsafe_cell_get",
                ItemKind::Fn,
                Linkage::Internal,
                interns.clone(),
                None,
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("core_atomic_load".to_owned()),
            mk_link_item(
                "core_atomic_load",
                ItemKind::Fn,
                Linkage::Internal,
                interns.clone(),
                None,
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("plain_reader".to_owned()),
            mk_link_item(
                "plain_reader",
                ItemKind::Fn,
                Linkage::exported(JsName::new("plain_reader".to_owned())),
                interns.clone(),
                None,
                vec![
                    JsName::new("SSR_ACTIVE_C".to_owned()),
                    JsName::new("unsafe_cell_get".to_owned()),
                    JsName::new("core_atomic_load".to_owned()),
                ],
            ),
        );
        table.insert(
            JsName::new("invoke_reader".to_owned()),
            mk_link_item(
                "invoke_reader",
                ItemKind::Fn,
                Linkage::exported(JsName::new("invoke_reader".to_owned())),
                interns.clone(),
                None,
                vec![
                    JsName::new("SSR_ACTIVE_C".to_owned()),
                    JsName::new("unsafe_cell_get".to_owned()),
                    JsName::new("core_atomic_load".to_owned()),
                ],
            ),
        );
        table.insert(
            JsName::new("merge_reader".to_owned()),
            mk_link_item(
                "merge_reader",
                ItemKind::Fn,
                Linkage::exported(JsName::new("merge_reader".to_owned())),
                interns.clone(),
                None,
                vec![
                    JsName::new("SSR_ACTIVE_C".to_owned()),
                    JsName::new("unsafe_cell_get".to_owned()),
                    JsName::new("core_atomic_load".to_owned()),
                ],
            ),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(
            JsName::new("unsafe_cell_get".to_owned()),
            Ok(get_func.clone()),
        );
        funcs.insert(
            JsName::new("core_atomic_load".to_owned()),
            Ok(load_func.clone()),
        );
        funcs.insert(
            JsName::new("plain_reader".to_owned()),
            Ok(plain_caller.clone()),
        );
        funcs.insert(
            JsName::new("invoke_reader".to_owned()),
            Ok(invoke_caller.clone()),
        );
        funcs.insert(JsName::new("merge_reader".to_owned()), Ok(merge_caller));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut opts = Opts::default();
        opts.roots.push("plain_reader".to_owned());
        opts.roots.push("invoke_reader".to_owned());
        opts.roots.push("merge_reader".to_owned());

        // Positive case: `plain_ops`, `Invoke`, and CFG-merged block-param callers all fold to
        // `0u8`, and `Invoke` is rewritten to `Goto` with unwind landing pad removed.
        let touched = run(&table, &mut funcs, &live, &opts, &ItemIndex::new());
        assert!(touched.contains(&JsName::new("plain_reader".to_owned())));
        assert!(touched.contains(&JsName::new("invoke_reader".to_owned())));
        assert!(touched.contains(&JsName::new("merge_reader".to_owned())));
        for fname in ["plain_reader", "invoke_reader", "merge_reader"] {
            let f = funcs
                .get(&JsName::new(fname.to_owned()))
                .unwrap()
                .as_ref()
                .unwrap();
            assert!(!f.has_invoke(), "{fname} must not retain Invoke after fold");
            assert!(
                f.blocks.iter().any(|blk| blk.plain_ops.iter().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 })
                    )
                })),
                "{fname} must fold read to constant 0u8"
            );
            assert!(
                !f.blocks.iter().any(|blk| blk
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::Call { .. }))),
                "{fname} must eliminate atomic_load and unsafe_cell_get calls"
            );
        }

        // Negative case 1: invalid ordering `1` reaches panic arm -> MUST NOT fold!
        let mut table_panic = table.clone();
        table_panic.insert(
            JsName::new("panic_reader".to_owned()),
            mk_link_item(
                "panic_reader",
                ItemKind::Fn,
                Linkage::exported(JsName::new("panic_reader".to_owned())),
                interns.clone(),
                None,
                vec![
                    JsName::new("SSR_ACTIVE_C".to_owned()),
                    JsName::new("unsafe_cell_get".to_owned()),
                    JsName::new("core_atomic_load".to_owned()),
                ],
            ),
        );
        let mut funcs_panic = BTreeMap::new();
        funcs_panic.insert(
            JsName::new("unsafe_cell_get".to_owned()),
            Ok(get_func.clone()),
        );
        funcs_panic.insert(
            JsName::new("core_atomic_load".to_owned()),
            Ok(load_func.clone()),
        );
        funcs_panic.insert(
            JsName::new("plain_reader".to_owned()),
            Ok(plain_caller.clone()),
        );
        funcs_panic.insert(
            JsName::new("invoke_reader".to_owned()),
            Ok(invoke_caller.clone()),
        );
        funcs_panic.insert(JsName::new("panic_reader".to_owned()), Ok(panic_caller));
        let live_panic: BTreeSet<JsName> = table_panic.keys().cloned().collect();
        let mut opts_panic = opts.clone();
        opts_panic.roots.push("panic_reader".to_owned());
        let touched_panic = run(
            &table_panic,
            &mut funcs_panic,
            &live_panic,
            &opts_panic,
            &ItemIndex::new(),
        );
        assert!(
            touched_panic.is_empty(),
            "panic-arm ordering call must disqualify static from folding"
        );

        // Negative case 2: reachable writer via `StaticField` -> MUST NOT fold!
        let mut wb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 216,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: UNIT,
            },
        );
        let we = FuncBuilder::ENTRY;
        let wcell = wb.op(
            we,
            OpKind::Const(ConstTree::StaticField {
                target: StaticRef {
                    definition: static_def,
                    link_name: s_flag,
                },
                path: StaticPath::single(StaticStep::Field(s_v)),
            }),
            REF_UNSAFE_CELL_U8,
            O,
        );
        let wptr = wb.op(
            we,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: wcell,
                from: REF_UNSAFE_CELL_U8,
                to: PTR_MUT_U8,
            },
            PTR_MUT_U8,
            O,
        );
        let one = wb.op(
            we,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
            U8,
            O,
        );
        wb.effect(
            we,
            OpKind::Intrinsic {
                name: s_store_relaxed,
                types: vec![U8],
                args: vec![wptr, one],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            O,
        );
        wb.terminate(we, RTerm::Return(None));
        let writer_func = wb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("writer verifies");

        table.insert(
            JsName::new("enable_ssr_c".to_owned()),
            mk_link_item(
                "enable_ssr_c",
                ItemKind::Fn,
                Linkage::exported(JsName::new("enable_ssr_c".to_owned())),
                interns.clone(),
                None,
                vec![JsName::new("SSR_ACTIVE_C".to_owned())],
            ),
        );
        let mut funcs_written = BTreeMap::new();
        funcs_written.insert(JsName::new("unsafe_cell_get".to_owned()), Ok(get_func));
        funcs_written.insert(JsName::new("core_atomic_load".to_owned()), Ok(load_func));
        funcs_written.insert(JsName::new("plain_reader".to_owned()), Ok(plain_caller));
        funcs_written.insert(JsName::new("invoke_reader".to_owned()), Ok(invoke_caller));
        funcs_written.insert(JsName::new("enable_ssr_c".to_owned()), Ok(writer_func));
        let live_w: BTreeSet<JsName> = table.keys().cloned().collect();
        opts.roots.push("enable_ssr_c".to_owned());
        let touched_w = run(
            &table,
            &mut funcs_written,
            &live_w,
            &opts,
            &ItemIndex::new(),
        );
        assert!(
            touched_w.is_empty(),
            "reachable writer must prevent scalar-reader static folding"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end positive and negative pure Symbol.for js_once promotion fixtures"
    )]
    fn promotes_pure_symbol_for_js_once_to_js_init_and_fails_closed_on_impure_cases() {
        let mut interns = base_interns();
        let s_once = interns.intern_str("mires.host.once");
        let s_dummy = interns.intern_str("dummy");
        let s_sentinel = interns.intern_str("react.memo_cache_sentinel");
        let s_other_key = interns.intern_str("custom.symbol.key");
        let encode_extern = |desc: Descriptor| -> Vec<u8> {
            desc.encode()
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .expect("descriptor starts with prefix")
                .as_bytes()
                .to_vec()
        };
        let sym_for_call = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Call {
                root: BindingRoot::ExplicitGlobal,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "Symbol.for".to_owned(),
            slots: BTreeMap::new(),
        }));
        let sym_for_method = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "Symbol.for".to_owned(),
            slots: BTreeMap::new(),
        }));
        let sym_for_fallible = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Fallible,
                variadic: false,
            },
            name: "Symbol.for".to_owned(),
            slots: BTreeMap::new(),
        }));
        let date_now = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Call {
                root: BindingRoot::ExplicitGlobal,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "Date.now".to_owned(),
            slots: BTreeMap::new(),
        }));
        let dynamic_str_fn = interns.intern_bytes(&encode_extern(Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "getDynamicKey".to_owned(),
            slots: BTreeMap::new(),
        }));

        let mk_closure_ty = |interns: &mut Interns, id: u128, hash: u64| {
            let tid = TypeId(id);
            interns.intern_type(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: hash,
                    },
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::zst(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: tid,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            (
                tid,
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: hash,
                    },
                    instantiation: id,
                },
            )
        };

        let (c_pure_call, id_pure_call) = mk_closure_ty(&mut interns, 301, 301);
        let (c_pure_method, id_pure_method) = mk_closure_ty(&mut interns, 302, 302);
        let (c_dyn_key, id_dyn_key) = mk_closure_ty(&mut interns, 303, 303);
        let (c_side_effect, id_side_effect) = mk_closure_ty(&mut interns, 304, 304);
        let (c_date_now, id_date_now) = mk_closure_ty(&mut interns, 305, 305);
        let (c_fallible, id_fallible) = mk_closure_ty(&mut interns, 306, 306);

        let extern_call_op = |bytes_id, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 399,
                    },
                    instantiation: 0,
                },
                link_name: s_dummy,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
        };

        // 1. Positive init (Invoke path): `|| Symbol.for("react.memo_cache_sentinel")`
        let init_pure_call = {
            let mut b = FuncBuilder::new(
                id_pure_call,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![c_pure_call],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let normal = b.block();
            let unwind = b.block();
            let _env = b.param(c_pure_call, O);
            let key = b.op(
                e,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(s_sentinel)))),
                REF_STR,
                O,
            );
            let sym = b.value(JS_VAL, O);
            let inv = crate::jir::repr::InvokeOp::try_from_op(Op {
                result: Some(sym),
                origin: O,
                kind: extern_call_op(sym_for_call, vec![key]),
            })
            .expect("call is invokable");
            b.terminate(
                e,
                RTerm::Invoke {
                    op: Box::new(inv),
                    normal: crate::jir::repr::BlockTarget::bare(normal),
                    unwind: crate::jir::repr::BlockTarget::bare(unwind),
                },
            );
            b.terminate(normal, RTerm::Return(Some(sym)));
            b.terminate(unwind, RTerm::Throw(None));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("pure Symbol.for init verifies")
        };

        // 2. Positive init (MemberRoot::Global Method): `|| Symbol.for("custom.symbol.key")`
        let init_pure_method = {
            let mut b = FuncBuilder::new(
                id_pure_method,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![c_pure_method],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(c_pure_method, O);
            let key = b.op(e, OpKind::Const(ConstTree::Str(s_other_key)), REF_STR, O);
            let sym = b.op(e, extern_call_op(sym_for_method, vec![key]), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(sym)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("method Symbol.for init verifies")
        };

        // 3. Negative init: dynamic non-literal key to `Symbol.for(getDynamicKey())`
        let init_dyn_key = {
            let mut b = FuncBuilder::new(
                id_dyn_key,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![c_dyn_key],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(c_dyn_key, O);
            let key = b.op(e, extern_call_op(dynamic_str_fn, Vec::new()), REF_STR, O);
            let sym = b.op(e, extern_call_op(sym_for_call, vec![key]), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(sym)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("dyn key init verifies")
        };

        // 4. Negative init: side-effecting `Date.now()` alongside `Symbol.for("react.memo_cache_sentinel")`
        let init_side_effect = {
            let mut b = FuncBuilder::new(
                id_side_effect,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![c_side_effect],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(c_side_effect, O);
            let _ts = b.op(e, extern_call_op(date_now, Vec::new()), JS_VAL, O);
            let key = b.op(e, OpKind::Const(ConstTree::Str(s_sentinel)), REF_STR, O);
            let sym = b.op(e, extern_call_op(sym_for_call, vec![key]), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(sym)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("side-effect init verifies")
        };

        // 5. Negative init: non-`Symbol.for` global call `Date.now()`
        let init_date_now = {
            let mut b = FuncBuilder::new(
                id_date_now,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![c_date_now],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(c_date_now, O);
            let ts = b.op(e, extern_call_op(date_now, Vec::new()), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(ts)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("date_now init verifies")
        };

        // 6. Negative init: fallible `Symbol.for` descriptor
        let init_fallible = {
            let mut b = FuncBuilder::new(
                id_fallible,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![c_fallible],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(c_fallible, O);
            let key = b.op(e, OpKind::Const(ConstTree::Str(s_sentinel)), REF_STR, O);
            let sym = b.op(e, extern_call_op(sym_for_fallible, vec![key]), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(sym)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("fallible init verifies")
        };

        let mk_caller = |hash: u64, clos_ty: TypeId, use_invoke: bool, direct_link_marker: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let clos = b.op(e, OpKind::Const(ConstTree::Unit), clos_ty, O);
            let call_kind = OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 390,
                        },
                        instantiation: 0,
                    },
                    link_name: if direct_link_marker { s_once } else { s_dummy },
                },
                args: vec![clos],
                track_caller: CallerLocation::None,
                semantic: if direct_link_marker {
                    CallSemantic::Ordinary
                } else {
                    CallSemantic::Host(HostPayload::Marker {
                        section: s_once,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 390,
                        },
                        helpers: Vec::new(),
                    })
                },
            };
            if use_invoke {
                let normal = b.block();
                let unwind = b.block();
                let v = b.value(JS_VAL, O);
                let inv = crate::jir::repr::InvokeOp::try_from_op(Op {
                    result: Some(v),
                    origin: O,
                    kind: call_kind,
                })
                .expect("call is invokable");
                b.terminate(
                    e,
                    RTerm::Invoke {
                        op: Box::new(inv),
                        normal: crate::jir::repr::BlockTarget::bare(normal),
                        unwind: crate::jir::repr::BlockTarget::bare(unwind),
                    },
                );
                b.terminate(normal, RTerm::Return(Some(v)));
                b.terminate(unwind, RTerm::Throw(None));
            } else {
                let v = b.op(e, call_kind, JS_VAL, O);
                b.terminate(e, RTerm::Return(Some(v)));
            }
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("caller verifies")
        };

        let mut items = ItemIndex::new();
        for (id, clos_ty, name) in [
            (id_pure_call, c_pure_call, "init_pure_call"),
            (id_pure_method, c_pure_method, "init_pure_method"),
            (id_dyn_key, c_dyn_key, "init_dyn_key"),
            (id_side_effect, c_side_effect, "init_side_effect"),
            (id_date_now, c_date_now, "init_date_now"),
            (id_fallible, c_fallible, "init_fallible"),
        ] {
            items.insert(
                id,
                ItemEntry {
                    name: name.to_owned(),
                    params: Some(1),
                    result: Some(JS_VAL),
                    arguments: vec![clos_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: true,
                    standard: None,
                },
            );
        }

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, func) in [
            ("init_pure_call", init_pure_call),
            ("init_pure_method", init_pure_method),
            ("init_dyn_key", init_dyn_key),
            ("init_side_effect", init_side_effect),
            ("init_date_now", init_date_now),
            ("init_fallible", init_fallible),
        ] {
            table.insert(
                JsName::new(name.to_owned()),
                mk_link_item(
                    name,
                    ItemKind::Fn,
                    Linkage::Internal,
                    interns.clone(),
                    None,
                    Vec::new(),
                ),
            );
            funcs.insert(JsName::new(name.to_owned()), Ok(func));
        }

        let caller_specs = [
            (
                "caller_plain_pure",
                401,
                c_pure_call,
                false,
                false,
                "init_pure_call",
            ),
            (
                "caller_invoke_pure",
                402,
                c_pure_call,
                true,
                false,
                "init_pure_call",
            ),
            (
                "caller_method_direct",
                403,
                c_pure_method,
                false,
                true,
                "init_pure_method",
            ),
            (
                "caller_dyn_key",
                404,
                c_dyn_key,
                false,
                false,
                "init_dyn_key",
            ),
            (
                "caller_side_effect",
                405,
                c_side_effect,
                false,
                false,
                "init_side_effect",
            ),
            (
                "caller_date_now",
                406,
                c_date_now,
                false,
                false,
                "init_date_now",
            ),
            (
                "caller_fallible",
                407,
                c_fallible,
                false,
                false,
                "init_fallible",
            ),
        ];
        let mut opts = Opts::default();
        for (name, hash, clos_ty, use_invoke, direct_link, init_ref) in caller_specs {
            let f = mk_caller(hash, clos_ty, use_invoke, direct_link);
            table.insert(
                JsName::new(name.to_owned()),
                mk_link_item(
                    name,
                    ItemKind::Fn,
                    Linkage::exported(JsName::new(name.to_owned())),
                    interns.clone(),
                    None,
                    vec![JsName::new(init_ref.to_owned())],
                ),
            );
            funcs.insert(JsName::new(name.to_owned()), Ok(f));
            opts.roots.push(name.to_owned());
        }

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let touched = promote_pure_symbol_once(&mut table, &mut funcs, &live, &opts, &items);

        let expected_promoted = [
            "caller_plain_pure",
            "caller_invoke_pure",
            "caller_method_direct",
        ];
        let expected_kept = [
            "caller_dyn_key",
            "caller_side_effect",
            "caller_date_now",
            "caller_fallible",
        ];

        for name in expected_promoted {
            assert!(
                touched.contains(name),
                "expected `{name}` to be promoted to mires.host.init"
            );
            let f = funcs.get(name).unwrap().as_ref().unwrap();
            let item_interns = table.get(name).unwrap().jir.interns().unwrap();
            assert!(
                !f.has_invoke(),
                "`{name}` must not retain Invoke after promotion"
            );
            let intrinsics: Vec<HostIntrinsic> = f
                .blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .filter_map(|op| call_host_intrinsic(op, item_interns))
                .collect();
            assert_eq!(
                intrinsics,
                vec![HostIntrinsic::Init],
                "`{name}` must rewrite mires.host.once -> mires.host.init"
            );
        }

        for name in expected_kept {
            assert!(
                !touched.contains(name),
                "impure/non-literal `{name}` must NOT be promoted"
            );
            let f = funcs.get(name).unwrap().as_ref().unwrap();
            let item_interns = table.get(name).unwrap().jir.interns().unwrap();
            let intrinsics: Vec<HostIntrinsic> = f
                .blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .filter_map(|op| call_host_intrinsic(op, item_interns))
                .collect();
            assert_eq!(
                intrinsics,
                vec![HostIntrinsic::Once],
                "impure/non-literal `{name}` must remain mires.host.once"
            );
        }
    }
}
