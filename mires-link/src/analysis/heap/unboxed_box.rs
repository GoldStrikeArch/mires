//! Whole-program legality analysis for unboxed `Box<T, Global>` (`unboxed_box_types`).
//!
//! When Tier-A `TypedHeapMode::Unregistered` is active with zero raw-allocator reachability and
//! zero fallback functions, a `Box<T, Global>` whose sized pointee `T` is always represented as a
//! fresh plain JS object (struct or tagged non-fieldless enum), never enters `_boxes` tracking,
//! never aliases a whole-`*b` move-out with a whole-`*b` in-place overwrite, and never has its box
//! pointer internals (`Unique<T>`, raw views, casts, transmutes, foreign/host boundaries, or
//! non-`None` constants) observed can be represented as bare `T` instead of a 1-element slot
//! wrapper `{ $b: [val], $o: 0 }` (and `Option<Box<T>>` as bare `T | null`).
//!
//! Supports both coinductively drop-free `T` (whose `Box<T>` drops elide to no-ops) and droppable
//! indirect `T` (whose `DropGlue(Box<T>)` invokes `drop_in_place::<T>(b)` directly while
//! `<Box<T, Global> as Drop>::drop` deallocation elides to a no-op).
//!
//! Keyed strictly on **unpeeled** `Box<T, Global>` [`TypeId`]s so `*const T` / `*mut T` /
//! `NonNull<T>` / `Unique<T>` (which share the same `table.peeled(ty)`) are never conflated.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, Proj, RCallee, RTerm, Root, ValueId};
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldIdx, FieldKey, IntWidth, NominalAbi,
    PinnedBoundary, RepresentationCandidate, SpecializedEnumRepr, TypeId, TypeKind, TypeTable,
    VariantIdx, WireEnumRepr,
};

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::ptr_world::PtrWorldPlan;
use crate::item::LinkItem;
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::TypeTableKey;

/// Synthetic `DefinitionId::crate_id` reserved for non-empty indirect `TypeKind::Tuple` pointees
/// of unboxed `Box<Tuple, Global>` candidates (carried through existing `UnboxedBoxMeta.pointee_def`
/// and `raw_field_projected_defs` so Monolithic and ThinLTO `partition_facts` stay in lockstep).
pub(super) const TUPLE_BOX_DEF_CRATE_ID: u64 = u64::MAX;

/// Sentinel `DefinitionId` recorded in `FinalizedBoxes::raw_field_projected_defs` whenever
/// `boxed_non_adt_keys` is `TrackedSet::All`, disqualifying all `Box<Tuple, Global>` candidates.
pub(super) const ALL_NON_ADT_BOXED_SENTINEL_DEF: DefinitionId = DefinitionId {
    crate_id: TUPLE_BOX_DEF_CRATE_ID,
    local_hash: 0,
};

/// Deterministically maps a `NonAdtBoxKey` (for a non-empty indirect tuple) to its synthetic
/// `DefinitionId` (`crate_id == TUPLE_BOX_DEF_CRATE_ID`, `local_hash != 0`).
pub(super) fn tuple_box_pointee_def(key: &super::NonAdtBoxKey) -> DefinitionId {
    fn hash_def(h: &mut Hasher128, def: &DefinitionId) {
        h.write(&def.crate_id.to_le_bytes());
        h.write(&def.local_hash.to_le_bytes());
    }
    fn hash_elem(h: &mut Hasher128, elem: &super::NonAdtElemKey) {
        use super::NonAdtElemKey as E;
        match elem {
            E::Bool => h.write(&[1]),
            E::Char => h.write(&[2]),
            E::Int(signed, w) => {
                h.write(&[3, u8::from(*signed), w.bytes()]);
            }
            E::Float(w) => {
                h.write(&[4, *w as u8]);
            }
            E::Adt(def) => {
                h.write(&[5]);
                hash_def(h, def);
            }
            E::Str => h.write(&[6]),
            E::Ref => h.write(&[7]),
            E::Raw => h.write(&[8]),
            E::Array(len) => {
                h.write(&[9]);
                h.write(&len.to_le_bytes());
            }
            E::Slice => h.write(&[10]),
            E::Tuple(arity) => {
                h.write(&[11]);
                h.write(&(*arity as u64).to_le_bytes());
            }
            E::Closure(def) => {
                h.write(&[12]);
                hash_def(h, def);
            }
            E::Coroutine(def) => {
                h.write(&[13]);
                hash_def(h, def);
            }
            E::CoroutineClosure(def) => {
                h.write(&[14]);
                hash_def(h, def);
            }
            E::Other => h.write(&[15]),
        }
    }
    let mut h = Hasher128::new();
    h.write(b"mires.unboxed_box.tuple_def.v1\0");
    match key {
        super::NonAdtBoxKey::Tuple(elems) => {
            h.write(&[1]);
            h.write(&(elems.len() as u64).to_le_bytes());
            for e in elems {
                hash_elem(&mut h, e);
            }
        }
        super::NonAdtBoxKey::Closure(def) => {
            h.write(&[2]);
            hash_def(&mut h, def);
        }
        super::NonAdtBoxKey::Coroutine(def) => {
            h.write(&[3]);
            hash_def(&mut h, def);
        }
        super::NonAdtBoxKey::CoroutineClosure(def) => {
            h.write(&[4]);
            hash_def(&mut h, def);
        }
        super::NonAdtBoxKey::Other => {
            h.write(&[5]);
        }
    }
    let bytes = h.finish().to_bytes();
    let raw = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    DefinitionId {
        crate_id: TUPLE_BOX_DEF_CRATE_ID,
        local_hash: if raw == 0 { 1 } else { raw },
    }
}

/// Per-candidate static metadata extracted while scanning a `TypeTable`, enabling exact
/// monolithic / ThinLTO `partition_facts` finalization without decoding `TypeTable`s during
/// Stage 1 solving.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct UnboxedBoxMeta {
    /// `DefinitionId` of the peeled indirect `Struct` / `Enum` pointee `T` (checked against
    /// `boxes.boxed_defs`, `boxes.raw_field_projected_defs`, and `boxes.slot_mutated_boxed_defs`
    /// at finalization).
    pub(super) pointee_def: DefinitionId,
    /// All transitively contained `Box<U, Global>` `TypeId`s reachable inside `T` while proving
    /// coinductive drop-freeness; if any inner box is disqualified, the outer box fails closed.
    pub(super) inner_boxes: Vec<TypeId>,
}

/// Memoizes recursive embedded-box collection per `(TypeTableKey, TypeId)` and lazy
/// pointee-`DefinitionId` -> `Box<T, Global>` lookups per `TypeTableKey`.
#[derive(Default)]
pub(super) struct EmbeddedGlobalBoxCache<'a> {
    entries: HashMap<(TypeTableKey<'a>, TypeId), Vec<TypeId>>,
    boxes_by_pointee_def: HashMap<TypeTableKey<'a>, HashMap<DefinitionId, Vec<TypeId>>>,
}

fn box_pointee_disqualify_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind)? {
        TypeKind::Adt { def, .. } => Some(*def),
        TypeKind::Tuple(elems) if !elems.is_empty() => {
            super::non_adt_box_key(table, peeled).map(|key| tuple_box_pointee_def(&key))
        }
        _ => None,
    }
}

fn disqualify_global_boxes_for_pointee_def<'a>(
    table: &'a TypeTable,
    def: DefinitionId,
    cache: &mut EmbeddedGlobalBoxCache<'a>,
    out: &mut BTreeSet<TypeId>,
) {
    let key = TypeTableKey::of(table);
    let map = cache.boxes_by_pointee_def.entry(key).or_insert_with(|| {
        let mut by_def: HashMap<DefinitionId, Vec<TypeId>> = HashMap::new();
        for desc in table.iter() {
            if !is_global_box_ty(table, desc.id) {
                continue;
            }
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&pt) = args.first() {
                    if let Some(pdef) = box_pointee_disqualify_def(table, pt) {
                        by_def.entry(pdef).or_default().push(desc.id);
                    }
                }
            }
        }
        by_def
    });
    if let Some(boxes) = map.get(&def) {
        out.extend(boxes.iter().copied());
    }
}

/// Peels transparent single-field wrappers (e.g. `NonNull<T>`, `Unique<T>`, `ManuallyDrop<*mut T>`)
/// and `TypeKind::Pattern` (`pattern_type!(*const T is !null)` inside `NonNull<T>`) down to a
/// raw pointer or reference pointee without EVER crossing `Box<T, Global>`.
fn peel_non_box_ptr_pointee(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        if is_global_box_ty(table, ty) {
            return None;
        }
        match table.get(ty).map(|d| &d.kind)? {
            TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. } => {
                return Some(*pointee);
            }
            TypeKind::Pattern(base) => {
                if *base == ty {
                    return None;
                }
                ty = *base;
            }
            _ => {
                let tf = table.transparent_field(ty)?;
                if tf.ty == ty {
                    return None;
                }
                ty = tf.ty;
            }
        }
    }
    None
}

/// Peels single-non-ZST-field transparent wrappers (`ManuallyDrop`, `UnsafeCell`, `Cell`),
/// `TypeKind::Pattern`, and single-payload unions (`MaybeUninit<T>`) without EVER crossing
/// `Box<T, Global>`.
fn peel_non_box_layout_wrapper(table: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..16 {
        if is_global_box_ty(table, ty) {
            return ty;
        }
        if let Some(tf) = table.transparent_field(ty) {
            if tf.ty != ty && !is_global_box_ty(table, tf.ty) {
                ty = tf.ty;
                continue;
            }
            return ty;
        }
        let Some(desc) = table.get(ty) else {
            return ty;
        };
        if let TypeKind::Pattern(base) = &desc.kind {
            if *base != ty && !is_global_box_ty(table, *base) {
                ty = *base;
                continue;
            }
            return ty;
        }
        if let TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        } = &desc.kind
        {
            let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
            if let Some(only) = non_zst.next() {
                if non_zst.next().is_none()
                    && only.offset == 0
                    && only.ty != ty
                    && !is_global_box_ty(table, only.ty)
                    && value::size_of(table, only.ty) == value::size_of(table, ty)
                {
                    ty = only.ty;
                    continue;
                }
            }
        }
        return ty;
    }
    ty
}

/// Returns `true` iff `a` and `b` have identical JS/Rust representation without crossing any
/// `Box<T, Global>` wrapper boundary (including `[T; N] <-> [MaybeUninit<T>; N]` and
/// `[T] <-> [MaybeUninit<T>]`).
fn same_non_box_layout(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    same_non_box_layout_depth(table, a, b, 0)
}

fn same_non_box_layout_depth(table: &TypeTable, a: TypeId, b: TypeId, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    if a == b {
        return true;
    }
    if is_global_box_ty(table, a) || is_global_box_ty(table, b) {
        return false;
    }
    let ap = peel_non_box_layout_wrapper(table, a);
    let bp = peel_non_box_layout_wrapper(table, b);
    if ap == bp {
        return true;
    }
    if is_global_box_ty(table, ap) || is_global_box_ty(table, bp) {
        return false;
    }
    match (
        table.get(ap).map(|d| &d.kind),
        table.get(bp).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Array {
                element: e1,
                length: l1,
            }),
            Some(TypeKind::Array {
                element: e2,
                length: l2,
            }),
        ) => l1 == l2 && same_non_box_layout_depth(table, *e1, *e2, depth + 1),
        (Some(TypeKind::Slice(e1)), Some(TypeKind::Slice(e2))) => {
            same_non_box_layout_depth(table, *e1, *e2, depth + 1)
        }
        _ => false,
    }
}

/// Returns `true` iff transmuting `from -> to` never reinterprets the memory layout of any
/// `Box<U, Global>` or any type containing a `Box<U, Global>`:
/// - Same-pointee raw-pointer / reference / `NonNull` / `Unique` transmutes (`*mut T <-> NonNull<T>`,
///   `*const T <-> *mut T`, `&mut T <-> NonNull<T>`, etc. where `T` has identical non-box layout);
/// - Layout-identical wrapper transmutes (`T <-> MaybeUninit<T>`, `[T; N] <-> [MaybeUninit<T>; N]`);
/// - 1-element array wrap/unwrap (`T <-> [E; 1]` with identical non-box layout).
///
/// Fails closed whenever `from` or `to` is itself a `Box<T, Global>`, crosses `Box<T, Global>`,
/// transmutes `Option<Box<T>> <-> *mut T`, or changes pointee layout (`*mut Node <-> *mut u8`).
fn is_safe_non_punning_box_transmute(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if is_global_box_ty(table, from) || is_global_box_ty(table, to) {
        return false;
    }
    if same_non_box_layout(table, from, to) {
        return true;
    }
    if let (Some(fp), Some(tp)) = (
        peel_non_box_ptr_pointee(table, from),
        peel_non_box_ptr_pointee(table, to),
    ) {
        if same_non_box_layout(table, fp, tp) {
            return true;
        }
    }
    // 1-element array wrap/unwrap (`T <-> [MaybeUninit<T>; 1]`).
    let fp = peel_non_box_layout_wrapper(table, from);
    let tp = peel_non_box_layout_wrapper(table, to);
    if !is_global_box_ty(table, fp) && !is_global_box_ty(table, tp) {
        if let Some(TypeKind::Array { element, length: 1 }) = table.get(tp).map(|d| &d.kind) {
            if same_non_box_layout(table, fp, *element) {
                return true;
            }
        }
        if let Some(TypeKind::Array { element, length: 1 }) = table.get(fp).map(|d| &d.kind) {
            if same_non_box_layout(table, *element, tp) {
                return true;
            }
        }
    }
    false
}

fn is_const_zero_or_one(func: &Func, mut v: ValueId) -> bool {
    for _ in 0..4 {
        let mut found = None;
        'search: for block in &func.blocks {
            for op in block.all_ops() {
                if op.result == Some(v) {
                    found = Some(&op.kind);
                    break 'search;
                }
            }
        }
        match found {
            Some(OpKind::Const(ConstTree::Scalar { bits: 0 | 1, .. })) => return true,
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff `seed` (the result of an `OpKind::RawView` projecting a non-transparent
/// field out of an indirect struct/enum/tuple, e.g. `Cell<f64>` or `mem::replace(&mut node.kind,
/// ...)`) is consumed exclusively by non-escaping single-element accesses (`Deref`,
/// `StoreThrough`, `read_via_copy`, `write_via_move`, count-`<= 1` `copy_nonoverlapping`,
/// `typed_swap_nonoverlapping`, or immutable count-`<= 1` `SliceView`) of the exact same
/// pointee type — with zero pointer arithmetic, zero `PtrToInt` / `addr_of`, zero pointee-punning
/// casts, zero calls, and zero escaping uses.
fn raw_field_ptr_is_safe_in_place_access_only(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    expected_pointee: TypeId,
) -> bool {
    let mut seen = BTreeSet::from([seed]);
    let mut work = vec![seed];
    let mut saw_access = false;

    while let Some(v) = work.pop() {
        if seen.len() > 64 {
            return false;
        }
        for block in &func.blocks {
            match &block.term {
                RTerm::Goto(target) => {
                    for (idx, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            let Some(&param) = func
                                .blocks
                                .get(target.block)
                                .and_then(|b| b.params.get(idx))
                            else {
                                return false;
                            };
                            if seen.insert(param) {
                                work.push(param);
                            }
                        }
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if *scrut == v {
                        return false;
                    }
                    for target in cases
                        .iter()
                        .map(|c| &c.target)
                        .chain(std::iter::once(default))
                    {
                        for (idx, &arg) in target.args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func
                                    .blocks
                                    .get(target.block)
                                    .and_then(|b| b.params.get(idx))
                                else {
                                    return false;
                                };
                                if seen.insert(param) {
                                    work.push(param);
                                }
                            }
                        }
                    }
                }
                other => {
                    let mut used = false;
                    other.for_each_use(|u| {
                        if u == v {
                            used = true;
                        }
                    });
                    if used {
                        return false;
                    }
                }
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v: src,
                        from,
                        to,
                    } if *src == v => {
                        let Some(fp) = peel_non_box_ptr_pointee(table, *from) else {
                            return false;
                        };
                        let Some(tp) = peel_non_box_ptr_pointee(table, *to) else {
                            return false;
                        };
                        if !same_non_box_layout(table, fp, expected_pointee)
                            || !same_non_box_layout(table, tp, expected_pointee)
                            || table.crosses_transparent_union(tp)
                        {
                            return false;
                        }
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => {}
                    OpKind::Deref(ptr) if *ptr == v => {
                        saw_access = true;
                    }
                    OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {
                        saw_access = true;
                    }
                    OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                        Some("read_via_copy" | "read" | "volatile_load")
                            if args.len() == 1 && args[0] == v =>
                        {
                            saw_access = true;
                        }
                        Some("write_via_move" | "write" | "volatile_store")
                            if args.len() == 2 && args[0] == v && args[1] != v =>
                        {
                            saw_access = true;
                        }
                        Some("copy_nonoverlapping" | "copy")
                            if args.len() >= 3
                                && (args[0] == v || args[1] == v)
                                && !args[2..].contains(&v)
                                && is_const_zero_or_one(func, args[2])
                                && args[..2].iter().all(|&p| {
                                    func.ty(p)
                                        .and_then(|t| peel_non_box_ptr_pointee(table, t))
                                        .is_some_and(|pt| {
                                            same_non_box_layout(table, pt, expected_pointee)
                                        })
                                }) =>
                        {
                            saw_access = true;
                        }
                        Some("typed_swap_nonoverlapping")
                            if args.len() >= 2
                                && (args[0] == v || args[1] == v)
                                && !args[2..].contains(&v)
                                && args[..2].iter().all(|&p| {
                                    func.ty(p)
                                        .and_then(|t| peel_non_box_ptr_pointee(table, t))
                                        .is_some_and(|pt| {
                                            same_non_box_layout(table, pt, expected_pointee)
                                        })
                                }) =>
                        {
                            saw_access = true;
                        }
                        _ => return false,
                    },
                    OpKind::SliceView { ptr, len }
                        if *ptr == v
                            && *len != v
                            && !is_global_box_ty(table, expected_pointee)
                            && is_const_zero_or_one(func, *len)
                            && op.result.and_then(|r| func.ty(r)).is_some_and(|rt| {
                                matches!(
                                    value::kind(table, table.peeled(rt)),
                                    Some(
                                        TypeKind::Reference {
                                            pointee,
                                            mutable: false,
                                        } | TypeKind::RawPointer {
                                            pointee,
                                            mutable: false,
                                        }
                                    ) if matches!(
                                        value::kind(table, table.peeled(*pointee)),
                                        Some(TypeKind::Slice(el))
                                            if same_non_box_layout(table, *el, expected_pointee)
                                    )
                                )
                            }) =>
                    {
                        saw_access = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_access
}

/// Checks whether an `OpKind::RawView { root, path, .. }` projecting `path[tail_start..]` from
/// `start_ty` is strictly a non-escaping field projection to a non-ZST slot-pointee field (direct
/// or indirect, e.g. `Cell<f64>` or `mem::replace(&mut node.kind, ...)`), consumed ONLY by safe
/// single-element accesses of the exact same type with zero pointer arithmetic, zero `PtrToInt`,
/// zero pointee-changing casts, and zero escapes.
fn is_safe_field_raw_view(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    path: &[Proj],
    tail_start: usize,
    start_ty: TypeId,
) -> bool {
    let Some(res) = op.result else {
        return false;
    };
    let Some(res_ty) = func.ty(res) else {
        return false;
    };
    let Some(res_pt) = peel_non_box_ptr_pointee(table, res_ty) else {
        return false;
    };
    if table.is_zst(res_pt)
        || !value::is_slot_pointee(table, res_pt)
        || table.crosses_transparent_union(res_pt)
    {
        return false;
    }
    let tail = &path[tail_start..];
    if tail.is_empty() {
        return false;
    }
    let mut cur_ty = start_ty;
    let mut variant: Option<u32> = None;
    let mut saw_non_transparent_field = false;
    for proj in tail {
        if table.crosses_transparent_union(cur_ty)
            || matches!(
                value::kind(table, table.peeled(cur_ty)),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
        {
            return false;
        }
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                if is_global_box_ty(table, cur_ty) || table.is_zst(*field_ty) {
                    return false;
                }
                let Some(fdesc) = table.field(cur_ty, variant.map(VariantIdx), FieldIdx(*field))
                else {
                    return false;
                };
                if !matches!(fdesc.key, FieldKey::Transparent) {
                    if !table.is_indirect(cur_ty) || !value::is_slot_pointee(table, cur_ty) {
                        return false;
                    }
                    saw_non_transparent_field = true;
                }
                cur_ty = *field_ty;
                variant = None;
            }
            Proj::Deref | Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                return false;
            }
        }
    }
    if !saw_non_transparent_field {
        return false;
    }
    raw_field_ptr_is_safe_in_place_access_only(func, table, interns, res, res_pt)
}

/// Returns `true` iff unpeeled `ty` is `alloc::boxed::Box<_, Global>`.
#[inline]
pub(crate) fn is_global_box_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        d.candidate() == RepresentationCandidate::Box && d.allocator() == AllocatorIdentity::Global
    })
}

/// Returns `Some((box_ty, pointee_ty, pointee_def))` iff unpeeled `ty` is a sized `Box<T, Global>`
/// whose pointee `T` is always represented as a fresh plain JS object (`Struct` or tagged
/// non-fieldless `Enum`), never `null`/`undefined`/primitive/Array/TypedArray/`PodFlat`.
pub(crate) fn eligible_unboxed_box_ty(
    table: &TypeTable,
    ty: TypeId,
    pod_flat: Option<&PodFlatPlan>,
) -> Option<(TypeId, TypeId, DefinitionId)> {
    let desc = table.get(ty)?;
    if desc.candidate() != RepresentationCandidate::Box
        || desc.abi() != NominalAbi::Rust
        || desc.allocator() != AllocatorIdentity::Global
        || desc.boundary() != PinnedBoundary::None
        || !matches!(desc.boundary_kind(), BoundaryKind::None | BoundaryKind::Box)
        || desc.js.crosses_transparent_union
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let &pointee = args.first()?;
    let p_desc = table.get(pointee)?;
    if !p_desc.layout.is_sized()
        || p_desc.layout.is_zst()
        || !table.is_indirect(pointee)
        || p_desc.js.crosses_transparent_union
        || p_desc.candidate() != RepresentationCandidate::None
        || p_desc.boundary() != PinnedBoundary::None
        || p_desc.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    let peeled_pt = table.peeled(pointee);
    let pp_desc = table.get(peeled_pt)?;
    if !table.is_indirect(peeled_pt)
        || !value::is_slot_pointee(table, peeled_pt)
        || table.unsized_tail(peeled_pt).is_some()
        || pp_desc.js.crosses_transparent_union
        || pp_desc.candidate() != RepresentationCandidate::None
        || pp_desc.boundary() != PinnedBoundary::None
        || pp_desc.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    if pod_flat.is_some_and(|pf| {
        pf.layouts().contains_key(&pointee) || pf.layouts().contains_key(&peeled_pt)
    }) {
        return None;
    }
    let pointee_def = match &pp_desc.kind {
        TypeKind::Adt {
            def,
            kind: AdtKind::Struct { .. },
            ..
        } => *def,
        TypeKind::Adt {
            def,
            kind: AdtKind::Enum { .. },
            ..
        } if matches!(
            table.enum_repr(peeled_pt),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
            )
        ) =>
        {
            *def
        }
        // Non-empty indirect Rust tuples lower to a fresh JS Array (`typeof === "object"`,
        // `!== null`), preserving `Option<Box<Tuple>>` `NullNiche` and bare-object semantics.
        TypeKind::Tuple(elems) if !elems.is_empty() => {
            let key = super::non_adt_box_key(table, peeled_pt)?;
            tuple_box_pointee_def(&key)
        }
        _ => return None,
    };
    Some((ty, pointee, pointee_def))
}

/// Statically verifies that dropping `root_ty` has zero observable side effects under
/// `TypedHeapMode::Unregistered` with zero raw allocations (matching
/// `plan::native_types::box_pointee_is_coinductively_drop_free`), returning all transitively
/// contained `Box<U, Global>` `TypeId`s so finalization can verify none are disqualified.
pub(super) fn box_pointee_static_drop_free(
    table: &TypeTable,
    root_ty: TypeId,
) -> Option<Vec<TypeId>> {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut inner_boxes: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let desc = table.get(ty)?;
        if !desc.layout.needs_drop() {
            continue;
        }
        if desc.layout.has_own_drop() {
            match desc.candidate() {
                RepresentationCandidate::Box => {
                    if desc.abi() != NominalAbi::Rust
                        || desc.allocator() != AllocatorIdentity::Global
                        || desc.boundary() != PinnedBoundary::None
                    {
                        return None;
                    }
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return None;
                    };
                    let &pointee = args.first()?;
                    inner_boxes.insert(ty);
                    stack.push(pointee);
                }
                RepresentationCandidate::Vec => {
                    if desc.allocator() != AllocatorIdentity::Global
                        || desc.boundary() != PinnedBoundary::None
                    {
                        return None;
                    }
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return None;
                    };
                    let &elem = args.first()?;
                    stack.push(elem);
                }
                RepresentationCandidate::String => {
                    if desc.boundary() != PinnedBoundary::None {
                        return None;
                    }
                }
                RepresentationCandidate::None
                | RepresentationCandidate::BTreeMap
                | RepresentationCandidate::StructuralEqEnum
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::RefCell
                | RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::MutexGuard
                | RepresentationCandidate::RwLock
                | RepresentationCandidate::RwLockReadGuard
                | RepresentationCandidate::RwLockWriteGuard => return None,
            }
            continue;
        }
        // Do NOT peel `table.peeled(ty)` here: transparent/newtype-erased wrappers around
        // `Box<T>` peel transitively to `*const T`, hiding `Box<T>` and custom `Drop` in `T`.
        match &desc.kind {
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    stack.push(field.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for variant in variants {
                    for field in &variant.fields {
                        stack.push(field.ty);
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => return None,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
        }
    }
    Some(inner_boxes.into_iter().collect())
}

/// Collects every `Box<_, Global>` `TypeId` reachable inside `root_ty` (including through
/// references, raw pointers, ADTs, tuples, arrays, slices, and closures).
pub(super) fn collect_embedded_global_boxes(
    table: &TypeTable,
    root_ty: TypeId,
    out: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if is_global_box_ty(table, ty) {
            out.insert(ty);
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
}

fn collect_embedded_global_boxes_cached<'a>(
    table: &'a TypeTable,
    root_ty: TypeId,
    cache: &mut EmbeddedGlobalBoxCache<'a>,
    out: &mut BTreeSet<TypeId>,
) {
    let key = (TypeTableKey::of(table), root_ty);
    if let Some(cached) = cache.entries.get(&key) {
        out.extend(cached.iter().copied());
        return;
    }
    let mut found = BTreeSet::new();
    collect_embedded_global_boxes(table, root_ty, &mut found);
    out.extend(found.iter().copied());
    cache.entries.insert(key, found.into_iter().collect());
}

fn collect_const_global_boxes<'a>(
    table: &'a TypeTable,
    tree: &ConstTree,
    ty: TypeId,
    cache: &mut EmbeddedGlobalBoxCache<'a>,
    out: &mut BTreeSet<TypeId>,
    depth: u32,
) {
    if depth > 64 {
        collect_embedded_global_boxes_cached(table, ty, cache, out);
        return;
    }
    if is_global_box_ty(table, ty) {
        out.insert(ty);
        return;
    }
    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
        ConstTree::Aggregate(fields) => {
            let Some(desc) = table.get(ty) else {
                return;
            };
            match &desc.kind {
                TypeKind::Tuple(elems) => {
                    for (f, &ft) in fields.iter().zip(elems.iter()) {
                        collect_const_global_boxes(table, f, ft, cache, out, depth + 1);
                    }
                }
                TypeKind::Array { element, .. } => {
                    for f in fields {
                        collect_const_global_boxes(table, f, *element, cache, out, depth + 1);
                    }
                }
                TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } => {
                    for (f, sf) in fields.iter().zip(sfields.iter()) {
                        collect_const_global_boxes(table, f, sf.ty, cache, out, depth + 1);
                    }
                }
                _ => collect_embedded_global_boxes_cached(table, ty, cache, out),
            }
        }
        ConstTree::Variant { variant, fields } => {
            if fields.is_empty() {
                return;
            }
            let Some(desc) = table.get(ty) else {
                return;
            };
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(v) = variants.get(*variant) {
                    for (f, vf) in fields.iter().zip(v.fields.iter()) {
                        collect_const_global_boxes(table, f, vf.ty, cache, out, depth + 1);
                    }
                    return;
                }
            }
            collect_embedded_global_boxes_cached(table, ty, cache, out);
        }
        ConstTree::Reference(inner) => {
            if let Some(pt) = value::pointee_of(table, ty) {
                collect_const_global_boxes(table, inner, pt, cache, out, depth + 1);
            } else {
                collect_embedded_global_boxes_cached(table, ty, cache, out);
            }
        }
        ConstTree::Slice(elements) | ConstTree::ConstSlot { elements, .. } => {
            if let Some(pt) = value::pointee_of(table, ty) {
                if let Some(TypeKind::Slice(elem)) = table.get(table.peeled(pt)).map(|d| &d.kind) {
                    for el in elements {
                        collect_const_global_boxes(table, el, *elem, cache, out, depth + 1);
                    }
                    return;
                }
            }
            collect_embedded_global_boxes_cached(table, ty, cache, out);
        }
        ConstTree::Dyn { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {
            collect_embedded_global_boxes_cached(table, ty, cache, out);
        }
    }
}

/// Returns `Some(box_ty)` when `item` is `DropGlue(Box<T, Global>)`, `<Box<T, Global> as
/// Drop>::drop` (`BodySemantic::StdContainerDrop` or `StandardOperation::BoxDrop`), or `Box::new`
/// for a global `Box<T, Global>`, whose internal `Unique<T>` projection / dealloc does not
/// disqualify `box_ty`.
fn self_box_drop_or_new_ty(item: &LinkItem, func: &Func, table: &TypeTable) -> Option<TypeId> {
    match item.jir.semantic()? {
        BodySemantic::DropGlue { ty, .. } if is_global_box_ty(table, ty) => Some(ty),
        BodySemantic::Standard(StandardOperation::BoxDrop) => {
            let p0 = *func.params().first()?;
            let pt = value::pointee_of(table, func.ty(p0)?)?;
            is_global_box_ty(table, pt).then_some(pt)
        }
        BodySemantic::StdContainerDrop if table.is_zst(func.sig.result) => {
            let [p0] = func.params() else {
                return None;
            };
            let pt = value::pointee_of(table, func.ty(*p0)?)?;
            is_global_box_ty(table, pt).then_some(pt)
        }
        BodySemantic::Standard(StandardOperation::BoxNew) => {
            let sig = item.jir.fn_signature()?;
            is_global_box_ty(table, sig.result).then_some(sig.result)
        }
        _ => None,
    }
}

/// Traces a single-use `StandardOperation::BoxNew` raw-pointer result (`*mut T`, matching rustc's
/// `Box::new` lowering `mires_box_new(x) -> *mut T -> transmute -> Box<T, Global>`) exclusively
/// through non-escaping `Move`/`Copy`/same-pointee raw casts/transparent pointer aggregates into
/// its `Box<T, Global>` construction op.
///
/// Returns `Some((ctor_val, box_ty))` iff EVERY intermediate value on the chain has `Carrier::Baseline`,
/// zero terminator uses, and strictly one non-noop op use leading directly into `Box<T, Global>`.
/// Optionally appends every visited hop result (including `ctor_val`) into `chain_ops`.
fn trace_box_new_to_global_box_with_hops(
    func: &Func,
    table: &TypeTable,
    box_new_res: ValueId,
    mut chain_ops: Option<&mut BTreeSet<ValueId>>,
) -> Option<(ValueId, TypeId)> {
    let res_ty = func.ty(box_new_res)?;
    if is_global_box_ty(table, res_ty) || !value::is_raw(table, res_ty) {
        return None;
    }
    let pointee = value::pointee_of(table, res_ty)?;
    let peeled_t = table.peeled(pointee);
    if table.is_zst(pointee) || table.is_zst(peeled_t) {
        return None;
    }

    let mut cur = box_new_res;
    let mut hops: Vec<ValueId> = Vec::new();
    for _ in 0..8 {
        if !func
            .values
            .get(cur)
            .is_some_and(|d| d.carrier == Carrier::Baseline)
        {
            return None;
        }
        let mut sole_op: Option<&Op> = None;
        for block in &func.blocks {
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_used = true;
                }
            });
            if term_used {
                return None;
            }
            for op in block.all_ops() {
                let mut count = 0usize;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        count += 1;
                    }
                });
                if count == 0 {
                    continue;
                }
                if matches!(
                    &op.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty()
                ) {
                    continue;
                }
                if count > 1 || sole_op.is_some() {
                    return None;
                }
                sole_op = Some(op);
            }
        }
        let use_op = sole_op?;
        let next = use_op.result?;
        match &use_op.kind {
            OpKind::Move(src) | OpKind::Copy(src) if *src == cur => {
                hops.push(next);
                cur = next;
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::Transmute,
                from,
                to,
                v,
            } if *v == cur => {
                if !value::is_raw(table, *from) || !value::is_raw(table, *to) {
                    return None;
                }
                if value::pointee_of(table, *from).map(|p| table.peeled(p)) != Some(peeled_t)
                    || value::pointee_of(table, *to).map(|p| table.peeled(p)) != Some(peeled_t)
                {
                    return None;
                }
                hops.push(next);
                if is_global_box_ty(table, *to) {
                    if let Some(out) = chain_ops.as_deref_mut() {
                        out.extend(hops);
                    }
                    return Some((next, *to));
                }
                cur = next;
            }
            OpKind::Aggregate {
                ty,
                fields,
                active_field: None,
                ..
            } => {
                let tf = table.transparent_field(*ty)?;
                if !value::is_raw(table, *ty)
                    || value::pointee_of(table, *ty).map(|p| table.peeled(p)) != Some(peeled_t)
                {
                    return None;
                }
                let idx = tf.field.as_usize();
                if fields.get(idx) != Some(&cur)
                    || fields.iter().enumerate().any(|(i, &f)| {
                        i != idx && (f == cur || !func.ty(f).is_some_and(|ft| table.is_zst(ft)))
                    })
                {
                    return None;
                }
                hops.push(next);
                if is_global_box_ty(table, *ty) {
                    if let Some(out) = chain_ops.as_deref_mut() {
                        out.extend(hops);
                    }
                    return Some((next, *ty));
                }
                cur = next;
            }
            _ => return None,
        }
    }
    None
}

/// Shared sole-use `BoxNew(*mut T) -> ... -> Box<T, Global>` tracer used by both whole-program
/// legality analysis and `typed_heap.rs` lowering so both agree on the exact elided `Box::new`
/// sites.
pub(crate) fn trace_box_new_to_global_box(
    func: &Func,
    table: &TypeTable,
    box_new_res: ValueId,
) -> Option<(ValueId, TypeId)> {
    trace_box_new_to_global_box_with_hops(func, table, box_new_res, None)
}

/// Returns `true` iff `kind: from -> to` inside `self_box` (`DropGlue(Box<T, Global>)` or
/// `<Box<T, Global> as Drop>::drop`) is the standard raw-pointer deallocation cast
/// (`*const/mut T` / `NonNull<T>` -> `*const/mut u8` / `NonNull<u8>` or same-pointee raw cast).
fn is_self_box_dealloc_cast(
    table: &TypeTable,
    self_box: Option<TypeId>,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    let Some(box_ty) = self_box else {
        return false;
    };
    if !matches!(
        kind,
        CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype
    ) || !value::is_raw(table, from)
        || !value::is_raw(table, to)
    {
        return false;
    }
    let Some(box_pt) = value::pointee_of(table, box_ty).map(|p| table.peeled(p)) else {
        return false;
    };
    if value::pointee_of(table, from).map(|p| table.peeled(p)) != Some(box_pt) {
        return false;
    }
    value::pointee_of(table, to).is_some_and(|tp| {
        let peeled = table.peeled(tp);
        peeled == box_pt
            || matches!(
                value::kind(table, peeled),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    signed: false,
                })
            )
    })
}

/// Maximum forwarding hop depth allowed in an `ElaborateBoxDerefs` raw-pointer chain, strictly
/// below `lower/js/place/walk.rs::is_unboxed_box_deref`'s 8-hop backward trace bound so every
/// admitted deref/reborrow/store-through is guaranteed to recognize its unboxed `Box<T, Global>`.
const MAX_ELABORATED_BOX_DEREF_HOPS: u8 = 6;

/// Returns `true` iff `start` (the `Unique<T>` / `*const T` / `*mut T` raw pointer extracted from
/// `box_ty = Box<T, Global>` by rustc's `ElaborateBoxDerefs` MIR pass) stays strictly within safe
/// same-pointee deref/reborrow/store-through/layout-query operations on `T` and NEVER escapes as
/// a raw pointer, integer cast, punning transmute, raw view, comparison, offset, call argument,
/// terminator/block argument, or custom deallocation.
///
/// Fails closed on any unsupported use, non-`Baseline` carrier, ZST field projection through the
/// dereferenced box, or hop depth exceeding [`MAX_ELABORATED_BOX_DEREF_HOPS`].
fn is_safe_elaborated_box_deref_chain(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    start: ValueId,
    box_ty: TypeId,
    initial_depth: u8,
) -> bool {
    let Some(box_pt) = value::pointee_of(table, box_ty) else {
        return false;
    };
    let peeled_pt = table.peeled(box_pt);
    if table.is_zst(box_pt) || table.is_zst(peeled_pt) {
        return false;
    }
    let Some(start_ty) = func.ty(start) else {
        return false;
    };
    if is_global_box_ty(table, start_ty)
        || !value::is_raw(table, start_ty)
        || value::pointee_of(table, start_ty).map(|p| table.peeled(p)) != Some(peeled_pt)
    {
        return false;
    }

    let mut queue: Vec<(ValueId, u8)> = vec![(start, initial_depth)];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut saw_deref = false;
    while let Some((cur, depth)) = queue.pop() {
        if depth > MAX_ELABORATED_BOX_DEREF_HOPS {
            return false;
        }
        if !seen.insert(cur) {
            continue;
        }
        if !func
            .values
            .get(cur)
            .is_some_and(|d| d.carrier == Carrier::Baseline)
        {
            return false;
        }
        for block in &func.blocks {
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_used = true;
                }
            });
            if term_used {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        queue.push((next, depth + 1));
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field: 0,
                    } if *base == cur => {
                        let (Some(next), Some(base_ty)) = (op.result, func.ty(*base)) else {
                            return false;
                        };
                        let Some(next_ty) = func.ty(next) else {
                            return false;
                        };
                        let transparent = table
                            .field(base_ty, None, FieldIdx(0))
                            .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent));
                        if !transparent
                            || is_global_box_ty(table, next_ty)
                            || !value::is_raw(table, next_ty)
                            || value::pointee_of(table, next_ty).map(|p| table.peeled(p))
                                != Some(peeled_pt)
                        {
                            return false;
                        }
                        queue.push((next, depth + 1));
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::Transmute,
                        v,
                        from,
                        to,
                    } if *v == cur => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        if is_global_box_ty(table, *to)
                            || !value::is_raw(table, *from)
                            || !value::is_raw(table, *to)
                            || value::pointee_of(table, *from).map(|p| table.peeled(p))
                                != Some(peeled_pt)
                            || value::pointee_of(table, *to).map(|p| table.peeled(p))
                                != Some(peeled_pt)
                        {
                            return false;
                        }
                        queue.push((next, depth + 1));
                    }
                    OpKind::Deref(ptr) if *ptr == cur => {
                        saw_deref = true;
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                        saw_deref = true;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && path.first() == Some(&Proj::Deref)
                        && !super::boxes::path_uses_value(path, cur) =>
                    {
                        if path[1..]
                            .iter()
                            .any(|p| matches!(p, Proj::Field { ty, .. } if table.is_zst(*ty)))
                        {
                            return false;
                        }
                        saw_deref = true;
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 1
                            && args[0] == cur
                            && matches!(
                                interns.str(*name),
                                Some("size_of_val" | "align_of_val" | "min_align_of_val")
                            ) =>
                    {
                        saw_deref = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_deref
}

/// Verifies a `BorrowView { root, path: [..., Proj::Field { field: 0 }] }` targeting transparent
/// field 0 (`Unique<T>`) of `box_ty = Box<T, Global>` is only read via `OpKind::Deref` into a
/// safe [`is_safe_elaborated_box_deref_chain`], never escaping as `&Unique<T>` / `&mut Unique<T>`.
fn is_safe_elaborated_box_field_borrow(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    borrow_res: ValueId,
    box_ty: TypeId,
) -> bool {
    let mut queue: Vec<(ValueId, u8)> = vec![(borrow_res, 0)];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    while let Some((cur, depth)) = queue.pop() {
        if depth > 3 {
            return false;
        }
        if !seen.insert(cur) {
            continue;
        }
        if !func
            .values
            .get(cur)
            .is_some_and(|d| d.carrier == Carrier::Baseline)
        {
            return false;
        }
        for block in &func.blocks {
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_used = true;
                }
            });
            if term_used {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == cur => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        queue.push((next, depth + 1));
                    }
                    OpKind::Deref(ptr) if *ptr == cur => {
                        let Some(deref_res) = op.result else {
                            return false;
                        };
                        if !is_safe_elaborated_box_deref_chain(
                            func,
                            table,
                            interns,
                            deref_res,
                            box_ty,
                            depth + 2,
                        ) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Returns the `Box<T, Global>` type when `(root, path)` terminates with `Proj::Field { field: 0 }`
/// projecting transparent field 0 (`Unique<T>`) of a `Box<T, Global>`.
fn box_transparent_field0_borrow_ty(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    if !matches!(path.last(), Some(Proj::Field { field: 0, .. })) {
        return None;
    }
    let mut cur_ty = func.root_ty(root)?;
    for (idx, proj) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        match proj {
            Proj::Deref => cur_ty = value::pointee_of(table, cur_ty)?,
            Proj::Field { field, ty } => {
                if is_last {
                    return (*field == 0
                        && is_global_box_ty(table, cur_ty)
                        && table
                            .field(cur_ty, None, FieldIdx(0))
                            .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent)))
                    .then_some(cur_ty);
                }
                cur_ty = *ty;
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    return None;
                };
                cur_ty = *element;
            }
        }
    }
    None
}

/// Returns the `Box<T, Global>` type when `(root, path)` terminates with `Proj::Deref` directly
/// dereferencing a `Box<T, Global>` (naming the whole pointee `*b`).
fn whole_box_deref_path_ty(
    func: &Func,
    table: &TypeTable,
    defs: &HashMap<ValueId, &Op>,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    if !matches!(path.last(), Some(Proj::Deref)) {
        return None;
    }
    if path.len() == 1 {
        if let Root::Value(v) = root {
            if let Some(box_ty) = whole_box_raw_ptr_ty(func, table, defs, v) {
                return Some(box_ty);
            }
        }
    }
    let mut cur_ty = func.root_ty(root)?;
    for (idx, proj) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        match proj {
            Proj::Deref => {
                if is_last {
                    return is_global_box_ty(table, cur_ty).then_some(cur_ty);
                }
                cur_ty = value::pointee_of(table, cur_ty)?;
            }
            Proj::Field { ty, .. } => cur_ty = *ty,
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    return None;
                };
                cur_ty = *element;
            }
        }
    }
    None
}

/// Traces `ptr` backward through `ElaborateBoxDerefs` raw-pointer projections (`Field(box, 0)`,
/// `Deref(BorrowView([..., Field(0)]))`, and same-pointee raw `Cast`s) to its originating
/// `Box<T, Global>` type.
fn whole_box_raw_ptr_ty(
    func: &Func,
    table: &TypeTable,
    defs: &HashMap<ValueId, &Op>,
    mut ptr: ValueId,
) -> Option<TypeId> {
    let start_pt = func
        .ty(ptr)
        .and_then(|t| value::pointee_of(table, t))
        .map(|p| table.peeled(p));
    for _ in 0..8 {
        if let Some(ty) = func.ty(ptr) {
            if is_global_box_ty(table, ty)
                && value::pointee_of(table, ty).map(|p| table.peeled(p)) == start_pt
            {
                return Some(ty);
            }
        }
        let op = defs.get(&ptr)?;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => ptr = *src,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Transmute,
                v: src,
                from,
                to,
            } if value::is_raw(table, *from)
                && value::is_raw(table, *to)
                && value::pointee_of(table, *from).map(|p| table.peeled(p)) == start_pt
                && value::pointee_of(table, *to).map(|p| table.peeled(p)) == start_pt =>
            {
                ptr = *src;
            }
            OpKind::Field {
                base: src,
                variant: None,
                field: 0,
            } if func.ty(*src).is_some_and(|src_ty| {
                table
                    .field(src_ty, None, FieldIdx(0))
                    .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
            }) =>
            {
                ptr = *src;
            }
            OpKind::Deref(ref_v) => {
                let mut r = *ref_v;
                for _ in 0..4 {
                    let Some(r_op) = defs.get(&r) else {
                        break;
                    };
                    match &r_op.kind {
                        OpKind::Copy(s)
                        | OpKind::Move(s)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } => r = *s,
                        OpKind::BorrowView { root, path, .. } => {
                            return box_transparent_field0_borrow_ty(func, table, *root, path)
                                .filter(|&bt| {
                                    value::pointee_of(table, bt).map(|p| table.peeled(p))
                                        == start_pt
                                });
                        }
                        _ => break,
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Returns `Some(box_ty)` when `ptr` directly names a whole `*b` place for `Box<T, Global>`
/// (either `ptr` itself has type `Box<T, Global>`, traces through an `ElaborateBoxDerefs` chain
/// to `Box<T, Global>`, or traces through `Copy`/`Move`/`Subtype` to a `BorrowView` whose final
/// projection is `Proj::Deref` of `Box<T, Global>`).
fn whole_box_pointee_ptr_ty(
    func: &Func,
    table: &TypeTable,
    defs: &HashMap<ValueId, &Op>,
    mut ptr: ValueId,
) -> Option<TypeId> {
    if let Some(box_ty) = whole_box_raw_ptr_ty(func, table, defs, ptr) {
        return Some(box_ty);
    }
    for _ in 0..8 {
        if let Some(ty) = func.ty(ptr) {
            if is_global_box_ty(table, ty) {
                return Some(ty);
            }
        }
        let op = defs.get(&ptr)?;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => ptr = *src,
            OpKind::BorrowView { root, path, .. } => {
                return whole_box_deref_path_ty(func, table, defs, *root, path);
            }
            _ => return None,
        }
    }
    None
}

/// Disqualifies any `Box<T, Global>` that within `func` undergoes BOTH an escaping whole-value
/// deref-move (`let old = *b;`) AND a whole-`*b` overwrite (`*b = new_val;`). Under bare-object
/// unboxing, `*b = new_val` mutates the JS object in place via `__rt.overwrite`, which would
/// otherwise alias and clobber `old`.
fn disqualify_moved_and_overwritten_boxes(
    func: &Func,
    table: &TypeTable,
    reachable: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
    self_box: Option<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut defs: HashMap<ValueId, &Op> = HashMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                defs.insert(res, op);
            }
        }
    }

    let mut overwritten_boxes: BTreeSet<TypeId> = BTreeSet::new();
    let mut whole_deref_results: Vec<(ValueId, TypeId)> = Vec::new();
    for &b_id in reachable {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if let Some(box_ty) = whole_box_pointee_ptr_ty(func, table, &defs, *ptr) {
                        if Some(box_ty) != self_box {
                            overwritten_boxes.insert(box_ty);
                        }
                    }
                }
                OpKind::Deref(ptr) => {
                    if let Some(res) = op.result {
                        if let Some(box_ty) = whole_box_pointee_ptr_ty(func, table, &defs, *ptr) {
                            if Some(box_ty) != self_box {
                                whole_deref_results.push((res, box_ty));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if overwritten_boxes.is_empty() || whole_deref_results.is_empty() {
        return;
    }

    let tracked_derefs: HashMap<ValueId, TypeId> = whole_deref_results
        .into_iter()
        .filter(|(_, box_ty)| overwritten_boxes.contains(box_ty))
        .collect();
    if tracked_derefs.is_empty() {
        return;
    }

    for &b_id in reachable {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        block.term.for_each_use(|u| {
            if let Some(&box_ty) = tracked_derefs.get(&u) {
                disqualified.insert(box_ty);
            }
        });
        for op in block.all_ops() {
            op.kind.for_each_use(|u| {
                let Some(&box_ty) = tracked_derefs.get(&u) else {
                    return;
                };
                let field_or_discr_only = matches!(
                    &op.kind,
                    OpKind::Field { base, .. } if *base == u
                ) || matches!(
                    &op.kind,
                    OpKind::Discriminant(base) if *base == u
                ) || matches!(
                    &op.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == u && path.is_empty()
                );
                if !field_or_discr_only {
                    disqualified.insert(box_ty);
                }
            });
        }
    }
}

fn is_value_preserving_box_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "size_of"
            | "align_of"
            | "min_align_of"
            | "align_of_val"
            | "min_align_of_val"
            | "size_of_val"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "forget"
            | "read"
            | "read_via_copy"
            | "write"
            | "write_via_move"
            | "copy"
            | "copy_nonoverlapping"
            | "typed_swap_nonoverlapping"
            | "volatile_load"
            | "volatile_store"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_guaranteed_cmp"
            | "slice_get_unchecked"
            | "const_eval_select"
            | "likely"
            | "unlikely"
            | "assume"
    )
}

fn is_array_or_slice_elem_cast(table: &TypeTable, container: TypeId, elem: TypeId) -> bool {
    let peeled_c = table.peeled(container);
    let peeled_e = table.peeled(elem);
    match table.get(peeled_c).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
            *element == elem || table.peeled(*element) == peeled_e
        }
        _ => false,
    }
}

fn is_array_to_slice_unsize(table: &TypeTable, from_pt: TypeId, to_pt: TypeId) -> bool {
    match (
        table.get(table.peeled(from_pt)).map(|d| &d.kind),
        table.get(table.peeled(to_pt)).map(|d| &d.kind),
    ) {
        (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2))) => e1 == e2,
        _ => false,
    }
}

/// Mutable output accumulators for [`scan_func_for_unboxed_boxes_cached`].
pub(super) struct UnboxedBoxScanOut<'a, 't> {
    pub candidates: &'a mut BTreeMap<TypeId, UnboxedBoxMeta>,
    pub disqualified: &'a mut BTreeSet<TypeId>,
    pub cache: &'a mut EmbeddedGlobalBoxCache<'t>,
}

/// Immutable per-function context for [`scan_op_for_unboxed_boxes`].
struct FuncScanCtx<'a, 't> {
    func: &'a Func,
    table: &'t TypeTable,
    interns: &'a Interns,
    pod_flat: Option<&'a PodFlatPlan>,
    self_box: Option<TypeId>,
    box_new_chain_ops: &'a BTreeSet<ValueId>,
}

/// Scans one reachable JIR function for unboxed `Box<T, Global>` candidates and disqualifiers.
pub(super) fn scan_func_for_unboxed_boxes_cached<'t>(
    item: &LinkItem,
    func: &Func,
    table: &'t TypeTable,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    // Any exported or host-marshaled function boundary disqualifies embedded boxes in its ABI.
    let is_boundary_fn = item.linkage.is_exported()
        || matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        );
    if is_boundary_fn {
        if let Some(sig) = item.jir.fn_signature() {
            for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                collect_embedded_global_boxes_cached(table, ty, out.cache, out.disqualified);
            }
        }
    }

    let self_box = self_box_drop_or_new_ty(item, func, table);
    let reachable = reachable_blocks(func, table);

    // Pre-collect verified sole-use `BoxNew(*mut T) -> ... -> Box<T, Global>` construction hops
    // so rustc's `Box::new` transmute/aggregate does not self-disqualify `Box<T, Global>`.
    let mut box_new_chain_ops: BTreeSet<ValueId> = BTreeSet::new();
    for &b_id in &reachable {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                ..
            } = &op.kind
            {
                if let Some(res) = op.result {
                    if let Some((_, box_ty)) = trace_box_new_to_global_box_with_hops(
                        func,
                        table,
                        res,
                        Some(&mut box_new_chain_ops),
                    ) {
                        if let Some((box_ty, _pointee, pointee_def)) =
                            eligible_unboxed_box_ty(table, box_ty, pod_flat)
                        {
                            out.candidates.entry(box_ty).or_insert(UnboxedBoxMeta {
                                pointee_def,
                                inner_boxes: Vec::new(),
                            });
                        }
                    }
                }
            }
        }
    }

    let ctx = FuncScanCtx {
        func,
        table,
        interns,
        pod_flat,
        self_box,
        box_new_chain_ops: &box_new_chain_ops,
    };
    for &b_id in &reachable {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            scan_op_for_unboxed_boxes(op, &ctx, out);
        }
    }
    disqualify_moved_and_overwritten_boxes(func, table, &reachable, self_box, out.disqualified);
}

fn scan_cast_for_unboxed_boxes<'t>(
    table: &'t TypeTable,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    if matches!(kind, CastKind::Transmute) {
        if is_safe_non_punning_box_transmute(table, from, to) {
            return;
        }
        collect_embedded_global_boxes_cached(table, from, out.cache, out.disqualified);
        collect_embedded_global_boxes_cached(table, to, out.cache, out.disqualified);
        return;
    }
    let from_pt = value::pointee_of(table, from);
    let to_pt = value::pointee_of(table, to);
    if from_pt == to_pt {
        return;
    }
    let safe_coercion = match (from_pt, to_pt) {
        (Some(fp), Some(tp))
            if matches!(kind, CastKind::PointerCoercion)
                && is_array_to_slice_unsize(table, fp, tp) =>
        {
            true
        }
        (Some(fp), Some(tp))
            if matches!(kind, CastKind::PointerCoercion)
                && !is_global_box_ty(table, fp)
                && matches!(
                    table.get(table.peeled(tp)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) =>
        {
            true
        }
        (Some(fp), Some(tp))
            if matches!(kind, CastKind::PtrToPtr)
                && (is_array_or_slice_elem_cast(table, fp, tp)
                    || is_array_or_slice_elem_cast(table, tp, fp)) =>
        {
            true
        }
        _ => false,
    };
    if !safe_coercion {
        if let Some(pt) = from_pt {
            collect_embedded_global_boxes_cached(table, pt, out.cache, out.disqualified);
        }
        if let Some(pt) = to_pt {
            collect_embedded_global_boxes_cached(table, pt, out.cache, out.disqualified);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal RawView unboxed-box scanner forwarding function/type/cache context"
)]
fn scan_raw_view_for_unboxed_boxes<'t>(
    op: &mires_jir_ssa::repr::Op,
    root: mires_jir_ssa::repr::Root,
    path: &[Proj],
    func: &Func,
    table: &'t TypeTable,
    interns: &Interns,
    self_box: Option<TypeId>,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    let disq_if_box = |ty: TypeId, disq: &mut BTreeSet<TypeId>| {
        if is_global_box_ty(table, ty) && Some(ty) != self_box {
            disq.insert(ty);
        }
    };
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    let mut variant: Option<u32> = None;
    let mut safe_from: Option<usize> = if !is_global_box_ty(table, cur_ty)
        && is_safe_field_raw_view(func, table, interns, op, path, 0, cur_ty)
    {
        Some(0)
    } else {
        None
    };
    for (proj_idx, proj) in path.iter().enumerate() {
        match proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    disq_if_box(cur_ty, out.disqualified);
                    break;
                };
                if is_safe_field_raw_view(func, table, interns, op, path, proj_idx + 1, pt) {
                    safe_from = Some(proj_idx + 1);
                } else {
                    disq_if_box(cur_ty, out.disqualified);
                }
                cur_ty = pt;
                variant = None;
            }
            Proj::Field { field, ty } => {
                disq_if_box(cur_ty, out.disqualified);
                let in_safe_tail = safe_from.is_some_and(|start| proj_idx >= start);
                if !in_safe_tail {
                    let non_transparent = table
                        .field(cur_ty, variant.map(VariantIdx), FieldIdx(*field))
                        .is_none_or(|fd| !matches!(fd.key, FieldKey::Transparent));
                    if non_transparent && table.is_indirect(cur_ty) {
                        if let Some(pdef) = box_pointee_disqualify_def(table, cur_ty) {
                            disqualify_global_boxes_for_pointee_def(
                                table,
                                pdef,
                                out.cache,
                                out.disqualified,
                            );
                        }
                    }
                }
                cur_ty = *ty;
                variant = None;
            }
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Subslice { .. } => {
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    break;
                };
                cur_ty = *element;
                variant = None;
            }
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive OpKind match auditing unboxed-Box legality and ElaborateBoxDerefs chains"
)]
fn scan_op_for_unboxed_boxes<'t>(
    op: &mires_jir_ssa::repr::Op,
    ctx: &FuncScanCtx<'_, 't>,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    let func = ctx.func;
    let table = ctx.table;
    let interns = ctx.interns;
    let pod_flat = ctx.pod_flat;
    let self_box = ctx.self_box;
    let disq_if_box = |ty: TypeId, disq: &mut BTreeSet<TypeId>| {
        if is_global_box_ty(table, ty) && Some(ty) != self_box {
            disq.insert(ty);
        }
    };
    let disq_args_and_res = |args: &[mires_jir_ssa::repr::ValueId],
                             res: Option<mires_jir_ssa::repr::ValueId>,
                             out: &mut UnboxedBoxScanOut<'_, 't>| {
        for &arg in args {
            if let Some(ty) = func.ty(arg) {
                collect_embedded_global_boxes_cached(table, ty, out.cache, out.disqualified);
            }
        }
        if let Some(r) = res {
            if let Some(ty) = func.ty(r) {
                collect_embedded_global_boxes_cached(table, ty, out.cache, out.disqualified);
            }
        }
    };

    match &op.kind {
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            match semantic {
                CallSemantic::Standard(StandardOperation::BoxNew) => {
                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                        if let Some((box_ty, _pointee, pointee_def)) =
                            eligible_unboxed_box_ty(table, res_ty, pod_flat)
                        {
                            out.candidates.entry(box_ty).or_insert(UnboxedBoxMeta {
                                pointee_def,
                                inner_boxes: Vec::new(),
                            });
                        }
                    }
                }
                CallSemantic::Standard(StandardOperation::RcFromBox) => {
                    for &arg in args {
                        if let Some(ty) = func.ty(arg) {
                            disq_if_box(ty, out.disqualified);
                        }
                    }
                }
                CallSemantic::Standard(
                    StandardOperation::TypedDealloc
                    | StandardOperation::TypedDeallocRaw
                    | StandardOperation::TypedRealloc,
                ) => {
                    if let Some(ty) = args.first().and_then(|&a| func.ty(a)) {
                        disq_if_box(ty, out.disqualified);
                    }
                }
                CallSemantic::Host(_) => disq_args_and_res(args, op.result, out),
                _ => {}
            }
            if matches!(
                callee,
                RCallee::Foreign { .. } | RCallee::Runtime { sysroot: false, .. }
            ) {
                disq_args_and_res(args, op.result, out);
            }
        }
        OpKind::Host { args, .. } => disq_args_and_res(args, op.result, out),
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if let Some(base_ty) = func.ty(*base) {
                let safe_elaborated_deref = variant.is_none()
                    && *field == 0
                    && is_global_box_ty(table, base_ty)
                    && table
                        .field(base_ty, None, FieldIdx(0))
                        .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                    && op.result.is_some_and(|r| {
                        is_safe_elaborated_box_deref_chain(func, table, interns, r, base_ty, 1)
                    });
                if !safe_elaborated_deref {
                    disq_if_box(base_ty, out.disqualified);
                    if let Some(pt) = value::pointee_of(table, base_ty) {
                        disq_if_box(pt, out.disqualified);
                    }
                }
            }
        }
        OpKind::SetField { base, .. } => {
            if let Some(base_ty) = func.ty(*base) {
                disq_if_box(base_ty, out.disqualified);
                if let Some(pt) = value::pointee_of(table, base_ty) {
                    disq_if_box(pt, out.disqualified);
                }
            }
        }
        OpKind::Aggregate { ty, .. } => {
            if !op
                .result
                .is_some_and(|r| ctx.box_new_chain_ops.contains(&r))
            {
                disq_if_box(*ty, out.disqualified);
            }
        }
        OpKind::Cast { kind, from, to, .. } => {
            if op
                .result
                .is_some_and(|r| ctx.box_new_chain_ops.contains(&r))
                || is_self_box_dealloc_cast(table, self_box, *kind, *from, *to)
            {
                return;
            }
            disq_if_box(*from, out.disqualified);
            disq_if_box(*to, out.disqualified);
            if matches!(kind, CastKind::PointerCoercion | CastKind::DynUpcast { .. }) {
                for start in [*from, *to] {
                    let mut cur = start;
                    for _ in 0..8 {
                        let Some(tf) = table.transparent_field(cur) else {
                            break;
                        };
                        cur = tf.ty;
                        disq_if_box(cur, out.disqualified);
                    }
                }
            }
            scan_cast_for_unboxed_boxes(table, *kind, *from, *to, out);
        }
        OpKind::RawView { root, path, .. } => {
            scan_raw_view_for_unboxed_boxes(op, *root, path, func, table, interns, self_box, out);
        }
        OpKind::BorrowView { root, path, .. } => {
            if let Some(mut cur_ty) = func.root_ty(*root) {
                let mut derefed_boxes: Vec<TypeId> = Vec::new();
                for (proj_idx, proj) in path.iter().enumerate() {
                    match proj {
                        Proj::Deref => {
                            if is_global_box_ty(table, cur_ty) && Some(cur_ty) != self_box {
                                derefed_boxes.push(cur_ty);
                            }
                            let Some(pt) = value::pointee_of(table, cur_ty) else {
                                break;
                            };
                            cur_ty = pt;
                        }
                        Proj::Field { field, ty } => {
                            let safe_elaborated_field0 = proj_idx + 1 == path.len()
                                && *field == 0
                                && is_global_box_ty(table, cur_ty)
                                && table
                                    .field(cur_ty, None, FieldIdx(0))
                                    .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                                && op.result.is_some_and(|r| {
                                    is_safe_elaborated_box_field_borrow(
                                        func, table, interns, r, cur_ty,
                                    )
                                });
                            if !safe_elaborated_field0 {
                                disq_if_box(cur_ty, out.disqualified);
                            }
                            if !derefed_boxes.is_empty() && table.is_zst(*ty) {
                                out.disqualified.extend(derefed_boxes.iter().copied());
                            }
                            cur_ty = *ty;
                        }
                        Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                                table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                            else {
                                break;
                            };
                            cur_ty = *element;
                        }
                    }
                }
            }
        }
        OpKind::Binary { l, r, ty, .. } => {
            disq_if_box(*ty, out.disqualified);
            if let Some(t) = func.ty(*l) {
                disq_if_box(t, out.disqualified);
            }
            if let Some(t) = func.ty(*r) {
                disq_if_box(t, out.disqualified);
            }
        }
        OpKind::Unary { v, ty, .. } => {
            disq_if_box(*ty, out.disqualified);
            if let Some(t) = func.ty(*v) {
                disq_if_box(t, out.disqualified);
            }
        }
        OpKind::Intrinsic {
            name, args, types, ..
        } => {
            let iname = interns.str(*name);
            if matches!(iname, Some("transmute" | "transmute_unchecked")) {
                let pair = match types.as_slice() {
                    [from, to] => Some((*from, *to)),
                    _ => args
                        .first()
                        .and_then(|&a| func.ty(a))
                        .zip(op.result.and_then(|r| func.ty(r))),
                };
                if let Some((from, to)) = pair {
                    disq_if_box(from, out.disqualified);
                    disq_if_box(to, out.disqualified);
                    if !is_safe_non_punning_box_transmute(table, from, to) {
                        collect_embedded_global_boxes_cached(
                            table,
                            from,
                            out.cache,
                            out.disqualified,
                        );
                        collect_embedded_global_boxes_cached(
                            table,
                            to,
                            out.cache,
                            out.disqualified,
                        );
                    }
                } else {
                    disq_args_and_res(args, op.result, out);
                    for &targ in types {
                        collect_embedded_global_boxes_cached(
                            table,
                            targ,
                            out.cache,
                            out.disqualified,
                        );
                    }
                }
            } else if iname.is_some_and(is_value_preserving_box_intrinsic) {
                let ptr_arg_count = match iname {
                    Some(
                        "read"
                        | "read_via_copy"
                        | "write"
                        | "write_via_move"
                        | "volatile_load"
                        | "volatile_store"
                        | "offset"
                        | "arith_offset"
                        | "slice_get_unchecked",
                    ) => 1,
                    Some(
                        "copy"
                        | "copy_nonoverlapping"
                        | "typed_swap_nonoverlapping"
                        | "ptr_offset_from"
                        | "ptr_offset_from_unsigned"
                        | "ptr_guaranteed_cmp",
                    ) => 2,
                    _ => 0,
                };
                for &arg in args.iter().take(ptr_arg_count) {
                    if let Some(ty) = func.ty(arg) {
                        disq_if_box(ty, out.disqualified);
                    }
                }
            } else {
                disq_args_and_res(args, op.result, out);
                for &targ in types {
                    collect_embedded_global_boxes_cached(table, targ, out.cache, out.disqualified);
                }
            }
        }
        OpKind::Const(tree) => {
            if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                collect_const_global_boxes(table, tree, ty, out.cache, out.disqualified, 0);
            }
        }
        _ => {}
    }
}

/// Returns `true` iff unpeeled `box_ty` is a committed unboxed `Box<T, Global>` whose pointee `T`
/// is coinductively drop-free (and every transitively contained `Box<U, Global>` inside `T` is
/// also unboxed), so dropping `box_ty` has zero observable side effects under
/// `TypedHeapMode::Unregistered` with zero raw-allocator reachability.
pub(crate) fn is_drop_free_unboxed_box_ty(
    table: &TypeTable,
    box_ty: TypeId,
    heap: &super::HeapPlan,
) -> bool {
    if !heap.is_unboxed_box_ty(table, box_ty) {
        return false;
    }
    let Some(TypeKind::Adt { args, .. }) = table.get(box_ty).map(|d| &d.kind) else {
        return false;
    };
    let Some(&pointee) = args.first() else {
        return false;
    };
    box_pointee_static_drop_free(table, pointee).is_some_and(|inner_boxes| {
        inner_boxes
            .iter()
            .all(|&ib| heap.is_unboxed_box_ty(table, ib))
    })
}

/// Returns `true` iff `OpKind::Drop { root, path, .. }` targets a committed **drop-free** unboxed
/// `Box<T, Global>` under `TypedHeapMode::Unregistered` with zero raw-allocator reachability.
///
/// Returns `false` for droppable unboxed `Box<T, Global>` so `T`'s own drop glue still executes.
pub fn drop_targets_unboxed_box(
    func: &Func,
    table: &TypeTable,
    heap: &super::HeapPlan,
    root: &Root,
    path: &[Proj],
) -> bool {
    if heap.unboxed_box_types().is_empty() {
        return false;
    }
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return false;
    };
    for proj in path {
        match proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return false;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => {
                cur_ty = *ty;
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                cur_ty = *element;
            }
        }
    }
    is_drop_free_unboxed_box_ty(table, cur_ty, heap)
}

/// Solves the final committed set of unboxed `Box<T, Global>` `TypeId`s from scanned candidates,
/// disqualifiers, and finalized `_boxes` tracking sets.
pub(super) fn solve_unboxed_box_types(
    candidates: &BTreeMap<TypeId, UnboxedBoxMeta>,
    disqualified: &super::TrackedSet<TypeId>,
    boxed_defs: &super::TrackedSet<DefinitionId>,
    raw_field_projected_defs: &BTreeSet<DefinitionId>,
    slot_mutated_boxed_defs: &BTreeSet<DefinitionId>,
) -> BTreeSet<TypeId> {
    if disqualified.is_all() || boxed_defs.is_all() {
        return BTreeSet::new();
    }
    let all_non_adt_boxed = raw_field_projected_defs.contains(&ALL_NON_ADT_BOXED_SENTINEL_DEF);
    candidates
        .iter()
        .filter_map(|(&box_ty, meta)| {
            let pointee_boxed = if meta.pointee_def.crate_id == TUPLE_BOX_DEF_CRATE_ID {
                all_non_adt_boxed || raw_field_projected_defs.contains(&meta.pointee_def)
            } else {
                boxed_defs.contains(&meta.pointee_def)
                    || slot_mutated_boxed_defs.contains(&meta.pointee_def)
            };
            if disqualified.contains(&box_ty)
                || pointee_boxed
                || meta.inner_boxes.iter().any(|ib| disqualified.contains(ib))
            {
                None
            } else {
                Some(box_ty)
            }
        })
        .collect()
}

/// Component-scoped raw-allocation-aware variant of [`solve_unboxed_box_types`]: under
/// `TypedHeapMode::Unregistered` when unrelated raw allocations exist in other components
/// (e.g. `RawAllocReach::RcOnly`), admits only `Box<T, Global>` candidates whose pointee
/// definition and every reachable `TypeTable` view of `box_ty` are proven isolated from raw
/// allocations, World-2, raw-byte, and opaque components by [`PtrWorldPlan`].
pub(super) fn solve_unboxed_box_types_with_ptr_world(
    candidates: &BTreeMap<TypeId, UnboxedBoxMeta>,
    disqualified: &super::TrackedSet<TypeId>,
    boxed_defs: &super::TrackedSet<DefinitionId>,
    raw_field_projected_defs: &BTreeSet<DefinitionId>,
    slot_mutated_boxed_defs: &BTreeSet<DefinitionId>,
    ptr_world: &PtrWorldPlan,
    type_tables: &[&TypeTable],
) -> BTreeSet<TypeId> {
    let base = solve_unboxed_box_types(
        candidates,
        disqualified,
        boxed_defs,
        raw_field_projected_defs,
        slot_mutated_boxed_defs,
    );
    if base.is_empty() || ptr_world.all_components_free_of_raw_alloc() {
        return base;
    }
    base.into_iter()
        .filter(|&box_ty| {
            let Some(meta) = candidates.get(&box_ty) else {
                return false;
            };
            let is_tuple = meta.pointee_def.crate_id == TUPLE_BOX_DEF_CRATE_ID;
            if !is_tuple && !ptr_world.adt_def_is_free_of_raw_alloc(meta.pointee_def) {
                return false;
            }
            let mut matched_any_table = false;
            for &types in type_tables {
                if types.get(box_ty).is_some() {
                    matched_any_table = true;
                    if !ptr_world.type_is_free_of_raw_alloc(types, box_ty) {
                        return false;
                    }
                }
            }
            // Fail closed when no reachable `TypeTable` could verify a candidate (always required
            // for tuple pointees whose synthetic `DefinitionId` uses `PTR_WORLD_TUPLE_DEF_CRATE_ID`).
            matched_any_table
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::types::{
        DropKind, FieldDescriptor, FieldKey, HeapAllocator, JsFacts, JsShape, LayoutFacts,
        PointerForm, StructCandidate, StructMeta, TypeDescriptor,
    };
    use std::num::NonZeroU64;

    #[test]
    fn newtype_erased_box_wrapping_custom_drop_is_not_drop_free() {
        let mut interns = Interns::new();
        let custom_drop = TypeId(1);
        let raw_custom = TypeId(2);
        let box_custom = TypeId(3);
        let outer_newtype = TypeId(4);

        let custom_name = interns.intern_str("CountedDrop");
        let box_name = interns.intern_str("Box");
        let outer_name = interns.intern_str("OuterBox");
        let f0 = FieldKey::Index(0);

        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        let mut custom_layout = LayoutFacts::sized(4, nz4);
        custom_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: custom_drop,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: custom_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: custom_layout,
            js: JsFacts::plain(custom_drop),
        });
        let mut raw_js = JsFacts::plain(raw_custom);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: raw_custom,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: custom_drop,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: raw_js,
        });
        let mut box_layout = LayoutFacts::sized(4, nz4);
        box_layout.drop = DropKind::Own;
        let mut box_js = JsFacts::plain(box_custom);
        box_js.peeled = raw_custom;
        let mut box_fields = IndexVec::new();
        box_fields.push(FieldDescriptor {
            key: f0,
            ty: raw_custom,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: box_custom,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![custom_drop],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: box_name,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: box_layout,
            js: box_js,
        });
        let mut outer_layout = LayoutFacts::sized(4, nz1);
        outer_layout.drop = DropKind::Structural;
        // Simulate enum_repr newtype erasure peeling `OuterBox(Box<CountedDrop>)` transitively
        // straight to `*const CountedDrop` (`raw_custom`).
        let mut outer_js = JsFacts::plain(outer_newtype);
        outer_js.peeled = raw_custom;
        let mut outer_fields = IndexVec::new();
        outer_fields.push(FieldDescriptor {
            key: f0,
            ty: box_custom,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: outer_newtype,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: outer_name,
                    fields: outer_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: outer_layout,
            js: outer_js,
        });

        assert!(
            box_pointee_static_drop_free(&interns.types, outer_newtype).is_none(),
            "newtype-erased wrapper around Box<CountedDrop> must NOT be treated as drop-free"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained positive and fail-closed regression suite for Cell<f64> Box unboxing"
    )]
    fn box_with_direct_cell_f64_raw_field_view_unboxes_and_unsafe_raw_uses_fail_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, CallSemantic, CastKind, ItemId, Signature,
        };
        use mires_object::jir::types::{FloatWidth, IntWidth, TransparentField};

        let mut interns = Interns::new();
        let nz8 = NonZeroU64::new(8).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        let t_unit = TypeId(1);
        let t_f64 = TypeId(2);
        let t_cell_f64 = TypeId(3);
        let t_quad = TypeId(4);
        let t_raw_quad = TypeId(5);
        let t_box_quad = TypeId(6);
        let t_raw_f64 = TypeId(7);
        let t_isize = TypeId(8);
        let t_usize = TypeId(9);
        let quad_def = DefinitionId {
            crate_id: 1,
            local_hash: 10,
        };
        let s_cell = interns.intern_str("Cell");
        let s_quad = interns.intern_str("Quad");
        let s_box = interns.intern_str("Box");
        let s_mass = interns.intern_str("mass");
        let s_ext = interns.intern_str("escape_ptr");
        let s_box_new = interns.intern_str("box_new");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_f64),
        });
        interns.types.insert(TypeDescriptor {
            id: t_isize,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_isize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_usize),
        });
        let mut cell_fields = IndexVec::new();
        cell_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_f64,
            offset: 0,
        });
        let mut cell_js = JsFacts::plain(t_cell_f64);
        cell_js.peeled = t_f64;
        cell_js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_f64,
        });
        interns.types.insert(TypeDescriptor {
            id: t_cell_f64,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![t_f64],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: cell_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: cell_js,
        });
        let mut quad_fields = IndexVec::new();
        quad_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_mass),
            ty: t_cell_f64,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_quad,
            name: None,
            kind: TypeKind::Adt {
                def: quad_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_quad,
                    fields: quad_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_quad)
            },
        });
        for (tid, pointee) in [(t_raw_quad, t_quad), (t_raw_f64, t_f64)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(tid)
                },
            });
        }
        let mut box_fields = IndexVec::new();
        box_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_raw_quad,
            offset: 0,
        });
        let mut box_layout = LayoutFacts::sized(4, nz4);
        box_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: t_box_quad,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![t_quad],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: box_layout,
            js: JsFacts {
                peeled: t_raw_quad,
                ..JsFacts::plain(t_box_quad)
            },
        });

        #[derive(Clone, Copy)]
        enum Mode {
            SafeCellGetSet,
            OffsetArith,
            EscapeCall,
            PtrToInt,
            WholeBoxRawView,
        }

        let run_case = |mode: Mode| -> bool {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_box_quad, t_f64, t_isize],
                    result: t_f64,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let bx = b.param(t_box_quad, OriginId(0));
            let val = b.param(t_f64, OriginId(0));
            let delta = b.param(t_isize, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let _seeded_box = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 20,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_new,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_box_quad,
                OriginId(0),
            );
            let raw_ptr = match mode {
                Mode::WholeBoxRawView => b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(bx),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    t_raw_quad,
                    OriginId(0),
                ),
                _ => b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(bx),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t_cell_f64,
                            },
                        ],
                        mutable: true,
                    },
                    t_raw_f64,
                    OriginId(0),
                ),
            };
            match mode {
                Mode::SafeCellGetSet => {
                    let cur = b.op(e, OpKind::Deref(raw_ptr), t_f64, OriginId(0));
                    b.effect(
                        e,
                        OpKind::StoreThrough {
                            ptr: raw_ptr,
                            v: val,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(cur)));
                }
                Mode::OffsetArith => {
                    let _ = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: raw_ptr,
                            r: delta,
                            ty: t_raw_f64,
                        },
                        t_raw_f64,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(val)));
                }
                Mode::EscapeCall => {
                    b.effect(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_ext,
                            },
                            args: vec![raw_ptr],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(val)));
                }
                Mode::PtrToInt => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: raw_ptr,
                            from: t_raw_f64,
                            to: t_usize,
                        },
                        t_usize,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(val)));
                }
                Mode::WholeBoxRawView => {
                    b.terminate(e, RTerm::Return(Some(val)));
                }
            }
            let func = b.finish();
            let dummy_item = LinkItem {
                name: mires_object::item::JsName::new("test_fn".to_owned()),
                kind: mires_object::item::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: mires_object::object::Linkage::fixed(mires_object::item::JsName::new(
                    "test_fn".to_owned(),
                )),
                debug_path: String::new(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            let mut candidates = BTreeMap::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedGlobalBoxCache::default();
            let mut out = UnboxedBoxScanOut {
                candidates: &mut candidates,
                disqualified: &mut disqualified,
                cache: &mut cache,
            };
            scan_func_for_unboxed_boxes_cached(
                &dummy_item,
                &func,
                &interns.types,
                &interns,
                None,
                &mut out,
            );
            let solved = solve_unboxed_box_types(
                &candidates,
                &super::super::TrackedSet::from_parts(false, disqualified),
                &super::super::TrackedSet::empty(),
                &BTreeSet::from([quad_def]),
                &BTreeSet::new(),
            );
            solved.contains(&t_box_quad)
        };

        assert!(
            run_case(Mode::SafeCellGetSet),
            "Box<Quad> with direct Cell<f64> RawView -> Deref/StoreThrough must unbox"
        );
        assert!(
            !run_case(Mode::OffsetArith),
            "pointer arithmetic on Cell<f64> raw ptr must disqualify unboxing"
        );
        assert!(
            !run_case(Mode::EscapeCall),
            "escaping Cell<f64> raw ptr must disqualify unboxing"
        );
        assert!(
            !run_case(Mode::PtrToInt),
            "PointerExposeProvenance on Cell<f64> raw ptr must disqualify unboxing"
        );
        assert!(
            !run_case(Mode::WholeBoxRawView),
            "RawView([Deref]) on Box<Quad> must disqualify unboxing"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-case soundness test covering same-pointee transmutes, tuple boxes, and indirect RawViews"
    )]
    fn unboxed_box_same_pointee_transmute_tuple_and_indirect_raw_view_soundness() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_child = interns.intern_str("Child");
        let s_node = interns.intern_str("Node");
        let s_box = interns.intern_str("Box");
        let s_nn = interns.intern_str("NonNull");
        let s_val = interns.intern_str("val");
        let s_kind = interns.intern_str("kind");
        let s_ptr = interns.intern_str("pointer");
        let s_box_new = interns.intern_str("box_new");
        let s_read_copy = interns.intern_str("read_via_copy");
        let s_write_move = interns.intern_str("write_via_move");
        let s_transmute = interns.intern_str("transmute");
        let s_ext = interns.intern_str("ext_sink");

        let t_usize = TypeId(1);
        let t_u8 = TypeId(2);
        let t_child = TypeId(3);
        let t_box_child = TypeId(4);
        let t_raw_child = TypeId(5);
        let t_node = TypeId(6);
        let t_raw_node = TypeId(7);
        let t_nn_node = TypeId(8);
        let t_raw_u8 = TypeId(9);
        let t_box_node = TypeId(10);
        let t_tuple = TypeId(11);
        let t_raw_tuple = TypeId(12);
        let t_box_tuple = TypeId(13);
        let t_ref_mut_node = TypeId(14);
        let t_raw_box_child = TypeId(15);
        let t_isize = TypeId(16);

        let child_def = DefinitionId {
            crate_id: 1,
            local_hash: 501,
        };
        let node_def = DefinitionId {
            crate_id: 1,
            local_hash: 502,
        };
        let box_def = DefinitionId {
            crate_id: 2,
            local_hash: 2,
        };
        let nn_def = DefinitionId {
            crate_id: 2,
            local_hash: 3,
        };

        let ptr_layout = LayoutFacts::sized(4, NonZeroU64::new(4).expect("align"));
        let ptr_js = |id, form| JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        };

        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_usize)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_isize,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_isize)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("align")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(t_u8)
            },
        });

        let mut child_fields = IndexVec::new();
        child_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: t_usize,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_child,
            name: Some(s_child),
            kind: TypeKind::Adt {
                def: child_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_child,
                    fields: child_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_child)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_child,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_child,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_child, PointerForm::Slot),
        });
        let mut box_child_fields = IndexVec::new();
        box_child_fields.push(FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_child,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_box_child,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: box_def,
                args: vec![t_child],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_child_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: ptr_layout,
            js: JsFacts {
                peeled: t_raw_child,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_raw_child,
                }),
                ..JsFacts::plain(t_box_child)
            },
        });

        let mut node_fields = IndexVec::new();
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_kind),
            ty: t_box_child,
            offset: 0,
        });
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: t_usize,
            offset: 4,
        });
        interns.intern_type(TypeDescriptor {
            id: t_node,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: node_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: node_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_node)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_node,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_node,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_node, PointerForm::Slot),
        });
        let mut nn_fields = IndexVec::new();
        nn_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_raw_node,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_nn_node,
            name: Some(s_nn),
            kind: TypeKind::Adt {
                def: nn_def,
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: nn_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: ptr_layout,
            js: JsFacts {
                peeled: t_raw_node,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_raw_node,
                }),
                ..JsFacts::plain(t_nn_node)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_u8, PointerForm::Slot),
        });
        let mut box_node_fields = IndexVec::new();
        box_node_fields.push(FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_node,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_box_node,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: box_def,
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_node_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: ptr_layout,
            js: JsFacts {
                peeled: t_raw_node,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_raw_node,
                }),
                ..JsFacts::plain(t_box_node)
            },
        });

        let mut tup_fields = IndexVec::new();
        tup_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_usize,
            offset: 0,
        });
        tup_fields.push(FieldDescriptor {
            key: FieldKey::Index(1),
            ty: t_usize,
            offset: 4,
        });
        interns.intern_type(TypeDescriptor {
            id: t_tuple,
            name: None,
            kind: TypeKind::Tuple(vec![t_usize, t_usize]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(tup_fields),
                ..JsFacts::plain(t_tuple)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_tuple,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_tuple,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_tuple, PointerForm::Slot),
        });
        let mut box_tup_fields = IndexVec::new();
        box_tup_fields.push(FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_tuple,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_box_tuple,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: box_def,
                args: vec![t_tuple],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_tup_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: ptr_layout,
            js: JsFacts {
                peeled: t_raw_tuple,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_raw_tuple,
                }),
                ..JsFacts::plain(t_box_tuple)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_mut_node,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_node,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_ref_mut_node, PointerForm::Thin),
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_box_child,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_box_child,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_box_child, PointerForm::Slot),
        });

        #[derive(Clone, Copy)]
        enum Case {
            SamePointeeNonNullTransmute,
            TypePunningRawTransmute,
            DirectBoxTransmute,
            MemReplaceIndirectFieldRawView,
            MemReplaceEscapingFieldRawView,
            MemReplaceOffsetFieldRawView,
        }

        let run_case = |case: Case,
                        boxed_defs: &super::super::TrackedSet<DefinitionId>,
                        raw_field_projected_defs: &BTreeSet<DefinitionId>| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 601,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_raw_node, t_box_child, t_ref_mut_node, t_isize],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                },
            );
            let p_raw_node = b.param(t_raw_node, OriginId(0));
            let p_box_child = b.param(t_box_child, OriginId(0));
            let p_ref_node = b.param(t_ref_mut_node, OriginId(0));
            let p_delta = b.param(t_isize, OriginId(0));
            let e = FuncBuilder::ENTRY;
            for (h, ty) in [(30, t_box_child), (31, t_box_node), (32, t_box_tuple)] {
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: h,
                                },
                                instantiation: 0,
                            },
                            link_name: s_box_new,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    },
                    ty,
                    OriginId(0),
                );
            }
            match case {
                Case::SamePointeeNonNullTransmute => {
                    let _nn = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: p_raw_node,
                            from: t_raw_node,
                            to: t_nn_node,
                        },
                        t_nn_node,
                        OriginId(0),
                    );
                    let _intr = b.op(
                        e,
                        OpKind::Intrinsic {
                            name: s_transmute,
                            args: vec![p_raw_node],
                            types: vec![t_raw_node, t_nn_node],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        t_nn_node,
                        OriginId(0),
                    );
                }
                Case::TypePunningRawTransmute => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: p_raw_node,
                            from: t_raw_node,
                            to: t_raw_u8,
                        },
                        t_raw_u8,
                        OriginId(0),
                    );
                }
                Case::DirectBoxTransmute => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: p_box_child,
                            from: t_box_child,
                            to: t_raw_child,
                        },
                        t_raw_child,
                        OriginId(0),
                    );
                }
                Case::MemReplaceIndirectFieldRawView => {
                    let raw_f = b.op(
                        e,
                        OpKind::RawView {
                            root: Root::Value(p_ref_node),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: t_box_child,
                                },
                            ],
                            mutable: true,
                        },
                        t_raw_box_child,
                        OriginId(0),
                    );
                    let _old = b.op(
                        e,
                        OpKind::Intrinsic {
                            name: s_read_copy,
                            args: vec![raw_f],
                            types: vec![t_box_child],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        t_box_child,
                        OriginId(0),
                    );
                    b.effect(
                        e,
                        OpKind::Intrinsic {
                            name: s_write_move,
                            args: vec![raw_f, p_box_child],
                            types: vec![t_box_child],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        OriginId(0),
                    );
                }
                Case::MemReplaceEscapingFieldRawView => {
                    let raw_f = b.op(
                        e,
                        OpKind::RawView {
                            root: Root::Value(p_ref_node),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: t_box_child,
                                },
                            ],
                            mutable: true,
                        },
                        t_raw_box_child,
                        OriginId(0),
                    );
                    b.effect(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 699,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_ext,
                            },
                            args: vec![raw_f],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                }
                Case::MemReplaceOffsetFieldRawView => {
                    let raw_f = b.op(
                        e,
                        OpKind::RawView {
                            root: Root::Value(p_ref_node),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: t_box_child,
                                },
                            ],
                            mutable: true,
                        },
                        t_raw_box_child,
                        OriginId(0),
                    );
                    let _ = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: raw_f,
                            r: p_delta,
                            ty: t_raw_box_child,
                        },
                        t_raw_box_child,
                        OriginId(0),
                    );
                }
            }
            let z = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(z)));
            let func = b.finish();
            let dummy_item = LinkItem {
                name: mires_object::item::JsName::new("test_fn".to_owned()),
                kind: mires_object::item::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: mires_object::object::Linkage::fixed(mires_object::item::JsName::new(
                    "test_fn".to_owned(),
                )),
                debug_path: String::new(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            let mut candidates = BTreeMap::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedGlobalBoxCache::default();
            let mut out = UnboxedBoxScanOut {
                candidates: &mut candidates,
                disqualified: &mut disqualified,
                cache: &mut cache,
            };
            scan_func_for_unboxed_boxes_cached(
                &dummy_item,
                &func,
                &interns.types,
                &interns,
                None,
                &mut out,
            );
            solve_unboxed_box_types(
                &candidates,
                &super::super::TrackedSet::from_parts(false, disqualified),
                boxed_defs,
                raw_field_projected_defs,
                &BTreeSet::new(),
            )
        };

        let empty_boxed = super::super::TrackedSet::empty();
        let default_raw_proj = BTreeSet::from([child_def, node_def]);

        // 1. Same-pointee `*mut Node -> NonNull<Node>` Transmute preserves `Box<Child>` AND
        //    `Box<(usize, usize)>` is admitted!
        let solved_nn = run_case(
            Case::SamePointeeNonNullTransmute,
            &empty_boxed,
            &default_raw_proj,
        );
        assert!(
            solved_nn.contains(&t_box_child),
            "same-pointee *mut Node -> NonNull<Node> transmute must NOT disqualify embedded Box<Child>"
        );
        assert!(
            solved_nn.contains(&t_box_tuple),
            "non-empty indirect Box<(usize, usize)> must be admitted to unboxed_box_types"
        );

        // 2. Type-punning `*mut Node -> *mut u8` MUST still disqualify embedded `Box<Child>`.
        let solved_pun = run_case(
            Case::TypePunningRawTransmute,
            &empty_boxed,
            &default_raw_proj,
        );
        assert!(
            !solved_pun.contains(&t_box_child),
            "type-punning *mut Node -> *mut u8 transmute MUST disqualify embedded Box<Child>"
        );

        // 3. Direct `Box<Child> -> *mut Child` transmute MUST disqualify `Box<Child>`.
        let solved_direct = run_case(Case::DirectBoxTransmute, &empty_boxed, &default_raw_proj);
        assert!(
            !solved_direct.contains(&t_box_child),
            "direct Box<Child> -> *mut Child transmute MUST disqualify Box<Child>"
        );

        // 4. `Box<(usize, usize)>` MUST fail closed when its synthetic tuple def or sentinel is boxed.
        let tup_key = super::super::non_adt_box_key(&interns.types, t_tuple).expect("tuple key");
        let tup_def = tuple_box_pointee_def(&tup_key);
        let mut raw_proj_tup = default_raw_proj.clone();
        raw_proj_tup.insert(tup_def);
        assert!(
            !run_case(
                Case::SamePointeeNonNullTransmute,
                &empty_boxed,
                &raw_proj_tup,
            )
            .contains(&t_box_tuple),
            "boxed tuple NonAdtBoxKey mirrored into raw_field_projected_defs MUST disqualify Box<Tuple>"
        );
        let mut raw_proj_all_non_adt = default_raw_proj.clone();
        raw_proj_all_non_adt.insert(ALL_NON_ADT_BOXED_SENTINEL_DEF);
        assert!(
            !run_case(
                Case::SamePointeeNonNullTransmute,
                &empty_boxed,
                &raw_proj_all_non_adt,
            )
            .contains(&t_box_tuple),
            "ALL_NON_ADT_BOXED_SENTINEL_DEF MUST disqualify Box<Tuple>"
        );

        // 5. `mem::replace(&mut node.kind, ...)` via RawView + read_via_copy + write_via_move
        //    preserves `Box<Node>` AND `Box<Child>`, while escaping/offset RawViews fail closed!
        let solved_replace = run_case(
            Case::MemReplaceIndirectFieldRawView,
            &empty_boxed,
            &default_raw_proj,
        );
        assert!(
            solved_replace.contains(&t_box_node) && solved_replace.contains(&t_box_child),
            "mem::replace indirect field RawView -> read_via_copy/write_via_move must keep Box<Node> and Box<Child> unboxed"
        );
        let solved_esc = run_case(
            Case::MemReplaceEscapingFieldRawView,
            &empty_boxed,
            &default_raw_proj,
        );
        assert!(
            !solved_esc.contains(&t_box_node),
            "escaping field RawView MUST disqualify Box<Node>"
        );
        let solved_off = run_case(
            Case::MemReplaceOffsetFieldRawView,
            &empty_boxed,
            &default_raw_proj,
        );
        assert!(
            !solved_off.contains(&t_box_node),
            "pointer-arithmetic Offset on field RawView MUST disqualify Box<Node>"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained positive and fail-closed regression test for align_of_val in Box drop glue"
    )]
    fn drop_glue_align_of_val_and_size_of_val_preserves_unboxed_box_and_embedded_child() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, CallSemantic, ItemId, Signature};
        use mires_object::jir::types::{IntWidth, TransparentField};

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).expect("align");
        let ptr_layout = LayoutFacts::sized(4, nz4);
        let ptr_js = |id: TypeId, form: PointerForm| JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        };

        let t_unit = TypeId(1);
        let t_usize = TypeId(2);
        let t_child = TypeId(3);
        let t_raw_child = TypeId(4);
        let t_box_child = TypeId(5);
        let t_node = TypeId(6);
        let t_raw_node = TypeId(7);
        let t_box_node = TypeId(8);

        let child_def = DefinitionId {
            crate_id: 1,
            local_hash: 10,
        };
        let node_def = DefinitionId {
            crate_id: 1,
            local_hash: 11,
        };
        let box_def = DefinitionId {
            crate_id: 2,
            local_hash: 20,
        };

        let s_child = interns.intern_str("Child");
        let s_node = interns.intern_str("Node");
        let s_box = interns.intern_str("Box");
        let s_val = interns.intern_str("val");
        let s_next = interns.intern_str("next");
        let s_box_new = interns.intern_str("box_new");
        let s_size_of_val = interns.intern_str("size_of_val");
        let s_align_of_val = interns.intern_str("align_of_val");
        let s_min_align_of_val = interns.intern_str("min_align_of_val");
        let s_unknown_intr = interns.intern_str("unknown_ptr_intrinsic");

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: ptr_layout,
            js: JsFacts::plain(t_usize),
        });
        let mut child_fields = IndexVec::new();
        child_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: t_usize,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_child,
            name: Some(s_child),
            kind: TypeKind::Adt {
                def: child_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_child,
                    fields: child_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_child)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_child,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_child,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_child, PointerForm::Slot),
        });
        let mut box_child_fields = IndexVec::new();
        box_child_fields.push(FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_child,
            offset: 0,
        });
        let mut box_layout = ptr_layout;
        box_layout.drop = DropKind::Own;
        interns.intern_type(TypeDescriptor {
            id: t_box_child,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: box_def,
                args: vec![t_child],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_child_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: box_layout,
            js: JsFacts {
                peeled: t_raw_child,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_raw_child,
                }),
                ..JsFacts::plain(t_box_child)
            },
        });
        let mut node_fields = IndexVec::new();
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_next),
            ty: t_box_child,
            offset: 0,
        });
        node_fields.push(FieldDescriptor {
            key: FieldKey::Index(1),
            ty: t_box_node,
            offset: 4,
        });
        let mut node_layout = LayoutFacts::sized(8, nz4);
        node_layout.drop = DropKind::Structural;
        interns.intern_type(TypeDescriptor {
            id: t_node,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: node_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: node_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: node_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_node)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_node,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_node,
                mutable: true,
            },
            layout: ptr_layout,
            js: ptr_js(t_raw_node, PointerForm::Slot),
        });
        let mut box_node_fields = IndexVec::new();
        box_node_fields.push(FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_node,
            offset: 0,
        });
        interns.intern_type(TypeDescriptor {
            id: t_box_node,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: box_def,
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_node_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: box_layout,
            js: JsFacts {
                peeled: t_raw_node,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_raw_node,
                }),
                ..JsFacts::plain(t_box_node)
            },
        });

        let run_case = |include_unknown_intrinsic: bool| -> BTreeSet<TypeId> {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_raw_node],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw_node = b.param(t_raw_node, OriginId(0));
            // Seed both `Box<Node>` and `Box<Child>` candidates via `BoxNew`.
            let _bn = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 21,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_new,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_box_node,
                OriginId(0),
            );
            let _bc = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 22,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_new,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_box_child,
                OriginId(0),
            );
            for intr in [s_size_of_val, s_align_of_val, s_min_align_of_val] {
                let _ = b.op(
                    e,
                    OpKind::Intrinsic {
                        name: intr,
                        types: vec![t_node],
                        args: vec![raw_node],
                        track_caller: CallerLocation::None,
                        fallback: None,
                    },
                    t_usize,
                    OriginId(0),
                );
            }
            if include_unknown_intrinsic {
                let _ = b.op(
                    e,
                    OpKind::Intrinsic {
                        name: s_unknown_intr,
                        types: vec![t_node],
                        args: vec![raw_node],
                        track_caller: CallerLocation::None,
                        fallback: None,
                    },
                    t_usize,
                    OriginId(0),
                );
            }
            b.terminate(e, RTerm::Return(None));
            let func = b.finish();
            let dummy_item = LinkItem {
                name: mires_object::item::JsName::new("drop_glue_box_node".to_owned()),
                kind: mires_object::item::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: mires_object::object::Linkage::fixed(mires_object::item::JsName::new(
                    "drop_glue_box_node".to_owned(),
                )),
                debug_path: String::new(),
                crate_name: "core".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            let mut candidates = BTreeMap::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedGlobalBoxCache::default();
            let mut out = UnboxedBoxScanOut {
                candidates: &mut candidates,
                disqualified: &mut disqualified,
                cache: &mut cache,
            };
            scan_func_for_unboxed_boxes_cached(
                &dummy_item,
                &func,
                &interns.types,
                &interns,
                None,
                &mut out,
            );
            solve_unboxed_box_types(
                &candidates,
                &super::super::TrackedSet::from_parts(false, disqualified),
                &super::super::TrackedSet::empty(),
                &BTreeSet::new(),
                &BTreeSet::new(),
            )
        };

        let ok = run_case(false);
        assert!(
            ok.contains(&t_box_node) && ok.contains(&t_box_child),
            "size_of_val + align_of_val + min_align_of_val in Box<Node> drop glue must preserve unboxing for both Box<Node> and embedded Box<Child>: got {ok:?}"
        );

        let bad = run_case(true);
        assert!(
            !bad.contains(&t_box_node) && !bad.contains(&t_box_child),
            "unknown intrinsic on *mut Node must fail closed and disqualify both Box<Node> and embedded Box<Child>: got {bad:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies TypeKind::Pattern NonNull peeling and ElaborateBoxDerefs positive chains plus fail-closed raw escapes"
    )]
    fn pattern_nonnull_peeling_and_elaborate_box_derefs_positive_and_fail_closed() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, BinaryOp, ItemId, Signature};
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, HeapAllocator, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, StructCandidate, StructMeta, TransparentField, TypeDescriptor,
        };

        let mut interns = Interns::new();
        let s_node = interns.intern_str("Node");
        let s_val = interns.intern_str("val");
        let s_zst = interns.intern_str("zst");
        let s_ptr = interns.intern_str("pointer");
        let s_nonnull = interns.intern_str("NonNull");
        let s_unique = interns.intern_str("Unique");
        let s_box = interns.intern_str("Box");
        let s_box_new = interns.intern_str("alloc$boxed$Box$new");
        let s_escape_fn = interns.intern_str("user$escape_raw_ptr");
        let s_align_of_val = interns.intern_str("align_of_val");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_u8 = TypeId(3);
        let t_usize = TypeId(4);
        let t_bool = TypeId(5);
        let t_node = TypeId(10);
        let t_const_node = TypeId(11);
        let t_mut_node = TypeId(12);
        let t_pat_const_node = TypeId(13);
        let t_nonnull_node = TypeId(14);
        let t_unique_node = TypeId(15);
        let t_box_node = TypeId(16);
        let t_ref_node = TypeId(17);
        let t_ref_box_node = TypeId(18);
        let t_ref_unique_node = TypeId(19);
        let t_const_u8 = TypeId(20);
        let t_ref_u32 = TypeId(21);
        let t_ref_unit = TypeId(22);

        let nz1 = NonZeroU64::new(1).expect("nz");
        let nz4 = NonZeroU64::new(4).expect("nz");
        let nz8 = NonZeroU64::new(8).expect("nz");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(t_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_usize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(t_bool),
        });
        let mut node_fields = IndexVec::new();
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: t_u32,
            offset: 0,
        });
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_zst),
            ty: t_unit,
            offset: 4,
        });
        interns.types.insert(TypeDescriptor {
            id: t_node,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: node_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Plain,
                ..JsFacts::plain(t_node)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_node,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_const_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_node,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_node,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_mut_node),
        });
        // `pattern_type!(*const Node is !null)` inside `NonNull<Node>` on nightly-2026-12-14.
        interns.types.insert(TypeDescriptor {
            id: t_pat_const_node,
            name: None,
            kind: TypeKind::Pattern(t_const_node),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                ..JsFacts::plain(t_pat_const_node)
            },
        });
        let mut nn_fields = IndexVec::new();
        nn_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_pat_const_node,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_node,
            name: Some(s_nonnull),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 200,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: nn_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_pat_const_node,
                }),
                ..JsFacts::plain(t_nonnull_node)
            },
        });
        let mut uniq_fields = IndexVec::new();
        uniq_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_nonnull_node,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_unique_node,
            name: Some(s_unique),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 201,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_unique,
                    fields: uniq_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_nonnull_node,
                }),
                ..JsFacts::plain(t_unique_node)
            },
        });
        let mut box_fields = IndexVec::new();
        box_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_unique_node,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_box_node,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 300,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_const_node,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_unique_node,
                }),
                ..JsFacts::plain(t_box_node)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_node,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_box_node,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_box_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_box_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_unique_node,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_unique_node,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_unique_node),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_const_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_unit,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_unit,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_ref_unit),
        });

        // 1. Direct unit checks for `TypeKind::Pattern` peeling in `NonNull`/`Unique`.
        assert_eq!(
            peel_non_box_ptr_pointee(&interns.types, t_nonnull_node),
            Some(t_node)
        );
        assert_eq!(
            peel_non_box_ptr_pointee(&interns.types, t_unique_node),
            Some(t_node)
        );
        assert_eq!(
            peel_non_box_ptr_pointee(&interns.types, t_box_node),
            None,
            "peel_non_box_ptr_pointee must never cross Box<T, Global>"
        );
        assert_eq!(
            peel_non_box_layout_wrapper(&interns.types, t_pat_const_node),
            t_const_node
        );
        assert!(is_safe_non_punning_box_transmute(
            &interns.types,
            t_unique_node,
            t_const_node
        ));
        assert!(is_safe_non_punning_box_transmute(
            &interns.types,
            t_nonnull_node,
            t_mut_node
        ));
        assert!(
            !is_safe_non_punning_box_transmute(&interns.types, t_unique_node, t_const_u8),
            "punning Unique<Node> -> *const u8 must fail closed"
        );
        assert!(
            !is_safe_non_punning_box_transmute(&interns.types, t_box_node, t_const_node),
            "Box<Node> -> *const Node must fail closed in is_safe_non_punning_box_transmute"
        );

        #[derive(Clone, Copy)]
        enum Case {
            SafeFieldTransmuteDeref,
            SafeRefBoxField0Borrow,
            FailRawEscapeCall,
            FailPtrToInt,
            FailPtrEq,
            FailPunningCast,
            FailRefTransmute,
            FailRawViewDeref,
            FailZstFieldBorrow,
            FailCrossBlockPhi,
            FailMoveAndOverwrite,
        }

        let run_case = |case: Case| -> BTreeSet<TypeId> {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 500,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_box_node, t_node],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_ref_box = b.param(t_ref_box_node, OriginId(0));
            let p_new_node = b.param(t_node, OriginId(0));
            let bx = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 301,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_new,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_box_node,
                OriginId(0),
            );
            let u = b.op(
                e,
                OpKind::Field {
                    base: bx,
                    variant: None,
                    field: 0,
                },
                t_unique_node,
                OriginId(0),
            );
            let p = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: u,
                    from: t_unique_node,
                    to: t_mut_node,
                },
                t_mut_node,
                OriginId(0),
            );
            match case {
                Case::SafeFieldTransmuteDeref => {
                    let r_val = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(p),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: t_u32,
                                },
                            ],
                            mutable: false,
                        },
                        t_ref_u32,
                        OriginId(0),
                    );
                    let _ = b.op(e, OpKind::Deref(r_val), t_u32, OriginId(0));
                    let _ = b.op(
                        e,
                        OpKind::Intrinsic {
                            name: s_align_of_val,
                            types: vec![t_node],
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            fallback: None,
                        },
                        t_usize,
                        OriginId(0),
                    );
                    b.effect(
                        e,
                        OpKind::StoreThrough {
                            ptr: p,
                            v: p_new_node,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::SafeRefBoxField0Borrow => {
                    // Also borrow `(*p_ref_box).0` via BorrowView([Deref, Field(0)]) -> Deref -> Transmute -> BorrowView([Deref]).
                    let _ = b.op(e, OpKind::Deref(p), t_node, OriginId(0));
                    let ref_u = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(p_ref_box),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: t_unique_node,
                                },
                            ],
                            mutable: false,
                        },
                        t_ref_unique_node,
                        OriginId(0),
                    );
                    let u2 = b.op(e, OpKind::Deref(ref_u), t_unique_node, OriginId(0));
                    let p2 = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: u2,
                            from: t_unique_node,
                            to: t_const_node,
                        },
                        t_const_node,
                        OriginId(0),
                    );
                    let _ = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(p2),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                        t_ref_node,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailRawEscapeCall => {
                    b.effect(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 501,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_escape_fn,
                            },
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailPtrToInt => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: p,
                            from: t_mut_node,
                            to: t_usize,
                        },
                        t_usize,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailPtrEq => {
                    let _ = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: p,
                            r: p,
                            ty: t_mut_node,
                        },
                        t_bool,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailPunningCast => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: p,
                            from: t_mut_node,
                            to: t_const_u8,
                        },
                        t_const_u8,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailRefTransmute => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: p,
                            from: t_mut_node,
                            to: t_ref_node,
                        },
                        t_ref_node,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailRawViewDeref => {
                    let _ = b.op(
                        e,
                        OpKind::RawView {
                            root: Root::Value(p),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                        t_const_node,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailZstFieldBorrow => {
                    let _ = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(p),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: t_unit,
                                },
                            ],
                            mutable: false,
                        },
                        t_ref_unit,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
                Case::FailCrossBlockPhi => {
                    let bb1 = b.block();
                    let phi = b.block_param(bb1, t_mut_node, OriginId(0));
                    b.terminate(
                        e,
                        RTerm::Goto(mires_jir_ssa::repr::BlockTarget {
                            block: bb1,
                            args: vec![p],
                        }),
                    );
                    let _ = b.op(bb1, OpKind::Deref(phi), t_node, OriginId(0));
                    b.terminate(bb1, RTerm::Return(None));
                }
                Case::FailMoveAndOverwrite => {
                    // Both escaping whole-value move (`old = *p`) AND whole overwrite (`*p = new_node`)
                    // via `ElaborateBoxDerefs` must still trigger `disqualify_moved_and_overwritten_boxes`.
                    let old = b.op(e, OpKind::Deref(p), t_node, OriginId(0));
                    b.effect(
                        e,
                        OpKind::StoreThrough {
                            ptr: p,
                            v: p_new_node,
                        },
                        OriginId(0),
                    );
                    b.effect(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 502,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_escape_fn,
                            },
                            args: vec![old],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(None));
                }
            }
            let func = b.finish();
            let dummy_item = LinkItem {
                name: mires_object::item::JsName::new("test_elaborate_box_derefs".to_owned()),
                kind: mires_object::item::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: mires_object::object::Linkage::fixed(mires_object::item::JsName::new(
                    "test_elaborate_box_derefs".to_owned(),
                )),
                debug_path: String::new(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            let mut candidates = BTreeMap::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedGlobalBoxCache::default();
            let mut out = UnboxedBoxScanOut {
                candidates: &mut candidates,
                disqualified: &mut disqualified,
                cache: &mut cache,
            };
            scan_func_for_unboxed_boxes_cached(
                &dummy_item,
                &func,
                &interns.types,
                &interns,
                None,
                &mut out,
            );
            solve_unboxed_box_types(
                &candidates,
                &super::super::TrackedSet::from_parts(false, disqualified),
                &super::super::TrackedSet::empty(),
                &BTreeSet::new(),
                &BTreeSet::new(),
            )
        };

        assert!(
            run_case(Case::SafeFieldTransmuteDeref).contains(&t_box_node),
            "safe ElaborateBoxDerefs Field(box, 0) -> Transmute(*mut Node) -> BorrowView/align_of_val/StoreThrough must preserve unboxing"
        );
        assert!(
            run_case(Case::SafeRefBoxField0Borrow).contains(&t_box_node),
            "safe ElaborateBoxDerefs BorrowView(&Box, [Deref, Field(0)]) -> Deref -> Transmute -> BorrowView([Deref]) must preserve unboxing"
        );
        for (label, case) in [
            ("raw escape call", Case::FailRawEscapeCall),
            ("ptr-to-int expose provenance", Case::FailPtrToInt),
            ("pointer equality", Case::FailPtrEq),
            ("punning ptr cast", Case::FailPunningCast),
            ("direct transmute to &Node", Case::FailRefTransmute),
            ("RawView([Deref])", Case::FailRawViewDeref),
            ("ZST field borrow through deref", Case::FailZstFieldBorrow),
            ("cross-block phi escape", Case::FailCrossBlockPhi),
            ("move-out + whole overwrite", Case::FailMoveAndOverwrite),
        ] {
            assert!(
                !run_case(case).contains(&t_box_node),
                "{label} MUST fail closed and disqualify Box<Node>"
            );
        }
    }

    #[test]
    fn solve_unboxed_box_types_with_ptr_world_isolates_unrelated_raw_alloc() {
        use crate::analysis::byte_views::ByteViewMode;
        use crate::analysis::heap::World2Mode;
        use crate::analysis::ptr_world::{
            ComponentByteView, ComponentSummary, PtrComponentId, PtrWorldKind, PtrWorldSolveConfig,
        };
        use mires_object::jir::types::TransparentField;

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let clean_ty = TypeId(2);
        let dirty_ty = TypeId(3);
        let raw_clean = TypeId(4);
        let raw_dirty = TypeId(5);
        let box_clean = TypeId(6);
        let box_dirty = TypeId(7);

        let clean_def = DefinitionId {
            crate_id: 2,
            local_hash: 10,
        };
        let dirty_def = DefinitionId {
            crate_id: 2,
            local_hash: 20,
        };
        let box_def = DefinitionId {
            crate_id: 1,
            local_hash: 99,
        };

        let nz4 = NonZeroU64::new(4).expect("non-zero");
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        for (ty, def, sname) in [
            (clean_ty, clean_def, "CleanBoxNode"),
            (dirty_ty, dirty_def, "DirtyBoxNode"),
        ] {
            let name = interns.intern_str(sname);
            let f_key = FieldKey::Name(interns.intern_str("v"));
            let mut js = JsFacts::plain(ty);
            js.is_indirect = true;
            interns.types.insert(TypeDescriptor {
                id: ty,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: f_key,
                            ty: u32_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js,
            });
        }
        for (raw_ty, box_ty, pt) in [
            (raw_clean, box_clean, clean_ty),
            (raw_dirty, box_dirty, dirty_ty),
        ] {
            let mut raw_js = JsFacts::plain(raw_ty);
            raw_js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: raw_ty,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: pt,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: raw_js,
            });
            let box_name = interns.intern_str("Box");
            let mut box_js = JsFacts::plain(raw_ty);
            box_js.shape = JsShape::Pointer(PointerForm::Slot);
            box_js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: raw_ty,
            });
            interns.types.insert(TypeDescriptor {
                id: box_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: box_def,
                    args: vec![pt],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: box_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: raw_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: box_js,
            });
        }

        let ptr_world = PtrWorldPlan {
            components: IndexVec::from(vec![
                ComponentSummary {
                    world: PtrWorldKind::MixedStraddling {
                        needs_w2_guard: false,
                        needs_blk_check: true,
                    },
                    byte_view: ComponentByteView::ProxyFreeElideScalar,
                    may_be_raw_alloc: true,
                    has_int_to_ptr: false,
                    touches_raw_bytes: true,
                    scalar_only_raw_alloc: false,
                },
                ComponentSummary::pure_world1(),
            ]),
            node_to_component: BTreeMap::new(),
            item_summaries: BTreeMap::new(),
            escaped_raw_byte_structs: BTreeSet::from([dirty_def]),
            u16_pure_world1: true,
            any_world2_linear: false,
            opaque_component: PtrComponentId(0),
            config: PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Off,
                ByteViewMode::ProxyFreeElideScalar,
                true,
                false,
            ),
        };

        let candidates = BTreeMap::from([
            (
                box_clean,
                UnboxedBoxMeta {
                    pointee_def: clean_def,
                    inner_boxes: Vec::new(),
                },
            ),
            (
                box_dirty,
                UnboxedBoxMeta {
                    pointee_def: dirty_def,
                    inner_boxes: Vec::new(),
                },
            ),
        ]);
        let solved = solve_unboxed_box_types_with_ptr_world(
            &candidates,
            &super::super::TrackedSet::empty(),
            &super::super::TrackedSet::empty(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            &ptr_world,
            &[&interns.types],
        );
        assert!(
            solved.contains(&box_clean),
            "isolated Box<CleanBoxNode> must unbox despite unrelated raw-alloc component"
        );
        assert!(
            !solved.contains(&box_dirty),
            "raw-alloc-connected Box<DirtyBoxNode> must fail closed"
        );
        let disq_slot_mut = solve_unboxed_box_types_with_ptr_world(
            &candidates,
            &super::super::TrackedSet::empty(),
            &super::super::TrackedSet::empty(),
            &BTreeSet::new(),
            &BTreeSet::from([clean_def]),
            &ptr_world,
            &[&interns.types],
        );
        assert!(
            !disq_slot_mut.contains(&box_clean),
            "slot_mutated_boxed_defs MUST fail closed and disqualify Box<CleanBoxNode>"
        );
    }
}
