//! Shared chunk-slice & scalar-array shape predicates and aggregate worklist steps.
//!
//! Used by both whole-program windowed chunk-slice / identity-free array analysis
//! ([`super::array_identity`]) and intra-function lowering checks (`lower::js::ptr::window`).

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{Op, OpKind, Proj, Root, ValueId};
use mires_object::jir::semantic::DropGlue;
use mires_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};

use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

/// Maximum nested aggregate depth tracked when chasing chunk slices/element pointers through
/// iterator wrappers (e.g. `Zip<Iter<[E; N]>, ...>`).
pub(crate) const CHUNK_MAX_AGG_DEPTH: usize = 4;

/// Whether a tracked SSA value represents a chunk slice (`&[[E; N]]`/`*const [[E; N]]`) or a
/// chunk element pointer (`*const [E; N]`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) enum ChunkTracked {
    Slice,
    Elem,
}

/// Stack of `(variant, field)` steps from innermost to outermost wrapping a tracked chunk value.
pub(crate) type ChunkFieldPath = Vec<(u32, u32)>;

/// Worklist entry tracking an aggregate value (or reference to one) carrying a chunk value at `path`.
pub(crate) type ChunkAggEntry = (ValueId, ChunkFieldPath, ChunkTracked);

/// Normalized SSA use site for chunk worklist step helpers shared across analysis and lowering.
#[derive(Clone, Copy)]
pub(crate) enum ChunkUseSite<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Escape,
}

/// Shared multi-queue worklist tracking windowed chunk slices, element pointers, wrapping
/// aggregates, aggregate references, and projected field references.
pub(crate) struct ChunkWindowWorklist {
    pub(crate) slice_seen: BTreeSet<ValueId>,
    pub(crate) elem_seen: BTreeSet<ValueId>,
    pub(crate) slice_queue: Vec<ValueId>,
    pub(crate) elem_queue: Vec<ValueId>,
    pub(crate) agg_seen: BTreeSet<ChunkAggEntry>,
    pub(crate) agg_queue: Vec<ChunkAggEntry>,
    pub(crate) agg_ref_seen: BTreeSet<ChunkAggEntry>,
    pub(crate) agg_ref_queue: Vec<ChunkAggEntry>,
    pub(crate) field_ref_seen: BTreeSet<(ValueId, ChunkTracked)>,
    pub(crate) field_ref_queue: Vec<(ValueId, ChunkTracked)>,
}

impl ChunkWindowWorklist {
    pub(crate) fn new(slice_seeds: Vec<ValueId>) -> Self {
        Self {
            slice_seen: BTreeSet::new(),
            elem_seen: BTreeSet::new(),
            slice_queue: slice_seeds,
            elem_queue: Vec::new(),
            agg_seen: BTreeSet::new(),
            agg_queue: Vec::new(),
            agg_ref_seen: BTreeSet::new(),
            agg_ref_queue: Vec::new(),
            field_ref_seen: BTreeSet::new(),
            field_ref_queue: Vec::new(),
        }
    }

    pub(crate) fn has_work(&self) -> bool {
        !self.slice_queue.is_empty()
            || !self.elem_queue.is_empty()
            || !self.agg_queue.is_empty()
            || !self.agg_ref_queue.is_empty()
            || !self.field_ref_queue.is_empty()
    }

    pub(crate) fn push_tracked(&mut self, value: ValueId, kind: ChunkTracked) {
        match kind {
            ChunkTracked::Slice => self.slice_queue.push(value),
            ChunkTracked::Elem => self.elem_queue.push(value),
        }
    }
}

/// Advances a `BorrowView`/`RawView` projection sequence on a tracked aggregate carrying a chunk
/// value at `path`, enqueuing either a projected field reference or a shallower aggregate reference.
pub(crate) fn step_chunk_agg_projs(
    projs: &[Proj],
    path: &[(u32, u32)],
    result: ValueId,
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    let mut rem = path.to_vec();
    let mut cur_variant: Option<u32> = None;
    for proj in projs {
        match proj {
            Proj::Downcast { variant: dv } => {
                cur_variant = Some(*dv);
            }
            Proj::Field { field, .. } => {
                let Some(&(exp_var, exp_field)) = rem.last() else {
                    return false;
                };
                let var_ok = cur_variant.is_none_or(|dv| dv == exp_var);
                cur_variant = None;
                if var_ok && *field == exp_field {
                    rem.pop();
                } else {
                    return true;
                }
            }
            _ => return false,
        }
    }
    if rem.is_empty() {
        wl.field_ref_queue.push((result, kind));
    } else {
        wl.agg_ref_queue.push((result, rem, kind));
    }
    true
}

/// Steps one SSA use of a projected reference to a chunk field inside an aggregate.
pub(crate) fn step_chunk_field_ref_use(
    site: ChunkUseSite<'_>,
    fref: ValueId,
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    match site {
        ChunkUseSite::EdgeArg(param) => {
            wl.field_ref_queue.push((param, kind));
            true
        }
        ChunkUseSite::Escape => false,
        ChunkUseSite::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if *v == fref && matches!(path.as_slice(), [Proj::Deref]) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::Deref(v) if *v == fref => {
                let Some(r) = op.result else { return false };
                wl.push_tracked(r, kind);
                true
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

/// Steps one SSA use of a reference to a wrapping aggregate carrying a chunk field at `path`.
pub(crate) fn step_chunk_agg_ref_use(
    site: ChunkUseSite<'_>,
    aref: ValueId,
    path: &[(u32, u32)],
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    match site {
        ChunkUseSite::EdgeArg(param) => {
            wl.agg_ref_queue.push((param, path.to_vec(), kind));
            true
        }
        ChunkUseSite::Escape => false,
        ChunkUseSite::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.agg_ref_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::Deref(v) if *v == aref => {
                let Some(r) = op.result else { return false };
                wl.agg_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: projs,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: projs,
                ..
            } if *v == aref && matches!(projs.first(), Some(Proj::Deref)) => {
                let Some(r) = op.result else { return false };
                step_chunk_agg_projs(&projs[1..], path, r, kind, wl)
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

/// Handles the common aggregate-value SSA ops shared by analysis and lowering chunk walkers.
///
/// Returns `Some(ok)` when `op` is handled directly, or `None` when the caller should inspect
/// context-specific ops (such as `CellStore` or authenticated `Zip::new` calls) before failing
/// closed.
pub(crate) fn step_chunk_agg_common_op(
    op: &Op,
    agg_val: ValueId,
    path: &[(u32, u32)],
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> Option<bool> {
    let Some(&(exp_variant, exp_field)) = path.last() else {
        return Some(false);
    };
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) => {
            let Some(r) = op.result else {
                return Some(false);
            };
            wl.agg_queue.push((r, path.to_vec(), kind));
            Some(true)
        }
        OpKind::BorrowView {
            root: Root::Value(v),
            path: projs,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(v),
            path: projs,
            ..
        } if *v == agg_val => {
            let Some(r) = op.result else {
                return Some(false);
            };
            Some(step_chunk_agg_projs(projs, path, r, kind, wl))
        }
        OpKind::Aggregate {
            variant, fields, ..
        } if path.len() < CHUNK_MAX_AGG_DEPTH => {
            let Some(r) = op.result else {
                return Some(false);
            };
            for (idx, &fld) in fields.iter().enumerate() {
                if fld == agg_val {
                    let mut next = path.to_vec();
                    next.push((*variant, idx as u32));
                    wl.agg_queue.push((r, next, kind));
                }
            }
            Some(true)
        }
        OpKind::Field {
            base,
            variant,
            field,
        } if *base == agg_val => {
            if variant.is_none_or(|v| v == exp_variant) && *field == exp_field {
                let Some(r) = op.result else {
                    return Some(false);
                };
                if path.len() == 1 {
                    wl.push_tracked(r, kind);
                } else {
                    let mut rest = path.to_vec();
                    rest.pop();
                    wl.agg_queue.push((r, rest, kind));
                }
            }
            Some(true)
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } if *base == agg_val
            && *v != agg_val
            && variant.is_none_or(|dv| dv == exp_variant)
            && *field != exp_field =>
        {
            Some(true)
        }
        OpKind::Discriminant(_)
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => Some(true),
        _ => None,
    }
}

/// True iff `ty` (after peeling transparent wrappers) is a pure scalar, ZST, or nested flat
/// array/`PodFlat` of pure scalars that carries no pointer identity.
pub(crate) fn is_pure_value_ty(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ty: TypeId,
) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    if let Some((element, _)) = PodFlatPlan::flat_array_shape(table, pod_flat, peeled) {
        return is_pure_value_ty(table, pod_flat, element);
    }
    matches!(
        value::kind(table, peeled),
        Some(TypeKind::Integer { .. } | TypeKind::Float { .. } | TypeKind::Bool | TypeKind::Char)
    )
}

/// Returns the peeled scalar element `TypeId` when `ty` points to a pure scalar, slice of pure
/// scalars, or flat array/`PodFlat` of pure scalars.
pub(crate) fn ptr_elem_family(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let pointee = value::pointee_of(table, peeled)?;
    let p = table.peeled(pointee);
    if let Some((element, _)) = PodFlatPlan::flat_array_shape(table, pod_flat, p) {
        let e = table.peeled(element);
        return is_pure_value_ty(table, pod_flat, e).then_some(e);
    }
    match value::kind(table, p) {
        Some(TypeKind::Slice(element)) => {
            let e = table.peeled(*element);
            is_pure_value_ty(table, pod_flat, e).then_some(e)
        }
        _ => is_pure_value_ty(table, pod_flat, p).then_some(p),
    }
}

/// True iff pointer/reference types `from` and `to` share the same pure-scalar element family.
pub(crate) fn same_scalar_ptr_family(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    matches!(
        (
            ptr_elem_family(table, pod_flat, from),
            ptr_elem_family(table, pod_flat, to),
        ),
        (Some(a), Some(b)) if a == b
    )
}

/// True iff `pointee` is a slice `[T]` whose peeled element type equals `target_arr` (handling
/// transparent newtype wrappers such as `Array<u8, N>` around `[u8; N]`).
pub(crate) fn is_same_chunk_slice(table: &TypeTable, pointee: TypeId, target_arr: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(pointee)),
        Some(TypeKind::Slice(el)) if table.peeled(*el) == target_arr
    )
}

/// True iff `path` on a `*const/mut [E; N]` (or `*const/mut PodFlat`) window slot `p` is
/// `[Deref, (transparent | PodFlat non-ZST Field)*, Index(idx) | ConstantIndex]` on a flat
/// array-shaped type (or ends at a `PodFlat` field), which `place.rs` lowers through `$w`-aware
/// `unwindow_element` / `FlatSub`.
pub(crate) fn is_chunk_elem_deref_index_path(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    ptr_ty: TypeId,
    p: ValueId,
    path: &[Proj],
) -> bool {
    let Some((Proj::Deref, rest)) = path.split_first() else {
        return false;
    };
    let Some(mut cur_ty) = value::pointee_of(table, table.peeled(ptr_ty)) else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let mut saw_pod_flat = false;
    for (i, proj) in rest.iter().enumerate() {
        let is_last = i + 1 == rest.len();
        match proj {
            Proj::Field { field, ty } => {
                if table.is_zst(*ty) {
                    return false;
                }
                if table
                    .field(cur_ty, None, mires_object::jir::types::FieldIdx(*field))
                    .is_some_and(|f| f.key == FieldKey::Transparent)
                {
                    cur_ty = *ty;
                } else if pod_flat.is_some_and(|pf| pf.get(table, cur_ty).is_some()) {
                    saw_pod_flat = true;
                    cur_ty = *ty;
                } else {
                    return false;
                }
            }
            Proj::Index(idx) if is_last && *idx != p => {
                return PodFlatPlan::flat_array_shape(table, pod_flat, cur_ty).is_some();
            }
            Proj::ConstantIndex { .. } if is_last => {
                return PodFlatPlan::flat_array_shape(table, pod_flat, cur_ty).is_some();
            }
            _ => return false,
        }
    }
    saw_pod_flat
}
