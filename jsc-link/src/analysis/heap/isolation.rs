//! Tier-A allocator isolation and inter-procedural pointer-provenance verification.
//!
//! Proves whether non-`Rc`/`Arc` raw allocations (`__rust_alloc` / `__rust_dealloc` /
//! `__rust_realloc`) and byte-to-non-scalar pointer retypes (`unscale` / `unscale_uninit` /
//! `unscale_1_ind` / `retype`) are strictly isolated from Tier-A typed-heap buffers.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DefinitionId, DropGlue, StandardOperation,
};
use rcgjs_object::jir::types::{AdtKind, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::{reachable_blocks, ByteViewPlan};
use crate::analysis::dataflow::SsaFlowGraph;
use crate::analysis::graph::Lattice;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::{visit_const_fn_names, StdCrateIndex};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;

use super::boxes::target_is_dynamic;
use super::{
    is_raw_alloc_shim_name, item_std_op, peel_ptr_pointee, walk_place_fields, ReachOutcome,
};

type AdtField = (DefinitionId, u32);

const MAX_TRACKED_FIELDS: usize = 8;

/// Finite set of tracked pointer provenance sources (`KnownProv::default()` is canonical bottom).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct KnownProv {
    raw_alloc: bool,
    const_or_dangling: bool,
    scaled: bool,
    fields: BTreeSet<AdtField>,
    params: u64,
}

impl KnownProv {
    #[inline]
    fn is_empty(&self) -> bool {
        !self.raw_alloc
            && !self.const_or_dangling
            && !self.scaled
            && self.fields.is_empty()
            && self.params == 0
    }
}

/// Canonical abstract pointer provenance for verifying Tier-A isolation of raw allocations and
/// byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`).
///
/// Bottom is uniquely represented by `PtrProv::Finite(KnownProv::default())`, making an empty
/// `Known` duplicating a separate `Bot` variant unrepresentable.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PtrProv {
    Finite(KnownProv),
    Top,
}

impl PtrProv {
    fn raw_alloc() -> Self {
        Self::Finite(KnownProv {
            raw_alloc: true,
            ..KnownProv::default()
        })
    }

    fn const_or_dangling() -> Self {
        Self::Finite(KnownProv {
            const_or_dangling: true,
            ..KnownProv::default()
        })
    }

    fn scaled() -> Self {
        Self::Finite(KnownProv {
            scaled: true,
            ..KnownProv::default()
        })
    }

    fn field(af: AdtField) -> Self {
        let mut fields = BTreeSet::new();
        fields.insert(af);
        Self::Finite(KnownProv {
            fields,
            ..KnownProv::default()
        })
    }

    fn param(idx: usize) -> Self {
        if idx < 64 {
            Self::Finite(KnownProv {
                params: 1u64 << idx,
                ..KnownProv::default()
            })
        } else {
            Self::Top
        }
    }

    fn is_non_empty_finite(&self) -> bool {
        matches!(self, Self::Finite(known) if !known.is_empty())
    }

    fn is_pure_const(&self) -> bool {
        matches!(
            self,
            Self::Finite(KnownProv {
                raw_alloc: false,
                const_or_dangling: true,
                scaled: false,
                fields,
                params: 0,
            }) if fields.is_empty()
        )
    }

    fn substitute_params(&self, args: &[ValueId], caller_prov: &[PtrProv]) -> Self {
        match self {
            Self::Top => Self::Top,
            Self::Finite(known) => {
                let mut out = Self::Finite(KnownProv {
                    raw_alloc: known.raw_alloc,
                    const_or_dangling: known.const_or_dangling,
                    scaled: known.scaled,
                    fields: known.fields.clone(),
                    params: 0,
                });
                let mut mask = known.params;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if let Some(&arg) = args.get(idx) {
                        out.join(&caller_prov[arg.0 as usize]);
                    } else {
                        out.join(&Self::Top);
                    }
                }
                out
            }
        }
    }
}

impl Lattice for PtrProv {
    fn bottom() -> Self {
        Self::Finite(KnownProv::default())
    }

    fn join(&mut self, other: &Self) -> bool {
        match (&mut *self, other) {
            (Self::Top, _) => false,
            (_, Self::Top) => {
                *self = Self::Top;
                true
            }
            (Self::Finite(dst), Self::Finite(src)) => {
                if src.is_empty() {
                    return false;
                }
                let mut changed = false;
                if src.raw_alloc && !dst.raw_alloc {
                    dst.raw_alloc = true;
                    changed = true;
                }
                if src.const_or_dangling && !dst.const_or_dangling {
                    dst.const_or_dangling = true;
                    changed = true;
                }
                if src.scaled && !dst.scaled {
                    dst.scaled = true;
                    changed = true;
                }
                if (dst.params | src.params) != dst.params {
                    dst.params |= src.params;
                    changed = true;
                }
                for af in &src.fields {
                    if dst.fields.insert(*af) {
                        changed = true;
                    }
                }
                if dst.fields.len() > MAX_TRACKED_FIELDS {
                    *self = Self::Top;
                    return true;
                }
                changed
            }
        }
    }
}

pub(super) struct TierAIsolation {
    pub(super) non_rc_raw_alloc_reachable: bool,
    pub(super) byte_buf_retyped_on_tier_a: bool,
    pub(super) debug_reason: Option<String>,
}

pub(super) fn scan_func_for_conversion_hooks_and_addr_taken(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    native_vec_from_raw_parts: &mut bool,
    native_str_into_bytes: &mut bool,
    native_str_from_vec: &mut bool,
    addr_taken: &mut BTreeSet<JsName>,
) {
    for b_id in reachable_blocks(func, &interns.types) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    let std_op = match semantic {
                        CallSemantic::Standard(std_op) => Some(*std_op),
                        _ => match callee {
                            RCallee::Direct { link_name, .. } => {
                                item_std_op(interns.str(*link_name).and_then(|s| table.get(s)))
                            }
                            _ => None,
                        },
                    };
                    match std_op {
                        Some(StandardOperation::NativeVecFromRawParts) => {
                            *native_vec_from_raw_parts = true;
                        }
                        Some(StandardOperation::NativeStrIntoBytes) => {
                            *native_str_into_bytes = true;
                        }
                        Some(StandardOperation::NativeStrFromVec) => {
                            *native_str_from_vec = true;
                        }
                        _ => {}
                    }
                }
                OpKind::Const(tree) => {
                    visit_const_fn_names(tree, interns, &mut |s| {
                        if let Some((key, _)) = table.get_key_value(s) {
                            addr_taken.insert(key.clone());
                        }
                    });
                }
                _ => {}
            }
        }
    }
}

fn is_raw_alloc_producer_shim(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_realloc")
}

fn is_raw_dealloc_or_realloc_shim(name: &str) -> bool {
    name.contains("__rust_dealloc") || name.contains("__rust_realloc")
}

/// Mirrors `lower/js/ptr.rs::scalar_view_kind`: types where `*const/mut u8 -> *const/mut To`
/// lowers to `__rt.unscale_scalar`, which works natively on unregistered Tier-A buffers.
fn is_scalar_view_ty(table: &TypeTable, ty: TypeId) -> bool {
    match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Integer { width, .. }) if *width != IntWidth::W8 => true,
        Some(TypeKind::Float(FloatWidth::F32 | FloatWidth::F64) | TypeKind::Char) => true,
        _ => false,
    }
}

/// Conservative check whether `ty` consists solely of 1-byte integer fields/elements (so a cast
/// to `*const/mut u8` might lower to `pod_byte_view` without setting `$s` rather than `scale`).
fn ty_is_all_byte_fields(table: &TypeTable, ty: TypeId) -> bool {
    fn go(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
        if depth > 8 {
            return true;
        }
        let peeled = table.peeled(ty);
        if table.is_zst(peeled) {
            return true;
        }
        match value::kind(table, peeled) {
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }) => true,
            Some(TypeKind::Array { element, .. }) => go(table, *element, depth + 1),
            Some(TypeKind::Tuple(elems)) => elems.iter().all(|e| go(table, *e, depth + 1)),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => fields.iter().all(|f| go(table, f.ty, depth + 1)),
            _ => false,
        }
    }
    go(table, ty, 0)
}

/// Whether a pointer cast `from -> to` emits a Tier-A-incompatible byte-to-non-scalar retype
/// (`__rt.unscale`, `__rt.unscale_uninit`, `__rt.unscale_1_ind`, or `__rt.retype`) that expects
/// either a `_blocks`-registered heap block or a `scale`d pointer (`p.$s !== undefined`).
fn is_tier_a_byte_retype_cast(table: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if !matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
    ) {
        return false;
    }
    let (Some(from_pointee), Some(to_pointee)) = (
        value::pointee_of(table, from).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, from))
                .flatten()
        }),
        value::pointee_of(table, to).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, to))
                .flatten()
        }),
    ) else {
        return false;
    };
    let from_peeled = table.peeled(from_pointee);
    let from_elem = match value::kind(table, from_peeled) {
        Some(TypeKind::Slice(el)) => table.peeled(*el),
        _ => from_peeled,
    };
    if value::size_of(table, from_elem) != Some(1) || table.is_indirect(from_elem) {
        return false;
    }
    let to_peeled = table.peeled(to_pointee);
    if from_elem == to_peeled
        || table.is_zst(to_peeled)
        || value::is_str(table, to_peeled)
        || table.unsized_tail(to_peeled).is_some()
    {
        return false;
    }
    let target_pt = match value::kind(table, to_peeled) {
        Some(TypeKind::Array { element, .. }) => *element,
        _ => to_pointee,
    };
    let target_peeled = table.peeled(target_pt);
    if from_elem == target_peeled || table.is_zst(target_peeled) {
        return false;
    }
    let Some(target_size) = value::size_of(table, target_peeled) else {
        return false;
    };
    if target_size == 1 {
        if table.is_indirect(target_peeled) {
            // `*mut u8 -> *mut ByteStruct` (`unscale_1_ind`).
            return true;
        }
        // `*mut u8 -> *mut i8` uses `byte_sign`; `*mut u8 -> *mut bool` uses `retype`.
        let both_byte_int = matches!(
            (
                value::kind(table, from_elem),
                value::kind(table, target_peeled)
            ),
            (
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }),
            )
        );
        return !both_byte_int;
    }
    // `target_size > 1`: `unscale_scalar` works natively on Tier-A buffers unless `from_pointee`
    // crosses a transparent union (`MaybeUninit<u8>` -> `unscale_uninit`).
    table.crosses_transparent_union(from_pointee) || !is_scalar_view_ty(table, target_pt)
}

/// Whether `from -> to` casts a multi-byte non-all-byte pointer to a 1-byte pointer via
/// `__rt.scale` / `__rt.scale_scalar` (producing `p.$s !== undefined`, which `__rt.unscale`
/// reverses without consulting `_blocks`).
fn is_wide_to_byte_scale_cast(table: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if !matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
        return false;
    }
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let from_peeled = table.peeled(from_pt);
    let to_peeled = table.peeled(to_pt);
    value::size_of(table, to_peeled) == Some(1)
        && !table.is_indirect(to_peeled)
        && value::size_of(table, from_peeled).is_some_and(|s| s > 1)
        && !matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Array { .. })
        )
        && !ty_is_all_byte_fields(table, from_peeled)
}

/// Returns `(def, is_single_non_zst_field_wrapper)` if `peeled(ty)` is a struct.
fn struct_def_and_single_field(table: &TypeTable, ty: TypeId) -> Option<(DefinitionId, bool)> {
    let peeled = table.peeled(ty);
    let TypeKind::Adt {
        def,
        kind: AdtKind::Struct { fields, .. },
        ..
    } = value::kind(table, peeled)?
    else {
        return None;
    };
    let non_zst_count = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
    Some((*def, non_zst_count == 1))
}

/// Resolves the struct `(adt_def, field_idx)` read by dereferencing a `BorrowView`/`RawView`,
/// stepping past trailing single-non-ZST-field wrapper fields (e.g. `NonNull::pointer`).
fn view_adt_field_origin(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<AdtField> {
    let mut cur = func.root_ty(*root)?;
    let mut origin: Option<AdtField> = None;
    let mut downcast = false;
    for proj in path {
        match proj {
            Proj::Deref => {
                origin = None;
                downcast = false;
                cur = value::pointee_of(table, table.peeled(cur))?;
            }
            Proj::Downcast { .. } => {
                origin = None;
                downcast = true;
            }
            Proj::Field { field, ty } => {
                if !downcast {
                    if let Some((def, is_single_wrapper)) = struct_def_and_single_field(table, cur)
                    {
                        if !(origin.is_some() && is_single_wrapper) {
                            origin = Some((def, *field));
                        }
                    } else {
                        origin = None;
                    }
                }
                downcast = false;
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                origin = None;
                downcast = false;
                cur = match value::kind(table, table.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => {
                origin = None;
                downcast = false;
            }
        }
    }
    origin
}

/// Whether `path` from `root` projects through any struct field in `targets`.
fn place_crosses_any_adt_field(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    targets: &BTreeSet<AdtField>,
) -> Option<AdtField> {
    let mut hit = None;
    walk_place_fields(func, table, root, path, |cur, field| {
        if let Some((def, _)) = struct_def_and_single_field(table, cur) {
            if targets.contains(&(def, field)) {
                hit = Some((def, field));
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    });
    hit
}

fn ty_contains_adt_by_value(table: &TypeTable, ty: TypeId, target: DefinitionId) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ByValue,
        &mut |cur| {
            if !found {
                if let Some(TypeKind::Adt { def, .. }) = value::kind(table, table.peeled(cur)) {
                    if *def == target {
                        found = true;
                    }
                }
            }
        },
    );
    found
}

fn ty_mentions_adt(table: &TypeTable, ty: TypeId, target: DefinitionId) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if !found {
                if let Some(TypeKind::Adt { def, .. }) = value::kind(table, table.peeled(cur)) {
                    if *def == target {
                        found = true;
                    }
                }
            }
        },
    );
    found
}

fn is_mut_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

fn is_intercepted_tier_a_call(
    semantic: &CallSemantic,
    callee: &RCallee,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
) -> bool {
    if let CallSemantic::Standard(op) = semantic {
        if policy.is_dead_hook_item(*op) {
            return true;
        }
    }
    if let RCallee::Direct { link_name, .. } = callee {
        if let Some(target_item) = interns.str(*link_name).and_then(|s| link_table.get(s)) {
            if item_std_op(Some(target_item)).is_some_and(|op| policy.is_dead_hook_item(op)) {
                return true;
            }
        }
    }
    false
}

/// Precomputed per-function RPO block order and direct (`path.is_empty()`) alias / field-view
/// tables for intra-procedural [`PtrProv`] fixed-point evaluation.
///
/// Unlike [`SsaFlowGraph`], `cell_alias` and `val_alias` strictly track empty-path views so
/// `Deref` / `StoreThrough` on field or deref projections cannot confuse a projected slot with
/// its enclosing cell or base value.
struct FnProvInfo {
    rpo_blocks: Vec<RBlockId>,
    cell_alias: Vec<Option<CellId>>,
    val_alias: Vec<Option<ValueId>>,
    view_field: Vec<Option<AdtField>>,
}

impl FnProvInfo {
    fn build(func: &Func, table: &TypeTable) -> Self {
        let reached = reachable_blocks(func, table);
        let rpo_blocks = SsaFlowGraph::build(func, &reached)
            .reached_blocks()
            .to_vec();
        let n_vals = func.values.len();
        let mut cell_alias: Vec<Option<CellId>> = vec![None; n_vals];
        let mut val_alias: Vec<Option<ValueId>> = vec![None; n_vals];
        let mut view_field: Vec<Option<AdtField>> = vec![None; n_vals];

        for &b_id in &rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if let OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } =
                    &op.kind
                {
                    if path.is_empty() {
                        match root {
                            Root::Cell(c) => cell_alias[res.0 as usize] = Some(*c),
                            Root::Value(v) => val_alias[res.0 as usize] = Some(*v),
                        }
                    } else {
                        view_field[res.0 as usize] = view_adt_field_origin(func, table, root, path);
                    }
                }
            }
        }

        // Close empty-path aliases through `Copy`/`Move` to exact convergence so stores through
        // copied local-cell borrows are always reflected in `cell_prov`/`val_prov`.
        loop {
            let mut changed = false;
            for &b_id in &rpo_blocks {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                        let r = res.0 as usize;
                        let vi = v.0 as usize;
                        if cell_alias[r].is_none() && cell_alias[vi].is_some() {
                            cell_alias[r] = cell_alias[vi];
                            changed = true;
                        }
                        if val_alias[r].is_none() && val_alias[vi].is_some() {
                            val_alias[r] = val_alias[vi];
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            rpo_blocks,
            cell_alias,
            val_alias,
            view_field,
        }
    }
}

/// Intra-function pointer-provenance least-fixpoint solver over RPO reachable blocks of `func`,
/// iterated to exact convergence over the finite-height [`PtrProv`] [`Lattice`].
#[allow(
    clippy::too_many_lines,
    reason = "single intra-function provenance transfer loop over all JIR OpKind variants"
)]
fn compute_func_ptr_prov(
    func: &Func,
    interns: &Interns,
    info: &FnProvInfo,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
    func_ret_prov: &BTreeMap<JsName, PtrProv>,
) -> (Vec<PtrProv>, PtrProv) {
    let table = &interns.types;
    let reached = &info.rpo_blocks;
    let cell_alias = &info.cell_alias;
    let val_alias = &info.val_alias;
    let view_field = &info.view_field;
    let mut val_prov = vec![PtrProv::bottom(); func.values.len()];
    let mut cell_prov = vec![PtrProv::bottom(); func.cells.len()];

    for (idx, param) in func.params().iter().enumerate() {
        val_prov[param.0 as usize] = PtrProv::param(idx);
    }

    loop {
        let mut changed = false;
        for &b_id in reached {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let p = val_prov[v.0 as usize].clone();
                        if cell_prov[cell.0 as usize].join(&p) {
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(c) = cell_alias[ptr.0 as usize] {
                            let p = val_prov[v.0 as usize].clone();
                            if cell_prov[c.0 as usize].join(&p) {
                                changed = true;
                            }
                        }
                        if let Some(base) = val_alias[ptr.0 as usize] {
                            let p = val_prov[v.0 as usize].clone();
                            if val_prov[base.0 as usize].join(&p) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if let Some(base_ty) = func.ty(*base) {
                            let is_wrapper = struct_def_and_single_field(table, base_ty)
                                .is_none_or(|(_, single)| single);
                            if is_wrapper {
                                let p = val_prov[v.0 as usize].clone();
                                if val_prov[base.0 as usize].join(&p) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let next = match &op.kind {
                    OpKind::Const(_) => PtrProv::const_or_dangling(),
                    OpKind::Copy(v) | OpKind::Move(v) => val_prov[v.0 as usize].clone(),
                    OpKind::CellLoad(c) => cell_prov[c.0 as usize].clone(),
                    OpKind::Deref(ptr) => {
                        if let Some(af) = view_field[ptr.0 as usize] {
                            PtrProv::field(af)
                        } else if let Some(c) = cell_alias[ptr.0 as usize] {
                            cell_prov[c.0 as usize].clone()
                        } else if let Some(v) = val_alias[ptr.0 as usize] {
                            val_prov[v.0 as usize].clone()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Field { base, field, .. } => {
                        if let Some(base_ty) = func.ty(*base) {
                            if let Some((def, is_single_wrapper)) =
                                struct_def_and_single_field(table, base_ty)
                            {
                                if is_single_wrapper {
                                    if val_prov[base.0 as usize].is_non_empty_finite() {
                                        val_prov[base.0 as usize].clone()
                                    } else {
                                        PtrProv::field((def, *field))
                                    }
                                } else {
                                    PtrProv::field((def, *field))
                                }
                            } else {
                                val_prov[base.0 as usize].clone()
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        let base_prov = match root {
                            Root::Cell(c) => &cell_prov[c.0 as usize],
                            Root::Value(v) => &val_prov[v.0 as usize],
                        };
                        if path.first() == Some(&Proj::Deref)
                            && !path[1..].iter().any(|p| matches!(p, Proj::Deref))
                        {
                            let no_field_proj = !path[1..]
                                .iter()
                                .any(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }));
                            if no_field_proj || base_prov.is_pure_const() {
                                base_prov.clone()
                            } else {
                                PtrProv::Top
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::SliceView { ptr, .. } => val_prov[ptr.0 as usize].clone(),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => val_prov[l.0 as usize].clone(),
                    OpKind::Binary { l, r, .. } => {
                        if val_prov[l.0 as usize].is_pure_const()
                            && val_prov[r.0 as usize].is_pure_const()
                        {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Unary { v, .. } => {
                        if val_prov[v.0 as usize].is_pure_const() {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        let non_zst: Vec<ValueId> = fields
                            .iter()
                            .copied()
                            .filter(|f| func.ty(*f).is_none_or(|t| !table.is_zst(t)))
                            .collect();
                        if non_zst.is_empty() {
                            PtrProv::const_or_dangling()
                        } else {
                            let mut acc = PtrProv::bottom();
                            for f in non_zst {
                                acc.join(&val_prov[f.0 as usize]);
                            }
                            acc
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        if is_wide_to_byte_scale_cast(table, *kind, *from, *to) {
                            PtrProv::scaled()
                        } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
                            val_prov[v.0 as usize].clone()
                        } else if *kind == CastKind::Transmute {
                            if peel_ptr_pointee(table, *from).is_some()
                                && peel_ptr_pointee(table, *to).is_some()
                            {
                                val_prov[v.0 as usize].clone()
                            } else if val_prov[v.0 as usize].is_pure_const() {
                                PtrProv::const_or_dangling()
                            } else {
                                PtrProv::Top
                            }
                        } else if matches!(
                            kind,
                            CastKind::PointerWithExposedProvenance
                                | CastKind::IntToInt
                                | CastKind::PointerExposeProvenance
                        ) && val_prov[v.0 as usize].is_pure_const()
                        {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                        Some("offset" | "arith_offset" | "ptr_mask") => args
                            .first()
                            .map_or(PtrProv::Top, |a| val_prov[a.0 as usize].clone()),
                        Some("read_via_copy" | "volatile_load") => args
                            .first()
                            .and_then(|a| view_field[a.0 as usize])
                            .map_or(PtrProv::Top, PtrProv::field),
                        _ => PtrProv::Top,
                    },
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if is_intercepted_tier_a_call(semantic, callee, interns, link_table, policy)
                        {
                            PtrProv::Top
                        } else {
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(s) = interns.str(*link_name) {
                                        if is_raw_alloc_producer_shim(s) {
                                            PtrProv::raw_alloc()
                                        } else if let Some(ret) = func_ret_prov.get(s) {
                                            ret.substitute_params(args, &val_prov)
                                        } else {
                                            PtrProv::Top
                                        }
                                    } else {
                                        PtrProv::Top
                                    }
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    if interns.str(*symbol).is_some_and(is_raw_alloc_producer_shim)
                                    {
                                        PtrProv::raw_alloc()
                                    } else {
                                        PtrProv::Top
                                    }
                                }
                                _ => PtrProv::Top,
                            }
                        }
                    }
                    _ => PtrProv::Top,
                };
                if val_prov[r].join(&next) {
                    changed = true;
                }
            }
            for (target, edge_args) in block.term.edges() {
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args) {
                    let p = val_prov[arg.0 as usize].clone();
                    if val_prov[param.0 as usize].join(&p) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut ret_prov = PtrProv::bottom();
    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        if let RTerm::Return(ret) = &block.term {
            match ret {
                Some(v) => {
                    ret_prov.join(&val_prov[v.0 as usize]);
                }
                None => {
                    ret_prov.join(&PtrProv::const_or_dangling());
                }
            }
        }
    }
    (val_prov, ret_prov)
}

fn callee_is_raw_dealloc_or_realloc(callee: &RCallee, interns: &Interns) -> bool {
    match callee {
        RCallee::Direct { link_name, .. } => interns
            .str(*link_name)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        RCallee::Foreign { symbol, .. } => interns
            .str(*symbol)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        _ => false,
    }
}

/// Checks whether a value's provenance satisfies a sink constraint (`allow_scaled = false` for
/// `__rust_dealloc`/`__rust_realloc`/field-writes; `allow_scaled = true` for `unscale` byte
/// retypes). Records any required ADT fields and parameter demand bits; returns `Err(reason)` if
/// the provenance fails closed.
fn check_prov_at_sink(
    prov: &PtrProv,
    allow_scaled: bool,
    caller_external: bool,
    required_fields: &mut BTreeSet<AdtField>,
    param_mask_out: &mut u64,
    context: &str,
) -> Result<(), String> {
    match prov {
        PtrProv::Top => Err(format!("{context}: Top provenance")),
        PtrProv::Finite(known) => {
            if known.scaled && !allow_scaled {
                return Err(format!("{context}: scaled non-raw pointer"));
            }
            if known.params != 0 && caller_external {
                return Err(format!("{context}: param on external/addr-taken fn"));
            }
            required_fields.extend(known.fields.iter().copied());
            *param_mask_out |= known.params;
            Ok(())
        }
    }
}

/// Whether a pointer cast `from_pt -> to_pt` is a layout-preserving structural coercion
/// (array/slice element decay/unsize, `dyn Trait` unsizing, or offset-0 struct prefix) that
/// cannot forge or alias an isolated raw-alloc ADT `def`.
fn is_structural_same_element_cast(
    table: &TypeTable,
    from_pt: TypeId,
    to_pt: TypeId,
    to_ty: TypeId,
    def: DefinitionId,
) -> bool {
    let f = table.peeled(from_pt);
    let t = table.peeled(to_pt);
    if f == t || target_is_dynamic(table, to_ty) {
        return true;
    }
    match (value::kind(table, f), value::kind(table, t)) {
        (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2)))
            if table.peeled(*e1) == table.peeled(*e2) =>
        {
            return true
        }
        (Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)), _)
            if table.peeled(*element) == t =>
        {
            return true;
        }
        (_, Some(TypeKind::Array { element, .. })) if table.peeled(*element) == f => {
            return true;
        }
        _ => {}
    }
    // Offset-0 struct prefix (`InternalNode { data: LeafNode, .. } <-> LeafNode`).
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, f)
    {
        if fields
            .iter()
            .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == t)
        {
            return true;
        }
    }
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, t)
    {
        let has_offset0 = fields
            .iter()
            .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == f);
        if has_offset0
            && fields
                .iter()
                .filter(|fld| !(fld.offset == 0 && table.peeled(fld.ty) == f))
                .all(|fld| !ty_contains_adt_by_value(table, fld.ty, def))
        {
            return true;
        }
    }
    false
}

/// Whether `start` (the result of casting `*mut T -> *mut u8` / `*mut ()`) is NEVER written
/// through, dereferenced, or escaped — only forwarded to intercepted `TypedDealloc*` /
/// `TypedRealloc` hooks (e.g. `Box::<Node>::drop`) or pure null/equality checks.
fn cast_result_only_non_mutating_dealloc(
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
    start: ValueId,
) -> bool {
    let table = &interns.types;
    let mut tracked: BTreeSet<ValueId> = BTreeSet::new();
    let mut queue: VecDeque<ValueId> = VecDeque::new();
    tracked.insert(start);
    queue.push_back(start);

    let mut tracked_cells: BTreeSet<CellId> = BTreeSet::new();

    while let Some(cur) = queue.pop_front() {
        for &b_id in reached {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            // Follow SSA block-parameter edges (`Goto`/`Switch`/`Invoke` normal/unwind args);
            // reject `Return`/`Throw` escapes or `Switch` scrutinee uses.
            let mut escapes_term = false;
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if *v == cur => {
                    escapes_term = true;
                }
                RTerm::Switch { scrut, .. } if *scrut == cur => {
                    escapes_term = true;
                }
                _ => {
                    for (target, edge_args) in block.term.edges() {
                        if let Some(tblock) = func.blocks.get(target) {
                            for (param, arg) in tblock.params.iter().zip(edge_args) {
                                if *arg == cur && tracked.insert(*param) {
                                    queue.push_back(*param);
                                }
                            }
                        }
                    }
                }
            }
            if escapes_term {
                return false;
            }
            for op in block.all_ops() {
                if !op.kind.uses().contains(&cur) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::CellStore { cell, v } if *v == cur => {
                        if tracked_cells.insert(*cell) {
                            for &cb_id in reached {
                                if let Some(cblock) = func.blocks.get(cb_id) {
                                    for cop in cblock.all_ops() {
                                        if let OpKind::CellLoad(c) = &cop.kind {
                                            if *c == *cell {
                                                if let Some(res) = cop.result {
                                                    if tracked.insert(res) {
                                                        queue.push_back(res);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        true
                    }
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Aggregate { ty, .. }
                        if struct_def_and_single_field(table, *ty)
                            .is_some_and(|(_, single)| single) =>
                    {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        to,
                        ..
                    } if peel_ptr_pointee(table, *from) == peel_ptr_pointee(table, *to) => {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    OpKind::Binary {
                        op:
                            BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp,
                        ..
                    } => true,
                    OpKind::Intrinsic { name, .. }
                        if matches!(interns.str(*name), Some("ptr_guaranteed_cmp")) =>
                    {
                        true
                    }
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        let std_op = match semantic {
                            CallSemantic::Standard(op) => Some(*op),
                            _ => match callee {
                                RCallee::Direct { link_name, .. } => item_std_op(
                                    interns.str(*link_name).and_then(|s| link_table.get(s)),
                                ),
                                _ => None,
                            },
                        };
                        policy.typed_heap
                            && matches!(
                                std_op,
                                Some(
                                    StandardOperation::TypedDealloc
                                        | StandardOperation::TypedDeallocRaw
                                )
                            )
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}

/// Audits whether every write and integrity constraint on `required_fields` holds across ALL
/// reachable non-hook JIR functions. Returns `Ok(())` only when every runtime value ever stored
/// into every `(adt_def, field_idx)` in `required_fields` (transitively closed over field-to-field
/// copies) originates exclusively from raw `__rust_alloc*` or compile-time `Const`/static/dangling
/// pointers, with zero escaping mutable/raw views, transmutes, or type-punning casts.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "whole-program write/alias/cast integrity audit for isolated raw-alloc ADT fields"
)]
fn audit_isolated_raw_fields<F: std::borrow::Borrow<Func>>(
    initial_fields: &BTreeSet<AdtField>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    val_prov_map: &BTreeMap<JsName, Vec<PtrProv>>,
    is_external: &impl Fn(&JsName) -> bool,
) -> Result<(), String> {
    let mut required = initial_fields.clone();
    let mut param_writes: BTreeMap<JsName, u64> = BTreeMap::new();
    let std_crate_ids = StdCrateIndex::discover(table).core_and_alloc;

    loop {
        let prev_req_len = required.len();
        let prev_pw = param_writes.clone();
        let required_defs: BTreeSet<DefinitionId> = required.iter().map(|(d, _)| *d).collect();

        // 1. No external/root/exported function may accept a parameter mentioning an isolated ADT.
        for name in prov_info_map.keys() {
            let Some(item) = table.get(name) else {
                continue;
            };
            if !(item.linkage.is_root() || item.linkage.is_exported()) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
                continue;
            };
            let func: &Func = func.borrow();
            for &p in func.params() {
                if let Some(ty) = func.ty(p) {
                    for &def in &required_defs {
                        if ty_mentions_adt(&interns.types, ty, def) {
                            return Err(format!("exported `{name}` takes isolated ADT param"));
                        }
                    }
                }
            }
        }

        // 2. Scan every reachable JIR function for writes, field views, transmutes, casts, and
        //    foreign/runtime boundaries touching `required`.
        for (name, prov_info) in prov_info_map {
            let reached = &prov_info.rpo_blocks;
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let types = &interns.types;
            let val_prov = &val_prov_map[name];
            let caller_ext = is_external(name);

            // Track mutable/raw views crossing any required field so we can verify every use.
            let mut field_views: Vec<Option<AdtField>> = vec![None; func.values.len()];
            let mut any_field_views = false;

            for &b_id in reached {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Aggregate { ty, fields, .. } => {
                            if let Some((def, _)) = struct_def_and_single_field(types, *ty) {
                                if required_defs.contains(&def) {
                                    for (f_idx, f_val) in fields.iter().enumerate() {
                                        let af = (def, f_idx as u32);
                                        if required.contains(&af) {
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[f_val.0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: Aggregate field {f_idx}"),
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::SetField { base, field, v, .. } => {
                            if let Some(base_ty) = func.ty(*base) {
                                if let Some((def, _)) = struct_def_and_single_field(types, base_ty)
                                {
                                    if required.contains(&(def, *field)) {
                                        let mask = param_writes.entry(name.clone()).or_insert(0);
                                        check_prov_at_sink(
                                            &val_prov[v.0 as usize],
                                            false,
                                            caller_ext,
                                            &mut required,
                                            mask,
                                            &format!("{name}: SetField {field}"),
                                        )?;
                                    }
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root,
                            path,
                            mutable: true,
                        }
                        | OpKind::RawView { root, path, .. } => {
                            if let Some(af) =
                                place_crosses_any_adt_field(func, types, root, path, &required)
                            {
                                if let Some(res) = op.result {
                                    field_views[res.0 as usize] = Some(af);
                                    any_field_views = true;
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v,
                            from,
                            to,
                            ..
                        } => {
                            if types.peeled(*from) != types.peeled(*to) {
                                let pt_from = peel_ptr_pointee(types, *from);
                                let pt_to = peel_ptr_pointee(types, *to);
                                for &def in &required_defs {
                                    let by_value = ty_contains_adt_by_value(types, *to, def);
                                    let ptr_pun = pt_to.is_some_and(|pt_t| {
                                        ty_contains_adt_by_value(types, pt_t, def)
                                            && match pt_from {
                                                Some(pt_f) => !is_structural_same_element_cast(
                                                    types, pt_f, pt_t, *to, def,
                                                ),
                                                None => !val_prov[v.0 as usize].is_pure_const(),
                                            }
                                    });
                                    if by_value || ptr_pun {
                                        let fnm = types
                                            .get(types.peeled(*from))
                                            .and_then(|d| d.name)
                                            .and_then(|id| interns.str(id))
                                            .unwrap_or("?");
                                        let tnm = types
                                            .get(types.peeled(*to))
                                            .and_then(|d| d.name)
                                            .and_then(|id| interns.str(id))
                                            .unwrap_or("?");
                                        return Err(format!(
                                            "{name}: transmute into isolated ADT ({fnm} -> {tnm})"
                                        ));
                                    }
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            from,
                            to,
                            ..
                        } => {
                            if let (Some(from_pt), Some(to_pt)) = (
                                value::pointee_of(types, *from),
                                value::pointee_of(types, *to),
                            ) {
                                if types.peeled(from_pt) != types.peeled(to_pt) {
                                    for &def in &required_defs {
                                        if is_structural_same_element_cast(
                                            types, from_pt, to_pt, *to, def,
                                        ) {
                                            continue;
                                        }
                                        let to_hits = ty_contains_adt_by_value(types, to_pt, def);
                                        let is_core_same_type_swap =
                                            table.get(name).is_some_and(|item| {
                                                let is_std_def = item.crate_name == "core"
                                                    || item.jir.body().is_some_and(|b| {
                                                        std_crate_ids
                                                            .contains(&b.item().definition.crate_id)
                                                    });
                                                is_std_def
                                                    && (item.debug_path.starts_with(
                                                        "core::ptr::swap_nonoverlapping",
                                                    ) || name.as_str().starts_with(
                                                        "core$ptr$swap_nonoverlapping",
                                                    ))
                                            }) && value::size_of(types, types.peeled(to_pt))
                                                == Some(1)
                                                && !types.is_indirect(types.peeled(to_pt));
                                        let from_mut_hits = !to_hits
                                            && !is_core_same_type_swap
                                            && ty_contains_adt_by_value(types, from_pt, def)
                                            && is_mut_ptr_or_ref(types, *from)
                                            && !op.result.is_some_and(|res| {
                                                cast_result_only_non_mutating_dealloc(
                                                    func, reached, interns, table, policy, res,
                                                )
                                            });
                                        if to_hits || from_mut_hits {
                                            let fnm = types
                                                .get(types.peeled(from_pt))
                                                .and_then(|d| d.name)
                                                .and_then(|id| interns.str(id))
                                                .unwrap_or("?");
                                            let tnm = types
                                                .get(types.peeled(to_pt))
                                                .and_then(|d| d.name)
                                                .and_then(|id| interns.str(id))
                                                .unwrap_or("?");
                                            return Err(format!(
                                                "{name}: ptr cast aliasing isolated ADT ({fnm} -> {tnm})"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Intrinsic {
                            name: iname,
                            types: itypes,
                            args,
                            ..
                        } => match interns.str(*iname) {
                            Some("transmute" | "transmute_unchecked") => {
                                if let [from, to] = itypes.as_slice() {
                                    if types.peeled(*from) != types.peeled(*to) {
                                        let pt_from = peel_ptr_pointee(types, *from);
                                        let pt_to = peel_ptr_pointee(types, *to);
                                        let arg_is_const = args.first().is_some_and(|a| {
                                            val_prov[a.0 as usize].is_pure_const()
                                        });
                                        for &def in &required_defs {
                                            let by_value =
                                                ty_contains_adt_by_value(types, *to, def);
                                            let ptr_pun = pt_to.is_some_and(|pt_t| {
                                                ty_contains_adt_by_value(types, pt_t, def)
                                                    && match pt_from {
                                                        Some(pt_f) => {
                                                            !is_structural_same_element_cast(
                                                                types, pt_f, pt_t, *to, def,
                                                            )
                                                        }
                                                        None => !arg_is_const,
                                                    }
                                            });
                                            if by_value || ptr_pun {
                                                return Err(format!(
                                                    "{name}: intrinsic transmute into isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                } else {
                                    for &t in itypes {
                                        for &def in &required_defs {
                                            if ty_contains_adt_by_value(types, t, def) {
                                                return Err(format!(
                                                    "{name}: opaque transmute on isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            Some("write_bytes" | "volatile_store") => {
                                if let Some(dst_pt) = args
                                    .first()
                                    .and_then(|a| func.ty(*a))
                                    .and_then(|t| value::pointee_of(types, t))
                                {
                                    for &def in &required_defs {
                                        if ty_contains_adt_by_value(types, dst_pt, def) {
                                            return Err(format!(
                                                "{name}: write_bytes/volatile_store on isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        },
                        OpKind::Call { callee, args, .. } => {
                            // Propagate caller args for helpers whose parameter writes an isolated field.
                            if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    if let Some(&pmask) = prev_pw.get(cname) {
                                        let mut m = pmask;
                                        while m != 0 {
                                            let idx = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            let Some(&arg) = args.get(idx) else {
                                                return Err(format!(
                                                    "{name}: missing arg {idx} for `{cname}`"
                                                ));
                                            };
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[arg.0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: arg {idx} -> `{cname}`"),
                                            )?;
                                        }
                                    }
                                }
                            }
                            // Foreign / runtime calls (other than raw alloc shims) must not touch
                            // isolated ADTs.
                            let is_opaque_extern = match callee {
                                RCallee::Foreign { symbol, .. } => {
                                    !interns.str(*symbol).is_some_and(is_raw_alloc_shim_name)
                                }
                                RCallee::Runtime { .. } => true,
                                _ => false,
                            };
                            if is_opaque_extern {
                                for &a in args {
                                    if let Some(ty) = func.ty(a) {
                                        for &def in &required_defs {
                                            if ty_mentions_adt(types, ty, def) {
                                                return Err(format!(
                                                    "{name}: extern/runtime arg mentions isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                    for &def in &required_defs {
                                        if ty_mentions_adt(types, res_ty, def) {
                                            return Err(format!(
                                                "{name}: extern/runtime result mentions isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            if any_field_views {
                for &b_id in reached {
                    let Some(block) = func.blocks.get(b_id) else {
                        continue;
                    };
                    for u in block.term.uses() {
                        if field_views[u.0 as usize].is_some() {
                            return Err(format!(
                                "{name}: mutable/raw view of isolated field escapes term"
                            ));
                        }
                    }
                    for op in block.all_ops() {
                        for u in op.kind.uses() {
                            if field_views[u.0 as usize].is_none() {
                                continue;
                            }
                            match &op.kind {
                                OpKind::Deref(ptr) if *ptr == u => {}
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                } => {}
                                OpKind::StoreThrough { ptr, v } if *ptr == u && *v != u => {
                                    let mask = param_writes.entry(name.clone()).or_insert(0);
                                    check_prov_at_sink(
                                        &val_prov[v.0 as usize],
                                        false,
                                        caller_ext,
                                        &mut required,
                                        mask,
                                        &format!("{name}: StoreThrough isolated field"),
                                    )?;
                                }
                                _ => {
                                    return Err(format!(
                                        "{name}: mutable/raw view of isolated field escapes"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        if required.len() == prev_req_len && param_writes == prev_pw {
            return Ok(());
        }
    }
}

/// Verifies whether Tier-A (`typed_heap_enabled` / `native_vec_enabled`) is sound in the presence
/// of non-RC raw allocations or byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` /
/// `unscale_1_ind` / `retype`).
///
/// 100% fail-closed: any non-isolated raw dealloc/realloc or unverified byte retype disables Tier A.
#[allow(
    clippy::too_many_lines,
    reason = "cohesive inter-procedural Tier-A isolation verifier"
)]
pub(super) fn verify_tier_a_isolation<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    policy: InterceptedOpPolicy,
    reach: &ReachOutcome,
) -> TierAIsolation {
    let mut eff_non_rc_raw_alloc = false;
    let mut byte_buf_retyped = reach.has_fallback_byte_retype;
    let mut debug_reason: Option<String> = None;

    // Hard fail-closed preconditions for isolating non-RC raw allocations.
    if reach.raw_alloc_reach.non_rc() {
        if !byte_views.raw_byte_derefs() {
            // Keep `needs_byte_slice_ref` / `try_inline_read_array` conservatively guarded when
            // any non-RC raw allocation exists without `raw_byte_derefs = true`.
            eff_non_rc_raw_alloc = true;
            debug_reason = Some("non_rc_raw_alloc_without_raw_byte_derefs".to_owned());
        } else if reach.has_fallback_fn || reach.has_non_rc_fallback_raw_alloc {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some("fallback_fn_with_non_rc_raw_alloc".to_owned());
        } else if reach.native_vec_from_raw_parts_reachable {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some("vec_from_raw_parts_with_non_rc_raw_alloc".to_owned());
        }
    }

    if eff_non_rc_raw_alloc {
        return TierAIsolation {
            non_rc_raw_alloc_reachable: true,
            byte_buf_retyped_on_tier_a: byte_buf_retyped,
            debug_reason,
        };
    }

    // Pre-scan reachable non-RC JIR items for any Tier-A-incompatible byte retype casts.
    // Fast path: if zero non-RC raw allocs AND zero byte-retype casts exist, Tier A is immediately
    // sound with zero provenance work.
    let mut has_any_byte_retype_cast = false;
    for name in &reach.reachable_non_rc_jir {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        for b_id in reachable_blocks(func, &interns.types) {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                if let OpKind::Cast { kind, from, to, .. } = &op.kind {
                    if is_tier_a_byte_retype_cast(&interns.types, *kind, *from, *to) {
                        has_any_byte_retype_cast = true;
                        break;
                    }
                }
            }
            if has_any_byte_retype_cast {
                break;
            }
        }
        if has_any_byte_retype_cast {
            break;
        }
    }

    if !reach.raw_alloc_reach.non_rc() && !has_any_byte_retype_cast {
        return TierAIsolation {
            non_rc_raw_alloc_reachable: false,
            byte_buf_retyped_on_tier_a: byte_buf_retyped,
            debug_reason: byte_buf_retyped.then(|| "fallback_fn_byte_retype".to_owned()),
        };
    }

    // Precompute RPO block lists and empty-path alias tables once for all reachable JIR functions.
    let mut prov_info_map: BTreeMap<JsName, FnProvInfo> = BTreeMap::new();
    for name in &reach.reachable_jir {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        prov_info_map.insert(name.clone(), FnProvInfo::build(func, &interns.types));
    }

    // Inter-procedural return-provenance least-fixpoint across reachable JIR functions.
    let mut func_ret_prov: BTreeMap<JsName, PtrProv> = BTreeMap::new();
    let mut val_prov_map: BTreeMap<JsName, Vec<PtrProv>> = BTreeMap::new();
    loop {
        let mut changed = false;
        for (name, prov_info) in &prov_info_map {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let (vprov, rprov) =
                compute_func_ptr_prov(func, interns, prov_info, table, policy, &func_ret_prov);
            val_prov_map.insert(name.clone(), vprov);
            let entry = func_ret_prov
                .entry(name.clone())
                .or_insert_with(PtrProv::bottom);
            if entry.join(&rprov) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let is_external = |name: &JsName| -> bool {
        reach.has_fallback_fn
            || reach.addr_taken_items.contains(name)
            || opts.link.roots.iter().any(|r| r == name.as_str())
            || table
                .get(name)
                .is_some_and(|item| item.linkage.is_root() || item.linkage.is_exported())
    };

    // Collect direct dealloc/realloc and byte-retype sink demands.
    let mut dealloc_fields: BTreeSet<AdtField> = BTreeSet::new();
    let mut retype_fields: BTreeSet<AdtField> = BTreeSet::new();
    let mut param_reaches_dealloc: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut param_reaches_retype: BTreeMap<JsName, u64> = BTreeMap::new();

    for name in &reach.reachable_non_rc_jir {
        let (Some(prov_info), Some(val_prov)) = (prov_info_map.get(name), val_prov_map.get(name))
        else {
            continue;
        };
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        let caller_ext = is_external(name);
        for &b_id in &prov_info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } if reach.raw_alloc_reach.non_rc()
                        && !eff_non_rc_raw_alloc
                        && !is_intercepted_tier_a_call(
                            semantic, callee, interns, table, policy,
                        )
                        && callee_is_raw_dealloc_or_realloc(callee, interns) =>
                    {
                        if let Some(&ptr_arg) = args.first() {
                            let mask = param_reaches_dealloc.entry(name.clone()).or_insert(0);
                            if let Err(err) = check_prov_at_sink(
                                &val_prov[ptr_arg.0 as usize],
                                false,
                                caller_ext,
                                &mut dealloc_fields,
                                mask,
                                &format!("{name}: dealloc/realloc"),
                            ) {
                                eff_non_rc_raw_alloc = true;
                                debug_reason = Some(err);
                            }
                        } else {
                            eff_non_rc_raw_alloc = true;
                            debug_reason = Some(format!("{name}: dealloc/realloc missing ptr arg"));
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } if !byte_buf_retyped
                        && is_tier_a_byte_retype_cast(&interns.types, *kind, *from, *to) =>
                    {
                        let mask = param_reaches_retype.entry(name.clone()).or_insert(0);
                        if let Err(err) = check_prov_at_sink(
                            &val_prov[v.0 as usize],
                            true,
                            caller_ext,
                            &mut retype_fields,
                            mask,
                            &format!("{name}: byte retype cast"),
                        ) {
                            byte_buf_retyped = true;
                            if debug_reason.is_none() {
                                debug_reason = Some(err);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Propagate parameter sink demands backward to direct callers to exact convergence.
    loop {
        let mut changed = false;
        let snapshot_dealloc = param_reaches_dealloc.clone();
        let snapshot_retype = param_reaches_retype.clone();
        for name in &reach.reachable_non_rc_jir {
            let (Some(prov_info), Some(val_prov)) =
                (prov_info_map.get(name), val_prov_map.get(name))
            else {
                continue;
            };
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let caller_ext = is_external(name);
            for &b_id in &prov_info.rpo_blocks {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    let RCallee::Direct { link_name, .. } = callee else {
                        continue;
                    };
                    if is_intercepted_tier_a_call(semantic, callee, interns, table, policy) {
                        continue;
                    }
                    let Some(cname) = interns.str(*link_name) else {
                        continue;
                    };
                    if !eff_non_rc_raw_alloc {
                        if let Some(&dmask) = snapshot_dealloc.get(cname) {
                            let mut m = dmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    eff_non_rc_raw_alloc = true;
                                    debug_reason =
                                        Some(format!("{name}: missing dealloc arg {idx}"));
                                    break;
                                };
                                let prev_fields = dealloc_fields.len();
                                let entry = param_reaches_dealloc.entry(name.clone()).or_insert(0);
                                let prev_mask = *entry;
                                if let Err(err) = check_prov_at_sink(
                                    &val_prov[arg.0 as usize],
                                    false,
                                    caller_ext,
                                    &mut dealloc_fields,
                                    entry,
                                    &format!("{name}: caller dealloc arg {idx} -> `{cname}`"),
                                ) {
                                    eff_non_rc_raw_alloc = true;
                                    debug_reason = Some(err);
                                    break;
                                }
                                if *entry != prev_mask || dealloc_fields.len() != prev_fields {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if !byte_buf_retyped {
                        if let Some(&rmask) = snapshot_retype.get(cname) {
                            let mut m = rmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    byte_buf_retyped = true;
                                    if debug_reason.is_none() {
                                        debug_reason =
                                            Some(format!("{name}: missing retype arg {idx}"));
                                    }
                                    break;
                                };
                                let prev_fields = retype_fields.len();
                                let entry = param_reaches_retype.entry(name.clone()).or_insert(0);
                                let prev_mask = *entry;
                                if let Err(err) = check_prov_at_sink(
                                    &val_prov[arg.0 as usize],
                                    true,
                                    caller_ext,
                                    &mut retype_fields,
                                    entry,
                                    &format!("{name}: caller retype arg {idx} -> `{cname}`"),
                                ) {
                                    byte_buf_retyped = true;
                                    if debug_reason.is_none() {
                                        debug_reason = Some(err);
                                    }
                                    break;
                                }
                                if *entry != prev_mask || retype_fields.len() != prev_fields {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Whole-program write/alias/cast audit for required ADT fields.
    if !eff_non_rc_raw_alloc && !dealloc_fields.is_empty() {
        if let Err(err) = audit_isolated_raw_fields(
            &dealloc_fields,
            table,
            funcs,
            policy,
            &prov_info_map,
            &val_prov_map,
            &is_external,
        ) {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some(format!("dealloc field audit failed: {err}"));
        }
    }
    if !byte_buf_retyped && !retype_fields.is_empty() {
        if let Err(err) = audit_isolated_raw_fields(
            &retype_fields,
            table,
            funcs,
            policy,
            &prov_info_map,
            &val_prov_map,
            &is_external,
        ) {
            byte_buf_retyped = true;
            if debug_reason.is_none() {
                debug_reason = Some(format!("retype field audit failed: {err}"));
            }
        }
    }

    TierAIsolation {
        non_rc_raw_alloc_reachable: eff_non_rc_raw_alloc,
        byte_buf_retyped_on_tier_a: byte_buf_retyped,
        debug_reason,
    }
}
