//! Whole-program immutable-field and per-function `Vec`-resize effect analysis.
//!
//! Computed over a closed monolithic program's live JIR-R functions before SSA optimization.
//! Produces two sound, fail-closed facts consumed by `opt/gvn`, `opt/licm`, and `opt/range`:
//!
//! 1. **Immutable struct/tuple/closure fields** split into two tiers:
//!    - [`FieldEffects::slot_immutable_fields`]: fields `(peeled_struct_ty, field_idx)` whose own
//!      storage slot is never overwritten after initial construction anywhere in the live program
//!      (so borrowing `&s.f` / `&mut s.f` for an indirect sub-object always yields the exact same
//!      JS object reference across calls and merges, even when `s.f`'s own internal fields mutate).
//!    - [`FieldEffects::value_immutable_fields`]: the subset of `slot_immutable_fields` whose
//!      field type also has no transitively reachable mutable by-value fields (so by-value loads
//!      `Deref(&s.f)` / `Field(s, f)` always observe the exact same value across calls and merges).
//! 2. **Per-function `Vec`-resize & external-call summaries** ([`FieldEffects::fn_effects`]):
//!    computed via iterative Tarjan SCC bottom-up propagation over normal-returning CFG paths
//!    (excluding unreachable/diverging panic blocks that can never reach `RTerm::Return`, while
//!    conservatively following all `Invoke::unwind` edges so locally caught unwinds are included).

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    CellId, Func, NativeMapAction, NativeRcAction, NativeRcOp, NativeRcPointeeShape,
    NativeVecAction, NativeVecOp, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, SoaVecAction,
    SoaVecOp, ValueId,
};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::item::ItemKind;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    Body, CallSemantic, CastKind, DefinitionId, DropGlue, HostPayload, Signature,
    StandardOperation, TypeId, VtableBody, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldIdx, IntWidth, StructCandidate, TypeKind, TypeTable, VariantIdx,
};

use crate::analysis::effects::classify_pure_js_string_op;
use crate::analysis::heap::{is_global_vec_ty, is_unsafe_cell_descriptor};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::plan::native_types::NativeBody;
use crate::ptr_key::TypeTableKey;

/// Upper bound on distinct `Vec<T, Global>` types tracked per function before widening to
/// [`VecResizeEffect::Unknown`].
const MAX_KNOWN_RESIZED_VECS: usize = 64;

/// Which `Vec<T, Global>` types (by peeled `Vec` [`TypeId`]) a function or any transitive callee
/// may resize on a normal-returning path.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum VecResizeEffect {
    /// Only `Vec<T, Global>` instances whose peeled `Vec` `TypeId` is in this set may be resized.
    /// An empty set means no `Vec` of any type is resized on any normal-returning path.
    Known(BTreeSet<TypeId>),
    /// Unknown or unbounded set of `Vec` types may be resized (fail-closed top).
    #[default]
    Unknown,
}

impl VecResizeEffect {
    /// Bottom of the lattice: resizes no `Vec` types.
    #[must_use]
    pub fn empty() -> Self {
        Self::Known(BTreeSet::new())
    }

    /// Inserts one resized `Vec` `TypeId`, widening to [`Self::Unknown`] past the cap.
    pub fn insert(&mut self, vec_ty: TypeId) {
        if let Self::Known(set) = self {
            set.insert(vec_ty);
            if set.len() > MAX_KNOWN_RESIZED_VECS {
                *self = Self::Unknown;
            }
        }
    }

    /// Joins `other` into `self` (lattice least upper bound).
    pub fn join_with(&mut self, other: &Self) {
        let widen = match (&mut *self, other) {
            (Self::Unknown, _) => false,
            (_, Self::Unknown) => true,
            (Self::Known(lhs), Self::Known(rhs)) => {
                for &ty in rhs {
                    lhs.insert(ty);
                    if lhs.len() > MAX_KNOWN_RESIZED_VECS {
                        return *self = Self::Unknown;
                    }
                }
                false
            }
        };
        if widen {
            *self = Self::Unknown;
        }
    }

    /// Returns `true` iff this effect definitely cannot resize `vec_ty`.
    #[must_use]
    pub fn is_disjoint_from(&self, vec_ty: TypeId) -> bool {
        match self {
            Self::Known(set) => !set.contains(&vec_ty),
            Self::Unknown => false,
        }
    }
}

/// Per-function whole-program summary over normal-returning execution paths.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FnEffectSummary {
    /// `Vec<T, Global>` peeled `TypeId`s that this function or any transitive callee may resize.
    pub vec_resize: VecResizeEffect,
    /// `true` if this function or any transitive callee may invoke external/JS host code, FFI,
    /// or an unanalyzed/unclosed callee on a normal-returning path.
    pub may_call_external: bool,
}

impl Default for FnEffectSummary {
    fn default() -> Self {
        Self {
            vec_resize: VecResizeEffect::Unknown,
            may_call_external: true,
        }
    }
}

impl FnEffectSummary {
    /// Bottom summary: resizes no `Vec`s and calls no external code.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            vec_resize: VecResizeEffect::empty(),
            may_call_external: false,
        }
    }

    /// Joins `other` into `self`.
    pub fn join_with(&mut self, other: &Self) {
        self.vec_resize.join_with(&other.vec_resize);
        self.may_call_external |= other.may_call_external;
    }
}

/// Unpacked return classification of a concrete vtable method, evaluated in its own `TypeTable`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VirtualRetTy {
    Zst,
    Concrete(TypeId),
    Opaque,
}

/// Unpacked non-receiver parameter and return signature of a concrete vtable method,
/// matching the `"rust-call"` spread convention used by `RCallee::Virtual` call sites.
#[derive(Clone, Debug, Eq, PartialEq)]
struct VirtualMethodSig {
    param_count: usize,
    /// `None` for an opaque/missing parameter type (conservatively matches any caller arg).
    arg_tys: Vec<Option<TypeId>>,
    ret_ty: VirtualRetTy,
}

/// One resolved vtable method target's unpacked signature and normal-return effect summary.
#[derive(Clone, Debug)]
struct VirtualMethodEffect {
    sig: Option<VirtualMethodSig>,
    summary: FnEffectSummary,
}

/// Whole-program immutable-field and per-function `Vec`-resize effect summaries.
///
/// Computed over closed monolithic and whole-program ThinLTO (`MissMode::WholeProgramB1`)
/// compilations; open-world and incremental ThinLTO builds omit this analysis
/// (`Option<&FieldEffects> == None`) and fail closed.
#[derive(Clone, Debug)]
pub struct FieldEffects {
    /// Non-union struct/tuple/closure fields `(peeled_container_ty, field_idx)` whose own storage
    /// slot is never overwritten after initial construction anywhere in the live program.
    pub slot_immutable_fields: BTreeSet<(TypeId, u32)>,
    /// Subset of `slot_immutable_fields` whose field value also has no transitively reachable
    /// mutable by-value subfields.
    pub value_immutable_fields: BTreeSet<(TypeId, u32)>,
    /// Per-function normal-return effect summaries keyed by item link name.
    pub fn_effects: BTreeMap<JsName, FnEffectSummary>,
    /// Signature-tagged normal-return summaries for resolved live vtable methods, keyed by
    /// `(principal_trait_def, absolute_slot)`.
    virtual_methods: BTreeMap<(DefinitionId, u32), Vec<VirtualMethodEffect>>,
    /// `(principal_trait_def, absolute_slot)` pairs where at least one live vtable had an
    /// unanalyzed target at `slot` (fail closed at virtual call sites for that slot).
    incomplete_virtual_slots: BTreeSet<(DefinitionId, u32)>,
    /// Joined normal-return effect summary across all live vtable `drop_in_place` targets
    /// (`FnEffectSummary::default()` if any live vtable drop target was unanalyzed).
    dynamic_drop_summary: FnEffectSummary,
    /// Whole-program map from each non-ZST by-value sub-type of any `StructCandidate::Vec` header
    /// (e.g. `Vec<T, A>`, `RawVec<T, A>`, `RawVecInner<T, A>`, `Cap`, `Unique<T>`, `NonNull<T>`)
    /// to the joined [`VecResizeEffect`] of all `Vec` types containing it.
    vec_header_owners: BTreeMap<TypeId, VecResizeEffect>,
    /// Link names of benign synthesized allocator shims (`AllocShimBody::Empty`, plus default
    /// `AllocShimBody::Runtime` hooks excluding `alloc_error` when `!has_custom_allocator`).
    benign_alloc_syms: BTreeSet<JsName>,
    /// `true` iff every live function body was inspected (closed world for `immutable_fields`).
    pub closed_world: bool,
    /// `true` iff a custom global allocator was detected (fail closed on allocating std ops).
    pub has_custom_allocator: bool,
}

impl Default for FieldEffects {
    fn default() -> Self {
        Self {
            slot_immutable_fields: BTreeSet::new(),
            value_immutable_fields: BTreeSet::new(),
            fn_effects: BTreeMap::new(),
            virtual_methods: BTreeMap::new(),
            incomplete_virtual_slots: BTreeSet::new(),
            dynamic_drop_summary: FnEffectSummary::default(),
            vec_header_owners: BTreeMap::new(),
            benign_alloc_syms: BTreeSet::new(),
            closed_world: false,
            has_custom_allocator: true,
        }
    }
}

impl FieldEffects {
    /// Returns `true` iff `(container_ty, field)`'s own storage slot is never overwritten after
    /// construction in the closed program (sound for `BorrowView` address/object-identity reuse).
    #[must_use]
    pub fn is_slot_immutable(&self, table: &TypeTable, container_ty: TypeId, field: u32) -> bool {
        self.closed_world
            && self
                .slot_immutable_fields
                .contains(&(table.peeled(container_ty), field))
    }

    /// Returns `true` iff `(container_ty, field)`'s stored value (including all nested by-value
    /// subfields) is never mutated after construction in the closed program (sound for `Deref` /
    /// `Field` value reuse across calls and loops).
    #[must_use]
    pub fn is_value_immutable(&self, table: &TypeTable, container_ty: TypeId, field: u32) -> bool {
        self.closed_world
            && self
                .value_immutable_fields
                .contains(&(table.peeled(container_ty), field))
    }

    /// Looks up the normal-return summary for a direct callee link name.
    #[must_use]
    pub fn callee_summary(&self, interns: &Interns, link_name: StrId) -> Option<&FnEffectSummary> {
        let name = interns.str(link_name)?;
        self.fn_effects.get(name)
    }

    /// Returns `true` iff calling `link_name` on a normal-returning path definitely does NOT call
    /// external/unclosed code and definitely does NOT resize `vec_ty`.
    #[cfg(test)]
    #[must_use]
    pub fn is_callee_vec_resize_free(
        &self,
        interns: &Interns,
        link_name: StrId,
        table: &TypeTable,
        vec_ty: TypeId,
    ) -> bool {
        let Some(summary) = self.callee_summary(interns, link_name) else {
            return false;
        };
        !summary.may_call_external && summary.vec_resize.is_disjoint_from(table.peeled(vec_ty))
    }

    /// Summarizes the `Vec`-resize and external-call effect of a single `op` in `func`, consulting
    /// `self.fn_effects` for direct callees and failing closed on unknown/indirect/virtual/host
    /// operations.
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive per-op effect summary over calls, drops, intrinsics, NativeMap, NativeRc, and NativeVec"
    )]
    #[must_use]
    pub fn op_effect_summary(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        op: &Op,
    ) -> FnEffectSummary {
        let mut summary = FnEffectSummary::empty();
        match &op.kind {
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                // Defense 1: any call passing a mutable borrow / raw pointer projecting strictly
                // into a `Vec` header field (`&mut vec.len`, `&mut vec.buf`, or a guard aggregate
                // containing one) may resize that `Vec` right at this call site even if the
                // callee only sees `&mut usize`.
                record_call_arg_vec_field_borrows(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    args,
                    &mut summary.vec_resize,
                );
                match semantic {
                    CallSemantic::Host(_) => {
                        if !interns.is_some_and(|i| {
                            is_no_memo_host_marker(semantic, i)
                                || classify_pure_js_string_op(
                                    func, table, i, semantic, args, op.result,
                                )
                                .is_some()
                        }) {
                            return FnEffectSummary::default();
                        }
                        return summary;
                    }
                    CallSemantic::RawParts | CallSemantic::Ordinary => {}
                    CallSemantic::GlobalAllocator => {
                        if self.has_custom_allocator {
                            return FnEffectSummary::default();
                        }
                        return summary;
                    }
                    CallSemantic::Standard(std_op) => {
                        if classify_std_op_for_fn_effects(
                            func,
                            table,
                            interns,
                            &self.vec_header_owners,
                            *std_op,
                            args,
                            self.has_custom_allocator,
                            &mut summary,
                        ) {
                            return summary;
                        }
                    }
                }
                match callee {
                    RCallee::Nop => summary,
                    RCallee::Direct { link_name, .. } => {
                        if let Some(cs) = interns.and_then(|i| self.callee_summary(i, *link_name)) {
                            summary.join_with(cs);
                            summary
                        } else if interns
                            .and_then(|i| i.str(*link_name))
                            .is_some_and(|s| self.benign_alloc_syms.contains(s))
                        {
                            summary
                        } else {
                            FnEffectSummary::default()
                        }
                    }
                    RCallee::Runtime { member, sysroot } => {
                        if *sysroot
                            && interns
                                .and_then(|i| i.str(*member))
                                .is_some_and(is_pure_runtime_helper)
                        {
                            summary
                        } else {
                            FnEffectSummary::default()
                        }
                    }
                    RCallee::Virtual { slot, receiver } => {
                        let Some(principal) =
                            table
                                .get(table.peeled(*receiver))
                                .and_then(|d| match &d.kind {
                                    TypeKind::Dynamic {
                                        principal: Some(tr),
                                        ..
                                    } => Some(tr.def),
                                    _ => None,
                                })
                        else {
                            return FnEffectSummary::default();
                        };
                        if self.incomplete_virtual_slots.contains(&(principal, *slot)) {
                            return FnEffectSummary::default();
                        }
                        if let Some(methods) = self.virtual_methods.get(&(principal, *slot)) {
                            for method in methods {
                                if virtual_call_sig_matches(
                                    func,
                                    table,
                                    args,
                                    op.result,
                                    method.sig.as_ref(),
                                ) {
                                    summary.join_with(&method.summary);
                                }
                            }
                        }
                        summary
                    }
                    RCallee::Foreign { symbol, .. } => {
                        if interns
                            .and_then(|i| i.str(*symbol))
                            .is_some_and(|s| self.benign_alloc_syms.contains(s))
                        {
                            summary
                        } else {
                            FnEffectSummary::default()
                        }
                    }
                    RCallee::Indirect { .. } => FnEffectSummary::default(),
                }
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => summary,
                DropGlue::Direct(target) => {
                    let mut out = interns
                        .and_then(|i| self.callee_summary(i, target.link_name))
                        .cloned()
                        .unwrap_or_default();
                    record_drop_vec_field_borrows(
                        func,
                        table,
                        interns,
                        &self.vec_header_owners,
                        *root,
                        path,
                        &mut out.vec_resize,
                    );
                    out
                }
                DropGlue::Dynamic => {
                    let mut out = self.dynamic_drop_summary.clone();
                    record_drop_vec_field_borrows(
                        func,
                        table,
                        interns,
                        &self.vec_header_owners,
                        *root,
                        path,
                        &mut out.vec_resize,
                    );
                    out
                }
            },
            OpKind::SetField {
                base,
                variant,
                field,
                ..
            } => {
                record_set_field_vec_effect(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    *base,
                    *variant,
                    *field,
                    &mut summary.vec_resize,
                );
                summary
            }
            OpKind::StoreThrough { ptr, v } => {
                record_store_vec_effect(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    *ptr,
                    Some(func.values[*v].ty),
                    &mut summary.vec_resize,
                );
                summary
            }
            OpKind::CellStore { cell, .. } => {
                collect_by_value_vec_tys(table, func.cells[*cell].ty, &mut summary.vec_resize);
                summary
            }
            OpKind::Intrinsic {
                name,
                args,
                fallback,
                ..
            } => self.intrinsic_effect_summary(func, table, interns, *name, args, fallback),
            OpKind::Host { .. } => FnEffectSummary::default(),
            OpKind::NativeRc(rc) => {
                if rc.effects().calls_unknown() || rc.effects().host_visible() {
                    return FnEffectSummary::default();
                }
                if let NativeRcAction::FromVec { vec } = rc.action {
                    collect_by_value_vec_tys(table, func.values[vec].ty, &mut summary.vec_resize);
                }
                summary
            }
            OpKind::NativeVec(nv) => {
                if nv.effects().calls_unknown() || nv.effects().host_visible() {
                    return FnEffectSummary::default();
                }
                let mut buf = [ValueId(0); 3];
                let args = nv.action.args_buf(&mut buf);
                record_call_arg_vec_field_borrows(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    args,
                    &mut summary.vec_resize,
                );
                let handled = classify_std_op_for_fn_effects(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    nv.action.std_op(),
                    args,
                    self.has_custom_allocator,
                    &mut summary,
                );
                if !handled && self.has_custom_allocator && nv.effects().allocates() {
                    return FnEffectSummary::default();
                }
                summary
            }
            OpKind::SoaVec(soa) => {
                scan_soa_vec_for_fn_effects(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    soa,
                    self.has_custom_allocator,
                    &mut summary,
                );
                summary
            }
            OpKind::NativeMap(_)
            | OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Deref(_)
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::VtableEq { .. } => summary,
        }
    }

    fn intrinsic_effect_summary(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        name: StrId,
        args: &[ValueId],
        fallback: &Option<mires_object::jir::semantic::DirectItemRef>,
    ) -> FnEffectSummary {
        let mut summary = FnEffectSummary::empty();
        let Some(iname) = interns.and_then(|i| i.str(name)) else {
            return FnEffectSummary::default();
        };
        if is_pure_or_read_intrinsic(iname) {
            return summary;
        }
        if is_mem_write_intrinsic(iname) {
            record_mem_write_intrinsic_vec_effect(
                func,
                table,
                interns,
                &self.vec_header_owners,
                iname,
                args,
                &mut summary.vec_resize,
            );
            summary
        } else if is_atomic_write_intrinsic(iname) {
            if let Some(&dst) = args.first() {
                record_store_vec_effect(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    dst,
                    None,
                    &mut summary.vec_resize,
                );
                summary
            } else {
                FnEffectSummary::default()
            }
        } else if iname == "const_eval_select" {
            if let Some(i) = interns {
                if let Some(rt_name) =
                    resolve_const_eval_select_runtime_callee(func, table, i, args)
                {
                    record_call_arg_vec_field_borrows(
                        func,
                        table,
                        interns,
                        &self.vec_header_owners,
                        &args[..args.len().min(1)],
                        &mut summary.vec_resize,
                    );
                    if let Some(callee_summary) = self.fn_effects.get(rt_name) {
                        summary.join_with(callee_summary);
                        return summary;
                    }
                }
            }
            FnEffectSummary::default()
        } else if !intrinsic_has_effectful_native_lowering(iname) {
            if let Some(fb_name) = fallback
                .as_ref()
                .and_then(|fb| interns.and_then(|i| i.str(fb.link_name)))
            {
                record_call_arg_vec_field_borrows(
                    func,
                    table,
                    interns,
                    &self.vec_header_owners,
                    args,
                    &mut summary.vec_resize,
                );
                if let Some(callee_summary) = self.fn_effects.get(fb_name) {
                    summary.join_with(callee_summary);
                    return summary;
                }
            }
            FnEffectSummary::default()
        } else {
            FnEffectSummary::default()
        }
    }

    /// Joins [`Self::op_effect_summary`] across every op (including `Invoke` ops) in every block
    /// of `func`, giving a conservative whole-function `Vec`-resize and external-call upper bound.
    #[must_use]
    pub fn func_effect_summary(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
    ) -> FnEffectSummary {
        let mut total = FnEffectSummary::empty();
        for block in &func.blocks {
            for op in block.all_ops() {
                total.join_with(&self.op_effect_summary(func, table, interns, op));
                if total.may_call_external && total.vec_resize == VecResizeEffect::Unknown {
                    return total;
                }
            }
        }
        total
    }

    /// Computes a deterministic 128-bit digest of every field of this [`FieldEffects`] snapshot
    /// so `b1_field_effects.opt` can skip per-function key hashing and cloning when `FieldEffects`
    /// is unchanged across links.
    pub(crate) fn content_digest(&self) -> mires_object::jir::hash::Hash128 {
        use mires_object::jir::hash::Hasher128;

        fn hash_vec_resize(h: &mut Hasher128, vr: &VecResizeEffect) {
            match vr {
                VecResizeEffect::Unknown => h.write(&[1]),
                VecResizeEffect::Known(set) => {
                    h.write(&[0]);
                    h.write(&(set.len() as u64).to_le_bytes());
                    for ty in set {
                        h.write(&ty.0.to_le_bytes());
                    }
                }
            }
        }
        fn hash_summary(h: &mut Hasher128, s: &FnEffectSummary) {
            h.write(&[u8::from(s.may_call_external)]);
            hash_vec_resize(h, &s.vec_resize);
        }

        let mut h = Hasher128::new();
        h.write(b"mires.field_effects.content_digest.v1\0");
        let Self {
            slot_immutable_fields,
            value_immutable_fields,
            fn_effects,
            virtual_methods,
            incomplete_virtual_slots,
            dynamic_drop_summary,
            vec_header_owners,
            benign_alloc_syms,
            closed_world,
            has_custom_allocator,
        } = self;
        h.write(&[u8::from(*closed_world), u8::from(*has_custom_allocator)]);
        h.write(&(slot_immutable_fields.len() as u64).to_le_bytes());
        for &(ty, f) in slot_immutable_fields {
            h.write(&ty.0.to_le_bytes());
            h.write(&f.to_le_bytes());
        }
        h.write(&(value_immutable_fields.len() as u64).to_le_bytes());
        for &(ty, f) in value_immutable_fields {
            h.write(&ty.0.to_le_bytes());
            h.write(&f.to_le_bytes());
        }
        h.write(&(fn_effects.len() as u64).to_le_bytes());
        for (name, summary) in fn_effects {
            let bytes = name.as_str().as_bytes();
            h.write(&(bytes.len() as u64).to_le_bytes());
            h.write(bytes);
            hash_summary(&mut h, summary);
        }
        h.write(&(virtual_methods.len() as u64).to_le_bytes());
        for (&(def, slot), methods) in virtual_methods {
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
            h.write(&slot.to_le_bytes());
            h.write(&(methods.len() as u64).to_le_bytes());
            for m in methods {
                match &m.sig {
                    None => h.write(&[0]),
                    Some(sig) => {
                        h.write(&[1]);
                        h.write(&(sig.param_count as u64).to_le_bytes());
                        h.write(&(sig.arg_tys.len() as u64).to_le_bytes());
                        for a in &sig.arg_tys {
                            match a {
                                None => h.write(&[0]),
                                Some(ty) => {
                                    h.write(&[1]);
                                    h.write(&ty.0.to_le_bytes());
                                }
                            }
                        }
                        match sig.ret_ty {
                            VirtualRetTy::Zst => h.write(&[0]),
                            VirtualRetTy::Concrete(ty) => {
                                h.write(&[1]);
                                h.write(&ty.0.to_le_bytes());
                            }
                            VirtualRetTy::Opaque => h.write(&[2]),
                        }
                    }
                }
                hash_summary(&mut h, &m.summary);
            }
        }
        h.write(&(incomplete_virtual_slots.len() as u64).to_le_bytes());
        for &(def, slot) in incomplete_virtual_slots {
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
            h.write(&slot.to_le_bytes());
        }
        hash_summary(&mut h, dynamic_drop_summary);
        h.write(&(vec_header_owners.len() as u64).to_le_bytes());
        for (&ty, vr) in vec_header_owners {
            h.write(&ty.0.to_le_bytes());
            hash_vec_resize(&mut h, vr);
        }
        h.write(&(benign_alloc_syms.len() as u64).to_le_bytes());
        for name in benign_alloc_syms {
            let bytes = name.as_str().as_bytes();
            h.write(&(bytes.len() as u64).to_le_bytes());
            h.write(bytes);
        }
        h.finish()
    }
}

/// Computes whole-program [`FieldEffects`] over the live closed-world program.
pub(crate) fn analyze<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    has_custom_allocator: bool,
) -> FieldEffects {
    analyze_cached(
        table,
        funcs,
        repr_bodies,
        live,
        has_custom_allocator,
        None,
        None,
    )
}

/// Computes whole-program [`FieldEffects`] with optional daemon-RAM per-function scan caching.
pub(crate) fn analyze_cached<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    has_custom_allocator: bool,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> FieldEffects {
    let mut live_funcs: Vec<LiveFunc<'_>> = Vec::new();
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    let mut closed_world = !has_custom_allocator;

    let explain = crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr);
    // Collect live vtable metadata for conservative virtual/dynamic-drop dispatch.
    let mut vtables: Vec<(&VtableBody, &Interns)> = Vec::new();
    for name in live {
        let Some(item) = table.get(name) else {
            closed_world = false;
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            // Hoisted JS constants (`ItemKind::Const`), default allocator shims (`ItemKind::Alloc`,
            // guarded by `has_custom_allocator` above), and ES module imports (`ItemKind::Import`,
            // whose actual calls are guarded at `RCallee::Foreign`/`CallSemantic::Host` sites)
            // never mutate Rust fields on their own.
            if !repr_bodies.contains_key(name)
                && !matches!(
                    item.kind,
                    ItemKind::Const | ItemKind::Alloc | ItemKind::Import
                )
            {
                closed_world = false;
            }
            continue;
        };
        if let Some(vtable) = item.jir.body().and_then(Body::as_vtable) {
            vtables.push((vtable, interns));
            continue;
        }
        if matches!(item.jir.body(), Some(Body::Static(_))) {
            continue;
        }
        if repr_bodies.contains_key(name) {
            continue;
        }
        match funcs.get(name) {
            Some(Ok(func)) => {
                let idx = live_funcs.len();
                let func_ref = func.borrow();
                let virtual_sig = unpack_virtual_method_sig(&func_ref.sig, &interns.types);
                name_to_idx.insert(name.as_str(), idx);
                live_funcs.push(LiveFunc {
                    name,
                    func: func_ref,
                    interns,
                    virtual_sig,
                });
            }
            Some(Err(_)) => {
                // A declined live function was not lowered to JIR-R -> fail closed for whole-program
                // immutable fields, while still computing conservative SCC summaries for callers.
                closed_world = false;
            }
            None => {
                if item.jir.body_ref().is_some() {
                    closed_world = false;
                }
            }
        }
    }

    let benign_alloc_syms: BTreeSet<JsName> = table
        .iter()
        .filter_map(|(name, item)| {
            let Some(mires_object::item::SynthesizedItem::AllocShim { body, .. }) =
                item.synthesized.as_ref()
            else {
                return None;
            };
            let benign = match body {
                mires_object::item::AllocShimBody::Empty => true,
                mires_object::item::AllocShimBody::Runtime { member, .. } => {
                    !has_custom_allocator && member != "alloc_error"
                }
                mires_object::item::AllocShimBody::Forward { .. } => false,
            };
            benign.then(|| name.clone())
        })
        .collect();
    let vec_header_owners = compute_vec_header_owners(&live_funcs);
    let vtable_index = VtableIndex::build(&vtables, &name_to_idx, repr_bodies);
    let mut fn_effects = compute_fn_effects(
        &live_funcs,
        &name_to_idx,
        repr_bodies,
        &vtable_index,
        &vec_header_owners,
        &benign_alloc_syms,
        has_custom_allocator,
        ram_cache,
        digests,
    );
    // Record inert stubs (empty or constant-throw `NativeBody`s) so `op_effect_summary` treats
    // direct calls/drops to them identically to `scan_op_for_fn_effects`.
    for (name, body) in repr_bodies {
        if body.is_inert_stub() {
            fn_effects
                .entry(name.clone())
                .or_insert_with(FnEffectSummary::empty);
        }
    }
    let mut virtual_methods: BTreeMap<(DefinitionId, u32), Vec<VirtualMethodEffect>> =
        BTreeMap::new();
    for (&key, target_indices) in &vtable_index.methods {
        let entries = target_indices
            .iter()
            .map(|&idx| {
                let lf = &live_funcs[idx];
                let summary = fn_effects.get(lf.name).cloned().unwrap_or_default();
                VirtualMethodEffect {
                    sig: lf.virtual_sig.clone(),
                    summary,
                }
            })
            .collect();
        virtual_methods.insert(key, entries);
    }
    let dynamic_drop_summary = if vtable_index.incomplete_drops {
        FnEffectSummary::default()
    } else {
        let mut combined = FnEffectSummary::empty();
        for &idx in &vtable_index.drop_targets {
            if let Some(s) = fn_effects.get(live_funcs[idx].name) {
                combined.join_with(s);
            } else {
                combined = FnEffectSummary::default();
                break;
            }
        }
        combined
    };

    let immut = if closed_world {
        compute_immutable_fields(
            &live_funcs,
            table,
            live,
            &name_to_idx,
            repr_bodies,
            explain,
            ram_cache,
            digests,
        )
    } else {
        ImmutableFieldsResult::fail_closed()
    };

    if explain {
        let ext_fns = fn_effects.values().filter(|s| s.may_call_external).count();
        let unk_vecs = fn_effects
            .values()
            .filter(|s| s.vec_resize == VecResizeEffect::Unknown)
            .count();
        eprintln!(
            "[field_effects] closed_world={} (pre={}) funcs={} slot_immut={} val_immut={} ext_fns={} unk_vec_fns={} incomplete_vslots={} incomplete_drops={}",
            immut.closed_world,
            closed_world,
            live_funcs.len(),
            immut.slot_immutable_fields.len(),
            immut.value_immutable_fields.len(),
            ext_fns,
            unk_vecs,
            vtable_index.incomplete_slots.len(),
            vtable_index.incomplete_drops,
        );
    }

    FieldEffects {
        slot_immutable_fields: immut.slot_immutable_fields,
        value_immutable_fields: immut.value_immutable_fields,
        fn_effects,
        virtual_methods,
        incomplete_virtual_slots: vtable_index.incomplete_slots,
        dynamic_drop_summary,
        vec_header_owners,
        benign_alloc_syms,
        closed_world: immut.closed_world,
        has_custom_allocator,
    }
}

struct LiveFunc<'a> {
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    virtual_sig: Option<VirtualMethodSig>,
}

fn is_opaque_or_missing_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_none_or(|d| {
        matches!(
            d.kind,
            TypeKind::Opaque
                | TypeKind::Never
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        )
    })
}

/// Extracts `(param_count, peeled_non_receiver_arg_tys, ret_ty)` from a vtable method's
/// `Signature` using its own `TypeTable`, unpacking `"rust-call"` spread tuples when present.
/// Returns `None` (fail closed: matches every virtual call at that slot) for caller-location
/// or ununpackable signatures.
fn unpack_virtual_method_sig(sig: &Signature, types: &TypeTable) -> Option<VirtualMethodSig> {
    if sig.abi.caller_location || sig.arguments.is_empty() {
        return None;
    }
    let classify_arg = |raw: TypeId| {
        let peeled = types.peeled(raw);
        (!is_opaque_or_missing_ty(types, peeled)).then_some(peeled)
    };
    let mut arg_tys = Vec::new();
    for (idx, &arg_ty) in sig.arguments.iter().enumerate().skip(1) {
        let is_spread = sig
            .abi
            .spread
            .is_some_and(|sp| sp.local.0 as usize == idx + 1);
        if is_spread {
            let sp = sig.abi.spread.expect("checked is_some_and");
            let peeled = types.peeled(arg_ty);
            let TypeKind::Tuple(elems) = &types.get(peeled)?.kind else {
                return None;
            };
            if elems.len() != usize::from(sp.arity) {
                return None;
            }
            for &elem in elems {
                arg_tys.push(classify_arg(elem));
            }
        } else {
            arg_tys.push(classify_arg(arg_ty));
        }
    }
    let ret_ty = if types.is_zst(sig.result) {
        VirtualRetTy::Zst
    } else {
        let peeled = types.peeled(sig.result);
        if is_opaque_or_missing_ty(types, peeled) {
            VirtualRetTy::Opaque
        } else {
            VirtualRetTy::Concrete(peeled)
        }
    };
    Some(VirtualMethodSig {
        param_count: 1 + arg_tys.len(),
        arg_tys,
        ret_ty,
    })
}

/// Returns `true` iff a `RCallee::Virtual` call site with `args` and `result` could dynamically
/// dispatch to a vtable method with unpacked signature `callee_sig`. Fails closed (`true`) when
/// signature information is missing or opaque.
fn virtual_call_sig_matches(
    func: &Func,
    table: &TypeTable,
    args: &[mires_jir_ssa::repr::ValueId],
    result: Option<mires_jir_ssa::repr::ValueId>,
    callee_sig: Option<&VirtualMethodSig>,
) -> bool {
    let Some(sig) = callee_sig else {
        return true;
    };
    if args.is_empty() {
        return true;
    }
    if args.len() != sig.param_count {
        return false;
    }
    for (&arg, &expected_opt) in args.iter().skip(1).zip(&sig.arg_tys) {
        let Some(expected_ty) = expected_opt else {
            continue;
        };
        let Some(raw_ty) = func.ty(arg) else {
            return true;
        };
        let actual_ty = table.peeled(raw_ty);
        if is_opaque_or_missing_ty(table, actual_ty) {
            continue;
        }
        if actual_ty != expected_ty {
            return false;
        }
    }
    if let Some(res) = result {
        if let Some(raw_res_ty) = func.ty(res) {
            let actual_ret = if table.is_zst(raw_res_ty) {
                VirtualRetTy::Zst
            } else {
                let peeled = table.peeled(raw_res_ty);
                if is_opaque_or_missing_ty(table, peeled) {
                    VirtualRetTy::Opaque
                } else {
                    VirtualRetTy::Concrete(peeled)
                }
            };
            match (actual_ret, sig.ret_ty) {
                (VirtualRetTy::Opaque, _) | (_, VirtualRetTy::Opaque) => {}
                (a, b) if a != b => return false,
                _ => {}
            }
        }
    }
    true
}

/// Resolved live vtable dispatch index for `RCallee::Virtual` and `DropGlue::Dynamic`.
struct VtableIndex {
    /// `(principal_trait_def, absolute_slot) -> target func indices`.
    methods: BTreeMap<(DefinitionId, u32), BTreeSet<usize>>,
    /// `(principal_trait_def, absolute_slot)` pairs where at least one live vtable had an
    /// unanalyzed method target at `slot`.
    incomplete_slots: BTreeSet<(DefinitionId, u32)>,
    /// All resolved `drop_in_place` targets across live vtables.
    drop_targets: BTreeSet<usize>,
    /// `true` if any live vtable's `drop_in_place` was not in `live_funcs` (nor an inert stub).
    incomplete_drops: bool,
}

impl VtableIndex {
    fn build(
        vtables: &[(&VtableBody, &Interns)],
        name_to_idx: &BTreeMap<&str, usize>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> Self {
        let mut methods: BTreeMap<(DefinitionId, u32), BTreeSet<usize>> = BTreeMap::new();
        let mut incomplete_slots: BTreeSet<(DefinitionId, u32)> = BTreeSet::new();
        let mut drop_targets: BTreeSet<usize> = BTreeSet::new();
        let mut incomplete_drops = false;

        let resolve_target = |link_name: StrId, interns: &Interns| -> TargetResolution {
            let Some(s) = interns.str(link_name) else {
                return TargetResolution::Unknown;
            };
            if let Some(&idx) = name_to_idx.get(s) {
                return TargetResolution::Func(idx);
            }
            if repr_bodies.get(s).is_some_and(NativeBody::is_inert_stub) {
                return TargetResolution::Inert;
            }
            TargetResolution::Unknown
        };

        for &(vtable, interns) in vtables {
            if let Some(drop_ref) = vtable.drop_in_place {
                match resolve_target(drop_ref.link_name, interns) {
                    TargetResolution::Func(idx) => {
                        drop_targets.insert(idx);
                    }
                    TargetResolution::Inert => {}
                    TargetResolution::Unknown => {
                        incomplete_drops = true;
                    }
                }
            }
            let Some(trait_def) = vtable.trait_def() else {
                continue;
            };
            for (slot, entry) in vtable.enumerated_methods() {
                if let VtableMethod::Method(target) = entry {
                    match resolve_target(target.link_name, interns) {
                        TargetResolution::Func(idx) => {
                            methods.entry((trait_def, slot)).or_default().insert(idx);
                        }
                        TargetResolution::Inert => {}
                        TargetResolution::Unknown => {
                            incomplete_slots.insert((trait_def, slot));
                        }
                    }
                }
            }
        }

        Self {
            methods,
            incomplete_slots,
            drop_targets,
            incomplete_drops,
        }
    }
}

enum TargetResolution {
    Func(usize),
    Inert,
    Unknown,
}

// ============================================================================
// Part 1: Per-function `Vec`-resize & external-call SCC analysis
// ============================================================================

/// Computes `can_reach_return[bb]`: `true` iff `bb` can reach some `RTerm::Return` block along
/// CFG edges (conservatively including `RTerm::Invoke::unwind` edges so locally caught unwinds
/// remain visible, while diverging panic/abort blocks that never return are excluded).
fn compute_can_reach_return(func: &Func) -> IndexVec<RBlockId, bool> {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<RBlockId>> = vec![Vec::new(); n];
    let mut can_reach = IndexVec::from_elem(false, n);
    let mut work: VecDeque<RBlockId> = VecDeque::new();

    for (idx, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId(idx as u32);
        if matches!(block.term, RTerm::Return(_)) {
            can_reach[bb] = true;
            work.push_back(bb);
        }
        for succ in block.term.successors() {
            let si = succ.0 as usize;
            if si < n {
                preds[si].push(bb);
            }
        }
    }

    while let Some(bb) = work.pop_front() {
        for &pred in &preds[bb.0 as usize] {
            if !can_reach[pred] {
                can_reach[pred] = true;
                work.push_back(pred);
            }
        }
    }
    can_reach
}

fn compute_vec_header_owners(live_funcs: &[LiveFunc<'_>]) -> BTreeMap<TypeId, VecResizeEffect> {
    let mut vec_roots: Vec<(TypeId, VecResizeEffect)> = Vec::new();
    let mut header_children: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut seen_tables: BTreeSet<TypeTableKey<'_>> = BTreeSet::new();

    for lf in live_funcs {
        let types = &lf.interns.types;
        if !seen_tables.insert(TypeTableKey::of(types)) {
            continue;
        }
        for desc in types.iter() {
            let raw_id = desc.id;
            let peeled = types.peeled(raw_id);
            if peeled != raw_id {
                header_children.entry(raw_id).or_default().insert(peeled);
            }
            match &desc.kind {
                TypeKind::Adt { kind, .. } => match kind {
                    AdtKind::Struct { fields, meta, .. } => {
                        if matches!(meta.candidate, StructCandidate::Vec(_)) {
                            let owner = if is_global_vec_ty(types, raw_id) {
                                VecResizeEffect::Known(BTreeSet::from([peeled]))
                            } else {
                                VecResizeEffect::Unknown
                            };
                            vec_roots.push((raw_id, owner));
                        }
                        if matches!(
                            meta.candidate,
                            StructCandidate::Box(_)
                                | StructCandidate::Rc(_)
                                | StructCandidate::Arc(_)
                        ) {
                            continue;
                        }
                        for f in fields {
                            if types.is_zst(f.ty) {
                                continue;
                            }
                            header_children.entry(raw_id).or_default().insert(f.ty);
                            header_children
                                .entry(peeled)
                                .or_default()
                                .insert(types.peeled(f.ty));
                        }
                    }
                    AdtKind::Union { fields, .. } => {
                        for f in fields {
                            if types.is_zst(f.ty) {
                                continue;
                            }
                            header_children.entry(raw_id).or_default().insert(f.ty);
                            header_children
                                .entry(peeled)
                                .or_default()
                                .insert(types.peeled(f.ty));
                        }
                    }
                    AdtKind::Enum { .. } | AdtKind::Opaque => {}
                },
                TypeKind::Tuple(elems) => {
                    for &e in elems {
                        if types.is_zst(e) {
                            continue;
                        }
                        header_children.entry(raw_id).or_default().insert(e);
                        header_children
                            .entry(peeled)
                            .or_default()
                            .insert(types.peeled(e));
                    }
                }
                TypeKind::Pattern(inner) => {
                    header_children.entry(raw_id).or_default().insert(*inner);
                    header_children
                        .entry(peeled)
                        .or_default()
                        .insert(types.peeled(*inner));
                }
                _ => {}
            }
        }
    }

    let mut owners: BTreeMap<TypeId, VecResizeEffect> = BTreeMap::new();
    for (root_ty, owner) in vec_roots {
        let mut visited: BTreeSet<TypeId> = BTreeSet::new();
        let mut stack: Vec<TypeId> = vec![root_ty];
        while let Some(ty) = stack.pop() {
            if !visited.insert(ty) {
                continue;
            }
            owners
                .entry(ty)
                .or_insert_with(VecResizeEffect::empty)
                .join_with(&owner);
            if let Some(children) = header_children.get(&ty) {
                for &child in children {
                    if !visited.contains(&child) {
                        stack.push(child);
                    }
                }
            }
        }
    }
    owners
}

fn compute_fe_local_env_digest(
    live_funcs: &[LiveFunc<'_>],
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    vtables: &VtableIndex,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    benign_alloc_syms: &BTreeSet<JsName>,
    has_custom_allocator: bool,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.field_effects.local_env.v1\0");
    h.write(&[
        u8::from(has_custom_allocator),
        u8::from(vtables.incomplete_drops),
    ]);
    h.write(&(name_to_idx.len() as u64).to_le_bytes());
    for &name in name_to_idx.keys() {
        h.write(&(name.len() as u64).to_le_bytes());
        h.write(name.as_bytes());
    }
    let inert_count = repr_bodies.values().filter(|b| b.is_inert_stub()).count();
    h.write(&(inert_count as u64).to_le_bytes());
    for (name, body) in repr_bodies {
        if body.is_inert_stub() {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
        }
    }
    h.write(&(benign_alloc_syms.len() as u64).to_le_bytes());
    for name in benign_alloc_syms {
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
    }
    h.write(&(vec_header_owners.len() as u64).to_le_bytes());
    for (&ty, eff) in vec_header_owners {
        h.write(&ty.0.to_le_bytes());
        match eff {
            VecResizeEffect::Unknown => h.write(&[1]),
            VecResizeEffect::Known(s) => {
                h.write(&[0]);
                h.write(&(s.len() as u64).to_le_bytes());
                for &v in s {
                    h.write(&v.0.to_le_bytes());
                }
            }
        }
    }
    h.write(&(vtables.incomplete_slots.len() as u64).to_le_bytes());
    for &(def, slot) in &vtables.incomplete_slots {
        h.write(&def.crate_id.to_le_bytes());
        h.write(&def.local_hash.to_le_bytes());
        h.write(&slot.to_le_bytes());
    }
    h.write(&(vtables.drop_targets.len() as u64).to_le_bytes());
    for &idx in &vtables.drop_targets {
        let name = live_funcs[idx].name.as_str();
        h.write(&(name.len() as u64).to_le_bytes());
        h.write(name.as_bytes());
    }
    h.write(&(vtables.methods.len() as u64).to_le_bytes());
    for (&(def, slot), targets) in &vtables.methods {
        h.write(&def.crate_id.to_le_bytes());
        h.write(&def.local_hash.to_le_bytes());
        h.write(&slot.to_le_bytes());
        h.write(&(targets.len() as u64).to_le_bytes());
        for &idx in targets {
            let lf = &live_funcs[idx];
            let name = lf.name.as_str();
            h.write(&(name.len() as u64).to_le_bytes());
            h.write(name.as_bytes());
            match &lf.virtual_sig {
                None => h.write(&[0]),
                Some(sig) => {
                    h.write(&[1]);
                    h.write(&(sig.param_count as u64).to_le_bytes());
                    h.write(&(sig.arg_tys.len() as u64).to_le_bytes());
                    for a in &sig.arg_tys {
                        match a {
                            None => h.write(&[0]),
                            Some(t) => {
                                h.write(&[1]);
                                h.write(&t.0.to_le_bytes());
                            }
                        }
                    }
                    match sig.ret_ty {
                        VirtualRetTy::Zst => h.write(&[0]),
                        VirtualRetTy::Opaque => h.write(&[1]),
                        VirtualRetTy::Concrete(t) => {
                            h.write(&[2]);
                            h.write(&t.0.to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    h.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-function effect computation threads whole-program indices and optional daemon cache"
)]
fn compute_fn_effects(
    live_funcs: &[LiveFunc<'_>],
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    vtables: &VtableIndex,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    benign_alloc_syms: &BTreeSet<JsName>,
    has_custom_allocator: bool,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> BTreeMap<JsName, FnEffectSummary> {
    use crate::link::thin_lto::stage2::post_o_cache::{combine_hash, CachedFieldEffectsLocalScan};

    let n = live_funcs.len();
    let mut local_summaries: Vec<FnEffectSummary> = vec![FnEffectSummary::empty(); n];
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];

    let mut miss_indices: Vec<(usize, Option<Hash128>)> = Vec::new();
    if let (Some(cache), Some(d)) = (ram_cache, digests) {
        let env_hash = compute_fe_local_env_digest(
            live_funcs,
            name_to_idx,
            repr_bodies,
            vtables,
            vec_header_owners,
            benign_alloc_syms,
            has_custom_allocator,
        );
        let keys: Vec<Option<Hash128>> = live_funcs
            .iter()
            .map(|lf| {
                d.exact_of(lf.name)
                    .map(|fh| combine_hash(b"mires.fe.local.v1\0", fh, env_hash))
            })
            .collect();
        let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
        let hits = cache.get_fe_local_batch(&probe_keys);
        let mut hit_iter = hits.into_iter();
        for (idx, key_opt) in keys.into_iter().enumerate() {
            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
            if let Some(cached) = hit {
                let mut resolved_edges = Vec::with_capacity(cached.callees.len());
                let mut all_valid = true;
                for cname in &cached.callees {
                    if let Some(&cidx) = name_to_idx.get(cname.as_str()) {
                        resolved_edges.push(cidx);
                    } else {
                        all_valid = false;
                        break;
                    }
                }
                if all_valid {
                    local_summaries[idx] = cached.summary.clone();
                    edges[idx] = resolved_edges;
                    continue;
                }
            }
            miss_indices.push((idx, key_opt));
        }
    } else {
        for idx in 0..n {
            miss_indices.push((idx, None));
        }
    }

    if !miss_indices.is_empty() {
        let scan_one = |&(idx, key_opt): &(usize, Option<Hash128>)| {
            let (summary, callees) = scan_func_local_effects(
                &live_funcs[idx],
                live_funcs,
                name_to_idx,
                repr_bodies,
                vtables,
                vec_header_owners,
                benign_alloc_syms,
                has_custom_allocator,
            );
            (idx, key_opt, summary, callees)
        };
        let scanned: Vec<(usize, Option<Hash128>, FnEffectSummary, Vec<usize>)> =
            if miss_indices.len() > 16 && crate::par::num_threads() > 1 {
                crate::par::map(&miss_indices, scan_one)
            } else {
                miss_indices.iter().map(scan_one).collect()
            };
        let mut to_insert: Vec<(Hash128, std::sync::Arc<CachedFieldEffectsLocalScan>)> = Vec::new();
        for (idx, key_opt, summary, callees) in scanned {
            if let Some(k) = key_opt {
                let callee_names: Vec<JsName> = callees
                    .iter()
                    .map(|&cidx| live_funcs[cidx].name.clone())
                    .collect();
                to_insert.push((
                    k,
                    std::sync::Arc::new(CachedFieldEffectsLocalScan {
                        summary: summary.clone(),
                        callees: callee_names,
                    }),
                ));
            }
            local_summaries[idx] = summary;
            edges[idx] = callees;
        }
        if let Some(cache) = ram_cache {
            if !to_insert.is_empty() {
                cache.insert_fe_local_batch(to_insert);
            }
        }
    }

    // Iterative Tarjan SCC returns components in reverse topological order (callees before callers).
    let sccs = tarjan_sccs_iterative(n, &edges);
    let mut resolved: Vec<Option<FnEffectSummary>> = vec![None; n];
    for scc in sccs {
        let mut combined = FnEffectSummary::empty();
        for &u in &scc {
            combined.join_with(&local_summaries[u]);
            for &v in &edges[u] {
                if let Some(callee_summary) = &resolved[v] {
                    combined.join_with(callee_summary);
                }
            }
        }
        for &u in &scc {
            resolved[u] = Some(combined.clone());
        }
    }

    let mut out = BTreeMap::new();
    for (idx, lf) in live_funcs.iter().enumerate() {
        let summary = resolved[idx].take().unwrap_or_default();
        out.insert(lf.name.clone(), summary);
    }
    out
}

/// Iterative Tarjan strongly connected components algorithm.
///
/// Produces SCCs in reverse topological order (every callee SCC appears before its caller SCC).
fn tarjan_sccs_iterative(n: usize, edges: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct Frame {
        u: usize,
        edge_idx: usize,
    }

    let mut index_counter: u32 = 0;
    let mut indices: Vec<u32> = vec![u32::MAX; n];
    let mut lowlink: Vec<u32> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut call_stack: Vec<Frame> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for root in 0..n {
        if indices[root] != u32::MAX {
            continue;
        }
        indices[root] = index_counter;
        lowlink[root] = index_counter;
        index_counter += 1;
        tarjan_stack.push(root);
        on_stack[root] = true;
        call_stack.push(Frame {
            u: root,
            edge_idx: 0,
        });

        while let Some(frame) = call_stack.last_mut() {
            let u = frame.u;
            if frame.edge_idx < edges[u].len() {
                let v = edges[u][frame.edge_idx];
                frame.edge_idx += 1;
                if indices[v] == u32::MAX {
                    indices[v] = index_counter;
                    lowlink[v] = index_counter;
                    index_counter += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    call_stack.push(Frame { u: v, edge_idx: 0 });
                } else if on_stack[v] {
                    lowlink[u] = lowlink[u].min(indices[v]);
                }
            } else {
                let finished = call_stack.pop().expect("non-empty stack");
                let u = finished.u;
                if let Some(parent) = call_stack.last_mut() {
                    lowlink[parent.u] = lowlink[parent.u].min(lowlink[u]);
                }
                if lowlink[u] == indices[u] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == u {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-function local effect scanner threading borrowed whole-program tables"
)]
fn scan_func_local_effects(
    lf: &LiveFunc<'_>,
    live_funcs: &[LiveFunc<'_>],
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    vtables: &VtableIndex,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    benign_alloc_syms: &BTreeSet<JsName>,
    has_custom_allocator: bool,
) -> (FnEffectSummary, Vec<usize>) {
    let func = lf.func;
    let interns = lf.interns;
    let table = &interns.types;
    let can_reach_return = compute_can_reach_return(func);

    let mut summary = FnEffectSummary::empty();
    let mut callees: BTreeSet<usize> = BTreeSet::new();

    for (bi, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId(bi as u32);
        if !can_reach_return[bb] {
            continue;
        }
        for op in block.all_ops() {
            scan_op_for_fn_effects(
                func,
                table,
                interns,
                op,
                live_funcs,
                name_to_idx,
                repr_bodies,
                vtables,
                vec_header_owners,
                benign_alloc_syms,
                has_custom_allocator,
                &mut summary,
                &mut callees,
            );
            if op
                .result
                .and_then(|r| func.ty(r))
                .and_then(|ty| table.get(table.peeled(ty)))
                .is_some_and(|d| matches!(d.kind, TypeKind::Never))
            {
                break;
            }
        }
    }

    (summary, callees.into_iter().collect())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-op effect scanner threading immutable program indices and accumulators"
)]
fn scan_op_for_fn_effects(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    live_funcs: &[LiveFunc<'_>],
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    vtables: &VtableIndex,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    benign_alloc_syms: &BTreeSet<JsName>,
    has_custom_allocator: bool,
    summary: &mut FnEffectSummary,
    callees: &mut BTreeSet<usize>,
) {
    let add_direct_or_unknown =
        |link_name: StrId, summary: &mut FnEffectSummary, callees: &mut BTreeSet<usize>| {
            let Some(name) = interns.str(link_name) else {
                *summary = FnEffectSummary::default();
                return;
            };
            if let Some(&idx) = name_to_idx.get(name) {
                callees.insert(idx);
            } else if repr_bodies.get(name).is_some_and(NativeBody::is_inert_stub) {
                // Empty or constant-throw stub cannot resize any Vec or call external JS.
            } else {
                *summary = FnEffectSummary::default();
            }
        };

    match &op.kind {
        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => {
            scan_call_for_fn_effects(
                func,
                table,
                interns,
                op,
                callee,
                semantic,
                args,
                live_funcs,
                name_to_idx,
                repr_bodies,
                vtables,
                vec_header_owners,
                benign_alloc_syms,
                has_custom_allocator,
                summary,
                callees,
            );
        }
        OpKind::Drop { root, path, glue } => match glue {
            DropGlue::None => {}
            DropGlue::Direct(target) => {
                record_drop_vec_field_borrows(
                    func,
                    table,
                    Some(interns),
                    vec_header_owners,
                    *root,
                    path,
                    &mut summary.vec_resize,
                );
                add_direct_or_unknown(target.link_name, summary, callees);
            }
            DropGlue::Dynamic => {
                record_drop_vec_field_borrows(
                    func,
                    table,
                    Some(interns),
                    vec_header_owners,
                    *root,
                    path,
                    &mut summary.vec_resize,
                );
                if vtables.incomplete_drops {
                    *summary = FnEffectSummary::default();
                } else {
                    callees.extend(vtables.drop_targets.iter().copied());
                }
            }
        },
        OpKind::SetField {
            base,
            variant,
            field,
            ..
        } => {
            record_set_field_vec_effect(
                func,
                table,
                Some(interns),
                vec_header_owners,
                *base,
                *variant,
                *field,
                &mut summary.vec_resize,
            );
        }
        OpKind::StoreThrough { ptr, v } => {
            record_store_vec_effect(
                func,
                table,
                Some(interns),
                vec_header_owners,
                *ptr,
                Some(func.values[*v].ty),
                &mut summary.vec_resize,
            );
        }
        OpKind::Intrinsic {
            name,
            args,
            fallback,
            ..
        } => {
            let Some(iname) = interns.str(*name) else {
                *summary = FnEffectSummary::default();
                return;
            };
            if is_pure_or_read_intrinsic(iname) {
                return;
            }
            if is_mem_write_intrinsic(iname) {
                record_mem_write_intrinsic_vec_effect(
                    func,
                    table,
                    Some(interns),
                    vec_header_owners,
                    iname,
                    args,
                    &mut summary.vec_resize,
                );
            } else if is_atomic_write_intrinsic(iname) {
                if let Some(&dst) = args.first() {
                    record_store_vec_effect(
                        func,
                        table,
                        Some(interns),
                        vec_header_owners,
                        dst,
                        None,
                        &mut summary.vec_resize,
                    );
                } else {
                    *summary = FnEffectSummary::default();
                }
            } else if iname == "const_eval_select" {
                if let Some(rt_name) =
                    resolve_const_eval_select_runtime_callee(func, table, interns, args)
                {
                    record_call_arg_vec_field_borrows(
                        func,
                        table,
                        Some(interns),
                        vec_header_owners,
                        &args[..args.len().min(1)],
                        &mut summary.vec_resize,
                    );
                    if let Some(&idx) = name_to_idx.get(rt_name) {
                        callees.insert(idx);
                    } else if repr_bodies
                        .get(rt_name)
                        .is_some_and(NativeBody::is_inert_stub)
                    {
                        // Inert runtime stub cannot resize any Vec or call external JS.
                    } else {
                        *summary = FnEffectSummary::default();
                    }
                } else {
                    *summary = FnEffectSummary::default();
                }
            } else if !intrinsic_has_effectful_native_lowering(iname) {
                if let Some(fb) = fallback {
                    record_call_arg_vec_field_borrows(
                        func,
                        table,
                        Some(interns),
                        vec_header_owners,
                        args,
                        &mut summary.vec_resize,
                    );
                    add_direct_or_unknown(fb.link_name, summary, callees);
                } else {
                    *summary = FnEffectSummary::default();
                }
            } else {
                *summary = FnEffectSummary::default();
            }
        }
        OpKind::Host { .. } => {
            *summary = FnEffectSummary::default();
        }
        OpKind::NativeRc(rc) => {
            if rc.effects().calls_unknown() || rc.effects().host_visible() {
                *summary = FnEffectSummary::default();
            } else if let NativeRcAction::FromVec { vec } = rc.action {
                collect_by_value_vec_tys(table, func.values[vec].ty, &mut summary.vec_resize);
            }
        }
        OpKind::NativeVec(nv) => scan_native_vec_for_fn_effects(
            func,
            table,
            Some(interns),
            vec_header_owners,
            nv,
            has_custom_allocator,
            summary,
        ),
        OpKind::SoaVec(soa) => scan_soa_vec_for_fn_effects(
            func,
            table,
            Some(interns),
            vec_header_owners,
            soa,
            has_custom_allocator,
            summary,
        ),
        OpKind::NativeMap(_)
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Deref(_)
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::VtableEq { .. } => {}
    }
}

fn scan_native_vec_for_fn_effects(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    nv: &NativeVecOp,
    has_custom_allocator: bool,
    summary: &mut FnEffectSummary,
) {
    if nv.effects().calls_unknown() || nv.effects().host_visible() {
        *summary = FnEffectSummary::default();
        return;
    }
    let mut buf = [ValueId(0); 3];
    let args = nv.action.args_buf(&mut buf);
    record_call_arg_vec_field_borrows(
        func,
        table,
        interns,
        vec_header_owners,
        args,
        &mut summary.vec_resize,
    );
    let handled = classify_std_op_for_fn_effects(
        func,
        table,
        interns,
        vec_header_owners,
        nv.action.std_op(),
        args,
        has_custom_allocator,
        summary,
    );
    if !handled && has_custom_allocator && nv.effects().allocates() {
        *summary = FnEffectSummary::default();
    }
}

fn scan_soa_vec_for_fn_effects(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    soa: &SoaVecOp,
    has_custom_allocator: bool,
    summary: &mut FnEffectSummary,
) {
    if soa.effects().calls_unknown() {
        *summary = FnEffectSummary::default();
        return;
    }
    let mut buf = [ValueId(0); 3];
    let args = soa.action.args_buf(&mut buf);
    record_call_arg_vec_field_borrows(
        func,
        table,
        interns,
        vec_header_owners,
        args,
        &mut summary.vec_resize,
    );
    if let Some(std_op) = soa.action.std_op() {
        let handled = classify_std_op_for_fn_effects(
            func,
            table,
            interns,
            vec_header_owners,
            std_op,
            args,
            has_custom_allocator,
            summary,
        );
        if !handled && has_custom_allocator && soa.effects().allocates() {
            *summary = FnEffectSummary::default();
        }
    } else if let Some(iname) = soa.action.intrinsic_name() {
        if is_pure_or_read_intrinsic(iname) {
            // Pure or read-only SoA intrinsic cannot resize any Vec.
        } else if is_mem_write_intrinsic(iname) {
            record_mem_write_intrinsic_vec_effect(
                func,
                table,
                interns,
                vec_header_owners,
                iname,
                args,
                &mut summary.vec_resize,
            );
        } else {
            *summary = FnEffectSummary::default();
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal call effect classifier threading program indices and accumulators"
)]
fn scan_call_for_fn_effects(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    callee: &RCallee,
    semantic: &CallSemantic,
    args: &[ValueId],
    live_funcs: &[LiveFunc<'_>],
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    vtables: &VtableIndex,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    benign_alloc_syms: &BTreeSet<JsName>,
    has_custom_allocator: bool,
    summary: &mut FnEffectSummary,
    callees: &mut BTreeSet<usize>,
) {
    // Defense 1: record any call argument tracing to a mutable borrow / raw pointer strictly
    // projecting into a `Vec` header field (`&mut vec.len`, `&mut vec.buf`, or a guard aggregate).
    record_call_arg_vec_field_borrows(
        func,
        table,
        Some(interns),
        vec_header_owners,
        args,
        &mut summary.vec_resize,
    );
    match semantic {
        CallSemantic::Host(_) => {
            if !is_no_memo_host_marker(semantic, interns)
                && classify_pure_js_string_op(func, table, interns, semantic, args, op.result)
                    .is_none()
            {
                *summary = FnEffectSummary::default();
            }
            return;
        }
        CallSemantic::Standard(std_op) => {
            if classify_std_op_for_fn_effects(
                func,
                table,
                Some(interns),
                vec_header_owners,
                *std_op,
                args,
                has_custom_allocator,
                summary,
            ) {
                return;
            }
            // Standard ops that may invoke user Drop/Clone/Ord/Eq fall through to resolve
            // `callee` in the callgraph (failing closed if replaced by an opaque NativeBody).
        }
        CallSemantic::GlobalAllocator => {
            if has_custom_allocator {
                *summary = FnEffectSummary::default();
            }
            return;
        }
        CallSemantic::Ordinary | CallSemantic::RawParts => {}
    }

    match callee {
        RCallee::Nop => {}
        RCallee::Direct { link_name, .. } => {
            let Some(name) = interns.str(*link_name) else {
                *summary = FnEffectSummary::default();
                return;
            };
            if let Some(&idx) = name_to_idx.get(name) {
                callees.insert(idx);
            } else if repr_bodies.get(name).is_some_and(NativeBody::is_inert_stub)
                || benign_alloc_syms.contains(name)
            {
                // Inert stub, rustc no-op alloc marker, or default global allocator shim has no
                // Vec-resize or external JS effects.
            } else {
                *summary = FnEffectSummary::default();
            }
        }
        RCallee::Virtual { slot, receiver } => {
            let principal = match table.get(table.peeled(*receiver)).map(|d| &d.kind) {
                Some(TypeKind::Dynamic {
                    principal: Some(tr),
                    ..
                }) => tr.def,
                _ => {
                    *summary = FnEffectSummary::default();
                    return;
                }
            };
            if vtables.incomplete_slots.contains(&(principal, *slot)) {
                *summary = FnEffectSummary::default();
                return;
            }
            if let Some(targets) = vtables.methods.get(&(principal, *slot)) {
                for &target_idx in targets {
                    if virtual_call_sig_matches(
                        func,
                        table,
                        args,
                        op.result,
                        live_funcs[target_idx].virtual_sig.as_ref(),
                    ) {
                        callees.insert(target_idx);
                    }
                }
            }
        }
        RCallee::Runtime { member, sysroot } => {
            if !(*sysroot && interns.str(*member).is_some_and(is_pure_runtime_helper)) {
                *summary = FnEffectSummary::default();
            }
        }
        RCallee::Foreign { symbol, .. } => {
            if !interns
                .str(*symbol)
                .is_some_and(|s| benign_alloc_syms.contains(s))
            {
                *summary = FnEffectSummary::default();
            }
        }
        RCallee::Indirect { .. } => {
            *summary = FnEffectSummary::default();
        }
    }
}

/// Handles `CallSemantic::Standard(op)` whose effects are completely self-contained (never call
/// arbitrary user `Drop`/`Clone`/`Ord`/`Eq` code).
///
/// Returns `true` when the call is completely accounted for (caller should NOT also mark unknown
/// if the callee item was replaced by a `NativeBody` in `repr_bodies`), or `false` when the
/// caller must also follow `RCallee` to capture transitive user hooks.
#[expect(
    clippy::too_many_arguments,
    reason = "exhaustive per-StandardOperation Vec-resize and external-call effect classifier"
)]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive per-StandardOperation Vec-resize and external-call effect classifier"
)]
fn classify_std_op_for_fn_effects(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    op: StandardOperation,
    args: &[ValueId],
    has_custom_allocator: bool,
    summary: &mut FnEffectSummary,
) -> bool {
    use StandardOperation as SO;

    let mark_arg0_vec = |summary: &mut FnEffectSummary, include_elem: bool| {
        if let Some(vty) = args
            .first()
            .and_then(|&a| extract_vec_arg_ty(func, table, a))
        {
            summary.vec_resize.insert(vty);
            if include_elem {
                if let Some(elem) = crate::analysis::heap::global_vec_elem_ty(table, vty) {
                    collect_by_value_vec_tys(table, elem, &mut summary.vec_resize);
                }
            }
        } else {
            summary.vec_resize = VecResizeEffect::Unknown;
        }
    };

    match op {
        // Pure / read-only / non-allocating ops: zero Vec resize, zero external call.
        SO::VecNew
        | SO::NativeVecNew
        | SO::VecLen
        | SO::VecCapacity
        | SO::VecIsEmpty
        | SO::VecAsSlice
        | SO::VecAsMutSlice
        | SO::VecIndex
        | SO::VecIndexMut
        | SO::VecRangeIndex
        | SO::VecRangeIndexMut
        | SO::VecIter
        | SO::VecIterMut
        | SO::NativeVecCapacity
        | SO::NativeVecAsPtr
        | SO::NativeVecAsMutPtr
        | SO::NativeVecAsSlice
        | SO::NativeVecAsMutSlice
        | SO::NativeVecFromRawParts
        | SO::VecFromBoxArray
        | SO::StringNew
        | SO::StringLen
        | SO::StringCapacity
        | SO::StringAsStr
        | SO::NativeStrNew
        | SO::NativeStrLen
        | SO::NativeStrCapacity
        | SO::NativeStrAsStr
        | SO::NativeStrFromVec
        | SO::NativeStrIntoBytes
        | SO::StrLen
        | SO::StrIsCharBoundary
        | SO::StrStartsWith
        | SO::StrEndsWith
        | SO::StrFind
        | SO::StrRFind
        | SO::StrContains
        | SO::StrIndex
        | SO::StrEq
        | SO::StrCmp
        | SO::StrStripPrefix
        | SO::StrStripSuffix
        | SO::StrTrim
        | SO::StrTrimStart
        | SO::StrTrimEnd
        | SO::StrGet
        | SO::StrPartialCmp
        | SO::StrIsAscii
        | SO::SliceIsAscii
        | SO::StrByteAt
        | SO::StrSliceUnchecked
        | SO::StrEqIgnoreAsciiCase
        | SO::StrTrimAscii
        | SO::StrTrimAsciiStart
        | SO::StrTrimAsciiEnd
        | SO::StrSplitOnce
        | SO::StrRsplitOnce
        | SO::StrChars
        | SO::CharsNext
        | SO::CharsNextBack
        | SO::CharsCount
        | SO::CharsAsStr
        | SO::CharsSizeHint
        | SO::StrEncodeUtf16
        | SO::EncodeUtf16Next
        | SO::EncodeUtf16SizeHint
        | SO::EncodeUtf16Count
        | SO::BstrEq
        | SO::BstrCmp
        | SO::BstrStartsWith
        | SO::BstrEndsWith
        | SO::BstrContains
        | SO::BstrFindChar
        | SO::BstrRfindChar
        | SO::BstrFindStr
        | SO::BstrRfindStr
        | SO::SliceContainsU8
        | SO::SliceStartsWithU8
        | SO::SliceEndsWithU8
        | SO::SliceStartsWithU16
        | SO::SliceEndsWithU16
        | SO::SliceEqU16
        | SO::SliceCmpU16
        | SO::SliceCmp
        | SO::SliceAlignTo
        | SO::TypeIdEq
        | SO::TypeIdPartialEq
        | SO::TypeIdPartialNe
        | SO::RcClone
        | SO::RcDeref
        | SO::RcSameAlloc
        | SO::RcPtrEq
        | SO::RcStrongCount
        | SO::RcGetMut
        | SO::RefCellNew
        | SO::RefCellBorrow
        | SO::RefCellBorrowMut
        | SO::RefCellIntoInner
        | SO::RefCellGetMut
        | SO::RefCellRefDeref
        | SO::RefCellRefMutDeref
        | SO::RefCellRefMutDerefMut
        | SO::MutexNew
        | SO::MutexLock
        | SO::MutexTryLock
        | SO::MutexIntoInner
        | SO::MutexGetMut
        | SO::MutexIsPoisoned
        | SO::MutexClearPoison
        | SO::MutexGuardDeref
        | SO::MutexGuardDerefMut
        | SO::RwLockNew
        | SO::RwLockRead
        | SO::RwLockTryRead
        | SO::RwLockWrite
        | SO::RwLockTryWrite
        | SO::RwLockIntoInner
        | SO::RwLockGetMut
        | SO::RwLockIsPoisoned
        | SO::RwLockClearPoison
        | SO::RwLockReadGuardDeref
        | SO::RwLockWriteGuardDeref
        | SO::RwLockWriteGuardDerefMut
        | SO::F64FromStr
        | SO::F32FromStr
        | SO::FormatArgumentNewDisplay
        | SO::FormatArgumentNewLowerHex
        | SO::FormatArgumentNewUpperHex
        | SO::FormatArgsNew
        | SO::ZipNew
        | SO::PanicHasCustomHook
        | SO::BTreeMapNew
        | SO::BTreeMapLen
        | SO::BTreeMapIsEmpty
        | SO::BTreeMapIter
        | SO::BTreeMapIterNext
        | SO::BTreeMapIterNextBack
        | SO::BTreeMapIterSizeHint
        | SO::BTreeMapIterLen
        | SO::BTreeMapIterClone
        | SO::BTreeMapIterDefault
        | SO::BTreeMapKeys
        | SO::BTreeMapKeysNext
        | SO::BTreeMapKeysNextBack
        | SO::BTreeMapKeysSizeHint
        | SO::BTreeMapKeysLen
        | SO::BTreeMapKeysClone
        | SO::BTreeMapKeysDefault
        | SO::BTreeMapValues
        | SO::BTreeMapValuesNext
        | SO::BTreeMapValuesNextBack
        | SO::BTreeMapValuesSizeHint
        | SO::BTreeMapValuesLen
        | SO::BTreeMapValuesClone
        | SO::BTreeMapValuesDefault
        | SO::BTreeMapIntoIter
        | SO::BTreeMapIntoIterNext
        | SO::BTreeMapIntoIterNextBack
        | SO::BTreeMapIntoIterSizeHint
        | SO::BTreeMapIntoIterLen
        | SO::BTreeMapIntoIterDefault
        | SO::NoAllocShimMarker => true,

        // Non-Vec heap-allocating std ops (only dangerous if a custom GlobalAlloc is installed).
        SO::VecWithCapacity
        | SO::NativeVecWithCapacity
        | SO::NativeVecFromElemZeroed
        | SO::NativeVecFromArray
        | SO::NativeVecIntoBoxedSlice
        | SO::VecFromEncodeUtf16
        | SO::StringWithCapacity
        | SO::StringPush
        | SO::StringPushStr
        | SO::StringClear
        | SO::StringDrop
        | SO::StringFmtWriteStr
        | SO::StringFmtWriteChar
        | SO::F64SpecToString
        | SO::IntToString
        | SO::BoolToString
        | SO::CharToString
        | SO::StrToLowercase
        | SO::StrToUppercase
        | SO::StrFromUtf16
        | SO::StrFromUtf16Lossy
        | SO::StrReplace
        | SO::StrReplacen
        | SO::NativeStrWithCapacity
        | SO::NativeStrFromStr
        | SO::NativeStrPushStr
        | SO::NativeStrPush
        | SO::NativeStrClear
        | SO::NativeStrTruncate
        | SO::NativeStrReserve
        | SO::NativeStrShrinkTo
        | SO::NativeStrPop
        | SO::NativeStrReplaceSlice
        | SO::NativeStrExtendWithin
        | SO::NativeStrCloneFrom
        | SO::NativeStrToAsciiLowercase
        | SO::NativeStrToAsciiUppercase
        | SO::NativeStrRepeat
        | SO::TypedAlloc
        | SO::TypedRealloc
        | SO::TypedDealloc
        | SO::TypedDeallocRaw
        | SO::ManagedDealloc
        | SO::BoxNew
        | SO::RcAllocSlice
        | SO::ArcAllocSlice
        | SO::RcNew
        | SO::RcFromVec
        | SO::RcFromSliceCopy
        | SO::RcFromBox
        | SO::RcFromStr
        | SO::RcFromString => {
            if has_custom_allocator {
                *summary = FnEffectSummary::default();
            }
            true
        }

        // In-place replacement/reordering ops that overwrite values of element/inner type `T`
        // (affecting any `Vec` embedded by value inside `T`, e.g. `RefCell<Vec<u32>>` or
        // `&mut [Vec<u32>]`).
        SO::RefCellReplace => {
            if let Some(&val) = args.get(1) {
                collect_by_value_vec_tys(table, func.values[val].ty, &mut summary.vec_resize);
            } else {
                summary.vec_resize = VecResizeEffect::Unknown;
            }
            true
        }
        SO::SliceSwap | SO::SliceCopyFromSlice | SO::SliceReverse | SO::SliceRevSwap => {
            if let Some(&a0) = args.first() {
                let pt = table
                    .pointee(func.values[a0].ty)
                    .unwrap_or(func.values[a0].ty);
                match table.get(table.peeled(pt)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                        collect_by_value_vec_tys(table, *elem, &mut summary.vec_resize);
                    }
                    _ => summary.vec_resize = VecResizeEffect::Unknown,
                }
            } else {
                summary.vec_resize = VecResizeEffect::Unknown;
            }
            true
        }

        // Direct Vec-resizing operations that do NOT drop or clone elements (pop/remove/swap_remove
        // move T out to the return value without running Drop::drop).
        SO::VecPush
        | SO::VecPushMut
        | SO::VecPop
        | SO::VecReserve
        | SO::VecReserveExact
        | SO::VecShrinkToFit
        | SO::VecRemove
        | SO::VecSwapRemove
        | SO::VecInsert
        | SO::VecSplitOff
        | SO::VecAppend
        | SO::VecExtendFromVec
        | SO::VecExtendEncodeUtf16
        | SO::VecMemSwap
        | SO::NativeVecReserve
        | SO::NativeVecReserveExact
        | SO::NativeVecTryReserve
        | SO::NativeVecTryReserveExact
        | SO::NativeVecShrinkTo
        | SO::NativeVecTryShrinkTo
        | SO::NativeVecGrowOne
        | SO::NativeVecPush
        | SO::NativeVecPushMut
        | SO::NativeVecPop => {
            if has_custom_allocator {
                *summary = FnEffectSummary::default();
            } else {
                let shifts_elems = matches!(
                    op,
                    SO::VecPop
                        | SO::VecRemove
                        | SO::VecSwapRemove
                        | SO::VecInsert
                        | SO::VecSplitOff
                        | SO::VecAppend
                        | SO::NativeVecPop
                );
                mark_arg0_vec(summary, shifts_elems);
                if matches!(op, SO::VecExtendFromVec | SO::VecAppend | SO::VecMemSwap) {
                    if let Some(vty) = args
                        .get(1)
                        .and_then(|&a| extract_vec_arg_ty(func, table, a))
                    {
                        summary.vec_resize.insert(vty);
                    }
                }
            }
            true
        }

        // Vec-resizing ops that MAY also run user Drop/Clone on elements: record the resized Vec
        // immediately, then return `false` so `scan_call_for_fn_effects` also follows `callee`.
        SO::VecClear
        | SO::VecTruncate
        | SO::VecResize
        | SO::VecReplace
        | SO::VecExtendFromSlice => {
            if has_custom_allocator {
                *summary = FnEffectSummary::default();
                true
            } else {
                mark_arg0_vec(summary, !matches!(op, SO::VecExtendFromSlice));
                false
            }
        }

        SO::PtrSwapNonOverlapping | SO::CellSwap => {
            if args.len() < 2 {
                summary.vec_resize = VecResizeEffect::Unknown;
            } else {
                for &arg in args.iter().take(2) {
                    record_store_vec_effect(
                        func,
                        table,
                        interns,
                        vec_header_owners,
                        arg,
                        None,
                        &mut summary.vec_resize,
                    );
                }
            }
            true
        }

        // Everything else (VecDrop, VecClone, VecFromElem, SliceToVec, BoxDrop, RcDrop, RcMakeMut,
        // RcTryUnwrap, BTreeMap*, SliceSort*, PartialOrdLt, FormatArgsToString, StringFmtWriteFmt,
        // PanicHookInstall): follow `callee` (or fail closed if unanalyzed/host).
        SO::VecDrop
        | SO::VecClone
        | SO::VecFromElem
        | SO::SliceToVec
        | SO::BoxDrop
        | SO::RcDrop
        | SO::RcMakeMut
        | SO::RcTryUnwrap
        | SO::BTreeMapClear
        | SO::BTreeMapContainsKey
        | SO::BTreeMapGet
        | SO::BTreeMapGetMut
        | SO::BTreeMapInsert
        | SO::BTreeMapRemove
        | SO::BTreeMapDrop
        | SO::BTreeMapIntoIterDrop
        | SO::BTreeMapClone
        | SO::SliceSort
        | SO::SliceSortCmp
        | SO::PartialOrdLt
        | SO::FormatArgsToString
        | SO::StringFmtWriteFmt
        | SO::PanicHookInstall
        | SO::DropInPlace
        | SO::NativeRcNew
        | SO::NativeRcClone
        | SO::NativeRcDeref
        | SO::NativeRcDrop
        | SO::NativeRcStrongCount
        | SO::NativeRcWeakCount
        | SO::NativeRcDowngrade
        | SO::NativeRcGetMutUnchecked
        | SO::NativeRcIsUnique
        | SO::NativeRcDetachWeak
        | SO::NativeRcTryTake
        | SO::NativeRcFromVec
        | SO::NativeRcFromSliceCopy
        | SO::NativeRcFromStr
        | SO::NativeRcFromString
        | SO::NativeRcAsPtr
        | SO::NativeRcIntoRaw
        | SO::NativeRcFromRaw
        | SO::NativeRcIncStrong
        | SO::NativeRcDecStrong
        | SO::NativeRcNewCyclicAlloc
        | SO::NativeRcNewCyclicInit
        | SO::NativeRcDowncastUnchecked
        | SO::NativeWeakNew
        | SO::NativeWeakClone
        | SO::NativeWeakDrop
        | SO::NativeWeakUpgrade
        | SO::NativeWeakStrongCount
        | SO::NativeWeakWeakCount
        | SO::NativeWeakPtrEq
        | SO::NativeWeakAsPtr
        | SO::NativeWeakIntoRaw
        | SO::NativeWeakFromRaw => false,
    }
}

fn extract_vec_arg_ty(
    func: &Func,
    table: &TypeTable,
    arg: mires_jir_ssa::repr::ValueId,
) -> Option<TypeId> {
    let ty = func.ty(arg)?;
    let candidate = table.pointee(ty).unwrap_or(ty);
    is_global_vec_ty(table, candidate).then(|| table.peeled(candidate))
}

fn is_custom_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(table.peeled(ty)).is_some_and(|d| {
        matches!(
            &d.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } if matches!(meta.candidate, StructCandidate::Vec(_))
        ) && !is_global_vec_ty(table, ty)
    })
}

fn is_stdlib_vec_header_struct_name(name: &str) -> bool {
    matches!(
        name,
        "RawVec" | "RawVecInner" | "Cap" | "UsizeNoHighBit" | "Unique" | "NonNull"
    )
}

fn is_struct_or_record_kind(kind: &TypeKind) -> bool {
    matches!(
        kind,
        TypeKind::Adt {
            kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
            ..
        } | TypeKind::Tuple(_)
    )
}

/// Returns `Some(effect)` iff `ty` is a `Vec` or a composite `Vec`-header container struct
/// (`RawVec`, `RawVecInner`, `Cap`, `UsizeNoHighBit`, `Unique`, `NonNull`).
fn vec_header_container_effect(
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    ty: TypeId,
) -> Option<VecResizeEffect> {
    let peeled = table.peeled(ty);
    if is_global_vec_ty(table, ty) {
        return Some(VecResizeEffect::Known(BTreeSet::from([peeled])));
    }
    if is_custom_vec_ty(table, ty) {
        return Some(VecResizeEffect::Unknown);
    }
    for candidate in [ty, peeled] {
        if table
            .get(candidate)
            .is_some_and(|d| is_struct_or_record_kind(&d.kind))
        {
            if let Some(eff) = vec_header_owners.get(&candidate) {
                return Some(eff.clone());
            }
        }
    }
    for candidate in [ty, peeled] {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Struct { name, .. },
            ..
        }) = table.get(candidate).map(|d| &d.kind)
        {
            if interns
                .and_then(|i| i.str(*name))
                .is_some_and(is_stdlib_vec_header_struct_name)
            {
                return Some(VecResizeEffect::Unknown);
            }
        }
    }
    None
}

fn is_opaque_or_union_or_unsafe_cell(
    table: &TypeTable,
    interns: Option<&Interns>,
    ty: TypeId,
) -> bool {
    if table.crosses_transparent_union(ty) {
        return true;
    }
    table.get(table.peeled(ty)).is_none_or(|d| {
        matches!(
            d.kind,
            TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Opaque | AdtKind::Union { .. },
                    ..
                }
        ) || interns.is_some_and(|i| is_unsafe_cell_descriptor(d, i))
    })
}

/// Whether a value of `root_ty` can carry a mutable reference or raw pointer (used to skip
/// read-only/scalar arguments when tracing call-site mutable `Vec`-field borrows).
fn ty_may_carry_mut_ptr(table: &TypeTable, root_ty: TypeId) -> bool {
    const MAX_VISITED: usize = 24;
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        let peeled = table.peeled(ty);
        if !visited.insert(peeled) {
            continue;
        }
        if visited.len() > MAX_VISITED {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Reference { mutable: true, .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Opaque => return true,
            TypeKind::Reference { mutable: false, .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
            TypeKind::Pattern(inner)
            | TypeKind::Array { element: inner, .. }
            | TypeKind::Slice(inner) => stack.push(*inner),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Opaque | AdtKind::Union { .. } => return true,
                AdtKind::Struct { fields, meta, .. } => {
                    if matches!(
                        meta.candidate,
                        StructCandidate::Vec(_)
                            | StructCandidate::Box(_)
                            | StructCandidate::Rc(_)
                            | StructCandidate::Arc(_)
                    ) {
                        continue;
                    }
                    for f in fields {
                        if !table.is_zst(f.ty) {
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            if !table.is_zst(f.ty) {
                                stack.push(f.ty);
                            }
                        }
                    }
                }
            },
        }
    }
    false
}

/// Flattens chained `BorrowView`/`RawView` projections across leading `Proj::Deref` steps
/// (`&mut (*(&mut a.b)).c` -> `(a, [b, c])`), reporting whether any `RawView` or `Cast` was crossed.
fn flatten_view_chain(func: &Func, root: Root, path: &[Proj]) -> (Root, Vec<Proj>, bool) {
    let mut cur_root = root;
    let mut cur_path = path.to_vec();
    let mut saw_raw_or_cast = false;
    for _ in 0..16 {
        let Root::Value(mut inner) = cur_root else {
            break;
        };
        if cur_path.first() != Some(&Proj::Deref) {
            break;
        }
        let mut link_view = None;
        for _ in 0..8 {
            match find_def_op(func, inner) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => inner = *src,
                Some(OpKind::Cast { v: src, .. }) => {
                    saw_raw_or_cast = true;
                    inner = *src;
                }
                Some(OpKind::BorrowView {
                    root: ir, path: ip, ..
                }) => {
                    link_view = Some((*ir, ip.as_slice(), false));
                    break;
                }
                Some(OpKind::RawView {
                    root: ir, path: ip, ..
                }) => {
                    link_view = Some((*ir, ip.as_slice(), true));
                    break;
                }
                _ => break,
            }
        }
        let Some((ir, ip, is_raw)) = link_view else {
            break;
        };
        saw_raw_or_cast |= is_raw;
        let mut merged = Vec::with_capacity(ip.len() + cur_path.len() - 1);
        merged.extend_from_slice(ip);
        merged.extend_from_slice(&cur_path[1..]);
        cur_root = ir;
        cur_path = merged;
    }
    (cur_root, cur_path, saw_raw_or_cast)
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum BorrowTraceNode {
    Val(ValueId),
    Cell(CellId),
}

/// Defense 1: traces call arguments (through `Copy`/`Move`/`Cast`/views/`Aggregate`/`CellStore`)
/// for any mutable `BorrowView` or `RawView` projecting strictly into a `Vec` header field (e.g.
/// `&mut vec.len`, `&mut vec.buf`, `&raw mut vec.len`, or a guard struct holding one), recording
/// that `Vec` right at the call site regardless of the callee's summary.
fn record_call_arg_vec_field_borrows(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    args: &[ValueId],
    out: &mut VecResizeEffect,
) {
    for &arg in args {
        if *out == VecResizeEffect::Unknown {
            return;
        }
        if !ty_may_carry_mut_ptr(table, func.values[arg].ty) {
            continue;
        }
        trace_value_vec_field_borrows(
            func,
            table,
            interns,
            vec_header_owners,
            BorrowTraceNode::Val(arg),
            out,
        );
    }
}

/// Defense 1 companion for `OpKind::Drop` on a local guard aggregate (e.g. `BackshiftOnDrop`
/// containing `&mut vec.len` / `&mut vec.buf`).
fn record_drop_vec_field_borrows(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    root: Root,
    path: &[Proj],
    out: &mut VecResizeEffect,
) {
    if *out == VecResizeEffect::Unknown || path.contains(&Proj::Deref) {
        return;
    }
    let target_ty = resolve_path_target_ty(func, table, None, root, path);
    if !target_ty.is_none_or(|ty| ty_may_carry_mut_ptr(table, ty)) {
        return;
    }
    let start = match root {
        Root::Cell(c) => BorrowTraceNode::Cell(c),
        Root::Value(v) => BorrowTraceNode::Val(v),
    };
    trace_value_vec_field_borrows(func, table, interns, vec_header_owners, start, out);
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Defense 1 view scanner threading type/effect context and worklist"
)]
fn scan_mut_view_for_vec_field_borrows(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    root: Root,
    path: &[Proj],
    is_raw: bool,
    forced_mut: bool,
    work: &mut Vec<(BorrowTraceNode, bool)>,
    out: &mut VecResizeEffect,
) {
    let (base_root, full_path, chain_raw_or_cast) = flatten_view_chain(func, root, path);
    let saw_raw_or_cast = is_raw || chain_raw_or_cast || forced_mut;
    let mut cur_ty = match base_root {
        Root::Cell(c) => func.cells.get(c).map(|cell| cell.ty),
        Root::Value(rv) => func.values.get(rv).map(|val| val.ty),
    };
    let mut step_failed = false;
    for step in &full_path {
        let Some(ty) = cur_ty else {
            step_failed = true;
            break;
        };
        if matches!(step, Proj::Field { .. }) {
            if let Some(eff) = vec_header_container_effect(table, interns, vec_header_owners, ty) {
                out.join_with(&eff);
            }
        }
        cur_ty = match step {
            Proj::Deref => deref_place_ty(table, ty),
            Proj::Field { ty: fty, .. } => Some(*fty),
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                match table.get(table.peeled(ty)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                    _ => None,
                }
            }
            Proj::Downcast { .. } => Some(ty),
            Proj::Subslice { .. } => None,
        };
    }
    if !step_failed && saw_raw_or_cast {
        if let Some(ty) = cur_ty {
            if let Some(eff) = vec_header_container_effect(table, interns, vec_header_owners, ty) {
                // A mutable raw pointer or type-punned cast to a `Vec` header container (e.g.
                // `(&raw mut vec) as *mut usize` or `&raw mut vec.buf`) can overwrite header fields.
                out.join_with(&eff);
            }
        }
    }
    // Follow `&mut guard_cell` / `&mut guard_val` into any guard aggregate holding `&mut vec.len`.
    if full_path.is_empty() {
        match base_root {
            Root::Cell(c) => work.push((BorrowTraceNode::Cell(c), false)),
            Root::Value(inner) => work.push((BorrowTraceNode::Val(inner), false)),
        }
    } else if let Root::Cell(c) = base_root {
        if !full_path.contains(&Proj::Deref)
            && cur_ty.is_some_and(|t| ty_may_carry_mut_ptr(table, t))
        {
            work.push((BorrowTraceNode::Cell(c), false));
        }
    }
}

fn trace_value_vec_field_borrows(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    start: BorrowTraceNode,
    out: &mut VecResizeEffect,
) {
    const MAX_NODES: usize = 24;
    let mut visited: BTreeSet<(BorrowTraceNode, bool)> = BTreeSet::new();
    let mut work: Vec<(BorrowTraceNode, bool)> = vec![(start, false)];

    while let Some((node, forced_mut)) = work.pop() {
        if *out == VecResizeEffect::Unknown {
            return;
        }
        if !visited.insert((node, forced_mut)) {
            continue;
        }
        if visited.len() > MAX_NODES {
            return;
        }
        match node {
            BorrowTraceNode::Val(v) => match find_def_op(func, v) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => {
                    work.push((BorrowTraceNode::Val(*src), forced_mut));
                }
                Some(OpKind::Cast {
                    v: src,
                    kind,
                    from,
                    to,
                }) => {
                    if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute) {
                        if let Some(from_pt) = table.pointee(*from) {
                            let to_pt = table.pointee(*to);
                            if to_pt.map(|t| table.peeled(t)) != Some(table.peeled(from_pt)) {
                                if let Some(eff) = vec_header_container_effect(
                                    table,
                                    interns,
                                    vec_header_owners,
                                    from_pt,
                                ) {
                                    out.join_with(&eff);
                                }
                            }
                        }
                    }
                    let to_is_mut = matches!(
                        table.get(table.peeled(*to)).map(|d| &d.kind),
                        Some(
                            TypeKind::RawPointer { mutable: true, .. }
                                | TypeKind::Reference { mutable: true, .. }
                        )
                    );
                    work.push((BorrowTraceNode::Val(*src), forced_mut || to_is_mut));
                }
                Some(OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                }) if *mutable || forced_mut => {
                    scan_mut_view_for_vec_field_borrows(
                        func,
                        table,
                        interns,
                        vec_header_owners,
                        *root,
                        path,
                        false,
                        forced_mut,
                        &mut work,
                        out,
                    );
                }
                Some(OpKind::RawView {
                    root,
                    path,
                    mutable,
                }) if *mutable || forced_mut => {
                    scan_mut_view_for_vec_field_borrows(
                        func,
                        table,
                        interns,
                        vec_header_owners,
                        *root,
                        path,
                        true,
                        forced_mut,
                        &mut work,
                        out,
                    );
                }
                Some(OpKind::Aggregate { fields, .. }) => {
                    for &f in fields {
                        if ty_may_carry_mut_ptr(table, func.values[f].ty) {
                            work.push((BorrowTraceNode::Val(f), false));
                        }
                    }
                }
                Some(OpKind::CellLoad(c)) => {
                    work.push((BorrowTraceNode::Cell(*c), forced_mut));
                }
                _ => {}
            },
            BorrowTraceNode::Cell(target_cell) => {
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let OpKind::CellStore { cell, v } = op.kind {
                            if cell == target_cell && ty_may_carry_mut_ptr(table, func.values[v].ty)
                            {
                                work.push((BorrowTraceNode::Val(v), false));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared SetField Vec-resize classifier called by op_effect_summary and scan_op_for_fn_effects"
)]
fn record_set_field_vec_effect(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
    out: &mut VecResizeEffect,
) {
    let base_ty = func.values[base].ty;
    let hit_vec_header = if let Some(eff) =
        vec_header_container_effect(table, interns, vec_header_owners, base_ty)
    {
        out.join_with(&eff);
        true
    } else {
        false
    };
    if let Some(fdesc) = table.field(base_ty, variant.map(VariantIdx), FieldIdx(field)) {
        collect_by_value_vec_tys(table, fdesc.ty, out);
    } else if !hit_vec_header {
        *out = VecResizeEffect::Unknown;
    }
}

fn record_mem_write_intrinsic_vec_effect(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    iname: &str,
    args: &[ValueId],
    out: &mut VecResizeEffect,
) {
    let dest_args: &[ValueId] = if iname == "typed_swap_nonoverlapping" {
        &args[..args.len().min(2)]
    } else if matches!(iname, "copy" | "copy_nonoverlapping") {
        args.get(1..2).unwrap_or(&[])
    } else {
        // `write_via_move`, `volatile_store`, `unaligned_volatile_store`, `nontemporal_store`,
        // `write_bytes`, `volatile_set_memory`, `volatile_copy_memory`, and
        // `volatile_copy_nonoverlapping_memory` all take `dst` as `args[0]`.
        &args[..args.len().min(1)]
    };
    if dest_args.is_empty() {
        *out = VecResizeEffect::Unknown;
        return;
    }
    for &dst in dest_args {
        record_store_vec_effect(func, table, interns, vec_header_owners, dst, None, out);
    }
}

fn is_vec_as_mut_slice_value(func: &Func, mut val: ValueId) -> bool {
    for _ in 0..8 {
        match find_def_op(func, val) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => val = *src,
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecAsMutSlice | StandardOperation::NativeVecAsMutSlice,
                    ),
                ..
            }) => return true,
            Some(OpKind::NativeVec(nv))
                if matches!(nv.action, NativeVecAction::AsMutSlice { .. }) =>
            {
                return true;
            }
            Some(OpKind::SoaVec(soa)) if matches!(soa.action, SoaVecAction::AsMutSlice { .. }) => {
                return true;
            }
            _ => return false,
        }
    }
    false
}

/// Checks whether an unscoped store through an arbitrary pointer to `pointee` (e.g. a function
/// parameter `&mut usize`, `*mut usize`, `&mut RawVec<T>`, or dereferenced guard field
/// `*(self.len_ptr)`) can alias a `Vec` header field (`len: usize`, `buf: RawVec`, `cap: Cap`,
/// `ptr: Unique`/`NonNull`/`*const T`).
fn record_unscoped_vec_header_alias(
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    pointee: TypeId,
    out: &mut VecResizeEffect,
) {
    let peeled = table.peeled(pointee);
    if is_opaque_or_union_or_unsafe_cell(table, interns, pointee) {
        *out = VecResizeEffect::Unknown;
        return;
    }
    if let Some(desc) = table.get(peeled) {
        match &desc.kind {
            // On wasm32/js32, `Vec::len` and `Cap`/`UsizeNoHighBit` peel to unsigned 32-bit int
            // (`usize`), and `Unique`/`NonNull` peel to `RawPointer`. An unscoped write of either
            // type can overwrite any live `Vec`'s header.
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
            | TypeKind::RawPointer { .. } => {
                *out = VecResizeEffect::Unknown;
                return;
            }
            _ => {}
        }
    }
    if let Some(eff) = vec_header_container_effect(table, interns, vec_header_owners, pointee) {
        out.join_with(&eff);
    }
}

/// Defense 2: classifies `OpKind::StoreThrough`, mem-write intrinsics, and `PtrSwapNonOverlapping`
/// for `Vec`-resize effects.
///
/// - Stores targeting a `Vec` or `Vec`-header container (`RawVec`/`RawVecInner`/`Cap`/`Unique`/
///   `NonNull`) along a view path record that `Vec` (or `Unknown` for non-Global/opaque).
/// - Stores proven to target a non-`Vec`-header place (a non-`Vec` struct/tuple/closure/enum
///   field after the last `Proj::Deref`, a local non-`Vec` cell without `Proj::Deref`, a `Box<T>`
///   deref, or a `VecIndexMut` / `VecAsMutSlice` / array element) only record `Vec`s embedded by
///   value in the stored type (`collect_by_value_vec_tys`).
/// - Unscoped stores through arbitrary pointers (`&mut usize` params, loaded pointer fields like
///   `*(self.len_ptr)`, raw pointers, casts, parameter slices) additionally check
///   [`record_unscoped_vec_header_alias`] so `*len_ptr = new_len` marks `VecResizeEffect::Unknown`.
fn record_store_vec_effect(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    vec_header_owners: &BTreeMap<TypeId, VecResizeEffect>,
    ptr: ValueId,
    val_ty_opt: Option<TypeId>,
    out: &mut VecResizeEffect,
) {
    if *out == VecResizeEffect::Unknown {
        return;
    }

    // Peel `Copy`/`Move`/`Cast` to locate any defining view or `VecIndexMut` call.
    let mut cur = ptr;
    let mut saw_raw_or_cast = false;
    let mut view_origin: Option<(Root, &[Proj])> = None;
    for _ in 0..8 {
        match find_def_op(func, cur) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
            Some(OpKind::Cast {
                v: src,
                kind,
                from,
                to,
            }) => {
                if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute) {
                    if let Some(from_pt) = table.pointee(*from) {
                        if table.pointee(*to).map(|t| table.peeled(t))
                            != Some(table.peeled(from_pt))
                        {
                            if let Some(eff) = vec_header_container_effect(
                                table,
                                interns,
                                vec_header_owners,
                                from_pt,
                            ) {
                                out.join_with(&eff);
                            }
                        }
                    }
                }
                saw_raw_or_cast = true;
                cur = *src;
            }
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecIndexMut),
                ..
            }) if !saw_raw_or_cast => {
                let Some(pointee) = table.pointee(func.values[cur].ty) else {
                    *out = VecResizeEffect::Unknown;
                    return;
                };
                if let Some(val_ty) = val_ty_opt {
                    if table.peeled(pointee) != table.peeled(val_ty) {
                        *out = VecResizeEffect::Unknown;
                        return;
                    }
                }
                collect_by_value_vec_tys(table, pointee, out);
                return;
            }
            Some(OpKind::BorrowView { root, path, .. }) => {
                view_origin = Some((*root, path.as_slice()));
                break;
            }
            Some(OpKind::RawView { root, path, .. }) => {
                saw_raw_or_cast = true;
                view_origin = Some((*root, path.as_slice()));
                break;
            }
            _ => break,
        }
    }

    if let Some((root, path)) = view_origin {
        let (base_root, full_path, chain_raw_or_cast) = flatten_view_chain(func, root, path);
        saw_raw_or_cast |= chain_raw_or_cast;
        let mut cur_ty = match base_root {
            Root::Cell(c) => func.cells.get(c).map(|cell| cell.ty),
            Root::Value(v) => func.values.get(v).map(|val| val.ty),
        };
        let mut hit_vec_header = false;
        let mut saw_unsafe_step = false;
        let mut last_deref_idx: Option<usize> = None;
        let mut last_deref_was_box = false;
        let mut safe_field_after_last_deref = false;
        let mut safe_elem_after_last_deref = false;

        for (step_idx, step) in full_path.iter().enumerate() {
            let Some(ty) = cur_ty else {
                saw_unsafe_step = true;
                break;
            };
            if let Some(eff) = vec_header_container_effect(table, interns, vec_header_owners, ty) {
                out.join_with(&eff);
                hit_vec_header = true;
            }
            if is_opaque_or_union_or_unsafe_cell(table, interns, ty) {
                saw_unsafe_step = true;
            }
            let peeled_ty = table.peeled(ty);
            match step {
                Proj::Deref => {
                    last_deref_idx = Some(step_idx);
                    safe_field_after_last_deref = false;
                    safe_elem_after_last_deref = false;
                    match table.get(peeled_ty).map(|d| &d.kind) {
                        Some(TypeKind::Adt {
                            kind: AdtKind::Struct { meta, .. },
                            ..
                        }) if matches!(meta.candidate, StructCandidate::Box(_)) => {
                            last_deref_was_box = true;
                        }
                        Some(TypeKind::Reference { .. }) => {
                            last_deref_was_box = false;
                        }
                        _ => {
                            saw_raw_or_cast = true;
                            last_deref_was_box = false;
                        }
                    }
                    cur_ty = deref_place_ty(table, ty);
                    if cur_ty.is_none() {
                        saw_unsafe_step = true;
                        break;
                    }
                }
                Proj::Field { ty: fty, .. } => {
                    let is_safe_record = !saw_unsafe_step
                        && vec_header_container_effect(table, interns, vec_header_owners, ty)
                            .is_none()
                        && table.get(peeled_ty).is_some_and(|d| {
                            matches!(
                                d.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                                    | TypeKind::Closure { .. }
                            )
                        });
                    if is_safe_record {
                        safe_field_after_last_deref = true;
                    }
                    cur_ty = Some(*fty);
                }
                Proj::Downcast { .. } => {
                    if !saw_unsafe_step
                        && table.get(peeled_ty).is_some_and(|d| {
                            matches!(
                                d.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Enum { .. },
                                    ..
                                }
                            )
                        })
                    {
                        safe_field_after_last_deref = true;
                    }
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    match table.get(peeled_ty).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, .. }) => {
                            if !saw_unsafe_step {
                                safe_elem_after_last_deref = true;
                            }
                            cur_ty = Some(*element);
                        }
                        Some(TypeKind::Slice(element)) => {
                            if !saw_unsafe_step
                                && step_idx == 1
                                && last_deref_idx == Some(0)
                                && matches!(base_root, Root::Value(sv) if is_vec_as_mut_slice_value(func, sv))
                            {
                                safe_elem_after_last_deref = true;
                            }
                            cur_ty = Some(*element);
                        }
                        _ => {
                            saw_unsafe_step = true;
                            cur_ty = None;
                            break;
                        }
                    }
                }
                Proj::Subslice { .. } => {
                    saw_unsafe_step = true;
                    cur_ty = None;
                    break;
                }
            }
        }

        if let Some(final_ty) = cur_ty {
            if let Some(eff) =
                vec_header_container_effect(table, interns, vec_header_owners, final_ty)
            {
                out.join_with(&eff);
                hit_vec_header = true;
            }
            if hit_vec_header {
                if let Some(val_ty) = val_ty_opt {
                    if table.peeled(final_ty) != table.peeled(val_ty) {
                        *out = VecResizeEffect::Unknown;
                        return;
                    }
                }
                collect_by_value_vec_tys(table, final_ty, out);
                return;
            }
            if !saw_raw_or_cast && !saw_unsafe_step {
                let is_safe_non_vec = (matches!(base_root, Root::Cell(_))
                    && last_deref_idx.is_none())
                    || last_deref_was_box
                    || safe_field_after_last_deref
                    || safe_elem_after_last_deref;
                if is_safe_non_vec {
                    if let Some(val_ty) = val_ty_opt {
                        if table.peeled(final_ty) != table.peeled(val_ty) {
                            *out = VecResizeEffect::Unknown;
                            return;
                        }
                    }
                    collect_by_value_vec_tys(table, final_ty, out);
                    return;
                }
            }
        } else if hit_vec_header {
            *out = VecResizeEffect::Unknown;
            return;
        }
    }

    // Unscoped pointer store (e.g. `&mut usize` / `*mut usize` parameter, loaded pointer field
    // `*(self.len_ptr)`, raw pointer, cast, or parameter slice): fail closed whenever the stored
    // type can alias a `Vec` header field.
    let Some(pointee) = resolve_store_through_pointee(func, table, None, ptr) else {
        *out = VecResizeEffect::Unknown;
        return;
    };
    if let Some(val_ty) = val_ty_opt {
        if table.peeled(pointee) != table.peeled(val_ty) {
            *out = VecResizeEffect::Unknown;
            return;
        }
    }
    collect_by_value_vec_tys(table, pointee, out);
    record_unscoped_vec_header_alias(table, interns, vec_header_owners, pointee, out);
}

/// Collects every `Vec<T, Global>` peeled `TypeId` embedded by value inside `root_ty` (never
/// following `Reference`/`RawPointer`/`Box`/`Rc`/`Arc` indirections).
fn collect_by_value_vec_tys(table: &TypeTable, root_ty: TypeId, out: &mut VecResizeEffect) {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        let peeled = table.peeled(ty);
        if !visited.insert(peeled) {
            continue;
        }
        if is_global_vec_ty(table, peeled) {
            out.insert(peeled);
            // A Vec's buffer is behind a pointer, not by-value, so don't walk into element type.
            continue;
        }
        let Some(desc) = table.get(peeled) else {
            *out = VecResizeEffect::Unknown;
            return;
        };
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
            TypeKind::Opaque => {
                *out = VecResizeEffect::Unknown;
                return;
            }
            TypeKind::Pattern(inner) => stack.push(*inner),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => stack.push(*element),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, meta, .. } => {
                    if matches!(
                        meta.candidate,
                        StructCandidate::Box(_) | StructCandidate::Rc(_) | StructCandidate::Arc(_)
                    ) {
                        continue;
                    }
                    if matches!(meta.candidate, StructCandidate::Vec(_)) {
                        // Non-Global custom-allocator Vec: fail closed.
                        *out = VecResizeEffect::Unknown;
                        return;
                    }
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        stack.extend(v.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Opaque => {
                    *out = VecResizeEffect::Unknown;
                    return;
                }
            },
        }
    }
}

fn is_pure_runtime_helper(member: &str) -> bool {
    matches!(
        member,
        "slice_from_parts"
            | "str_from_parts"
            | "byte_slice_ref"
            | "resolve_fn_addr"
            | "resolve_addr"
    )
}

fn is_pure_or_read_intrinsic(name: &str) -> bool {
    use crate::analysis::intrinsic::{IntrinsicId, MemEffect};

    let id = IntrinsicId::from_name(name);
    matches!(id.mem_effect(), MemEffect::Pure | MemEffect::ReadsMemory)
        || matches!(
            id,
            IntrinsicId::VolatileLoad
                | IntrinsicId::AtomicLoad
                | IntrinsicId::AtomicFence
                | IntrinsicId::AtomicSingleThreadFence
                | IntrinsicId::Assume
                | IntrinsicId::BlackBox
                | IntrinsicId::Breakpoint
                | IntrinsicId::AssertInhabited
                | IntrinsicId::AssertZeroValid
                | IntrinsicId::AssertMemUninitializedValid
                | IntrinsicId::Abort
                | IntrinsicId::Unreachable
        )
        || matches!(
            name,
            // Generic/unsuffixed float math intrinsics lowered natively in `lower/js/intrinsics/math.rs`.
            "floor"
                | "ceil"
                | "round"
                | "round_ties_even"
                | "trunc"
                | "fabs"
                | "sqrt"
                | "fma"
                | "fmuladd"
                | "powi"
                | "powf"
                | "exp"
                | "exp2"
                | "log"
                | "log2"
                | "log10"
                | "sin"
                | "cos"
                | "copysign"
                | "minimum"
                | "maximum"
                | "minnum"
                | "maxnum"
                | "minnumf32"
                | "minnumf64"
                | "maxnumf32"
                | "maxnumf64"
                | "minimum_number_nsz"
                | "maximum_number_nsz"
                | "minimumf16"
                | "maximumf16"
                | "minimumf128"
                | "maximumf128"
                | "fadd_fast"
                | "fsub_fast"
                | "fmul_fast"
                | "fdiv_fast"
                | "frem_fast"
                | "fadd_algebraic"
                | "fsub_algebraic"
                | "fmul_algebraic"
                | "fdiv_algebraic"
                | "frem_algebraic"
                | "float_to_int_unchecked"
                // Pure/read-only/hint/metadata intrinsics not enumerated in `IntrinsicId`.
                | "cold_path"
                | "select_unpredictable"
                | "caller_location"
                | "ptr_guaranteed_cmp"
                | "vtable_size"
                | "vtable_align"
                | "discriminant_value"
                | "forget"
                | "needs_drop"
                | "type_id"
                | "type_name"
                | "pref_align_of"
                | "variant_count"
                | "size_of_val"
                | "min_align_of_val"
                | "align_of_val"
                | "ub_checks"
                | "contract_checks"
                | "is_val_statically_known"
                | "three_way_compare"
                | "carrying_add"
                | "borrowing_sub"
                | "carrying_mul_add"
                | "unchecked_funnel_shl"
                | "unchecked_funnel_shr"
                | "unaligned_volatile_load"
                | "nontemporal_load"
                | "slice_get_unchecked"
                | "integer_min"
                | "integer_max"
        )
}

fn is_mem_write_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "write_bytes"
            | "volatile_set_memory"
            | "typed_swap_nonoverlapping"
    )
}

fn is_atomic_write_intrinsic(name: &str) -> bool {
    use crate::analysis::intrinsic::IntrinsicId;

    matches!(
        IntrinsicId::from_name(name),
        IntrinsicId::AtomicStore | IntrinsicId::AtomicRmw(_) | IntrinsicId::AtomicCmpXchg { .. }
    )
}

/// Whether `name` has an effectful / control-flow / memory-writing native intrinsic lowering
/// (never delegated to `OpKind::Intrinsic::fallback`). Unknown/unclassified intrinsics that do NOT
/// match here are lowered by calling `fallback` when present.
fn intrinsic_has_effectful_native_lowering(name: &str) -> bool {
    name == "catch_unwind"
        || name == "const_eval_select"
        || name.starts_with("atomic_")
        || name.starts_with("volatile_")
        || name.starts_with("unaligned_volatile_")
        || name.starts_with("nontemporal_")
        || is_mem_write_intrinsic(name)
        || matches!(
            name,
            "transmute" | "transmute_unchecked" | "abort" | "breakpoint" | "unreachable"
        )
}

/// Resolves the runtime callee link name of `const_eval_select(args_tuple, in_const, at_runtime)`
/// from `args[2]`'s `TypeKind::FnDef` instance (matching `lower/js/intrinsics/ptr.rs`).
fn resolve_const_eval_select_runtime_callee<'a>(
    func: &Func,
    types: &TypeTable,
    interns: &'a Interns,
    args: &[ValueId],
) -> Option<&'a str> {
    let rt_arg = *args.get(2)?;
    let peeled = types.peeled(func.values.get(rt_arg)?.ty);
    match types.get(peeled)?.kind {
        TypeKind::FnDef {
            instance: Some(inst),
            ..
        } => interns.str(inst.link_name),
        _ => None,
    }
}

// ============================================================================
// Part 2: Closed-world immutable-field analysis
// ============================================================================

/// Summary of one candidate non-union struct/tuple/closure type across all inspected `TypeTable`s.
struct StructShape {
    fields: Vec<TypeId>,
    disqualified_container: bool,
}

struct ImmutableFieldsResult {
    closed_world: bool,
    slot_immutable_fields: BTreeSet<(TypeId, u32)>,
    value_immutable_fields: BTreeSet<(TypeId, u32)>,
}

impl ImmutableFieldsResult {
    fn fail_closed() -> Self {
        Self {
            closed_world: false,
            slot_immutable_fields: BTreeSet::new(),
            value_immutable_fields: BTreeSet::new(),
        }
    }
}

fn compute_fe_immut_env_digest(
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    explain: bool,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.field_effects.immut_env.v1\0");
    h.write(&[u8::from(explain)]);
    h.write(&(name_to_idx.len() as u64).to_le_bytes());
    for &name in name_to_idx.keys() {
        h.write(&(name.len() as u64).to_le_bytes());
        h.write(name.as_bytes());
    }
    let inert_count = repr_bodies.values().filter(|b| b.is_inert_stub()).count();
    h.write(&(inert_count as u64).to_le_bytes());
    for (name, body) in repr_bodies {
        if body.is_inert_stub() {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
        }
    }
    h.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal immutable-field pass threads live indices and optional daemon cache"
)]
fn compute_immutable_fields(
    live_funcs: &[LiveFunc<'_>],
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    explain: bool,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ImmutableFieldsResult {
    let mut shapes: BTreeMap<TypeId, StructShape> = BTreeMap::new();
    let mut by_value_children: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut directly_mutated_fields: BTreeSet<(TypeId, u32)> = BTreeSet::new();
    let mut type_overwritten_via_ref: BTreeSet<TypeId> = BTreeSet::new();
    let mut stored_field_val_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut type_mutated_internally: BTreeSet<TypeId> = BTreeSet::new();

    // Check mutable statics: any `static mut` of type `T` can be overwritten via raw pointer.
    for name in live {
        if let Some(item) = table.get(name) {
            if let (Some(Body::Static(st)), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                if st.mutable {
                    type_overwritten_via_ref.insert(interns.types.peeled(st.ty));
                }
            }
        }
    }

    // Deduplicate TypeTable visits across functions before scanning per-function ops in parallel.
    let mut seen_tables: BTreeSet<TypeTableKey<'_>> = BTreeSet::new();
    for lf in live_funcs {
        let interns = lf.interns;
        let types = &interns.types;
        if seen_tables.insert(TypeTableKey::of(types)) {
            register_type_table(
                types,
                interns,
                &mut shapes,
                &mut by_value_children,
                &mut type_mutated_internally,
            );
        }
    }

    let per_func_audits: Vec<Result<PerFuncImmutAudit, Option<String>>> =
        if let (Some(cache), Some(d)) = (ram_cache, digests) {
            use crate::link::thin_lto::stage2::post_o_cache::{
                combine_hash, CachedFieldEffectsImmutScan,
            };
            let env_hash = compute_fe_immut_env_digest(name_to_idx, repr_bodies, explain);
            let keys: Vec<Option<Hash128>> = live_funcs
                .iter()
                .map(|lf| {
                    d.exact_of(lf.name)
                        .map(|fh| combine_hash(b"mires.fe.immut.v1\0", fh, env_hash))
                })
                .collect();
            let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
            use std::sync::Arc;
            let cached_hits = cache.get_fe_immut_batch(&probe_keys);
            let mut hit_iter = cached_hits.into_iter();
            let mut hit_entries: Vec<Arc<CachedFieldEffectsImmutScan>> = Vec::new();
            let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
            for (idx, key_opt) in keys.into_iter().enumerate() {
                let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                if let Some(entry) = hit {
                    hit_entries.push(entry);
                } else {
                    misses.push((idx, key_opt));
                }
            }
            let mut results: Vec<Result<PerFuncImmutAudit, Option<String>>> = Vec::new();
            for entry in hit_entries {
                match entry.as_ref() {
                    CachedFieldEffectsImmutScan::Ok(a) => {
                        directly_mutated_fields.extend(a.directly_mutated_fields.iter().copied());
                        type_overwritten_via_ref.extend(a.type_overwritten_via_ref.iter().copied());
                        stored_field_val_types.extend(a.stored_field_val_types.iter().copied());
                        type_mutated_internally.extend(a.type_mutated_internally.iter().copied());
                    }
                    CachedFieldEffectsImmutScan::FailClosed(msg) => {
                        results.push(Err(msg.clone()));
                    }
                }
            }
            if !misses.is_empty() {
                let scan_one = |&(idx, key_opt): &(usize, Option<Hash128>)| {
                    let res = audit_func_for_immut_fields(
                        &live_funcs[idx],
                        name_to_idx,
                        repr_bodies,
                        explain,
                    );
                    (key_opt, res)
                };
                type ImmutScanRow = (Option<Hash128>, Result<PerFuncImmutAudit, Option<String>>);
                let scanned: Vec<ImmutScanRow> =
                    if misses.len() > 16 && crate::par::num_threads() > 1 {
                        crate::par::map(&misses, scan_one)
                    } else {
                        misses.iter().map(scan_one).collect()
                    };
                let mut to_insert: Vec<(Hash128, Arc<CachedFieldEffectsImmutScan>)> =
                    Vec::with_capacity(scanned.len());
                for (key_opt, res) in scanned {
                    match res {
                        Ok(local) => {
                            directly_mutated_fields
                                .extend(local.directly_mutated_fields.iter().copied());
                            type_overwritten_via_ref
                                .extend(local.type_overwritten_via_ref.iter().copied());
                            stored_field_val_types
                                .extend(local.stored_field_val_types.iter().copied());
                            type_mutated_internally
                                .extend(local.type_mutated_internally.iter().copied());
                            if let Some(k) = key_opt {
                                to_insert
                                    .push((k, Arc::new(CachedFieldEffectsImmutScan::Ok(local))));
                            }
                        }
                        Err(msg) => {
                            if let Some(k) = key_opt {
                                to_insert.push((
                                    k,
                                    Arc::new(CachedFieldEffectsImmutScan::FailClosed(msg.clone())),
                                ));
                            }
                            results.push(Err(msg));
                        }
                    }
                }
                if !to_insert.is_empty() {
                    cache.insert_fe_immut_batch(to_insert);
                }
            }
            results
        } else {
            crate::par::map(live_funcs, |lf| {
                audit_func_for_immut_fields(lf, name_to_idx, repr_bodies, explain)
            })
        };
    for audit in per_func_audits {
        match audit {
            Ok(local) => {
                directly_mutated_fields.extend(local.directly_mutated_fields);
                type_overwritten_via_ref.extend(local.type_overwritten_via_ref);
                stored_field_val_types.extend(local.stored_field_val_types);
                type_mutated_internally.extend(local.type_mutated_internally);
            }
            Err(explain_msg) => {
                if let Some(msg) = explain_msg {
                    eprintln!("{msg}");
                }
                return ImmutableFieldsResult::fail_closed();
            }
        }
    }

    // Keep `direct_overwritten_types` (types directly overwritten via `&mut T`, raw pointers,
    // swaps, or multi-stored cells) separate from `fields_clobbered_types` (downward closure
    // through by-value containment). Overwriting `&mut Inner` (which contains a `u32` field)
    // clobbers all fields of `Inner` and any sub-struct inside `Inner`, and overwrites fields of
    // type `Inner` (like `Outer.inner`), WITHOUT disqualifying unrelated `u32` fields elsewhere
    // (like `Outer.id`).
    let direct_overwritten_types = type_overwritten_via_ref;
    let mut fields_clobbered_types: BTreeSet<TypeId> = direct_overwritten_types
        .union(&stored_field_val_types)
        .copied()
        .collect();
    let mut work: VecDeque<TypeId> = fields_clobbered_types.iter().copied().collect();
    while let Some(ty) = work.pop_front() {
        if let Some(children) = by_value_children.get(&ty) {
            for &child in children {
                if fields_clobbered_types.insert(child) {
                    work.push_back(child);
                }
            }
        }
    }

    // Compute `slot_immutable_fields`:
    // `(S, f)` is slot-immutable iff `S` is a non-disqualified struct/tuple/closure, `S` (and any
    // enclosing by-value container of `S`) is never overwritten as a whole, `(S, f)` is not
    // directly mutated, and field type `F` is not directly overwritten via `&mut F`.
    let mut slot_immutable_fields: BTreeSet<(TypeId, u32)> = BTreeSet::new();
    for (&struct_ty, shape) in &shapes {
        if shape.disqualified_container || fields_clobbered_types.contains(&struct_ty) {
            continue;
        }
        for (fi, &field_ty) in shape.fields.iter().enumerate() {
            let field_idx = fi as u32;
            if directly_mutated_fields.contains(&(struct_ty, field_idx))
                || direct_overwritten_types.contains(&field_ty)
            {
                continue;
            }
            slot_immutable_fields.insert((struct_ty, field_idx));
        }
    }

    // Compute `has_mutable_subvalue`: bottom-up propagation over by-value containment.
    let mut has_mutable_subvalue: BTreeSet<TypeId> = direct_overwritten_types
        .union(&type_mutated_internally)
        .copied()
        .collect();
    for &(struct_ty, _) in &directly_mutated_fields {
        has_mutable_subvalue.insert(struct_ty);
    }
    let mut parents: BTreeMap<TypeId, Vec<TypeId>> = BTreeMap::new();
    for (&parent, children) in &by_value_children {
        for &child in children {
            parents.entry(child).or_default().push(parent);
        }
    }
    let mut mut_work: VecDeque<TypeId> = has_mutable_subvalue.iter().copied().collect();
    while let Some(ty) = mut_work.pop_front() {
        if let Some(ps) = parents.get(&ty) {
            for &p in ps {
                if has_mutable_subvalue.insert(p) {
                    mut_work.push_back(p);
                }
            }
        }
    }

    let mut value_immutable_fields: BTreeSet<(TypeId, u32)> = BTreeSet::new();
    for &(struct_ty, field_idx) in &slot_immutable_fields {
        if let Some(shape) = shapes.get(&struct_ty) {
            if let Some(&field_ty) = shape.fields.get(field_idx as usize) {
                if !has_mutable_subvalue.contains(&field_ty) {
                    value_immutable_fields.insert((struct_ty, field_idx));
                }
            }
        }
    }

    ImmutableFieldsResult {
        closed_world: true,
        slot_immutable_fields,
        value_immutable_fields,
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PerFuncImmutAudit {
    pub(crate) directly_mutated_fields: BTreeSet<(TypeId, u32)>,
    pub(crate) type_overwritten_via_ref: BTreeSet<TypeId>,
    pub(crate) stored_field_val_types: BTreeSet<TypeId>,
    pub(crate) type_mutated_internally: BTreeSet<TypeId>,
}

fn audit_func_for_immut_fields(
    lf: &LiveFunc<'_>,
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    explain: bool,
) -> Result<PerFuncImmutAudit, Option<String>> {
    let func = lf.func;
    let interns = lf.interns;
    let types = &interns.types;
    let mut local = PerFuncImmutAudit::default();

    // Build fast per-function ValueId -> defining OpKind map for StoreThrough tracing.
    let mut defs: Vec<Option<&OpKind>> = vec![None; func.values.len()];
    let mut cell_store_counts: Vec<u32> = vec![0; func.cells.len()];
    let mut cell_addr_taken: Vec<bool> = vec![false; func.cells.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(r) = op.result {
                if let Some(slot) = defs.get_mut(r.0 as usize) {
                    *slot = Some(&op.kind);
                }
            }
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    if let Some(c) = cell_store_counts.get_mut(cell.0 as usize) {
                        *c = c.saturating_add(1);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(a) = cell_addr_taken.get_mut(cell.0 as usize) {
                        *a = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Any address-taken cell that may be stored more than once (or stored outside bb0 before
    // borrows) could overwrite the cell's value while a reference exists.
    let mut cell_stored_outside_bb0_prefix: Vec<bool> = vec![false; func.cells.len()];
    for (bi, block) in func.blocks.iter().enumerate() {
        let mut seen_borrow = false;
        for op in block.all_ops() {
            if matches!(
                op.kind,
                OpKind::BorrowView {
                    root: Root::Cell(_),
                    ..
                } | OpKind::RawView {
                    root: Root::Cell(_),
                    ..
                }
            ) {
                seen_borrow = true;
            }
            if let OpKind::CellStore { cell, .. } = op.kind {
                if bi != 0 || seen_borrow {
                    if let Some(flag) = cell_stored_outside_bb0_prefix.get_mut(cell.0 as usize) {
                        *flag = true;
                    }
                }
            }
        }
    }
    for (ci, cell) in func.cells.iter().enumerate() {
        if cell_addr_taken[ci] && (cell_store_counts[ci] > 1 || cell_stored_outside_bb0_prefix[ci])
        {
            local.type_overwritten_via_ref.insert(types.peeled(cell.ty));
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            if !scan_op_for_immut_fields(
                func,
                types,
                interns,
                op,
                &defs,
                name_to_idx,
                repr_bodies,
                &mut local.directly_mutated_fields,
                &mut local.type_overwritten_via_ref,
                &mut local.stored_field_val_types,
                &mut local.type_mutated_internally,
            ) {
                let msg = explain.then(|| {
                    format!(
                        "[field_effects] fail_closed fn={} op={:?}",
                        lf.name.as_str(),
                        op.kind,
                    )
                });
                return Err(msg);
            }
        }
    }

    Ok(local)
}

fn register_type_table(
    types: &TypeTable,
    interns: &Interns,
    shapes: &mut BTreeMap<TypeId, StructShape>,
    by_value_children: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) {
    for desc in types.iter() {
        let raw_id = desc.id;
        let peeled = types.peeled(raw_id);
        if peeled != raw_id {
            continue;
        }
        if is_unsafe_cell_descriptor(desc, interns) || desc.boundary_kind() != BoundaryKind::None {
            type_mutated_internally.insert(peeled);
        }
        match &desc.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, meta, .. } => {
                    let is_stdlib_container = meta.candidate != StructCandidate::None;
                    let is_unsafe_cell = is_unsafe_cell_descriptor(desc, interns);
                    let disqualified = is_stdlib_container
                        || is_unsafe_cell
                        || desc.boundary_kind() != BoundaryKind::None;
                    if matches!(
                        meta.candidate,
                        StructCandidate::Vec(_)
                            | StructCandidate::String
                            | StructCandidate::BTreeMap(_)
                            | StructCandidate::RefCell
                            | StructCandidate::Mutex
                            | StructCandidate::RwLock
                    ) {
                        type_mutated_internally.insert(peeled);
                    }
                    let field_tys: Vec<TypeId> =
                        fields.iter().map(|f| types.peeled(f.ty)).collect();
                    if !matches!(
                        meta.candidate,
                        StructCandidate::Box(_)
                            | StructCandidate::Rc(_)
                            | StructCandidate::Arc(_)
                            | StructCandidate::Vec(_)
                    ) {
                        let entry = by_value_children.entry(peeled).or_default();
                        for &fty in &field_tys {
                            entry.insert(fty);
                        }
                    }
                    shapes
                        .entry(peeled)
                        .and_modify(|s| s.disqualified_container |= disqualified)
                        .or_insert(StructShape {
                            fields: field_tys,
                            disqualified_container: disqualified,
                        });
                }
                AdtKind::Enum { variants, .. } => {
                    let entry = by_value_children.entry(peeled).or_default();
                    for v in variants {
                        for f in &v.fields {
                            entry.insert(types.peeled(f.ty));
                        }
                    }
                }
                AdtKind::Union { fields, .. } => {
                    type_mutated_internally.insert(peeled);
                    let entry = by_value_children.entry(peeled).or_default();
                    for f in fields {
                        entry.insert(types.peeled(f.ty));
                    }
                }
                AdtKind::Opaque => {
                    type_mutated_internally.insert(peeled);
                }
            },
            TypeKind::Tuple(elems) => {
                let field_tys: Vec<TypeId> = elems.iter().map(|&t| types.peeled(t)).collect();
                by_value_children
                    .entry(peeled)
                    .or_default()
                    .extend(field_tys.iter().copied());
                shapes.entry(peeled).or_insert(StructShape {
                    fields: field_tys,
                    disqualified_container: false,
                });
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                let field_tys: Vec<TypeId> = upvars.iter().map(|&t| types.peeled(t)).collect();
                by_value_children
                    .entry(peeled)
                    .or_default()
                    .extend(field_tys.iter().copied());
                shapes.entry(peeled).or_insert(StructShape {
                    fields: field_tys,
                    disqualified_container: false,
                });
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                by_value_children
                    .entry(peeled)
                    .or_default()
                    .insert(types.peeled(*element));
            }
            TypeKind::Coroutine(coro) => {
                type_mutated_internally.insert(peeled);
                let entry = by_value_children.entry(peeled).or_default();
                for sl in &coro.saved_locals {
                    entry.insert(types.peeled(sl.ty));
                }
            }
            TypeKind::Opaque | TypeKind::Dynamic { .. } | TypeKind::Foreign(_) => {
                type_mutated_internally.insert(peeled);
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
        }
    }
}

/// Scans one op for potential field mutations. Returns `false` to fail closed (aborting
/// `immutable_fields`) when an untyped/opaque mutation cannot be localized to a specific type.
#[expect(
    clippy::too_many_arguments,
    reason = "internal immutable-field op scanner updating mutation sets"
)]
fn scan_op_for_immut_fields(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    op: &Op,
    defs: &[Option<&OpKind>],
    name_to_idx: &BTreeMap<&str, usize>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    directly_mutated_fields: &mut BTreeSet<(TypeId, u32)>,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    stored_field_val_types: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) -> bool {
    match &op.kind {
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            let base_ty = types.peeled(func.values[*base].ty);
            if variant.is_none() {
                directly_mutated_fields.insert((base_ty, *field));
            } else {
                type_mutated_internally.insert(base_ty);
            }
            stored_field_val_types.insert(types.peeled(func.values[*v].ty));
        }
        OpKind::SetDiscriminant { base, .. } => {
            let peeled = types.peeled(func.values[*base].ty);
            type_mutated_internally.insert(peeled);
            if !types.is_indirect(peeled) {
                type_overwritten_via_ref.insert(peeled);
            }
        }
        OpKind::StoreThrough { ptr, v } => {
            if !classify_store_through_mutation(
                func,
                types,
                defs,
                *ptr,
                *v,
                directly_mutated_fields,
                type_overwritten_via_ref,
                stored_field_val_types,
                type_mutated_internally,
            ) {
                return false;
            }
        }
        OpKind::RawView { root, path, .. } => {
            if let Some(target_ty) = resolve_path_target_ty(func, types, Some(defs), *root, path) {
                type_overwritten_via_ref.insert(types.peeled(target_ty));
                if let Some((parent_ty, field_idx)) =
                    resolve_path_final_struct_field(func, types, Some(defs), *root, path)
                {
                    directly_mutated_fields.insert((parent_ty, field_idx));
                }
            } else if let Some(target_ty) = op
                .result
                .and_then(|r| types.pointee(func.values[r].ty))
                .filter(|&pt| !is_opaque_or_missing_ty(types, types.peeled(pt)))
            {
                type_overwritten_via_ref.insert(types.peeled(target_ty));
            } else {
                return false;
            }
        }
        OpKind::Cast {
            kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerWithExposedProvenance,
            from,
            to,
            ..
        } => {
            let from_pt = types.pointee(*from).map(|t| types.peeled(t));
            let to_pt = types.pointee(*to).map(|t| types.peeled(t));
            if from_pt != to_pt {
                if let Some(t) = from_pt {
                    type_overwritten_via_ref.insert(t);
                }
                if let Some(t) = to_pt {
                    type_overwritten_via_ref.insert(t);
                }
            }
        }
        OpKind::Intrinsic {
            name,
            args,
            fallback,
            ..
        } => {
            let Some(iname) = interns.str(*name) else {
                return false;
            };
            if matches!(iname, "transmute" | "transmute_unchecked") {
                let from_pt = args
                    .first()
                    .and_then(|&a| types.pointee(func.values[a].ty))
                    .map(|t| types.peeled(t));
                let to_pt = op
                    .result
                    .and_then(|r| types.pointee(func.values[r].ty))
                    .map(|t| types.peeled(t));
                if from_pt != to_pt {
                    if let Some(t) = from_pt {
                        type_overwritten_via_ref.insert(t);
                    }
                    if let Some(t) = to_pt {
                        type_overwritten_via_ref.insert(t);
                    }
                }
            } else if is_pure_or_read_intrinsic(iname) {
                // Pure or read-only intrinsic cannot mutate struct fields.
            } else if is_mem_write_intrinsic(iname) {
                let dest_args: &[mires_jir_ssa::repr::ValueId] =
                    if iname == "typed_swap_nonoverlapping" {
                        &args[..args.len().min(2)]
                    } else if matches!(iname, "copy" | "copy_nonoverlapping") {
                        args.get(1..2).unwrap_or(&[])
                    } else {
                        &args[..args.len().min(1)]
                    };
                if dest_args.is_empty() {
                    return false;
                }
                for &dst in dest_args {
                    let pt = resolve_store_through_pointee(func, types, Some(defs), dst)
                        .or_else(|| deref_place_ty(types, func.values[dst].ty));
                    if let Some(pt) = pt {
                        type_overwritten_via_ref.insert(types.peeled(pt));
                    } else {
                        return false;
                    }
                }
            } else if is_atomic_write_intrinsic(iname) {
                let Some(&dst) = args.first() else {
                    return false;
                };
                let pt = resolve_store_through_pointee(func, types, Some(defs), dst)
                    .or_else(|| deref_place_ty(types, func.values[dst].ty));
                if let Some(pt) = pt {
                    type_overwritten_via_ref.insert(types.peeled(pt));
                } else {
                    return false;
                }
            } else if iname == "const_eval_select" {
                let Some(rt_name) =
                    resolve_const_eval_select_runtime_callee(func, types, interns, args)
                else {
                    return false;
                };
                if !name_to_idx.contains_key(rt_name)
                    && !repr_bodies
                        .get(rt_name)
                        .is_some_and(NativeBody::is_inert_stub)
                {
                    return false;
                }
            } else if !intrinsic_has_effectful_native_lowering(iname) {
                let Some(fb_name) = fallback.as_ref().and_then(|fb| interns.str(fb.link_name))
                else {
                    return false;
                };
                if !name_to_idx.contains_key(fb_name)
                    && !repr_bodies
                        .get(fb_name)
                        .is_some_and(NativeBody::is_inert_stub)
                {
                    return false;
                }
            } else {
                return false;
            }
        }
        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => {
            match semantic {
                CallSemantic::Standard(std_op) => {
                    record_std_op_field_mutations(
                        func,
                        types,
                        *std_op,
                        args,
                        op.result,
                        type_overwritten_via_ref,
                        type_mutated_internally,
                    );
                }
                CallSemantic::Host(_) => {
                    if classify_pure_js_string_op(func, types, interns, semantic, args, op.result)
                        .is_none()
                    {
                        for &arg in args {
                            if let Some(pt) = types.pointee(func.values[arg].ty) {
                                type_overwritten_via_ref.insert(types.peeled(pt));
                            }
                        }
                    }
                }
                CallSemantic::Ordinary | CallSemantic::RawParts | CallSemantic::GlobalAllocator => {
                }
            }
            if let RCallee::Foreign { .. } = callee {
                for &arg in args {
                    if let Some(pt) = types.pointee(func.values[arg].ty) {
                        type_overwritten_via_ref.insert(types.peeled(pt));
                    }
                }
            }
        }
        OpKind::Host { args, .. } => {
            for &arg in args {
                if let Some(pt) = types.pointee(func.values[arg].ty) {
                    type_overwritten_via_ref.insert(types.peeled(pt));
                }
            }
        }
        OpKind::NativeMap(nmap) => scan_native_map_for_immut_fields(
            func,
            types,
            nmap,
            type_overwritten_via_ref,
            type_mutated_internally,
        ),
        OpKind::NativeRc(rc) => {
            return scan_native_rc_for_immut_fields(
                func,
                types,
                rc,
                type_overwritten_via_ref,
                type_mutated_internally,
            );
        }
        OpKind::NativeVec(nv) => {
            return scan_native_vec_for_immut_fields(
                func,
                types,
                nv,
                op.result,
                type_overwritten_via_ref,
                type_mutated_internally,
            );
        }
        OpKind::SoaVec(soa) => {
            return scan_soa_vec_for_immut_fields(
                func,
                types,
                defs,
                soa,
                op.result,
                type_overwritten_via_ref,
                type_mutated_internally,
            );
        }
        _ => {}
    }
    true
}

fn scan_native_map_for_immut_fields(
    func: &Func,
    types: &TypeTable,
    nmap: &mires_jir_ssa::repr::NativeMapOp,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) {
    match &nmap.action {
        NativeMapAction::SlotWriteVal { val, .. } | NativeMapAction::Insert { val, .. } => {
            type_overwritten_via_ref.insert(types.peeled(func.values[*val].ty));
        }
        NativeMapAction::Remove { map, .. } | NativeMapAction::Clear { map } => {
            let mty = func.values[*map].ty;
            type_mutated_internally.insert(types.peeled(types.pointee(mty).unwrap_or(mty)));
        }
        _ => {}
    }
}

fn scan_native_vec_for_immut_fields(
    func: &Func,
    types: &TypeTable,
    nv: &NativeVecOp,
    result: Option<ValueId>,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) -> bool {
    if nv.effects().calls_unknown() || nv.effects().host_visible() {
        return false;
    }
    let mut buf = [ValueId(0); 3];
    let args = nv.action.args_buf(&mut buf);
    record_std_op_field_mutations(
        func,
        types,
        nv.action.std_op(),
        args,
        result,
        type_overwritten_via_ref,
        type_mutated_internally,
    );
    true
}

fn scan_soa_vec_for_immut_fields(
    func: &Func,
    types: &TypeTable,
    defs: &[Option<&OpKind>],
    soa: &SoaVecOp,
    result: Option<ValueId>,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) -> bool {
    if soa.effects().calls_unknown() {
        return false;
    }
    let mut buf = [ValueId(0); 3];
    let args = soa.action.args_buf(&mut buf);
    if let Some(std_op) = soa.action.std_op() {
        record_std_op_field_mutations(
            func,
            types,
            std_op,
            args,
            result,
            type_overwritten_via_ref,
            type_mutated_internally,
        );
    } else if let Some(iname) = soa.action.intrinsic_name() {
        if is_pure_or_read_intrinsic(iname) {
            // Pure or read-only SoA intrinsic cannot mutate struct fields.
        } else if is_mem_write_intrinsic(iname) {
            let dest_args: &[ValueId] = if iname == "typed_swap_nonoverlapping" {
                &args[..args.len().min(2)]
            } else if matches!(iname, "copy" | "copy_nonoverlapping") {
                args.get(1..2).unwrap_or(&[])
            } else {
                &args[..args.len().min(1)]
            };
            if dest_args.is_empty() {
                return false;
            }
            for &dst in dest_args {
                let pt = resolve_store_through_pointee(func, types, Some(defs), dst)
                    .or_else(|| deref_place_ty(types, func.values[dst].ty));
                if let Some(pt) = pt {
                    type_overwritten_via_ref.insert(types.peeled(pt));
                } else {
                    return false;
                }
            }
        } else {
            return false;
        }
    }
    true
}

fn scan_native_rc_for_immut_fields(
    func: &Func,
    types: &TypeTable,
    rc: &NativeRcOp,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) -> bool {
    if rc.effects().calls_unknown() || rc.effects().host_visible() {
        return false;
    }
    let mark_pointee_overwritten = |set: &mut BTreeSet<TypeId>| {
        set.insert(types.peeled(rc.meta.pointee_ty));
        if let NativeRcPointeeShape::Slice { elem_ty } = rc.meta.pointee {
            set.insert(types.peeled(elem_ty));
        }
    };
    let mark_handle_mutated = |set: &mut BTreeSet<TypeId>| {
        if let Some(hty) = rc.meta.handle_ty {
            set.insert(types.peeled(hty));
        }
    };
    match &rc.action {
        NativeRcAction::GetMutUnchecked { .. }
        | NativeRcAction::TryTake { .. }
        | NativeRcAction::AsPtr { .. }
        | NativeRcAction::IntoRaw { .. }
        | NativeRcAction::WeakAsPtr { .. }
        | NativeRcAction::WeakIntoRaw { .. } => {
            mark_pointee_overwritten(type_overwritten_via_ref);
            mark_handle_mutated(type_mutated_internally);
        }
        NativeRcAction::DetachWeak { .. } => {
            mark_pointee_overwritten(type_overwritten_via_ref);
            mark_handle_mutated(type_mutated_internally);
            if let Some(hty) = rc.meta.handle_ty {
                type_overwritten_via_ref.insert(types.peeled(hty));
            }
        }
        NativeRcAction::NewCyclicInit { val, .. } => {
            mark_pointee_overwritten(type_overwritten_via_ref);
            type_overwritten_via_ref.insert(types.peeled(func.values[*val].ty));
            mark_handle_mutated(type_mutated_internally);
        }
        NativeRcAction::FromVec { vec } => {
            type_mutated_internally.insert(types.peeled(func.values[*vec].ty));
        }
        NativeRcAction::FromString { s } => {
            type_mutated_internally.insert(types.peeled(func.values[*s].ty));
        }
        NativeRcAction::Clone { .. }
        | NativeRcAction::Drop { .. }
        | NativeRcAction::Downgrade { .. }
        | NativeRcAction::WeakClone { .. }
        | NativeRcAction::WeakDrop { .. }
        | NativeRcAction::WeakUpgrade { .. }
        | NativeRcAction::IncStrong { .. }
        | NativeRcAction::DecStrong { .. } => {
            if !rc.effects().is_pure() {
                mark_handle_mutated(type_mutated_internally);
            }
        }
        NativeRcAction::New { .. }
        | NativeRcAction::FromSliceCopy { .. }
        | NativeRcAction::FromStr { .. }
        | NativeRcAction::NewCyclicAlloc
        | NativeRcAction::WeakNew
        | NativeRcAction::DowncastUnchecked { .. }
        | NativeRcAction::Deref { .. }
        | NativeRcAction::StrongCount { .. }
        | NativeRcAction::WeakCount { .. }
        | NativeRcAction::IsUnique { .. }
        | NativeRcAction::PtrEq { .. }
        | NativeRcAction::WeakStrongCount { .. }
        | NativeRcAction::WeakWeakCount { .. }
        | NativeRcAction::WeakPtrEq { .. }
        | NativeRcAction::FromRaw { .. }
        | NativeRcAction::WeakFromRaw { .. } => {}
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal StoreThrough field-vs-whole-type classifier"
)]
fn classify_store_through_mutation(
    func: &Func,
    types: &TypeTable,
    defs: &[Option<&OpKind>],
    ptr: mires_jir_ssa::repr::ValueId,
    val: mires_jir_ssa::repr::ValueId,
    directly_mutated_fields: &mut BTreeSet<(TypeId, u32)>,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    stored_field_val_types: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) -> bool {
    let mut cur = ptr;
    for _ in 0..8 {
        match defs.get(cur.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
            Some(OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }) if matches!(path.as_slice(), [Proj::Deref]) => cur = *inner,
            Some(OpKind::BorrowView { root, path, .. }) => {
                // Walk path to see whether this store writes a single struct field or an enum
                // variant payload, without overwriting the enclosing struct as a whole.
                if let Some(outcome) =
                    trace_borrow_store_target(func, types, Some(defs), *root, path)
                {
                    match outcome {
                        BorrowStoreTarget::StructField { parent_ty, field } => {
                            directly_mutated_fields.insert((parent_ty, field));
                            stored_field_val_types.insert(types.peeled(func.values[val].ty));
                            return true;
                        }
                        BorrowStoreTarget::EnumVariantPayload {
                            enum_ty,
                            inner_field,
                            written_ty,
                        } => {
                            type_mutated_internally.insert(enum_ty);
                            if let Some((parent_ty, field)) = inner_field {
                                directly_mutated_fields.insert((parent_ty, field));
                            }
                            stored_field_val_types.insert(types.peeled(func.values[val].ty));
                            if let Some(wty) = written_ty {
                                type_overwritten_via_ref.insert(wty);
                            }
                            return true;
                        }
                        BorrowStoreTarget::UnionOverwrite(union_ty) => {
                            type_overwritten_via_ref.insert(union_ty);
                            type_overwritten_via_ref.insert(types.peeled(func.values[val].ty));
                            return true;
                        }
                    }
                }
                break;
            }
            _ => break,
        }
    }

    let val_ty = func.values[val].ty;
    let Some(pointee) = resolve_store_through_pointee(func, types, Some(defs), ptr) else {
        return false;
    };
    let peeled_pt = types.peeled(pointee);
    let peeled_val = types.peeled(val_ty);
    if peeled_pt != peeled_val {
        // Subslice array/slice store (`[T; N]` vs `[T; M]` / `[T]` with matching element type):
        // record both container types and the element type as overwritten.
        let matching_seq_elem = match (
            types.get(peeled_pt).map(|d| &d.kind),
            types.get(peeled_val).map(|d| &d.kind),
        ) {
            (
                Some(TypeKind::Array { element: e1, .. } | TypeKind::Slice(e1)),
                Some(TypeKind::Array { element: e2, .. } | TypeKind::Slice(e2)),
            ) if types.peeled(*e1) == types.peeled(*e2) => Some(types.peeled(*e1)),
            _ => None,
        };
        if let Some(elem_ty) = matching_seq_elem {
            type_overwritten_via_ref.insert(peeled_pt);
            type_overwritten_via_ref.insert(peeled_val);
            type_overwritten_via_ref.insert(elem_ty);
            return true;
        }
        // Untyped or type-punned write through a mismatched pointer -> fail closed.
        return false;
    }
    type_overwritten_via_ref.insert(peeled_pt);
    true
}

/// Resolves the pointee type of a `Proj::Deref` step: handles `&T`, `&mut T`, `*const T`,
/// `*mut T`, single-field pointer wrappers (`Unique<T>`, `NonNull<T>`, `Pin<P>`), and `Box<T>`.
fn deref_place_ty(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    if let Some(pt) = types.pointee(ty) {
        return Some(pt);
    }
    if let Some(pt) = crate::analysis::heap::peel_ptr_pointee(types, ty) {
        return Some(pt);
    }
    if let Some(TypeKind::Adt {
        args,
        kind: AdtKind::Struct { meta, .. },
        ..
    }) = types.get(types.peeled(ty)).map(|d| &d.kind)
    {
        if matches!(meta.candidate, StructCandidate::Box(_)) {
            return args.first().copied();
        }
    }
    None
}

/// Resolves the pointee type written by `StoreThrough { ptr, .. }`, including synthetic
/// `BorrowView`/`RawView` handles whose `ValueDef.ty` carries a non-pointer placeholder type.
fn resolve_store_through_pointee(
    func: &Func,
    types: &TypeTable,
    defs: Option<&[Option<&OpKind>]>,
    ptr: mires_jir_ssa::repr::ValueId,
) -> Option<TypeId> {
    if let Some(pt) = types.pointee(func.values[ptr].ty) {
        return Some(pt);
    }
    let mut cur = ptr;
    for _ in 0..8 {
        let def = match defs {
            Some(map) => map.get(cur.0 as usize).copied().flatten(),
            None => find_def_op(func, cur),
        };
        match def {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
            Some(OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) => {
                return resolve_path_target_ty(func, types, defs, *root, path);
            }
            _ => return None,
        }
    }
    None
}

enum BorrowStoreTarget {
    StructField {
        parent_ty: TypeId,
        field: u32,
    },
    EnumVariantPayload {
        enum_ty: TypeId,
        inner_field: Option<(TypeId, u32)>,
        written_ty: Option<TypeId>,
    },
    UnionOverwrite(TypeId),
}

/// Flattens chained `BorrowView`/`RawView` projections across leading `Proj::Deref` steps using
/// an optional pre-indexed `defs` table so synthetic views (whose `ValueDef.ty` is non-pointer)
/// resolve cleanly through outer `[Proj::Deref, ...]` views.
fn flatten_view_chain_with_defs(
    func: &Func,
    defs: Option<&[Option<&OpKind>]>,
    root: Root,
    path: &[Proj],
) -> (Root, Vec<Proj>) {
    let mut cur_root = root;
    let mut cur_path = path.to_vec();
    for _ in 0..16 {
        let Root::Value(mut inner) = cur_root else {
            break;
        };
        if cur_path.first() != Some(&Proj::Deref) {
            break;
        }
        let mut link_view = None;
        for _ in 0..8 {
            let def = match defs {
                Some(map) => map.get(inner.0 as usize).copied().flatten(),
                None => find_def_op(func, inner),
            };
            match def {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => inner = *src,
                Some(OpKind::BorrowView {
                    root: ir, path: ip, ..
                })
                | Some(OpKind::RawView {
                    root: ir, path: ip, ..
                }) => {
                    link_view = Some((*ir, ip.as_slice()));
                    break;
                }
                _ => break,
            }
        }
        let Some((ir, ip)) = link_view else {
            break;
        };
        let mut merged = Vec::with_capacity(ip.len() + cur_path.len() - 1);
        merged.extend_from_slice(ip);
        merged.extend_from_slice(&cur_path[1..]);
        cur_root = ir;
        cur_path = merged;
    }
    (cur_root, cur_path)
}

fn trace_borrow_store_target(
    func: &Func,
    types: &TypeTable,
    defs: Option<&[Option<&OpKind>]>,
    root: Root,
    path: &[Proj],
) -> Option<BorrowStoreTarget> {
    let (root, flat_path) = flatten_view_chain_with_defs(func, defs, root, path);
    let path = flat_path.as_slice();
    if path.is_empty() {
        return None;
    }
    let mut cur = match root {
        Root::Cell(c) => func.cells.get(c)?.ty,
        Root::Value(v) => func.values.get(v)?.ty,
    };
    let mut downcast_enum: Option<TypeId> = None;
    let mut deref_after_downcast = false;

    for (idx, step) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        let peeled_cur = types.peeled(cur);
        if types.crosses_transparent_union(cur)
            || matches!(
                types.get(peeled_cur).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
        {
            return Some(BorrowStoreTarget::UnionOverwrite(peeled_cur));
        }
        match step {
            Proj::Deref => {
                if downcast_enum.is_some() {
                    deref_after_downcast = true;
                }
                cur = deref_place_ty(types, cur)?;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match types.get(peeled_cur).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return None,
                };
            }
            Proj::Downcast { .. } => {
                if downcast_enum.is_none() {
                    downcast_enum = Some(peeled_cur);
                }
            }
            Proj::Field { field, ty } => {
                if is_last {
                    let is_non_union_record = types.get(peeled_cur).is_some_and(|d| {
                        matches!(
                            d.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            } | TypeKind::Tuple(_)
                                | TypeKind::Closure { .. }
                        )
                    });
                    if let Some(enum_ty) = downcast_enum {
                        // Writing a direct variant field of `enum_ty` mutates the enum internally
                        // without reassigning the parent struct's slot; writing a field of a
                        // nested struct inside the variant (or behind a deref) ALSO mutates
                        // `(peeled_cur, field)` directly.
                        let inner_field = if (peeled_cur != enum_ty || deref_after_downcast)
                            && is_non_union_record
                        {
                            Some((peeled_cur, *field))
                        } else if peeled_cur == enum_ty && !deref_after_downcast {
                            None
                        } else {
                            return None;
                        };
                        return Some(BorrowStoreTarget::EnumVariantPayload {
                            enum_ty,
                            inner_field,
                            written_ty: None,
                        });
                    }
                    return is_non_union_record.then_some(BorrowStoreTarget::StructField {
                        parent_ty: peeled_cur,
                        field: *field,
                    });
                }
                cur = *ty;
            }
            Proj::Subslice { .. } => return None,
        }
    }
    downcast_enum.map(|enum_ty| BorrowStoreTarget::EnumVariantPayload {
        enum_ty,
        inner_field: None,
        written_ty: Some(types.peeled(cur)),
    })
}

fn resolve_path_target_ty(
    func: &Func,
    types: &TypeTable,
    defs: Option<&[Option<&OpKind>]>,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let (root, flat_path) = flatten_view_chain_with_defs(func, defs, root, path);
    let mut cur = match root {
        Root::Cell(c) => func.cells.get(c)?.ty,
        Root::Value(v) => func.values.get(v)?.ty,
    };
    for step in &flat_path {
        let peeled_cur = types.peeled(cur);
        match step {
            Proj::Deref => cur = deref_place_ty(types, cur)?,
            Proj::Field { ty, .. } => cur = *ty,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match types.get(peeled_cur).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return None,
                };
            }
            Proj::Downcast { .. } => {}
            Proj::Subslice { .. } => {
                if !matches!(
                    types.get(peeled_cur).map(|d| &d.kind),
                    Some(TypeKind::Slice(_) | TypeKind::Array { .. })
                ) {
                    return None;
                }
            }
        }
    }
    Some(cur)
}

fn resolve_path_final_struct_field(
    func: &Func,
    types: &TypeTable,
    defs: Option<&[Option<&OpKind>]>,
    root: Root,
    path: &[Proj],
) -> Option<(TypeId, u32)> {
    let (root, flat_path) = flatten_view_chain_with_defs(func, defs, root, path);
    let (Proj::Field { field, .. }, prefix) = flat_path.split_last()? else {
        return None;
    };
    if prefix.iter().any(|p| matches!(p, Proj::Downcast { .. })) {
        return None;
    }
    let parent = resolve_path_target_ty(func, types, defs, root, prefix)?;
    let peeled = types.peeled(parent);
    let is_record = types.get(peeled).is_some_and(|d| {
        matches!(
            d.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
                | TypeKind::Closure { .. }
        )
    });
    is_record.then_some((peeled, *field))
}

fn record_std_op_field_mutations(
    func: &Func,
    types: &TypeTable,
    op: StandardOperation,
    args: &[mires_jir_ssa::repr::ValueId],
    result: Option<mires_jir_ssa::repr::ValueId>,
    type_overwritten_via_ref: &mut BTreeSet<TypeId>,
    type_mutated_internally: &mut BTreeSet<TypeId>,
) {
    use StandardOperation as SO;

    let mark_arg_pointee = |idx: usize, set: &mut BTreeSet<TypeId>| {
        if let Some(&a) = args.get(idx) {
            if let Some(pt) = types.pointee(func.values[a].ty) {
                set.insert(types.peeled(pt));
            }
        }
    };
    let mark_slice_elem = |ty: TypeId, set: &mut BTreeSet<TypeId>| {
        let pt = types.pointee(ty).unwrap_or(ty);
        if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
            types.get(types.peeled(pt)).map(|d| &d.kind)
        {
            set.insert(types.peeled(*elem));
        }
    };

    match op {
        // Whole-value swaps/replaces overwrite the referenced value itself.
        SO::VecReplace | SO::VecMemSwap | SO::PtrSwapNonOverlapping => {
            mark_arg_pointee(0, type_overwritten_via_ref);
            mark_arg_pointee(1, type_overwritten_via_ref);
        }
        SO::RefCellReplace => {
            mark_arg_pointee(0, type_mutated_internally);
            if let Some(&val) = args.get(1) {
                type_overwritten_via_ref.insert(types.peeled(func.values[val].ty));
            }
        }
        SO::SliceSwap
        | SO::SliceCopyFromSlice
        | SO::SliceReverse
        | SO::SliceRevSwap
        | SO::SliceSort
        | SO::SliceSortCmp => {
            if let Some(&a0) = args.first() {
                mark_slice_elem(func.values[a0].ty, type_overwritten_via_ref);
            }
        }
        SO::CellSwap => {
            mark_arg_pointee(0, type_mutated_internally);
            mark_arg_pointee(1, type_mutated_internally);
            mark_arg_pointee(0, type_overwritten_via_ref);
            mark_arg_pointee(1, type_overwritten_via_ref);
        }
        SO::SliceAlignTo => {
            if let Some(&a0) = args.first() {
                mark_slice_elem(func.values[a0].ty, type_overwritten_via_ref);
            }
            if let Some(r) = result {
                type_overwritten_via_ref.insert(types.peeled(func.values[r].ty));
            }
        }
        // Vec operations that mutate the Vec internally (and for element-shifting/removing ops,
        // may overwrite element slots in place).
        SO::VecPush
        | SO::VecPushMut
        | SO::VecReserve
        | SO::VecReserveExact
        | SO::VecShrinkToFit
        | SO::VecExtendFromSlice
        | SO::VecExtendFromVec
        | SO::VecExtendEncodeUtf16
        | SO::NativeVecReserve
        | SO::NativeVecReserveExact
        | SO::NativeVecTryReserve
        | SO::NativeVecTryReserveExact
        | SO::NativeVecShrinkTo
        | SO::NativeVecTryShrinkTo
        | SO::NativeVecGrowOne
        | SO::NativeVecPush
        | SO::NativeVecPushMut => {
            mark_arg_pointee(0, type_mutated_internally);
            if op == SO::VecExtendFromVec {
                mark_arg_pointee(1, type_mutated_internally);
            }
        }
        SO::VecPop
        | SO::VecClear
        | SO::VecTruncate
        | SO::VecResize
        | SO::VecRemove
        | SO::VecSwapRemove
        | SO::VecInsert
        | SO::VecSplitOff
        | SO::VecAppend
        | SO::NativeVecPop => {
            mark_arg_pointee(0, type_mutated_internally);
            if op == SO::VecAppend {
                mark_arg_pointee(1, type_mutated_internally);
            }
            if let Some(&a0) = args.first() {
                let pt = types
                    .pointee(func.values[a0].ty)
                    .unwrap_or(func.values[a0].ty);
                if let Some(elem) = crate::analysis::heap::global_vec_elem_ty(types, pt) {
                    type_overwritten_via_ref.insert(types.peeled(elem));
                }
            }
        }
        SO::StringPush
        | SO::StringPushStr
        | SO::StringClear
        | SO::NativeStrPush
        | SO::NativeStrPushStr
        | SO::NativeStrClear
        | SO::NativeStrTruncate
        | SO::NativeStrReserve
        | SO::NativeStrShrinkTo
        | SO::NativeStrPop
        | SO::NativeStrReplaceSlice
        | SO::NativeStrExtendWithin
        | SO::NativeStrCloneFrom
        | SO::BTreeMapClear
        | SO::BTreeMapInsert
        | SO::BTreeMapRemove => {
            mark_arg_pointee(0, type_mutated_internally);
        }
        _ => {}
    }
}

fn find_def_op(func: &Func, val: mires_jir_ssa::repr::ValueId) -> Option<&OpKind> {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(val) {
                return Some(&op.kind);
            }
        }
    }
    None
}

/// Returns `true` iff `semantic` is the compile-time `mires.host.nomemo` opt-out marker, which
/// takes zero arguments and lowers to zero JS statements (no `Vec`-resize or host side effects).
fn is_no_memo_host_marker(semantic: &CallSemantic, interns: &Interns) -> bool {
    matches!(
        semantic,
        CallSemantic::Host(HostPayload::Marker {
            section,
            helpers,
            ..
        }) if helpers.is_empty()
            && interns
                .str(*section)
                .and_then(HostIntrinsic::from_section)
                == Some(HostIntrinsic::NoMemo)
    )
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{AllocatorProvider, ItemKind};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, DirectItemRef, FnBody, InlineHint, ItemId, Signature,
        VtableBody, VtableMethod,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor,
        TypeId, TypeKind, TypeTable,
    };
    use mires_object::object::Linkage;

    use super::*;
    use crate::item::{LinkItem, LinkJir};

    const NO_ORIGIN: OriginId = OriginId(0);

    fn test_item_id(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn unit_ty() -> TypeId {
        TypeId(1)
    }
    fn u32_ty() -> TypeId {
        TypeId(2)
    }
    fn never_ty() -> TypeId {
        TypeId(3)
    }
    fn vec_a_ty() -> TypeId {
        TypeId(10)
    }
    fn ref_mut_vec_a_ty() -> TypeId {
        TypeId(11)
    }
    fn vec_b_ty() -> TypeId {
        TypeId(12)
    }
    fn ref_mut_vec_b_ty() -> TypeId {
        TypeId(13)
    }
    fn inner_ty() -> TypeId {
        TypeId(20)
    }
    fn ref_mut_inner_ty() -> TypeId {
        TypeId(21)
    }
    fn outer_ty() -> TypeId {
        TypeId(22)
    }
    fn ref_mut_outer_ty() -> TypeId {
        TypeId(23)
    }
    fn ref_mut_u32_ty() -> TypeId {
        TypeId(24)
    }
    fn dyn_trait_ty() -> TypeId {
        TypeId(30)
    }
    fn trait_def() -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash: 999,
        }
    }

    fn make_desc(id: TypeId, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        let layout = if matches!(kind, TypeKind::Dynamic { .. }) {
            LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap())
        } else if size == 0 {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap())
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect,
                shape: int.map_or(JsShape::Plain, JsShape::Int),
                ..JsFacts::plain(id)
            },
        }
    }

    fn build_base_interns() -> Interns {
        let mut interns = Interns::new();
        let f0_key = FieldKey::Name(interns.intern_str("f0"));
        let f1_key = FieldKey::Name(interns.intern_str("f1"));
        let s_vec = interns.intern_str("Vec");
        let s_inner = interns.intern_str("Inner");
        let s_outer = interns.intern_str("Outer");

        let mut table = TypeTable::default();
        table.insert(make_desc(unit_ty(), TypeKind::Tuple(Vec::new()), 0, false));
        table.insert(make_desc(
            u32_ty(),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        table.insert(make_desc(never_ty(), TypeKind::Never, 0, false));

        let make_vec = |id: TypeId, elem: TypeId| {
            let mut fields = IndexVec::new();
            fields.push(FieldDescriptor {
                key: f0_key,
                ty: u32_ty(),
                offset: 0,
            });
            make_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 100,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields,
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                12,
                true,
            )
        };
        table.insert(make_vec(vec_a_ty(), u32_ty()));
        table.insert(make_desc(
            ref_mut_vec_a_ty(),
            TypeKind::Reference {
                pointee: vec_a_ty(),
                mutable: true,
            },
            4,
            false,
        ));
        table.insert(make_vec(vec_b_ty(), inner_ty()));
        table.insert(make_desc(
            ref_mut_vec_b_ty(),
            TypeKind::Reference {
                pointee: vec_b_ty(),
                mutable: true,
            },
            4,
            false,
        ));

        let mut inner_fields = IndexVec::new();
        inner_fields.push(FieldDescriptor {
            key: f0_key,
            ty: u32_ty(),
            offset: 0,
        });
        inner_fields.push(FieldDescriptor {
            key: f1_key,
            ty: vec_a_ty(),
            offset: 4,
        });
        table.insert(make_desc(
            inner_ty(),
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: inner_fields,
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        table.insert(make_desc(
            ref_mut_inner_ty(),
            TypeKind::Reference {
                pointee: inner_ty(),
                mutable: true,
            },
            4,
            false,
        ));

        let mut outer_fields = IndexVec::new();
        outer_fields.push(FieldDescriptor {
            key: f0_key,
            ty: inner_ty(),
            offset: 0,
        });
        outer_fields.push(FieldDescriptor {
            key: f1_key,
            ty: u32_ty(),
            offset: 16,
        });
        table.insert(make_desc(
            outer_ty(),
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 22,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: outer_fields,
                    meta: StructMeta::default(),
                },
            },
            20,
            true,
        ));
        table.insert(make_desc(
            ref_mut_outer_ty(),
            TypeKind::Reference {
                pointee: outer_ty(),
                mutable: true,
            },
            4,
            false,
        ));
        table.insert(make_desc(
            ref_mut_u32_ty(),
            TypeKind::Reference {
                pointee: u32_ty(),
                mutable: true,
            },
            4,
            false,
        ));
        table.insert(make_desc(
            dyn_trait_ty(),
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def(),
                )),
                auto: Vec::new(),
            },
            0,
            false,
        ));

        interns.types = table;
        interns
    }

    fn dummy_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            arguments: args,
            result,
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        }
    }

    fn make_link_item(name: &str, id: u64, interns: Interns, body: Body) -> (JsName, LinkItem) {
        let js_name = JsName::new(name.to_owned());
        let linkage = Linkage::internal();
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            js_name.clone(),
            Some(test_item_id(id)),
        )
        .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(StrId(0)),
            Arc::new(interns),
        );
        let item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: format!("field_effects_test::{name}"),
            crate_name: "field_effects_test".to_owned(),
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            synthesized: None,
            jir,
        };
        (js_name, item)
    }

    fn dummy_fn_body(id: u64) -> Body {
        Body::Function(FnBody {
            item: test_item_id(id),
            semantic: BodySemantic::Ordinary,
            signature: dummy_sig(Vec::new(), unit_ty()),
            locals: Default::default(),
            blocks: Default::default(),
        })
    }

    fn make_unit(b: &mut FuncBuilder, bb: RBlockId) -> mires_jir_ssa::repr::ValueId {
        b.op(
            bb,
            OpKind::Aggregate {
                ty: unit_ty(),
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            unit_ty(),
            NO_ORIGIN,
        )
    }

    #[test]
    fn slot_vs_value_immutable_fields_distinguish_nested_mutation() {
        let interns = build_base_interns();
        let mut b = FuncBuilder::new(
            test_item_id(1),
            dummy_sig(vec![ref_mut_outer_ty(), u32_ty()], unit_ty()),
        );
        let p_outer = b.param(ref_mut_outer_ty(), NO_ORIGIN);
        let p_val = b.param(u32_ty(), NO_ORIGIN);
        let bb0 = FuncBuilder::ENTRY;
        let p_inner_f0 = b.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(p_outer),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: inner_ty(),
                    },
                    Proj::Field {
                        field: 0,
                        ty: u32_ty(),
                    },
                ],
                mutable: true,
            },
            ref_mut_u32_ty(),
            NO_ORIGIN,
        );
        b.effect(
            bb0,
            OpKind::StoreThrough {
                ptr: p_inner_f0,
                v: p_val,
            },
            NO_ORIGIN,
        );
        let p_vec = b.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(p_outer),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: inner_ty(),
                    },
                    Proj::Field {
                        field: 1,
                        ty: vec_a_ty(),
                    },
                ],
                mutable: true,
            },
            ref_mut_vec_a_ty(),
            NO_ORIGIN,
        );
        b.effect(
            bb0,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecPush),
                args: vec![p_vec, p_val],
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let u = make_unit(&mut b, bb0);
        b.terminate(bb0, RTerm::Return(Some(u)));
        let func = b.finish();

        let (name, item) = make_link_item("f_mut", 1, interns.clone(), dummy_fn_body(1));
        let mut table = BTreeMap::new();
        table.insert(name.clone(), item);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let live: BTreeSet<JsName> = [name.clone()].into_iter().collect();

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        assert!(fe.closed_world);
        assert!(fe.is_slot_immutable(&interns.types, outer_ty(), 0));
        assert!(!fe.is_value_immutable(&interns.types, outer_ty(), 0));
        assert!(fe.is_slot_immutable(&interns.types, outer_ty(), 1));
        assert!(fe.is_value_immutable(&interns.types, outer_ty(), 1));
        assert!(!fe.is_slot_immutable(&interns.types, inner_ty(), 0));
        assert!(!fe.is_value_immutable(&interns.types, inner_ty(), 0));
        assert!(fe.is_slot_immutable(&interns.types, inner_ty(), 1));
        assert!(!fe.is_value_immutable(&interns.types, inner_ty(), 1));

        let summary = fe.fn_effects.get(&name).unwrap();
        assert!(!summary.may_call_external);
        assert!(!summary.vec_resize.is_disjoint_from(vec_a_ty()));
        assert!(summary.vec_resize.is_disjoint_from(vec_b_ty()));
    }

    #[test]
    fn whole_struct_store_through_disqualifies_fields_fail_closed() {
        let interns = build_base_interns();
        let mut b = FuncBuilder::new(
            test_item_id(2),
            dummy_sig(vec![ref_mut_inner_ty(), inner_ty()], unit_ty()),
        );
        let p_ref = b.param(ref_mut_inner_ty(), NO_ORIGIN);
        let p_val = b.param(inner_ty(), NO_ORIGIN);
        let bb0 = FuncBuilder::ENTRY;
        b.effect(
            bb0,
            OpKind::StoreThrough {
                ptr: p_ref,
                v: p_val,
            },
            NO_ORIGIN,
        );
        let u = make_unit(&mut b, bb0);
        b.terminate(bb0, RTerm::Return(Some(u)));
        let func = b.finish();

        let (name, item) = make_link_item("f_overwrite", 2, interns.clone(), dummy_fn_body(2));
        let mut table = BTreeMap::new();
        table.insert(name.clone(), item);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let live: BTreeSet<JsName> = [name].into_iter().collect();

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        assert!(fe.closed_world);
        assert!(!fe.is_slot_immutable(&interns.types, outer_ty(), 0));
        assert!(!fe.is_slot_immutable(&interns.types, inner_ty(), 0));
        assert!(!fe.is_slot_immutable(&interns.types, inner_ty(), 1));
        assert!(fe.is_value_immutable(&interns.types, outer_ty(), 1));
    }

    #[test]
    fn diverging_panic_block_does_not_poison_vec_resize_or_external_call() {
        let mut interns = build_base_interns();
        let panic_sym = interns.intern_str("external_panic_handler");
        let mut b = FuncBuilder::new(test_item_id(3), dummy_sig(vec![u32_ty()], unit_ty()));
        let p_flag = b.param(u32_ty(), NO_ORIGIN);
        let bb0 = FuncBuilder::ENTRY;
        let bb_ok = b.block();
        let bb_panic = b.block();
        b.terminate(
            bb0,
            RTerm::Switch {
                scrut: p_flag,
                scrut_ty: u32_ty(),
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(bb_ok, Vec::new()),
                }],
                default: BlockTarget::new(bb_panic, Vec::new()),
            },
        );
        let u = make_unit(&mut b, bb_ok);
        b.terminate(bb_ok, RTerm::Return(Some(u)));
        b.effect(
            bb_panic,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    symbol: panic_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: Vec::new(),
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_panic, RTerm::Unreachable);
        let func = b.finish();

        let (name, item) = make_link_item("f_with_panic", 3, interns.clone(), dummy_fn_body(3));
        let mut table = BTreeMap::new();
        table.insert(name.clone(), item);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let live: BTreeSet<JsName> = [name.clone()].into_iter().collect();

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        let summary = fe.fn_effects.get(&name).unwrap();
        assert!(!summary.may_call_external);
        assert!(summary.vec_resize.is_disjoint_from(vec_a_ty()));
        assert!(summary.vec_resize.is_disjoint_from(vec_b_ty()));
    }

    #[test]
    fn recursive_scc_and_vtable_virtual_dispatch_propagate_vec_resize() {
        let mut interns = build_base_interns();
        let s_fa = interns.intern_str("f_a");
        let s_fb = interns.intern_str("f_b");
        let s_fimpl = interns.intern_str("f_impl");

        let f_a = {
            let mut b = FuncBuilder::new(test_item_id(10), dummy_sig(vec![], unit_ty()));
            let bb0 = FuncBuilder::ENTRY;
            let u = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(11),
                        link_name: s_fb,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let f_b = {
            let mut b = FuncBuilder::new(test_item_id(11), dummy_sig(vec![], unit_ty()));
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(10),
                        link_name: s_fa,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: dyn_trait_ty(),
                    },
                    semantic: CallSemantic::Ordinary,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let f_impl = {
            let mut b = FuncBuilder::new(
                test_item_id(12),
                dummy_sig(vec![ref_mut_vec_b_ty(), inner_ty()], unit_ty()),
            );
            let pv = b.param(ref_mut_vec_b_ty(), NO_ORIGIN);
            let pe = b.param(inner_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Call {
                    callee: RCallee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                    args: vec![pv, pe],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let vtable_body = Body::Vtable(VtableBody {
            item: test_item_id(13),
            concrete: inner_ty(),
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def(),
            )),
            drop_in_place: None,
            size: 16,
            align: NonZeroU64::new(4).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: test_item_id(12),
                link_name: s_fimpl,
            })],
        });

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (n, id, func) in [("f_a", 10, f_a), ("f_b", 11, f_b), ("f_impl", 12, f_impl)] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn.clone(), Ok(func));
            live.insert(jn);
        }
        let (vt_name, vt_item) = make_link_item("vt_inner", 13, interns.clone(), vtable_body);
        table.insert(vt_name.clone(), vt_item);
        live.insert(vt_name);

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        assert!(fe.is_callee_vec_resize_free(&interns, s_fa, &interns.types, vec_a_ty()));
        assert!(!fe.is_callee_vec_resize_free(&interns, s_fa, &interns.types, vec_b_ty()));
        assert!(fe.is_callee_vec_resize_free(&interns, s_fb, &interns.types, vec_a_ty()));
        assert!(!fe.is_callee_vec_resize_free(&interns, s_fb, &interns.types, vec_b_ty()));
    }

    #[test]
    fn custom_allocator_fails_closed() {
        let interns = build_base_interns();
        let mut b = FuncBuilder::new(
            test_item_id(20),
            dummy_sig(vec![ref_mut_vec_a_ty(), u32_ty()], unit_ty()),
        );
        let pv = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
        let pe = b.param(u32_ty(), NO_ORIGIN);
        let bb0 = FuncBuilder::ENTRY;
        b.effect(
            bb0,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecPush),
                args: vec![pv, pe],
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let u = make_unit(&mut b, bb0);
        b.terminate(bb0, RTerm::Return(Some(u)));
        let func = b.finish();

        let (name, item) = make_link_item("f_push", 20, interns.clone(), dummy_fn_body(20));
        let mut table = BTreeMap::new();
        table.insert(name.clone(), item);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let live: BTreeSet<JsName> = [name.clone()].into_iter().collect();

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, true);
        assert!(!fe.closed_world);
        assert!(!fe.is_slot_immutable(&interns.types, outer_ty(), 1));
        let summary = fe.fn_effects.get(&name).unwrap();
        assert!(summary.may_call_external);
        assert_eq!(summary.vec_resize, VecResizeEffect::Unknown);
    }

    #[test]
    fn virtual_calls_filter_by_signature_and_incomplete_slot_and_const_keeps_closed_world() {
        let mut interns = build_base_interns();
        let ref_mut_dyn_ty = TypeId(31);
        let ref_mut_inner_ty = TypeId(32);
        interns.types.insert(make_desc(
            ref_mut_dyn_ty,
            TypeKind::Reference {
                pointee: dyn_trait_ty(),
                mutable: true,
            },
            16,
            false,
        ));
        interns.types.insert(make_desc(
            ref_mut_inner_ty,
            TypeKind::Reference {
                pointee: inner_ty(),
                mutable: true,
            },
            8,
            false,
        ));
        let s_getter = interns.intern_str("f_getter");
        let s_effect = interns.intern_str("f_effect");
        let s_dead_slot0 = interns.intern_str("f_dead_slot0");
        let s_call_getter = interns.intern_str("f_call_getter");
        let s_call_effect = interns.intern_str("f_call_effect");

        // `f_getter(&mut Inner, &mut VecA) -> u32` does NOT resize VecA.
        let f_getter = {
            let mut b = FuncBuilder::new(
                test_item_id(30),
                dummy_sig(vec![ref_mut_inner_ty, ref_mut_vec_a_ty()], u32_ty()),
            );
            let _self_p = b.param(ref_mut_inner_ty, NO_ORIGIN);
            let _arg = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let c = b.op(
                bb0,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
                u32_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(c)));
            b.finish()
        };
        // `f_effect(&mut Inner, &mut VecA) -> ()` DOES resize VecA (different return type!).
        let f_effect = {
            let mut b = FuncBuilder::new(
                test_item_id(31),
                dummy_sig(vec![ref_mut_inner_ty, ref_mut_vec_a_ty()], unit_ty()),
            );
            let _self_p = b.param(ref_mut_inner_ty, NO_ORIGIN);
            let pv = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let zero = b.op(
                bb0,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty(),
                NO_ORIGIN,
            );
            b.effect(
                bb0,
                OpKind::Call {
                    callee: RCallee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                    args: vec![pv, zero],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };
        // `f_call_getter` calls Virtual slot 4 returning `u32`.
        let f_call_getter = {
            let mut b = FuncBuilder::new(
                test_item_id(32),
                dummy_sig(vec![ref_mut_dyn_ty, ref_mut_vec_a_ty()], u32_ty()),
            );
            let p_dyn = b.param(ref_mut_dyn_ty, NO_ORIGIN);
            let pv = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let r = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 4,
                        receiver: dyn_trait_ty(),
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![p_dyn, pv],
                    track_caller: CallerLocation::None,
                },
                u32_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(r)));
            b.finish()
        };
        // `f_call_effect` calls Virtual slot 4 returning `()`.
        let f_call_effect = {
            let mut b = FuncBuilder::new(
                test_item_id(33),
                dummy_sig(vec![ref_mut_dyn_ty, ref_mut_vec_a_ty()], unit_ty()),
            );
            let p_dyn = b.param(ref_mut_dyn_ty, NO_ORIGIN);
            let pv = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let r = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 4,
                        receiver: dyn_trait_ty(),
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![p_dyn, pv],
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(r)));
            b.finish()
        };

        // Two vtables sharing `trait_def()`: slot 3 (`call_once`) is unanalyzed (must only taint
        // slot 3, NOT slot 4!), while slot 4 has `f_getter` (-> u32) and `f_effect` (-> ()).
        let vt_getter = Body::Vtable(VtableBody {
            item: test_item_id(34),
            concrete: inner_ty(),
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def(),
            )),
            drop_in_place: None,
            size: 16,
            align: NonZeroU64::new(4).unwrap(),
            methods: vec![
                VtableMethod::Method(DirectItemRef {
                    item: test_item_id(99),
                    link_name: s_dead_slot0,
                }),
                VtableMethod::Method(DirectItemRef {
                    item: test_item_id(30),
                    link_name: s_getter,
                }),
            ],
        });
        let vt_effect = Body::Vtable(VtableBody {
            item: test_item_id(35),
            concrete: inner_ty(),
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def(),
            )),
            drop_in_place: None,
            size: 16,
            align: NonZeroU64::new(4).unwrap(),
            methods: vec![
                VtableMethod::Method(DirectItemRef {
                    item: test_item_id(99),
                    link_name: s_dead_slot0,
                }),
                VtableMethod::Method(DirectItemRef {
                    item: test_item_id(31),
                    link_name: s_effect,
                }),
            ],
        });

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (n, id, func) in [
            ("f_getter", 30, f_getter),
            ("f_effect", 31, f_effect),
            ("f_call_getter", 32, f_call_getter.clone()),
            ("f_call_effect", 33, f_call_effect.clone()),
        ] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn.clone(), Ok(func));
            live.insert(jn);
        }
        for (n, id, body) in [("vt_getter", 34, vt_getter), ("vt_effect", 35, vt_effect)] {
            let (jn, item) = make_link_item(n, id, interns.clone(), body);
            table.insert(jn.clone(), item);
            live.insert(jn);
        }
        // Also add a hoisted `ItemKind::Const` with no JIR interns: must NOT break `closed_world`.
        let hc_name = JsName::new("$hc_0".to_owned());
        table.insert(
            hc_name.clone(),
            LinkItem {
                name: hc_name.clone(),
                kind: ItemKind::Const,
                linkage: Linkage::internal(),
                js: "const $hc_0 = 0;".to_owned(),
                refs: BTreeSet::new(),
                crate_name: "field_effects_test".to_owned(),
                debug_path: String::new(),
                zombies: Vec::new(),
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: Default::default(),
            },
        );
        live.insert(hc_name);

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        assert!(
            fe.closed_world,
            "hoisted ItemKind::Const without JIR interns must not break closed_world"
        );
        assert!(
            fe.is_callee_vec_resize_free(&interns, s_call_getter, &interns.types, vec_a_ty()),
            "f_call_getter (-> u32) must not be polluted by f_effect (-> ()) or unanalyzed slot 3"
        );
        assert!(
            !fe.is_callee_vec_resize_free(&interns, s_call_effect, &interns.types, vec_a_ty()),
            "f_call_effect (-> ()) must see f_effect resizing VecA"
        );
        // `op_effect_summary` on the virtual call inside `f_call_getter` itself must also be exact.
        let getter_call_op = &f_call_getter.blocks[FuncBuilder::ENTRY].plain_ops[0];
        let op_eff = fe.op_effect_summary(
            &f_call_getter,
            &interns.types,
            Some(&interns),
            getter_call_op,
        );
        assert!(
            !op_eff.may_call_external && op_eff.vec_resize.is_disjoint_from(vec_a_ty()),
            "op_effect_summary on virtual getter call must stay VecA-resize-free: {op_eff:?}"
        );
        let effect_call_op = &f_call_effect.blocks[FuncBuilder::ENTRY].plain_ops[0];
        let eff_op_eff = fe.op_effect_summary(
            &f_call_effect,
            &interns.types,
            Some(&interns),
            effect_call_op,
        );
        assert!(
            !eff_op_eff.vec_resize.is_disjoint_from(vec_a_ty()),
            "op_effect_summary on virtual effect call must include VecA resize: {eff_op_eff:?}"
        );
    }

    #[test]
    fn synthetic_box_store_cold_path_and_default_alloc_foreign_symbols_preserve_closed_world() {
        let mut interns = build_base_interns();
        let box_u32_ty = TypeId(40);
        let s_box = interns.intern_str("Box");
        interns.types.insert(make_desc(
            box_u32_ty,
            TypeKind::Adt {
                def: test_item_id(40).definition,
                args: vec![u32_ty()],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        ));

        let s_cold_path = interns.intern_str("cold_path");
        let s_no_alloc_marker = interns.intern_str("__rust_no_alloc_shim_is_unstable_v2");
        let s_rust_alloc = interns.intern_str("__rust_alloc");
        let s_helper = interns.intern_str("f_alloc_and_box_init");

        // Function combining all three patterns from real `alloc`:
        // 1. `cold_path` intrinsic (`IntrinsicId::ColdPath`)
        // 2. `__rust_no_alloc_shim_is_unstable_v2` and `__rust_alloc` foreign calls
        // 3. Synthetic `BorrowView(box_v, [Deref])` whose `ValueDef.ty == u32` (not `&mut u32`)
        //    followed by `StoreThrough`
        let mut b = FuncBuilder::new(
            test_item_id(41),
            dummy_sig(vec![box_u32_ty, u32_ty()], unit_ty()),
        );
        let entry = FuncBuilder::ENTRY;
        let box_v = b.param(box_u32_ty, NO_ORIGIN);
        let val_v = b.param(u32_ty(), NO_ORIGIN);
        b.effect(
            entry,
            OpKind::Intrinsic {
                name: s_cold_path,
                types: Vec::new(),
                fallback: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: test_item_id(42).definition,
                    symbol: s_no_alloc_marker,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NoAllocShimMarker),
            },
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: test_item_id(43).definition,
                    symbol: s_rust_alloc,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::GlobalAllocator,
            },
            NO_ORIGIN,
        );
        // Synthetic view: result type is `u32` directly (not `&mut u32`).
        let synth_view = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(box_v),
                path: vec![Proj::Deref],
                mutable: true,
            },
            u32_ty(),
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: synth_view,
                v: val_v,
            },
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(None));
        let func = b.finish();

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let (jn, item) = make_link_item(
            "f_alloc_and_box_init",
            41,
            interns.clone(),
            dummy_fn_body(41),
        );
        table.insert(jn.clone(), item);
        funcs.insert(jn.clone(), Ok(func));
        live.insert(jn);

        // Default global allocator (`has_custom_allocator == false`):
        // - `closed_world` stays true
        // - `Outer.inner` (field 0) stays slot-immutable, while `u32` (overwritten through the
        //   synthetic Box deref view!) disqualifies `Outer.id` (field 1)
        // - `f_alloc_and_box_init` has NO external-call taint and NO VecA resize taint.
        let fe_default = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        assert!(
            fe_default.closed_world,
            "synthetic Box deref view + cold_path must keep closed_world=true"
        );
        assert!(
            fe_default.is_slot_immutable(&interns.types, outer_ty(), 0),
            "Outer.inner must stay slot-immutable"
        );
        assert!(
            !fe_default.is_slot_immutable(&interns.types, outer_ty(), 1),
            "Outer.id (u32) must be marked mutable because synthetic Box<u32> store wrote u32"
        );
        assert!(
            fe_default.is_callee_vec_resize_free(&interns, s_helper, &interns.types, vec_a_ty()),
            "default allocator + cold_path + Box<u32> init must stay VecA-resize-free"
        );

        // Negative control: with a custom global allocator (`has_custom_allocator == true`),
        // `__rust_alloc` MUST fail closed (`may_call_external = true`, not Vec-resize-free).
        let fe_custom = analyze(&table, &funcs, &BTreeMap::new(), &live, true);
        assert!(!fe_custom.closed_world);
        assert!(
            !fe_custom.is_callee_vec_resize_free(&interns, s_helper, &interns.types, vec_a_ty()),
            "custom global allocator must fail closed on __rust_alloc"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies both Defense 1 (call-site mutable Vec-field borrow + guard aggregate) and Defense 2 (callee unscoped &mut usize StoreThrough) plus non-Vec field precision"
    )]
    fn vec_retain_mut_usize_store_through_and_call_arg_defenses() {
        let mut interns = build_base_interns();
        let s_process_loop = interns.intern_str("process_loop");
        let s_retain_direct = interns.intern_str("retain_direct");
        let s_retain_guard = interns.intern_str("retain_guard");
        let s_guard_drop = interns.intern_str("guard_drop");
        let s_mut_inner_field = interns.intern_str("mut_inner_field");
        let s_guard = interns.intern_str("BackshiftGuard");
        let s_len_ptr = interns.intern_str("len_ptr");

        let guard_ty = TypeId(50);
        let ref_mut_guard_ty = TypeId(51);
        let mut guard_fields = IndexVec::new();
        guard_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_len_ptr),
            ty: ref_mut_u32_ty(),
            offset: 0,
        });
        interns.types.insert(make_desc(
            guard_ty,
            TypeKind::Adt {
                def: test_item_id(50).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_guard,
                    fields: guard_fields,
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        interns.types.insert(make_desc(
            ref_mut_guard_ty,
            TypeKind::Reference {
                pointee: guard_ty,
                mutable: true,
            },
            4,
            false,
        ));

        // 1. `process_loop(len_ptr: &mut usize)` writes `*len_ptr = 0` via unscoped `StoreThrough`.
        let process_loop = {
            let mut b = FuncBuilder::new(
                test_item_id(51),
                dummy_sig(vec![ref_mut_u32_ty()], unit_ty()),
            );
            let p_len = b.param(ref_mut_u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let zero = b.op(
                bb0,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty(),
                NO_ORIGIN,
            );
            b.effect(
                bb0,
                OpKind::StoreThrough {
                    ptr: p_len,
                    v: zero,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // 2. `retain_direct(v: &mut VecA)` passes `&mut (*v).len` to `process_loop`.
        let retain_direct = {
            let mut b = FuncBuilder::new(
                test_item_id(52),
                dummy_sig(vec![ref_mut_vec_a_ty()], unit_ty()),
            );
            let p_vec = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let len_ref = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(p_vec),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty(),
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty(),
                NO_ORIGIN,
            );
            let u = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(51),
                        link_name: s_process_loop,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![len_ref],
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // 3. `guard_drop(g: &mut BackshiftGuard)` writes `*((*g).len_ptr) = 0` via deref-after-field.
        let guard_drop = {
            let mut b = FuncBuilder::new(
                test_item_id(53),
                dummy_sig(vec![ref_mut_guard_ty], unit_ty()),
            );
            let p_g = b.param(ref_mut_guard_ty, NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let deref_len = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(p_g),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ref_mut_u32_ty(),
                        },
                        Proj::Deref,
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty(),
                NO_ORIGIN,
            );
            let zero = b.op(
                bb0,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty(),
                NO_ORIGIN,
            );
            b.effect(
                bb0,
                OpKind::StoreThrough {
                    ptr: deref_len,
                    v: zero,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // 4. `retain_guard(v: &mut VecA)` packs `&mut (*v).len` into `BackshiftGuard` cell and passes `&mut g`.
        let retain_guard = {
            let mut b = FuncBuilder::new(
                test_item_id(54),
                dummy_sig(vec![ref_mut_vec_a_ty()], unit_ty()),
            );
            let p_vec = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let len_ref = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(p_vec),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty(),
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty(),
                NO_ORIGIN,
            );
            let agg = b.op(
                bb0,
                OpKind::Aggregate {
                    ty: guard_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![len_ref],
                },
                guard_ty,
                NO_ORIGIN,
            );
            let cell_g = b.cell(guard_ty, true, NO_ORIGIN);
            b.effect(
                bb0,
                OpKind::CellStore {
                    cell: cell_g,
                    v: agg,
                },
                NO_ORIGIN,
            );
            let g_ref = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Cell(cell_g),
                    path: Vec::new(),
                    mutable: true,
                },
                ref_mut_guard_ty,
                NO_ORIGIN,
            );
            let u = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(53),
                        link_name: s_guard_drop,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![g_ref],
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // 5. Positive precision control: `mut_inner_field(i: &mut Inner, x: u32)` writes `(*i).f0 = x`
        //    (a non-`Vec` struct field of type `u32`). MUST remain `VecA`- and `VecB`-resize-free!
        let mut_inner_field = {
            let mut b = FuncBuilder::new(
                test_item_id(55),
                dummy_sig(vec![ref_mut_inner_ty(), u32_ty()], unit_ty()),
            );
            let p_inner = b.param(ref_mut_inner_ty(), NO_ORIGIN);
            let p_x = b.param(u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let f0_ref = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(p_inner),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty(),
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty(),
                NO_ORIGIN,
            );
            b.effect(
                bb0,
                OpKind::StoreThrough {
                    ptr: f0_ref,
                    v: p_x,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (n, id, func) in [
            ("process_loop", 51, process_loop),
            ("retain_direct", 52, retain_direct.clone()),
            ("guard_drop", 53, guard_drop),
            ("retain_guard", 54, retain_guard.clone()),
            ("mut_inner_field", 55, mut_inner_field),
        ] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn.clone(), Ok(func));
            live.insert(jn);
        }

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);

        // Defense 2: unscoped `&mut usize` and deref-after-field `*(g.len_ptr)` MUST widen to Unknown.
        assert_eq!(
            fe.callee_summary(&interns, s_process_loop)
                .unwrap()
                .vec_resize,
            VecResizeEffect::Unknown,
            "unscoped &mut usize StoreThrough must fail closed to VecResizeEffect::Unknown"
        );
        assert_eq!(
            fe.callee_summary(&interns, s_guard_drop)
                .unwrap()
                .vec_resize,
            VecResizeEffect::Unknown,
            "deref-after-field *(g.len_ptr) StoreThrough must fail closed to VecResizeEffect::Unknown"
        );
        assert!(!fe.is_callee_vec_resize_free(
            &interns,
            s_retain_direct,
            &interns.types,
            vec_a_ty()
        ));
        assert!(!fe.is_callee_vec_resize_free(
            &interns,
            s_retain_guard,
            &interns.types,
            vec_a_ty()
        ));

        // Precision control: writing non-Vec struct field `(*inner).f0` stays completely resize-free!
        assert!(
            fe.is_callee_vec_resize_free(&interns, s_mut_inner_field, &interns.types, vec_a_ty()),
            "mutating non-Vec struct field u32 must stay VecA-resize-free"
        );
        assert!(
            fe.is_callee_vec_resize_free(&interns, s_mut_inner_field, &interns.types, vec_b_ty()),
            "mutating non-Vec struct field u32 must stay VecB-resize-free"
        );

        // Defense 1 standalone check: even if callee summary were artificially `empty()`, the
        // call site passing `&mut vec.len` (or `&mut BackshiftGuard { len_ptr: &mut vec.len }`)
        // MUST STILL record `VecA` via `op_effect_summary`!
        let mut fe_empty_callees = FieldEffects {
            closed_world: true,
            has_custom_allocator: false,
            ..Default::default()
        };
        fe_empty_callees
            .fn_effects
            .insert("process_loop".to_owned().into(), FnEffectSummary::empty());
        fe_empty_callees
            .fn_effects
            .insert("guard_drop".to_owned().into(), FnEffectSummary::empty());

        let direct_call_op = retain_direct.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .find(|op| matches!(op.kind, OpKind::Call { .. }))
            .expect("call op exists");
        let direct_eff = fe_empty_callees.op_effect_summary(
            &retain_direct,
            &interns.types,
            Some(&interns),
            direct_call_op,
        );
        assert!(
            !direct_eff.vec_resize.is_disjoint_from(vec_a_ty()),
            "Defense 1 must mark VecA at call site passing &mut vec.len: {direct_eff:?}"
        );
        assert!(
            direct_eff.vec_resize.is_disjoint_from(vec_b_ty()),
            "Defense 1 must stay disjoint from unrelated VecB: {direct_eff:?}"
        );

        let guard_call_op = retain_guard.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .find(|op| matches!(op.kind, OpKind::Call { .. }))
            .expect("guard call op exists");
        let guard_eff = fe_empty_callees.op_effect_summary(
            &retain_guard,
            &interns.types,
            Some(&interns),
            guard_call_op,
        );
        assert!(
            !guard_eff.vec_resize.is_disjoint_from(vec_a_ty()),
            "Defense 1 must trace BackshiftGuard aggregate in Cell back to &mut vec.len: {guard_eff:?}"
        );
    }

    #[test]
    fn refcell_replace_write_via_move_and_enum_nested_struct_field_mutation_are_sound() {
        let mut interns = build_base_interns();
        let s_refcell = interns.intern_str("RefCell");
        let s_va = interns.intern_str("A");
        let s_f0 = interns.intern_str("f0");
        let s_write_via_move = interns.intern_str("write_via_move");
        let s_fn_rc = interns.intern_str("f_refcell_replace");
        let s_fn_wvm = interns.intern_str("f_write_via_move");

        let refcell_veca_ty = TypeId(60);
        let ref_refcell_veca_ty = TypeId(61);
        let mut_ptr_u32_ty = TypeId(62);
        let my_enum_ty = TypeId(63);
        let ref_mut_enum_ty = TypeId(64);

        interns.types.insert(make_desc(
            refcell_veca_ty,
            TypeKind::Adt {
                def: test_item_id(60).definition,
                args: vec![vec_a_ty()],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_refcell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: vec_a_ty(),
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::RefCell,
                        ..StructMeta::default()
                    },
                },
            },
            16,
            true,
        ));
        interns.types.insert(make_desc(
            ref_refcell_veca_ty,
            TypeKind::Reference {
                pointee: refcell_veca_ty,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            mut_ptr_u32_ty,
            TypeKind::RawPointer {
                pointee: u32_ty(),
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            my_enum_ty,
            TypeKind::Adt {
                def: test_item_id(63).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![mires_object::jir::types::VariantDescriptor {
                        name: s_va,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: inner_ty(),
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    }]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: Default::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(make_desc(
            ref_mut_enum_ty,
            TypeKind::Reference {
                pointee: my_enum_ty,
                mutable: true,
            },
            4,
            false,
        ));

        // 1. `RefCell::<VecA>::replace` must mark `VecA` resized and stay disjoint from `VecB`.
        let f_rc = {
            let mut b = FuncBuilder::new(
                test_item_id(65),
                dummy_sig(vec![ref_refcell_veca_ty, vec_a_ty()], vec_a_ty()),
            );
            let p_rc = b.param(ref_refcell_veca_ty, NO_ORIGIN);
            let p_v = b.param(vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let old = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellReplace),
                    args: vec![p_rc, p_v],
                    track_caller: CallerLocation::None,
                },
                vec_a_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(old)));
            b.finish()
        };

        // 2. Unscoped `write_via_move(*mut usize, 0)` must widen to `VecResizeEffect::Unknown`.
        let f_wvm = {
            let mut b = FuncBuilder::new(
                test_item_id(66),
                dummy_sig(vec![mut_ptr_u32_ty, u32_ty()], unit_ty()),
            );
            let p_dst = b.param(mut_ptr_u32_ty, NO_ORIGIN);
            let p_val = b.param(u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Intrinsic {
                    name: s_write_via_move,
                    types: vec![u32_ty()],
                    fallback: None,
                    args: vec![p_dst, p_val],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // 3. Writing `(*e).A.0.f0 = x` inside an enum variant must disqualify `(Inner, 0)`!
        let f_enum_nested = {
            let mut b = FuncBuilder::new(
                test_item_id(67),
                dummy_sig(vec![ref_mut_enum_ty, u32_ty()], unit_ty()),
            );
            let p_e = b.param(ref_mut_enum_ty, NO_ORIGIN);
            let p_x = b.param(u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let p_inner_f0 = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 0 },
                        Proj::Field {
                            field: 0,
                            ty: inner_ty(),
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty(),
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty(),
                NO_ORIGIN,
            );
            b.effect(
                bb0,
                OpKind::StoreThrough {
                    ptr: p_inner_f0,
                    v: p_x,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (n, id, func) in [
            ("f_refcell_replace", 65, f_rc),
            ("f_write_via_move", 66, f_wvm),
            ("f_enum_nested", 67, f_enum_nested),
        ] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn.clone(), Ok(func));
            live.insert(jn);
        }

        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);
        assert!(fe.closed_world);
        assert!(!fe.is_callee_vec_resize_free(&interns, s_fn_rc, &interns.types, vec_a_ty()));
        assert!(fe.is_callee_vec_resize_free(&interns, s_fn_rc, &interns.types, vec_b_ty()));
        assert_eq!(
            fe.callee_summary(&interns, s_fn_wvm).unwrap().vec_resize,
            VecResizeEffect::Unknown
        );
        // With `f_wvm` (`write_via_move(*mut u32, ...)`) in the same program, `u32` is directly
        // overwritten via raw pointer so both `Inner.f0` and `Inner.f1` are soundly disqualified.
        assert!(!fe.is_slot_immutable(&interns.types, inner_ty(), 0));
        assert!(!fe.is_slot_immutable(&interns.types, inner_ty(), 1));

        // Without raw `*mut u32` writes, mutating `(*e).A.0.f0` disqualifies only `Inner.f0`.
        let live_enum = BTreeSet::from([JsName::from("f_enum_nested")]);
        let fe_enum = analyze(&table, &funcs, &BTreeMap::new(), &live_enum, false);
        assert!(fe_enum.closed_world);
        assert!(
            !fe_enum.is_slot_immutable(&interns.types, inner_ty(), 0),
            "mutating Inner.f0 nested inside an enum variant must disqualify Inner.f0"
        );
        assert!(
            fe_enum.is_slot_immutable(&interns.types, inner_ty(), 1),
            "unrelated Inner.f1 must stay slot-immutable"
        );
    }

    #[test]
    fn closed_world_handles_atomic_writes_and_volatile_copy_dst() {
        let mut interns = build_base_interns();
        let s_atomic_xadd = interns.intern_str("atomic_xadd_seqcst");
        let s_atomic_unknown = interns.intern_str("atomic_mystery_op");
        let s_volatile_copy = interns.intern_str("volatile_copy_memory");

        let mut_ptr_u32_ty = TypeId(70);
        let const_ptr_u32_ty = TypeId(71);
        let mut_ptr_veca_ty = TypeId(72);
        interns.types.insert(make_desc(
            mut_ptr_u32_ty,
            TypeKind::RawPointer {
                pointee: u32_ty(),
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            const_ptr_u32_ty,
            TypeKind::RawPointer {
                pointee: u32_ty(),
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            mut_ptr_veca_ty,
            TypeKind::RawPointer {
                pointee: vec_a_ty(),
                mutable: true,
            },
            4,
            false,
        ));

        let f_atomic = {
            let mut b = FuncBuilder::new(
                test_item_id(73),
                dummy_sig(vec![mut_ptr_u32_ty, u32_ty()], unit_ty()),
            );
            let p_dst = b.param(mut_ptr_u32_ty, NO_ORIGIN);
            let p_val = b.param(u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let _ = b.op(
                bb0,
                OpKind::Intrinsic {
                    name: s_atomic_xadd,
                    types: vec![u32_ty()],
                    fallback: None,
                    args: vec![p_dst, p_val],
                    track_caller: CallerLocation::None,
                },
                u32_ty(),
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };
        let f_vol_copy = {
            let mut b = FuncBuilder::new(
                test_item_id(74),
                dummy_sig(vec![mut_ptr_veca_ty, const_ptr_u32_ty, u32_ty()], unit_ty()),
            );
            let p_dst = b.param(mut_ptr_veca_ty, NO_ORIGIN);
            let p_src = b.param(const_ptr_u32_ty, NO_ORIGIN);
            let p_cnt = b.param(u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Intrinsic {
                    name: s_volatile_copy,
                    types: vec![vec_a_ty()],
                    fallback: None,
                    args: vec![p_dst, p_src, p_cnt],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };
        let f_bad_atomic = {
            let mut b =
                FuncBuilder::new(test_item_id(76), dummy_sig(vec![mut_ptr_u32_ty], unit_ty()));
            let p = b.param(mut_ptr_u32_ty, NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Intrinsic {
                    name: s_atomic_unknown,
                    types: vec![u32_ty()],
                    fallback: None,
                    args: vec![p],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (n, id, func) in [
            ("f_atomic", 73, f_atomic),
            ("f_vol_copy", 74, f_vol_copy),
            ("f_bad_atomic", 76, f_bad_atomic),
        ] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn, Ok(func));
        }

        let fe_atomic = analyze(
            &table,
            &funcs,
            &BTreeMap::new(),
            &BTreeSet::from([JsName::from("f_atomic")]),
            false,
        );
        assert!(fe_atomic.closed_world);
        assert!(!fe_atomic.is_slot_immutable(&interns.types, inner_ty(), 0));
        assert!(!fe_atomic.is_slot_immutable(&interns.types, outer_ty(), 1));
        assert!(fe_atomic.is_slot_immutable(&interns.types, inner_ty(), 1));
        assert!(fe_atomic.is_slot_immutable(&interns.types, outer_ty(), 0));

        // `volatile_copy_memory(dst=*mut VecA, src=*const u32, cnt)` disqualifies VecA (Inner.f1)
        // and leaves u32 (Inner.f0) immutable!
        let fe_vol = analyze(
            &table,
            &funcs,
            &BTreeMap::new(),
            &BTreeSet::from([JsName::from("f_vol_copy")]),
            false,
        );
        assert!(fe_vol.closed_world);
        assert!(!fe_vol.is_slot_immutable(&interns.types, inner_ty(), 1));
        assert!(fe_vol.is_slot_immutable(&interns.types, inner_ty(), 0));

        let fe_bad = analyze(
            &table,
            &funcs,
            &BTreeMap::new(),
            &BTreeSet::from([JsName::from("f_bad_atomic")]),
            false,
        );
        assert!(
            !fe_bad.closed_world,
            "SOUNDNESS: unknown atomic intrinsic (AtomicOther) must fail closed"
        );
    }

    #[test]
    fn closed_world_handles_const_eval_select_float_and_fallback_intrinsics() {
        let mut interns = build_base_interns();
        let s_const_eval = interns.intern_str("const_eval_select");
        let s_floor = interns.intern_str("floor");
        let s_cold_path = interns.intern_str("cold_path");
        let s_fallback_intr = interns.intern_str("custom_fallback_intrinsic");
        let s_catch_unwind = interns.intern_str("catch_unwind");
        let s_rt_pure = interns.intern_str("f_rt_pure");
        let s_missing_fn = interns.intern_str("f_missing_runtime");
        let s_fb_target = interns.intern_str("f_fb_target");

        let f64_ty = TypeId(73);
        let fndef_live_ty = TypeId(74);
        let fndef_missing_ty = TypeId(75);
        let tuple_unit_ty = TypeId(76);
        interns.types.insert(make_desc(
            f64_ty,
            TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            8,
            false,
        ));
        interns.types.insert(make_desc(
            fndef_live_ty,
            TypeKind::FnDef {
                def: test_item_id(71).definition,
                sig: crate::jir::SigId(0),
                instance: Some(mires_object::jir::semantic::DirectItemRef {
                    item: test_item_id(71),
                    link_name: s_rt_pure,
                }),
            },
            0,
            false,
        ));
        interns.types.insert(make_desc(
            fndef_missing_ty,
            TypeKind::FnDef {
                def: test_item_id(79).definition,
                sig: crate::jir::SigId(0),
                instance: Some(mires_object::jir::semantic::DirectItemRef {
                    item: test_item_id(79),
                    link_name: s_missing_fn,
                }),
            },
            0,
            false,
        ));
        interns.types.insert(make_desc(
            tuple_unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
        ));

        let mk_pure_fn = |id: u64| {
            let mut b = FuncBuilder::new(test_item_id(id), dummy_sig(vec![], unit_ty()));
            let u = make_unit(&mut b, FuncBuilder::ENTRY);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
            b.finish()
        };
        let f_rt_pure = mk_pure_fn(71);
        let f_fb_target = mk_pure_fn(72);

        let f_safe_mix = {
            let mut b = FuncBuilder::new(
                test_item_id(73),
                dummy_sig(vec![f64_ty, fndef_live_ty], unit_ty()),
            );
            let p_flt = b.param(f64_ty, NO_ORIGIN);
            let p_fn = b.param(fndef_live_ty, NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let tup = b.op(
                bb0,
                OpKind::Aggregate {
                    ty: tuple_unit_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                tuple_unit_ty,
                NO_ORIGIN,
            );
            let _ = b.op(
                bb0,
                OpKind::Intrinsic {
                    name: s_const_eval,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![tup, p_fn, p_fn],
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            let _ = b.op(
                bb0,
                OpKind::Intrinsic {
                    name: s_floor,
                    types: vec![f64_ty],
                    fallback: None,
                    args: vec![p_flt],
                    track_caller: CallerLocation::None,
                },
                f64_ty,
                NO_ORIGIN,
            );
            b.effect(
                bb0,
                OpKind::Intrinsic {
                    name: s_cold_path,
                    types: Vec::new(),
                    fallback: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let _ = b.op(
                bb0,
                OpKind::Intrinsic {
                    name: s_fallback_intr,
                    types: Vec::new(),
                    fallback: Some(mires_object::jir::semantic::DirectItemRef {
                        item: test_item_id(72),
                        link_name: s_fb_target,
                    }),
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };
        let f_bad_ces = {
            let mut b = FuncBuilder::new(
                test_item_id(75),
                dummy_sig(vec![fndef_missing_ty], unit_ty()),
            );
            let p_fn = b.param(fndef_missing_ty, NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let tup = b.op(
                bb0,
                OpKind::Aggregate {
                    ty: tuple_unit_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                tuple_unit_ty,
                NO_ORIGIN,
            );
            let _ = b.op(
                bb0,
                OpKind::Intrinsic {
                    name: s_const_eval,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![tup, p_fn, p_fn],
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };
        let f_bad_catch = {
            let mut b = FuncBuilder::new(test_item_id(77), dummy_sig(vec![], unit_ty()));
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Intrinsic {
                    name: s_catch_unwind,
                    types: Vec::new(),
                    fallback: Some(mires_object::jir::semantic::DirectItemRef {
                        item: test_item_id(72),
                        link_name: s_fb_target,
                    }),
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (n, id, func) in [
            ("f_rt_pure", 71, f_rt_pure),
            ("f_fb_target", 72, f_fb_target),
            ("f_safe_mix", 73, f_safe_mix),
            ("f_bad_ces", 75, f_bad_ces),
            ("f_bad_catch", 77, f_bad_catch),
        ] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn, Ok(func));
        }

        let live_safe = BTreeSet::from([
            JsName::from("f_safe_mix"),
            JsName::from("f_rt_pure"),
            JsName::from("f_fb_target"),
        ]);
        let fe_safe = analyze(&table, &funcs, &BTreeMap::new(), &live_safe, false);
        assert!(
            fe_safe.closed_world,
            "const_eval_select(live) + float/hint + fallback intrinsic must stay closed_world"
        );
        for bad in ["f_bad_ces", "f_bad_catch"] {
            let live_bad = BTreeSet::from([JsName::from(bad), JsName::from("f_fb_target")]);
            let fe_bad = analyze(&table, &funcs, &BTreeMap::new(), &live_bad, false);
            assert!(
                !fe_bad.closed_world,
                "SOUNDNESS: {bad} must fail closed (`closed_world=false`)"
            );
        }
    }

    #[test]
    fn raw_parts_direct_callee_propagates_vec_resize_and_no_memo_is_effect_free() {
        let mut interns = build_base_interns();
        let raw_u32_ty = TypeId(40);
        interns.types.insert(make_desc(
            raw_u32_ty,
            TypeKind::RawPointer {
                pointee: u32_ty(),
                mutable: false,
            },
            4,
            false,
        ));
        let s_clear_ptr = interns.intern_str("clear_pointer");
        let s_direct_caller = interns.intern_str("direct_caller");
        let s_unknown_raw = interns.intern_str("unknown_raw_parts_callee");
        let s_slice_from_parts = interns.intern_str("slice_from_parts");
        let s_nomemo_sec = interns.intern_str(HostIntrinsic::NoMemo.section_name());

        // `fn clear_pointer(v: &mut Vec<u32>) -> *const u32`: clears `v` then returns ptr.
        let f_clear_ptr = {
            let mut b = FuncBuilder::new(
                test_item_id(90),
                dummy_sig(vec![ref_mut_vec_a_ty()], raw_u32_ty),
            );
            let p_v = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            b.effect(
                bb0,
                OpKind::Call {
                    callee: RCallee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    args: vec![p_v],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            let ptr = b.op(
                bb0,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                raw_u32_ty,
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(ptr)));
            b.finish()
        };

        // `fn direct_caller(v: &mut Vec<u32>)`: calls `clear_pointer(v)` with `CallSemantic::RawParts`.
        let f_direct_caller = {
            let mut b = FuncBuilder::new(
                test_item_id(91),
                dummy_sig(vec![ref_mut_vec_a_ty()], unit_ty()),
            );
            let p_v = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let _ = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(90),
                        link_name: s_clear_ptr,
                    },
                    semantic: CallSemantic::RawParts,
                    args: vec![p_v],
                    track_caller: CallerLocation::None,
                },
                raw_u32_ty,
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // `fn transitive_caller(v: &mut Vec<u32>)`: calls `direct_caller(v)`.
        let f_transitive_caller = {
            let mut b = FuncBuilder::new(
                test_item_id(92),
                dummy_sig(vec![ref_mut_vec_a_ty()], unit_ty()),
            );
            let p_v = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let u = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(91),
                        link_name: s_direct_caller,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![p_v],
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // `fn unknown_raw_parts_caller(v: &mut Vec<u32>)`: calls unanalyzed Direct `RawParts`.
        let f_unknown_raw = {
            let mut b = FuncBuilder::new(
                test_item_id(93),
                dummy_sig(vec![ref_mut_vec_a_ty()], unit_ty()),
            );
            let p_v = b.param(ref_mut_vec_a_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let _ = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(999),
                        link_name: s_unknown_raw,
                    },
                    semantic: CallSemantic::RawParts,
                    args: vec![p_v],
                    track_caller: CallerLocation::None,
                },
                raw_u32_ty,
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // `fn pure_slice_from_parts_caller(p: *const u32, len: u32)`: calls sysroot `slice_from_parts`.
        let f_pure_rt = {
            let mut b = FuncBuilder::new(
                test_item_id(94),
                dummy_sig(vec![raw_u32_ty, u32_ty()], unit_ty()),
            );
            let p = b.param(raw_u32_ty, NO_ORIGIN);
            let len = b.param(u32_ty(), NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let _ = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: s_slice_from_parts,
                        sysroot: true,
                    },
                    semantic: CallSemantic::RawParts,
                    args: vec![p, len],
                    track_caller: CallerLocation::None,
                },
                raw_u32_ty,
                NO_ORIGIN,
            );
            let u = make_unit(&mut b, bb0);
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        // `fn no_memo_marker_caller()`: invokes `HostIntrinsic::NoMemo` marker.
        let f_no_memo = {
            let mut b = FuncBuilder::new(test_item_id(95), dummy_sig(vec![], unit_ty()));
            let bb0 = FuncBuilder::ENTRY;
            let u = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item_id(998),
                        link_name: s_nomemo_sec,
                    },
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_nomemo_sec,
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: 998,
                        },
                        helpers: Vec::new(),
                    }),
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                unit_ty(),
                NO_ORIGIN,
            );
            b.terminate(bb0, RTerm::Return(Some(u)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (n, id, func) in [
            ("clear_pointer", 90, f_clear_ptr),
            ("direct_caller", 91, f_direct_caller),
            ("transitive_caller", 92, f_transitive_caller),
            ("unknown_raw_parts_caller", 93, f_unknown_raw),
            ("pure_slice_from_parts_caller", 94, f_pure_rt),
            ("no_memo_marker_caller", 95, f_no_memo),
        ] {
            let (jn, item) = make_link_item(n, id, interns.clone(), dummy_fn_body(id));
            table.insert(jn.clone(), item);
            funcs.insert(jn, Ok(func));
        }

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let fe = analyze(&table, &funcs, &BTreeMap::new(), &live, false);

        for name in ["clear_pointer", "direct_caller", "transitive_caller"] {
            let s = &fe.fn_effects[&JsName::from(name)];
            assert!(
                !s.vec_resize.is_disjoint_from(vec_a_ty()),
                "SOUNDNESS: {name} must record Vec<A> resize across CallSemantic::RawParts: {s:?}"
            );
            assert!(
                s.vec_resize.is_disjoint_from(vec_b_ty()),
                "{name} should stay disjoint from unrelated Vec<B>: {s:?}"
            );
        }

        // Direct `op_effect_summary` at the `CallSemantic::RawParts` call site must also report
        // `vec_a_ty()` resized (blocking stale `v.len()` CSE / BCE across the call).
        let direct_fn = funcs[&JsName::from("direct_caller")].as_ref().unwrap();
        let direct_call_op = &direct_fn.blocks[FuncBuilder::ENTRY].plain_ops[0];
        let op_sum =
            fe.op_effect_summary(direct_fn, &interns.types, Some(&interns), direct_call_op);
        assert!(
            !op_sum.vec_resize.is_disjoint_from(vec_a_ty()),
            "SOUNDNESS: op_effect_summary for Direct CallSemantic::RawParts must record Vec<A> resize: {op_sum:?}"
        );

        let unk = &fe.fn_effects[&JsName::from("unknown_raw_parts_caller")];
        assert!(
            unk.may_call_external && !unk.vec_resize.is_disjoint_from(vec_a_ty()),
            "SOUNDNESS: unanalyzed Direct CallSemantic::RawParts must fail closed: {unk:?}"
        );

        for pure_name in ["pure_slice_from_parts_caller", "no_memo_marker_caller"] {
            let s = &fe.fn_effects[&JsName::from(pure_name)];
            assert!(
                !s.may_call_external && s.vec_resize.is_disjoint_from(vec_a_ty()),
                "{pure_name} must remain effect-free: {s:?}"
            );
        }
    }
}
