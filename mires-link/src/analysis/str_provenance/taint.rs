//! Lattice definitions, SSA taint transfer policies, and op-level provenance sinks.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::num::NonZeroU64;
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, StandardOperation};
use mires_object::jir::types::{AdtKind, FieldKey, TypeId, TypeKind, TypeTable};

use crate::analysis::dataflow::{solve_ssa_dataflow, DataflowState, ValueTransfer};
use crate::analysis::graph::Lattice;
use crate::lower::js::value;

use super::demand::{is_unbounded_one_sided_str_range, DemandTaint, StrOrigin};
use super::summary::{
    classify_exposed_addr_uses, is_o1_non_materializing_byte_slice, ActiveFunc, AddrUseOutcome,
    FuncFacts, FuncSummary, SummaryTable,
};
use super::{
    is_const_str_ref, is_owned_string, is_std_alignment_helper, is_string_or_ref_string,
    str_prov_debug_level,
};

fn is_std_adt(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    matches!(&desc.kind, TypeKind::Adt { def, .. } if std_crate_ids.contains(&def.crate_id))
}

/// Whether `(ty, field_idx)` is the private `template` field of `core::fmt::Arguments`.
///
/// In Rust 1.99, `core::fmt::Arguments::from_str(s)` packs `s.as_ptr()` into `Arguments.template`
/// and `(s.len() << 1) | 1` into `Arguments.args`, and MIR inlining exposes this struct literal at
/// `write!`/`writeln!` call sites targeting `&mut dyn fmt::Write`. Passing `Arguments` to
/// `fmt::Write::write_fmt` only reads the template bytes sequentially (reconstructing a `&str` for
/// `write_str`) and does NOT observe string address provenance; any concrete `impl fmt::Write`
/// that observes `as_ptr()` on `write_str`'s argument is analyzed directly via the vtable.
/// Meanwhile, the `args` field (field 1) still propagates taint so formatting a pointer such as
/// `write!(dyn_writer, "{:p}", s.as_ptr())` continues to fail closed (`fat_str = true`).
fn is_fmt_arguments_template_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    field_idx: usize,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    if field_idx != 0 {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    let TypeKind::Adt {
        def,
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if !std_crate_ids.contains(&def.crate_id) {
        return false;
    }
    if let Some(name) = desc.name.and_then(|id| interns.str(id)) {
        if !name.contains("Arguments") {
            return false;
        }
    }
    let [f0, f1] = fields.as_slice() else {
        return false;
    };
    let field_name = |key: FieldKey| match key {
        FieldKey::Name(id) => interns.str(id),
        FieldKey::Index(_) | FieldKey::Transparent => None,
    };
    field_name(f0.key) == Some("template") && field_name(f1.key) == Some("args")
}

fn is_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::RawPointer { .. })
    )
}

fn is_byte_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    let Some(TypeKind::Reference { pointee, .. }) = value::kind(table, table.peeled(ty)) else {
        return false;
    };
    matches!(
        value::kind(table, table.peeled(*pointee)),
        Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
    )
}

fn is_byte_slice_ref_or_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        value::kind(table, table.peeled(ty))
    else {
        return false;
    };
    matches!(
        value::kind(table, table.peeled(*pointee)),
        Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
    )
}

fn is_str_bytes_carrier(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let peeled = table.peeled(ty);
    if is_const_str_ref(table, peeled) || is_owned_string(table, peeled) {
        return false;
    }
    let Some(kind) = value::kind(table, peeled) else {
        return true;
    };
    match kind {
        TypeKind::Adt { def, .. } => std_crate_ids.contains(&def.crate_id),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Foreign(_) => false,
        TypeKind::Tuple(elems) => !elems.is_empty(),
        TypeKind::Str
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. } => true,
    }
}

fn is_ptr_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp
    )
}

fn is_offset_from_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr"
    )
}

fn is_str_raw_transmute_target(table: &TypeTable, to: TypeId) -> bool {
    let peeled = table.peeled(to);
    let Some(kind) = value::kind(table, peeled) else {
        return false;
    };
    match kind {
        TypeKind::RawPointer { .. } | TypeKind::Integer { .. } => true,
        TypeKind::Tuple(elems) => elems.iter().any(|e| {
            is_raw_ptr(table, *e)
                || matches!(
                    value::kind(table, table.peeled(*e)),
                    Some(TypeKind::Integer { .. })
                )
        }),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

// ============================================================================
// Phase 1: Interprocedural Summary Computation
// ============================================================================

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
enum ParamKind {
    #[default]
    Direct,
    StrBytes,
    StrRaw,
}

/// Non-empty bitmask of contributing function parameters (`0..64`) paired with their strongest
/// provenance kind, making a non-`Direct` kind with an empty parameter mask unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ParamMaskKind {
    #[default]
    None,
    Present {
        mask: NonZeroU64,
        kind: ParamKind,
    },
}

impl ParamMaskKind {
    fn param(idx: u8) -> Self {
        Self::Present {
            mask: NonZeroU64::new(1u64 << idx).expect("non-zero single parameter bit"),
            kind: ParamKind::Direct,
        }
    }

    fn mask(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Present { mask, .. } => mask.get(),
        }
    }

    fn is_empty(self) -> bool {
        matches!(self, Self::None)
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::Present { mask: m1, kind: k1 }, Self::Present { mask: m2, kind: k2 }) => {
                Self::Present {
                    mask: m1 | m2,
                    kind: k1.max(k2),
                }
            }
        }
    }

    fn with_kind(self, kind: ParamKind) -> Self {
        match self {
            Self::None => Self::None,
            Self::Present { mask, .. } => Self::Present { mask, kind },
        }
    }

    fn upgrade_kind(self, min_kind: ParamKind) -> Self {
        match self {
            Self::None => Self::None,
            Self::Present { mask, kind } => Self::Present {
                mask,
                kind: kind.max(min_kind),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct ParamTaint {
    /// Contributing parameters (`0..64`) and their strongest provenance kind, when non-empty.
    params: ParamMaskKind,
    /// Whether a local/const `StrRaw` pointer (not from a parameter) also contributes.
    local_str_raw: bool,
}

impl ParamTaint {
    const NONE: Self = Self {
        params: ParamMaskKind::None,
        local_str_raw: false,
    };

    const LOCAL_STR_RAW: Self = Self {
        params: ParamMaskKind::None,
        local_str_raw: true,
    };

    fn param(idx: u8) -> Self {
        Self {
            params: ParamMaskKind::param(idx),
            local_str_raw: false,
        }
    }

    fn is_empty(self) -> bool {
        self.params.is_empty() && !self.local_str_raw
    }

    fn param_mask(self) -> u64 {
        self.params.mask()
    }

    fn is_pure_str_bytes(self) -> bool {
        !self.local_str_raw
            && matches!(
                self.params,
                ParamMaskKind::Present {
                    kind: ParamKind::StrBytes,
                    ..
                }
            )
    }

    fn is_pure_direct_param(self) -> bool {
        !self.local_str_raw
            && matches!(
                self.params,
                ParamMaskKind::Present {
                    kind: ParamKind::Direct,
                    ..
                }
            )
    }

    fn has_str_raw_param(self) -> bool {
        matches!(
            self.params,
            ParamMaskKind::Present {
                kind: ParamKind::StrRaw,
                ..
            }
        )
    }

    fn join(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            params: self.params.join(other.params),
            local_str_raw: self.local_str_raw | other.local_str_raw,
        }
    }

    fn upgrade_str_raw(self) -> Self {
        if !self.params.is_empty() {
            Self {
                params: self.params.with_kind(ParamKind::StrRaw),
                local_str_raw: self.local_str_raw,
            }
        } else {
            Self::LOCAL_STR_RAW
        }
    }

    fn upgrade_str_bytes(self) -> Self {
        Self {
            params: self.params.upgrade_kind(ParamKind::StrBytes),
            local_str_raw: self.local_str_raw,
        }
    }
}

impl Lattice for ParamTaint {
    fn bottom() -> Self {
        Self::NONE
    }

    fn join(&mut self, other: &Self) -> bool {
        let next = ParamTaint::join(*self, *other);
        if next != *self {
            *self = next;
            true
        } else {
            false
        }
    }
}

/// Lossless identity of a single JIR operation site `(block, op_idx)` inside a function.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct OpSite {
    block: RBlockId,
    op_idx: u32,
}

impl OpSite {
    fn new(block: RBlockId, op_idx: usize) -> Self {
        Self {
            block,
            op_idx: op_idx as u32,
        }
    }
}

/// Product lattice tracking value taint alongside exposed integer-address taint (`addr`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct TaintPair<T> {
    val: T,
    addr: T,
}

impl<T: Lattice> Lattice for TaintPair<T> {
    fn bottom() -> Self {
        Self {
            val: T::bottom(),
            addr: T::bottom(),
        }
    }

    fn join(&mut self, other: &Self) -> bool {
        let c_val = self.val.join(&other.val);
        let c_addr = self.addr.join(&other.addr);
        c_val || c_addr
    }
}

/// Parameterizes [`StrTaintTransfer`] across Phase 1 summary taint ([`ParamTaint`]) and Phase 2
/// origin-sensitive demand taint ([`DemandTaint`]).
pub(super) trait StrTaintPolicy {
    type Taint: Lattice + Copy;

    fn seed(func: &Func, state: &mut DataflowState<TaintPair<Self::Taint>>);
    fn is_tainted(t: Self::Taint) -> bool;
    fn str_raw(base: Self::Taint, site: OpSite) -> Self::Taint;
    fn str_bytes(base: Self::Taint, site: OpSite) -> Self::Taint;
    fn local_str_raw(site: OpSite) -> Self::Taint;
    fn aggregate_field_allowed(
        t: Self::Taint,
        agg_ty: TypeId,
        ty_table: &TypeTable,
        std_crate_ids: &BTreeSet<u64>,
        allow_str_bytes: &mut Option<bool>,
    ) -> bool;
    fn call_arg_qualifies(arg_taint: Self::Taint, arg_ty: TypeId, ty_table: &TypeTable) -> bool;
    fn normalize_result(
        t: Self::Taint,
        res_ty: TypeId,
        ty_table: &TypeTable,
        std_crate_ids: &BTreeSet<u64>,
    ) -> Self::Taint;
}

struct SummaryTaintPolicy;

impl StrTaintPolicy for SummaryTaintPolicy {
    type Taint = ParamTaint;

    fn seed(func: &Func, state: &mut DataflowState<TaintPair<ParamTaint>>) {
        for (idx, &param) in func.params().iter().enumerate().take(64) {
            state.join_val(
                param,
                &TaintPair {
                    val: ParamTaint::param(idx as u8),
                    addr: ParamTaint::NONE,
                },
            );
        }
    }

    fn is_tainted(t: ParamTaint) -> bool {
        !t.is_empty()
    }

    fn str_raw(base: ParamTaint, _site: OpSite) -> ParamTaint {
        base.upgrade_str_raw()
    }

    fn str_bytes(base: ParamTaint, _site: OpSite) -> ParamTaint {
        base.upgrade_str_bytes()
    }

    fn local_str_raw(_site: OpSite) -> ParamTaint {
        ParamTaint::LOCAL_STR_RAW
    }

    fn aggregate_field_allowed(
        ft: ParamTaint,
        agg_ty: TypeId,
        ty_table: &TypeTable,
        std_crate_ids: &BTreeSet<u64>,
        allow_str_bytes: &mut Option<bool>,
    ) -> bool {
        !(ft.is_pure_str_bytes()
            && !*allow_str_bytes
                .get_or_insert_with(|| is_str_bytes_carrier(ty_table, agg_ty, std_crate_ids)))
    }

    fn call_arg_qualifies(_arg_taint: ParamTaint, _arg_ty: TypeId, _ty_table: &TypeTable) -> bool {
        true
    }

    fn normalize_result(
        next: ParamTaint,
        res_ty: TypeId,
        ty_table: &TypeTable,
        std_crate_ids: &BTreeSet<u64>,
    ) -> ParamTaint {
        if !next.is_empty() {
            if is_const_str_ref(ty_table, res_ty) {
                return ParamTaint {
                    params: next.params.with_kind(ParamKind::Direct),
                    local_str_raw: false,
                };
            } else if is_owned_string(ty_table, res_ty)
                || (next.is_pure_str_bytes()
                    && !is_str_bytes_carrier(ty_table, res_ty, std_crate_ids))
            {
                return ParamTaint::NONE;
            }
        }
        next
    }
}

pub(super) struct DemandTaintPolicy;

impl StrTaintPolicy for DemandTaintPolicy {
    type Taint = DemandTaint;

    fn seed(_func: &Func, _state: &mut DataflowState<TaintPair<DemandTaint>>) {}

    fn is_tainted(t: DemandTaint) -> bool {
        t.is_tainted()
    }

    fn str_raw(_base: DemandTaint, site: OpSite) -> DemandTaint {
        DemandTaint::One(StrOrigin::StrRaw(site))
    }

    fn str_bytes(_base: DemandTaint, site: OpSite) -> DemandTaint {
        DemandTaint::One(StrOrigin::StrBytes(site))
    }

    fn local_str_raw(site: OpSite) -> DemandTaint {
        DemandTaint::One(StrOrigin::StrRaw(site))
    }

    fn aggregate_field_allowed(
        ft: DemandTaint,
        agg_ty: TypeId,
        ty_table: &TypeTable,
        std_crate_ids: &BTreeSet<u64>,
        allow_str_bytes: &mut Option<bool>,
    ) -> bool {
        ft.is_str_raw_or_multi()
            || *allow_str_bytes.get_or_insert_with(|| {
                is_std_adt(ty_table, agg_ty, std_crate_ids)
                    || matches!(
                        value::kind(ty_table, ty_table.peeled(agg_ty)),
                        Some(TypeKind::Tuple(_) | TypeKind::Array { .. })
                    )
            })
    }

    fn call_arg_qualifies(at: DemandTaint, a_ty: TypeId, ty_table: &TypeTable) -> bool {
        is_const_str_ref(ty_table, a_ty)
            || is_string_or_ref_string(ty_table, a_ty)
            || at.is_tainted()
    }

    fn normalize_result(
        next: DemandTaint,
        res_ty: TypeId,
        ty_table: &TypeTable,
        std_crate_ids: &BTreeSet<u64>,
    ) -> DemandTaint {
        if next.is_tainted()
            && (is_const_str_ref(ty_table, res_ty)
                || is_owned_string(ty_table, res_ty)
                || (matches!(next, DemandTaint::One(StrOrigin::StrBytes(_)))
                    && !is_str_bytes_carrier(ty_table, res_ty, std_crate_ids)))
        {
            return DemandTaint::None;
        }
        next
    }
}

struct StrTaintTransfer<'a, P: StrTaintPolicy> {
    interns: &'a Interns,
    std_crate_ids: &'a BTreeSet<u64>,
    summaries: Option<&'a SummaryTable<'a>>,
    _policy: PhantomData<P>,
}

impl<P: StrTaintPolicy> ValueTransfer<TaintPair<P::Taint>> for StrTaintTransfer<'_, P> {
    fn seed(&mut self, func: &Func, state: &mut DataflowState<TaintPair<P::Taint>>) {
        P::seed(func, state);
    }

    fn store_value(&self, value: &TaintPair<P::Taint>) -> TaintPair<P::Taint> {
        TaintPair {
            val: value.val,
            addr: P::Taint::bottom(),
        }
    }

    fn propagate_set_field(&self, func: &Func, base: ValueId, field: u32, _v: ValueId) -> bool {
        !is_fmt_arguments_template_field(
            &self.interns.types,
            self.interns,
            func.values[base].ty,
            field as usize,
            self.std_crate_ids,
        )
    }

    fn transfer_op(
        &mut self,
        func: &Func,
        block_idx: RBlockId,
        op_idx: usize,
        op: &Op,
        res: ValueId,
        state: &DataflowState<TaintPair<P::Taint>>,
    ) -> TaintPair<P::Taint> {
        let ty_table = &self.interns.types;
        let res_ty = func.values[res].ty;
        let site = OpSite::new(block_idx, op_idx);
        let mut val = P::Taint::bottom();
        let mut addr = P::Taint::bottom();

        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => {
                let s = *state.val(*v);
                val = s.val;
                addr = s.addr;
            }
            OpKind::CellLoad(c) => {
                val = state.cell(*c).val;
            }
            OpKind::Deref(ptr) | OpKind::Field { base: ptr, .. } => {
                val = state.val(*ptr).val;
            }
            OpKind::BorrowView { root, .. } => {
                val = state.root(*root).val;
            }
            OpKind::RawView { root, path, .. } => {
                let base_taint = state.root(*root).val;
                let base_ty = match root {
                    Root::Cell(c) => func.cells[*c].ty,
                    Root::Value(v) => func.values[*v].ty,
                };
                if is_const_str_ref(ty_table, base_ty) && matches!(path.first(), Some(Proj::Deref))
                {
                    val = P::str_raw(base_taint, site);
                } else {
                    val = base_taint;
                }
            }
            OpKind::SliceView { ptr, .. } => {
                val = state.val(*ptr).val;
            }
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset {
                    val = state.val(*l).val;
                }
            }
            OpKind::Aggregate { ty, fields, .. } => {
                let mut allow_str_bytes: Option<bool> = None;
                for (idx, f) in fields.iter().enumerate() {
                    let ft = state.val(*f).val;
                    if !P::is_tainted(ft) {
                        continue;
                    }
                    if is_fmt_arguments_template_field(
                        ty_table,
                        self.interns,
                        *ty,
                        idx,
                        self.std_crate_ids,
                    ) {
                        continue;
                    }
                    if P::aggregate_field_allowed(
                        ft,
                        *ty,
                        ty_table,
                        self.std_crate_ids,
                        &mut allow_str_bytes,
                    ) {
                        val.join(&ft);
                    }
                }
            }
            OpKind::Cast {
                kind, v, from, to, ..
            } => {
                let vt = state.val(*v).val;
                match kind {
                    CastKind::PointerExposeProvenance => {
                        addr = vt;
                    }
                    CastKind::IntToInt => {
                        addr = state.val(*v).addr;
                    }
                    CastKind::Transmute => {
                        val = transfer_str_cast::<P>(ty_table, *from, *to, vt, site, true);
                    }
                    CastKind::PointerWithExposedProvenance
                    | CastKind::PointerCoercion
                    | CastKind::FloatToInt
                    | CastKind::FloatToFloat
                    | CastKind::IntToFloat
                    | CastKind::PtrToPtr
                    | CastKind::FnPtrToPtr
                    | CastKind::Subtype
                    | CastKind::DynUpcast { .. } => {
                        val = transfer_str_cast::<P>(ty_table, *from, *to, vt, site, false);
                    }
                }
            }
            OpKind::Intrinsic {
                name: iname, args, ..
            } => match self.interns.str(*iname) {
                Some("offset" | "arith_offset" | "slice_get_unchecked") => {
                    if let Some(a0) = args.first() {
                        val = state.val(*a0).val;
                    }
                }
                Some("transmute") => {
                    if let Some(a0) = args.first() {
                        let from = func.values[*a0].ty;
                        let vt = state.val(*a0).val;
                        val = transfer_str_cast::<P>(ty_table, from, res_ty, vt, site, true);
                    }
                }
                _ => {}
            },
            OpKind::Call { callee, args, .. } => {
                if let RCallee::Direct { link_name, .. } = callee {
                    if let Some(csum) = self
                        .summaries
                        .and_then(|s| self.interns.str(*link_name).and_then(|n| s.get(n)))
                    {
                        if csum.has_return_flow() {
                            if csum.returns_str_raw {
                                val.join(&P::local_str_raw(site));
                            }
                            if (csum.param_ret_str_raw
                                | csum.param_ret_str_bytes
                                | csum.param_ret_passthrough
                                | csum.param_ret_addr)
                                != 0
                            {
                                for (i, a) in args.iter().enumerate().take(64) {
                                    let bit = 1u64 << i;
                                    let at = state.val(*a).val;
                                    let a_ty = func.values[*a].ty;
                                    if csum.param_ret_str_raw & bit != 0
                                        && P::call_arg_qualifies(at, a_ty, ty_table)
                                    {
                                        val.join(&P::str_raw(at, site));
                                    }
                                    if csum.param_ret_str_bytes & bit != 0
                                        && P::call_arg_qualifies(at, a_ty, ty_table)
                                    {
                                        val.join(&P::str_bytes(at, site));
                                    }
                                    if csum.param_ret_passthrough & bit != 0 {
                                        val.join(&at);
                                    }
                                    if csum.param_ret_addr & bit != 0 {
                                        addr.join(&at);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => {}
        }

        val = P::normalize_result(val, res_ty, ty_table, self.std_crate_ids);
        TaintPair { val, addr }
    }
}

fn transfer_str_cast<P: StrTaintPolicy>(
    ty_table: &TypeTable,
    from: TypeId,
    to: TypeId,
    vt: P::Taint,
    site: OpSite,
    is_transmute: bool,
) -> P::Taint {
    if is_const_str_ref(ty_table, from) {
        if is_byte_slice_ref(ty_table, to) {
            return P::str_bytes(vt, site);
        }
        let to_raw = if is_transmute {
            is_str_raw_transmute_target(ty_table, to)
        } else {
            is_raw_ptr(ty_table, to)
        };
        if to_raw {
            return P::str_raw(vt, site);
        }
    }
    vt
}

pub(super) fn propagate_taint<P: StrTaintPolicy>(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: Option<&SummaryTable<'_>>,
) -> (Vec<P::Taint>, Vec<P::Taint>) {
    let mut transfer = StrTaintTransfer::<P> {
        interns: af.interns,
        std_crate_ids,
        summaries,
        _policy: PhantomData,
    };
    let pairs = solve_ssa_dataflow(af.func, &facts.flow, &mut transfer).into_values();
    let mut val_taint = Vec::with_capacity(pairs.len());
    let mut addr_taint = Vec::with_capacity(pairs.len());
    for pair in pairs {
        val_taint.push(pair.val);
        addr_taint.push(pair.addr);
    }
    (val_taint, addr_taint)
}

fn for_each_bit(mut mask: u64, mut f: impl FnMut(u8)) {
    while mask != 0 {
        let bit = mask.trailing_zeros() as u8;
        f(bit);
        mask &= mask - 1;
    }
}

pub(super) fn propagate_summary_taint(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: Option<&SummaryTable<'_>>,
) -> (Vec<ParamTaint>, Vec<ParamTaint>) {
    propagate_taint::<SummaryTaintPolicy>(af, facts, std_crate_ids, summaries)
}

/// Shared op-level provenance sink visitor unifying Phase 1 summary observation
/// ([`collect_summary_obs`]) and Phase 2 demand detection ([`super::demand::check_demand_op`]).
pub(super) trait ProvenanceOpSink {
    type Break;

    fn wants_observations(&self) -> bool {
        true
    }

    fn on_exposed_addr(
        &mut self,
        ptr_val: ValueId,
        exposed_res: ValueId,
    ) -> ControlFlow<Self::Break>;

    fn on_pair(
        &mut self,
        a: ValueId,
        b: ValueId,
        check_null: bool,
        force_str_obs: bool,
        label: &str,
    ) -> ControlFlow<Self::Break>;

    fn on_unsummarized_direct_call(
        &mut self,
        _callee_name: &str,
        _args: &[ValueId],
    ) -> ControlFlow<Self::Break> {
        ControlFlow::Continue(())
    }

    fn on_call_solo_arg(
        &mut self,
        callee_name: &str,
        arg_idx: usize,
        arg: ValueId,
    ) -> ControlFlow<Self::Break>;

    fn on_call_pair(
        &mut self,
        callee_name: &str,
        i: u8,
        ai: ValueId,
        j: u8,
        aj: ValueId,
    ) -> ControlFlow<Self::Break>;

    fn on_call_ret_addr(
        &mut self,
        callee_name: &str,
        ret_addr_mask: u64,
        args: &[ValueId],
        res: ValueId,
    ) -> ControlFlow<Self::Break>;

    fn on_other_op(&mut self, _op: &Op) -> ControlFlow<Self::Break> {
        ControlFlow::Continue(())
    }
}

pub(super) fn dispatch_op_sinks<S: ProvenanceOpSink>(
    interns: &Interns,
    ty_table: &TypeTable,
    summaries: Option<&SummaryTable<'_>>,
    op: &Op,
    sink: &mut S,
) -> ControlFlow<S::Break> {
    match &op.kind {
        OpKind::Cast { kind, v, .. } => {
            if *kind == CastKind::PointerExposeProvenance {
                if let Some(res) = op.result {
                    sink.on_exposed_addr(*v, res)?;
                }
            } else {
                sink.on_other_op(op)?;
            }
        }
        OpKind::Binary {
            op: bop, l, r, ty, ..
        } => {
            if sink.wants_observations() && is_ptr_cmp_op(*bop) && is_raw_ptr(ty_table, *ty) {
                sink.on_pair(*l, *r, true, true, "raw pointer comparison")?;
            } else {
                sink.on_other_op(op)?;
            }
        }
        OpKind::Intrinsic {
            name: iname, args, ..
        } => {
            if sink.wants_observations() {
                if let Some(s) = interns.str(*iname) {
                    if is_offset_from_intrinsic(s) && args.len() >= 2 {
                        sink.on_pair(args[0], args[1], false, false, s)?;
                    }
                }
            } else {
                sink.on_other_op(op)?;
            }
        }
        OpKind::Call { callee, args, .. } => {
            if let RCallee::Direct { link_name, .. } = callee {
                let callee_opt = interns.str(*link_name);
                let callee_name = callee_opt.unwrap_or("<direct>");
                let Some(csum) = summaries.and_then(|s| callee_opt.and_then(|n| s.get(n))) else {
                    return sink.on_unsummarized_direct_call(callee_name, args);
                };
                if sink.wants_observations() {
                    if csum.param_solo_obs != 0 {
                        for (i, &a) in args.iter().enumerate().take(64) {
                            if csum.param_solo_obs & (1u64 << i) != 0 {
                                sink.on_call_solo_arg(callee_name, i, a)?;
                            }
                        }
                    }
                    for &(i, j) in &csum.param_pair_obs {
                        if let (Some(&ai), Some(&aj)) = (args.get(i as usize), args.get(j as usize))
                        {
                            sink.on_call_pair(callee_name, i, ai, j, aj)?;
                        }
                    }
                }
                if csum.param_ret_addr != 0 {
                    if let Some(res) = op.result {
                        sink.on_call_ret_addr(callee_name, csum.param_ret_addr, args, res)?;
                    }
                }
            } else {
                sink.on_other_op(op)?;
            }
        }
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Unary { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => sink.on_other_op(op)?,
    }
    ControlFlow::Continue(())
}

struct SummarySink<'a> {
    func: &'a Func,
    interns: &'a Interns,
    ty_table: &'a TypeTable,
    facts: &'a FuncFacts,
    val_taint: &'a [ParamTaint],
    addr_taint: &'a [ParamTaint],
    summaries: Option<&'a SummaryTable<'a>>,
    collect_obs: bool,
    ignore_obs: bool,
    verbose: bool,
    out: FuncSummary,
    solo_reason: Option<String>,
}

impl SummarySink<'_> {
    fn record_pair(
        &mut self,
        a: ParamTaint,
        b: ParamTaint,
        a_is_null: bool,
        b_is_null: bool,
        why: &str,
    ) {
        if !self.collect_obs
            || self.ignore_obs
            || a_is_null
            || b_is_null
            || (a.is_empty() && b.is_empty())
        {
            return;
        }
        let prev_solo = self.out.param_solo_obs;
        let a_mask = a.param_mask();
        let b_mask = b.param_mask();
        if a.local_str_raw || b.local_str_raw || a_mask == 0 || b_mask == 0 {
            self.out.param_solo_obs |= a_mask | b_mask;
        } else {
            for_each_bit(a_mask, |p1| {
                for_each_bit(b_mask, |p2| {
                    if p1 == p2 {
                        if a.has_str_raw_param() || b.has_str_raw_param() {
                            self.out.param_solo_obs |= 1u64 << p1;
                        }
                        // Otherwise same-parameter subtraction/comparison cancels out!
                    } else {
                        self.out.param_pair_obs.insert((p1.min(p2), p1.max(p2)));
                    }
                });
            });
        }
        if self.verbose
            && prev_solo == 0
            && self.out.param_solo_obs != 0
            && self.solo_reason.is_none()
        {
            self.solo_reason = Some(format!("{why} ({a:?} vs {b:?})"));
        }
    }

    fn record_exposed_use(
        &mut self,
        vt: ParamTaint,
        use_out: &AddrUseOutcome,
        pair_label: &str,
        solo_on_non_direct_return: bool,
    ) {
        let can_ret_addr = vt.is_pure_direct_param();
        let mask = vt.param_mask();
        if use_out.purely_returned {
            if can_ret_addr {
                self.out.param_ret_addr |= mask;
            } else if solo_on_non_direct_return && self.collect_obs && !self.ignore_obs {
                self.out.param_solo_obs |= mask;
            }
        } else if self.collect_obs {
            if use_out.escapes_or_solo && !self.ignore_obs {
                self.out.param_solo_obs |= mask;
            }
            for &partner in &use_out.pair_partners {
                self.record_pair(
                    vt,
                    self.addr_taint[partner.0 as usize],
                    false,
                    self.facts.int_consts[partner.0 as usize] == Some(0),
                    pair_label,
                );
            }
        }
    }
    fn record_non_std_str_bytes_obs(
        &mut self,
        af: &ActiveFunc<'_>,
        op: &Op,
        whole_ty_cache: &mut BTreeMap<TypeId, bool>,
        whole_str_params: &mut Option<IndexVec<ValueId, WholeParamMask>>,
    ) {
        match &op.kind {
            OpKind::Cast { kind, v, from, to } => {
                if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
                    && is_const_str_ref(self.ty_table, *from)
                    && is_byte_slice_ref_or_ptr(self.ty_table, *to)
                    && !op.result.is_some_and(|res| {
                        is_o1_non_materializing_byte_slice(self.func, self.facts, res)
                    })
                {
                    let wp = whole_str_params.get_or_insert_with(|| {
                        propagate_whole_str_params(af, self.facts, self.summaries, whole_ty_cache)
                    });
                    self.out.param_uses_str_bytes |= wp[*v].0;
                }
            }
            OpKind::Call { callee, args, .. } => {
                if let RCallee::Direct { link_name, .. } = callee {
                    if let Some(csum) = self
                        .summaries
                        .and_then(|s| self.interns.str(*link_name).and_then(|n| s.get(n)))
                    {
                        let ret_mask = effective_param_ret_str_bytes(
                            op,
                            self.func,
                            self.facts,
                            self.ty_table,
                            csum.param_ret_str_bytes,
                        );
                        let use_mask = csum.param_uses_str_bytes;
                        if (ret_mask | use_mask) != 0 {
                            for (i, &a) in args.iter().enumerate().take(64) {
                                let bit = 1u64 << i;
                                if (use_mask & bit) != 0
                                    || ((ret_mask & bit) != 0
                                        && is_const_str_ref(self.ty_table, self.func.values[a].ty))
                                {
                                    let wp = whole_str_params.get_or_insert_with(|| {
                                        propagate_whole_str_params(
                                            af,
                                            self.facts,
                                            self.summaries,
                                            whole_ty_cache,
                                        )
                                    });
                                    self.out.param_uses_str_bytes |= wp[a].0;
                                }
                            }
                        }
                        if csum.has_unbounded_subslice_as_bytes {
                            self.out.has_unbounded_subslice_as_bytes = true;
                        }
                    }
                }
            }
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => {}
        }
    }
}

impl ProvenanceOpSink for SummarySink<'_> {
    type Break = ();

    fn wants_observations(&self) -> bool {
        self.collect_obs && !self.ignore_obs
    }

    fn on_exposed_addr(&mut self, ptr_val: ValueId, exposed_res: ValueId) -> ControlFlow<()> {
        let vt = self.val_taint[ptr_val.0 as usize];
        let can_ret_addr = vt.is_pure_direct_param();
        if self.collect_obs || can_ret_addr {
            let use_out = classify_exposed_addr_uses(self.func, self.facts, exposed_res);
            self.record_exposed_use(vt, &use_out, "expose_pair", true);
        }
        ControlFlow::Continue(())
    }

    fn on_pair(
        &mut self,
        a: ValueId,
        b: ValueId,
        check_null: bool,
        _force_str_obs: bool,
        label: &str,
    ) -> ControlFlow<()> {
        self.record_pair(
            self.val_taint[a.0 as usize],
            self.val_taint[b.0 as usize],
            check_null && self.facts.null_ptrs[a.0 as usize],
            check_null && self.facts.null_ptrs[b.0 as usize],
            label,
        );
        ControlFlow::Continue(())
    }

    fn on_call_solo_arg(
        &mut self,
        _callee_name: &str,
        _arg_idx: usize,
        arg: ValueId,
    ) -> ControlFlow<()> {
        self.out.param_solo_obs |= self.val_taint[arg.0 as usize].param_mask();
        ControlFlow::Continue(())
    }

    fn on_call_pair(
        &mut self,
        callee_name: &str,
        _i: u8,
        ai: ValueId,
        _j: u8,
        aj: ValueId,
    ) -> ControlFlow<()> {
        self.record_pair(
            self.val_taint[ai.0 as usize],
            self.val_taint[aj.0 as usize],
            self.facts.null_ptrs[ai.0 as usize],
            self.facts.null_ptrs[aj.0 as usize],
            callee_name,
        );
        ControlFlow::Continue(())
    }

    fn on_call_ret_addr(
        &mut self,
        _callee_name: &str,
        ret_addr_mask: u64,
        args: &[ValueId],
        res: ValueId,
    ) -> ControlFlow<()> {
        let need_uses = self.collect_obs
            || args.iter().enumerate().take(64).any(|(i, a)| {
                (ret_addr_mask & (1u64 << i)) != 0
                    && self.val_taint[a.0 as usize].is_pure_direct_param()
            });
        if need_uses {
            let use_out = classify_exposed_addr_uses(self.func, self.facts, res);
            for (i, a) in args.iter().enumerate().take(64) {
                if (ret_addr_mask & (1u64 << i)) == 0 {
                    continue;
                }
                self.record_exposed_use(
                    self.val_taint[a.0 as usize],
                    &use_out,
                    "ret_addr_pair",
                    false,
                );
            }
        }
        ControlFlow::Continue(())
    }

    fn on_other_op(&mut self, op: &Op) -> ControlFlow<()> {
        if let OpKind::Cast {
            kind: CastKind::PointerCoercion,
            from,
            ..
        } = &op.kind
        {
            if self.wants_observations() {
                // Format-argument constructors like `Argument::new_pointer(&p)` coerce
                // `<*const T as Pointer>::fmt` (which has `param_solo_obs & 1 != 0`) into a
                // function pointer while storing param 0 (`&p`). Propagate that observation
                // onto param 0 when param 0 is a reference/pointer.
                if let Some(TypeKind::FnDef {
                    instance: Some(inst),
                    ..
                }) = value::kind(self.ty_table, self.ty_table.peeled(*from))
                {
                    if let Some(csum) = self
                        .summaries
                        .and_then(|s| self.interns.str(inst.link_name).and_then(|n| s.get(n)))
                    {
                        if csum.param_solo_obs & 1 != 0 && !self.func.params().is_empty() {
                            let p0_ty = self.func.values[self.func.params()[0]].ty;
                            if matches!(
                                value::kind(self.ty_table, self.ty_table.peeled(p0_ty)),
                                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                            ) && !is_const_str_ref(self.ty_table, p0_ty)
                            {
                                self.out.param_solo_obs |= 1;
                            }
                        }
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }
}

pub(super) fn collect_summary_obs(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    val_taint: &[ParamTaint],
    addr_taint: &[ParamTaint],
    std_crate_ids: &BTreeSet<u64>,
    summaries: Option<&SummaryTable<'_>>,
    collect_obs: bool,
) -> (FuncSummary, Option<String>) {
    let name = af.name;
    let func = af.func;
    let interns = af.interns;
    let is_std = af.is_std;
    let ty_table = &interns.types;
    let ignore_obs = is_std_alignment_helper(name, is_std);
    let verbose = collect_obs && str_prov_debug_level() >= 2;

    let mut sink = SummarySink {
        func,
        interns,
        ty_table,
        facts,
        val_taint,
        addr_taint,
        summaries,
        collect_obs,
        ignore_obs,
        verbose,
        out: FuncSummary::default(),
        solo_reason: None,
    };
    let mut whole_ty_cache: BTreeMap<TypeId, bool> = BTreeMap::new();
    let mut whole_str_params: Option<IndexVec<ValueId, WholeParamMask>> = None;

    // Collect observations and return summaries across reachable blocks.
    for &b_idx in facts.flow.reached_blocks() {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            let prev_solo = sink.out.param_solo_obs;
            let _ = dispatch_op_sinks(interns, ty_table, summaries, op, &mut sink);
            if collect_obs && !is_std {
                sink.record_non_std_str_bytes_obs(
                    af,
                    op,
                    &mut whole_ty_cache,
                    &mut whole_str_params,
                );
            }
            if verbose
                && prev_solo == 0
                && sink.out.param_solo_obs != 0
                && sink.solo_reason.is_none()
            {
                sink.solo_reason = Some(format!("bb{}#op{o_idx}: {:?}", b_idx.0, op.kind));
            }
        }

        if !collect_obs || verbose {
            if let RTerm::Return(Some(ret_v)) = block.term {
                let ret_ty = func.values[ret_v].ty;
                let rt = val_taint[ret_v.0 as usize];
                if let ParamMaskKind::Present { mask, kind } = rt.params {
                    let params = mask.get();
                    if is_const_str_ref(ty_table, ret_ty) {
                        sink.out.param_ret_passthrough |= params;
                    } else if is_owned_string(ty_table, ret_ty) {
                        // Fresh heap allocation; does not alias parameter provenance.
                    } else {
                        match kind {
                            ParamKind::StrRaw => {
                                if is_std && is_byte_slice_ref(ty_table, ret_ty) {
                                    sink.out.param_ret_str_bytes |= params;
                                } else {
                                    sink.out.param_ret_str_raw |= params;
                                }
                            }
                            ParamKind::StrBytes => {
                                if is_str_bytes_carrier(ty_table, ret_ty, std_crate_ids) {
                                    sink.out.param_ret_str_bytes |= params;
                                }
                            }
                            ParamKind::Direct => {
                                for_each_bit(params, |param| {
                                    let bit = 1u64 << param;
                                    // Special case: `String::as_bytes(&self) -> &[u8]` /
                                    // `String::as_ptr(&self) -> *const u8` access `self.vec`
                                    // directly inside `alloc` without going through `&str`.
                                    let p_ty = func
                                        .params()
                                        .get(param as usize)
                                        .map(|v| func.values[*v].ty);
                                    if p_ty.is_some_and(|t| is_string_or_ref_string(ty_table, t)) {
                                        if is_raw_ptr(ty_table, ret_ty) {
                                            sink.out.param_ret_str_raw |= bit;
                                        } else if is_byte_slice_ref(ty_table, ret_ty) {
                                            sink.out.param_ret_str_bytes |= bit;
                                        } else {
                                            sink.out.param_ret_passthrough |= bit;
                                        }
                                    } else {
                                        sink.out.param_ret_passthrough |= bit;
                                    }
                                });
                            }
                        }
                    }
                }
                if rt.local_str_raw
                    && !is_const_str_ref(ty_table, ret_ty)
                    && !is_owned_string(ty_table, ret_ty)
                {
                    sink.out.returns_str_raw = true;
                }
            }
        }
    }

    if !collect_obs && !func.params().is_empty() {
        let has_str_return = facts.flow.reached_blocks().iter().any(|&b_idx| {
            matches!(
                func.blocks[b_idx].term,
                RTerm::Return(Some(ret_v))
                    if ty_carries_whole_str(ty_table, func.values[ret_v].ty, &mut whole_ty_cache)
            )
        });
        if has_str_return {
            let wp = propagate_whole_str_params(af, facts, summaries, &mut whole_ty_cache);
            for &b_idx in facts.flow.reached_blocks() {
                if let RTerm::Return(Some(ret_v)) = func.blocks[b_idx].term {
                    if ty_carries_whole_str(ty_table, func.values[ret_v].ty, &mut whole_ty_cache) {
                        sink.out.param_ret_whole_str |= wp[ret_v].0;
                    }
                }
            }
        }
    }

    if collect_obs
        && !is_std
        && !sink.out.has_unbounded_subslice_as_bytes
        && func_has_unbounded_subslice_to_bytes(func, interns, ty_table, facts, summaries)
    {
        sink.out.has_unbounded_subslice_as_bytes = true;
    }

    let mut out = sink.out;
    // Never let internal `core`/`alloc` single-`&str` helpers (like `str::is_ascii`, `count_chars`,
    // `str::len`, `fmt::Display`) claim `param_solo_obs` on a `&str` parameter. Provenance-observing
    // stdlib helpers either take raw pointers (`ptr::eq`, `offset_from`, `Pointer::fmt`) or compare
    // TWO `&str` parameters (`str::substr_range`, recorded in `param_pair_obs`).
    if collect_obs && is_std && out.param_solo_obs != 0 {
        for (i, p) in func.params().iter().enumerate() {
            if i < 64 && is_const_str_ref(ty_table, func.values[*p].ty) {
                out.param_solo_obs &= !(1u64 << i);
            }
        }
    }

    let debug_line = if verbose && out.param_solo_obs != 0 {
        Some(format!(
            "[str-prov:sum] `{}` solo={:#x} pair={:?} ret_pass={:#x} reason={}",
            name.as_str(),
            out.param_solo_obs,
            out.param_pair_obs,
            out.param_ret_passthrough,
            sink.solo_reason.as_deref().unwrap_or("<none>"),
        ))
    } else {
        None
    };

    (out, debug_line)
}

fn func_has_unbounded_subslice_to_bytes(
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
    facts: &FuncFacts,
    summaries: Option<&SummaryTable<'_>>,
) -> bool {
    let mut seeds: Vec<ValueId> = Vec::new();
    for &b_idx in facts.flow.reached_blocks() {
        for op in func.blocks[b_idx].all_ops() {
            if let Some(res) = op.result {
                if is_unbounded_one_sided_str_range(op, func, interns, ty_table) {
                    seeds.push(res);
                }
            }
        }
    }
    if seeds.is_empty() {
        return false;
    }
    let mut val_t = vec![false; func.values.len()];
    let mut cell_t = vec![false; func.cells.len()];
    for v in seeds {
        val_t[v.0 as usize] = true;
    }
    loop {
        let mut changed = false;
        for &b_idx in facts.flow.reached_blocks() {
            let block = &func.blocks[b_idx];
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if val_t[v.0 as usize] && !cell_t[cell.0 as usize] {
                            cell_t[cell.0 as usize] = true;
                            changed = true;
                        }
                    }
                    OpKind::Cast { kind, v, from, to } => {
                        if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
                            && val_t[v.0 as usize]
                            && is_const_str_ref(ty_table, *from)
                            && is_byte_slice_ref_or_ptr(ty_table, *to)
                            && !op.result.is_some_and(|res| {
                                is_o1_non_materializing_byte_slice(func, facts, res)
                            })
                        {
                            return true;
                        }
                    }
                    OpKind::Call { callee, args, .. } => {
                        if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(csum) = summaries
                                .and_then(|s| interns.str(*link_name).and_then(|n| s.get(n)))
                            {
                                let ret_mask = effective_param_ret_str_bytes(
                                    op,
                                    func,
                                    facts,
                                    ty_table,
                                    csum.param_ret_str_bytes,
                                );
                                let use_mask = csum.param_uses_str_bytes;
                                if (ret_mask | use_mask) != 0 {
                                    for (i, &a) in args.iter().enumerate().take(64) {
                                        let bit = 1u64 << i;
                                        if val_t[a.0 as usize]
                                            && ((use_mask & bit) != 0
                                                || ((ret_mask & bit) != 0
                                                    && is_const_str_ref(
                                                        ty_table,
                                                        func.values[a].ty,
                                                    )))
                                        {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {}
                }
                if let Some(res) = op.result {
                    let next = match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) | OpKind::Deref(v) => val_t[v.0 as usize],
                        OpKind::CellLoad(c) => cell_t[c.0 as usize],
                        OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } => {
                            match root {
                                Root::Cell(c) => cell_t[c.0 as usize],
                                Root::Value(v) => val_t[v.0 as usize],
                            }
                        }
                        OpKind::Field { base, .. } => val_t[base.0 as usize],
                        OpKind::Aggregate { fields, .. } => {
                            fields.iter().any(|f| val_t[f.0 as usize])
                        }
                        OpKind::Cast { v, .. } => val_t[v.0 as usize],
                        OpKind::Const(_)
                        | OpKind::Repeat { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellStore { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => false,
                    };
                    if next && !val_t[res.0 as usize] {
                        val_t[res.0 as usize] = true;
                        changed = true;
                    }
                }
            }
            block.term.for_each_target(|target| {
                for (&param, &arg) in func.blocks[target.block]
                    .params
                    .iter()
                    .zip(target.args.iter())
                {
                    if val_t[arg.0 as usize] && !val_t[param.0 as usize] {
                        val_t[param.0 as usize] = true;
                        changed = true;
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }
    false
}

fn effective_param_ret_str_bytes(
    op: &Op,
    func: &Func,
    facts: &FuncFacts,
    ty_table: &TypeTable,
    ret_mask: u64,
) -> u64 {
    if ret_mask == 0 {
        return 0;
    }
    let is_o1 = op.result.is_some_and(|res| {
        func.ty(res)
            .is_some_and(|ty| is_byte_slice_ref_or_ptr(ty_table, ty))
            && is_o1_non_materializing_byte_slice(func, facts, res)
    });
    if is_o1 {
        0
    } else {
        ret_mask
    }
}

fn is_subslicing_str_call_semantic(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::StrIndex
                | StandardOperation::StrGet
                | StandardOperation::StrSliceUnchecked
                | StandardOperation::StrTrim
                | StandardOperation::StrTrimStart
                | StandardOperation::StrTrimEnd
                | StandardOperation::StrTrimAscii
                | StandardOperation::StrTrimAsciiStart
                | StandardOperation::StrTrimAsciiEnd
                | StandardOperation::StrStripPrefix
                | StandardOperation::StrStripSuffix
                | StandardOperation::StrSplitOnce
                | StandardOperation::StrRsplitOnce
        )
    )
}

fn ty_carries_whole_str(table: &TypeTable, ty: TypeId, cache: &mut BTreeMap<TypeId, bool>) -> bool {
    let root = table.peeled(ty);
    if let Some(&cached) = cache.get(&root) {
        return cached;
    }
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    let mut found = false;
    while let Some(cur) = stack.pop() {
        let peeled = table.peeled(cur);
        if let Some(&cached) = cache.get(&peeled) {
            if cached {
                found = true;
                break;
            }
            continue;
        }
        if !seen.insert(peeled) {
            continue;
        }
        let Some(desc) = table.get(peeled) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Str | TypeKind::Dynamic { .. } | TypeKind::Opaque => {
                found = true;
                break;
            }
            TypeKind::Pattern(inner)
            | TypeKind::Reference { pointee: inner, .. }
            | TypeKind::RawPointer { pointee: inner, .. }
            | TypeKind::Array { element: inner, .. }
            | TypeKind::Slice(inner) => {
                stack.push(*inner);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                if !is_owned_string(table, peeled) {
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
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
    cache.insert(root, found);
    found
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct WholeParamMask(u64);

impl Lattice for WholeParamMask {
    fn bottom() -> Self {
        Self(0)
    }

    fn join(&mut self, other: &Self) -> bool {
        let next = self.0 | other.0;
        if next != self.0 {
            self.0 = next;
            true
        } else {
            false
        }
    }
}

struct WholeParamTransfer<'a> {
    interns: &'a Interns,
    summaries: Option<&'a SummaryTable<'a>>,
    ty_cache: &'a mut BTreeMap<TypeId, bool>,
}

impl ValueTransfer<WholeParamMask> for WholeParamTransfer<'_> {
    fn seed(&mut self, func: &Func, state: &mut DataflowState<WholeParamMask>) {
        let ty_table = &self.interns.types;
        for (idx, &param) in func.params().iter().enumerate().take(64) {
            if ty_carries_whole_str(ty_table, func.values[param].ty, self.ty_cache) {
                state.join_val(param, &WholeParamMask(1u64 << idx));
            }
        }
    }

    fn transfer_op(
        &mut self,
        func: &Func,
        _block_idx: RBlockId,
        _op_idx: usize,
        op: &Op,
        res: ValueId,
        state: &DataflowState<WholeParamMask>,
    ) -> WholeParamMask {
        let ty_table = &self.interns.types;
        let res_ty = func.values[res].ty;
        if !ty_carries_whole_str(ty_table, res_ty, self.ty_cache) {
            return WholeParamMask(0);
        }
        match &op.kind {
            OpKind::Copy(v)
            | OpKind::Move(v)
            | OpKind::Deref(v)
            | OpKind::Field { base: v, .. } => *state.val(*v),
            OpKind::CellLoad(c) => *state.cell(*c),
            OpKind::BorrowView { root, path, .. } => {
                if !path.iter().any(|p| matches!(p, Proj::Subslice { .. })) {
                    *state.root(*root)
                } else {
                    WholeParamMask(0)
                }
            }
            OpKind::Aggregate { fields, .. } => {
                WholeParamMask(fields.iter().fold(0u64, |acc, &f| acc | state.val(f).0))
            }
            OpKind::Cast { kind, v, .. } => {
                if matches!(kind, CastKind::Subtype | CastKind::PointerCoercion) {
                    *state.val(*v)
                } else {
                    WholeParamMask(0)
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                let mut mask = 0u64;
                if !is_subslicing_str_call_semantic(semantic) {
                    if let RCallee::Direct { link_name, .. } = callee {
                        if let Some(csum) = self
                            .summaries
                            .and_then(|s| self.interns.str(*link_name).and_then(|n| s.get(n)))
                        {
                            let ret_mask = csum.param_ret_whole_str;
                            if ret_mask != 0 {
                                for (i, &a) in args.iter().enumerate().take(64) {
                                    if (ret_mask & (1u64 << i)) != 0 {
                                        mask |= state.val(a).0;
                                    }
                                }
                            }
                        }
                    }
                }
                WholeParamMask(mask)
            }
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => WholeParamMask(0),
        }
    }
}

fn propagate_whole_str_params(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    summaries: Option<&SummaryTable<'_>>,
    ty_cache: &mut BTreeMap<TypeId, bool>,
) -> IndexVec<ValueId, WholeParamMask> {
    let ty_table = &af.interns.types;
    let has_str_param = af
        .func
        .params()
        .iter()
        .take(64)
        .any(|&param| ty_carries_whole_str(ty_table, af.func.values[param].ty, ty_cache));
    if !has_str_param {
        return IndexVec::from_elem(WholeParamMask(0), af.func.values.len());
    }
    let mut transfer = WholeParamTransfer {
        interns: af.interns,
        summaries,
        ty_cache,
    };
    solve_ssa_dataflow(af.func, &facts.flow, &mut transfer).into_values()
}
