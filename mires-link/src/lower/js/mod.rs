//! The JavaScript lowering of a JIR-R [`Func`] over `&TypeTable`, `&Interns`, and [`Plan`].
//!
//! [`JsCx`] is the lowering context one function is lowered through. Submodules (`call/`,
//! `intrinsics/`, `unsize.rs`, `host.rs`, `place.rs`, `ptr/`, `rvalue.rs`, `constant.rs`,
//! `emit/`) extend it via `impl JsCx<'_>` methods without threading extra state:
//!
//! - `expr_of(v)`: the JavaScript expression of an SSA value — the cached inline expression when
//!   the plan inlined it, its `let` name otherwise (`ty_of(v)` is its type);
//! - `cell_expr(c)`/`cell_ty(c)`: a cell's storage expression (`x` or `x[0]` when boxed);
//! - `walk_place`/`borrow_view`/`raw_view`/`read_place`/`write_place` (`place.rs`);
//! - `deref_read`/`deref_write`/`write_indirect`/`ptr_*`/`cast_pointer`/`build_fat` (`ptr/`);
//! - `binary`/`unary`/`cast`/`aggregate`/`repeat`/`discriminant`/`set_discriminant` (`rvalue.rs`);
//! - `const_expr`/`string_literal`/`caller_location_value` (`constant.rs`);
//! - `temp(value)`: a hoisted `$tN` temporary declared in the prelude;
//! - `zombie(message)`: records a zombie and returns the `__rt.js_abort` poison expression;
//! - `loc_of(origin)`: the `Stmt::Loc` marker of an origin, deduplicated per block;
//! - `decline(op, detail)`: the one way to say no (never panic, never emit wrong JavaScript).

pub mod ast_util;
pub(crate) mod byte_layout_union;
pub(crate) mod byte_view;
pub mod call;
pub mod constant;
pub mod emit;
pub mod export_boundary;
mod fn_opt;
pub mod function;
pub mod host;
pub mod host_box;
pub mod i128_limbs;
pub mod i64_pair;
pub mod intrinsics;
pub mod loop_opt;
mod map_entry;
pub mod module_ops;
pub mod place;
pub(crate) mod pod_codec;
pub mod post_opt;
pub mod ptr;
pub mod rvalue;
mod slice_sort;
pub mod soa;
pub mod unsize;
pub mod value;
pub mod verify_ast;
pub mod word32;

pub use ast_util::Atom;
pub(crate) use byte_view as byte_view_analysis;
pub use byte_view::{
    ByteView, ByteViewBase, ByteViewMode, LazyByteViewMat, LazyMatStrategy, ThinPtrSource,
};

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{
    AbiRewritten, CellId, Func, FuncStage, Op, OpKind, RBlockId, Root, ValueId, VerifiedFunc,
};
use mires_jsast::jsast::{self, Expr, Loc, Stmt};
use mires_runtime::rt_helper::ShimHelper;

/// Builds `__rt.<helper>(args...)` from the canonical single-source [`ShimHelper`] registry.
pub(super) fn shim_call(helper: ShimHelper, args: Vec<Expr>) -> Expr {
    debug_assert!(
        helper
            .arity()
            .is_some_and(|range| u8::try_from(args.len()).is_ok_and(|n| range.contains(&n))),
        "ShimHelper::{helper:?} (`{}`) called with {} args outside declared arity {:?}",
        helper.name(),
        args.len(),
        helper.arity(),
    );
    jsast::rt_call(helper.name(), args)
}

/// Matches `__rt.<member>` against the canonical [`ShimHelper`] registry.
pub(super) fn match_shim_member(expr: &Expr) -> Option<ShimHelper> {
    ast_util::rt_member(expr).and_then(ShimHelper::from_name)
}
use crate::jir::decline::{Decline, LowerDecline, OpClass};
use mires_object::index_vec::IndexVec;
use mires_object::item::{JsName, Zombie};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{OriginId, OriginTable, SourceFact, SourceFactId};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{TypeId, TypeTable};
use mires_object::opts::Opts;

use super::plan::Plan;

/// The lowering result type: a JavaScript value or a `Decline`.
pub type Res<T> = Result<T, Decline>;

/// The one constructor of a lowering decline.
#[track_caller]
pub fn decline(op: OpClass, detail: impl Into<String>) -> Decline {
    Decline::Lower(LowerDecline::other(op, detail))
}

/// Resolves an interned string or fails cleanly with a [`Decline`] rather than silently
/// substituting an empty string.
#[track_caller]
pub(crate) fn require_interned_str<'a>(
    interns: &'a Interns,
    id: StrId,
    op: OpClass,
    role: &str,
) -> Res<&'a str> {
    interns
        .str(id)
        .ok_or_else(|| decline(op, format!("missing interned string {id:?} for {role}")))
}

/// A [`mires_object::jir::types::FieldKey`] whose interned name (if any) has been validated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ResolvedFieldKey<'a> {
    Name(&'a str),
    Index(u32),
    Transparent,
}

/// The name of the trailing caller `Location` parameter (`intrinsics.rs:65`).
pub const CALLER_LOCATION_PARAM: &str = "$loc";

/// Pending `RTerm::Return` payload for a callee returning
/// [`crate::plan::abi_flat::SentinelResultShape`].
pub(super) enum PendingSentinelReturn {
    OkSingle(Expr),
    OkMulti {
        expr: Expr,
        payload: crate::plan::abi_flat::NichePayloadShape,
    },
    Err(Option<Expr>),
    Virtual {
        lanes: Vec<Expr>,
        err: Option<Expr>,
        shares_err_slot: bool,
    },
    Canonical {
        value: Expr,
        shape: crate::plan::abi_flat::SentinelResultShape,
    },
}

/// Pending `RTerm::Return` payload for a callee returning
/// [`crate::plan::abi_flat::NicheProductResultShape`].
pub(super) enum PendingNicheProductReturn {
    None,
    Some {
        expr: Expr,
        shape: crate::plan::abi_flat::NicheProductResultShape,
    },
    Virtual {
        lanes: Vec<Expr>,
    },
    Canonical {
        value: Expr,
        shape: crate::plan::abi_flat::NicheProductResultShape,
    },
}

/// The return payload parked by the last returning block for the `Region::Return` that follows.
pub(super) enum PendingReturn {
    /// Standard (or tagged/recursive/slice flat-ABI) return expression.
    Value(Expr),
    /// Signed-`Int32` `(lo, hi)` pair for a `flat_abi` `i64_pair` return.
    I64Pair(i64_pair::I64PairExpr),
    /// Payload for a `flat_abi` `SentinelResult` return.
    Sentinel(PendingSentinelReturn),
    /// Payload for a `flat_abi` `NicheProduct` return.
    NicheProduct(PendingNicheProductReturn),
    /// Payload for a `flat_abi` `ByValueOptRef` return (`null` or dereferenced `*p`).
    ByValueOptRef(PendingByValueOptRefReturn),
    /// Payload for a virtualized small 2..=4-variant `Tagged` enum return (`TAG` + spill slots).
    Tagged(PendingTaggedReturn),
}

/// Parked return payload for a callee returning a small virtualized
/// [`crate::plan::abi_flat::TaggedShape`].
pub(super) enum PendingTaggedReturn {
    Construct {
        variant: u32,
        field_exprs: Vec<Expr>,
        shape: crate::plan::abi_flat::TaggedShape,
    },
    Virtual {
        lanes: Vec<Expr>,
        shape: crate::plan::abi_flat::TaggedShape,
    },
    Canonical {
        value: Expr,
        shape: crate::plan::abi_flat::TaggedShape,
    },
}

/// How a virtual small 2..=4-variant [`crate::plan::abi_flat::TaggedShape`] value is represented
/// in [`JsCx`].
#[derive(Clone, Debug)]
pub(super) enum VirtualTaggedRep {
    /// Materialized in `1 + payload_lanes` local variables: `lane_vars[0]` holds the enum `TAG`
    /// value and `lane_vars[1..]` hold the packed physical payload slots.
    Slot { lane_vars: Vec<String> },
    /// Inline `Move`/`Copy` alias forwarding lazily to `source`.
    InlineAlias(ValueId),
    /// Inline `Aggregate` or `Const(ConstTree::Variant)` emitted directly at `Return` or a
    /// virtual `Phi` edge copy.
    InlineConstruct,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualTagged {
    pub shape: crate::plan::abi_flat::TaggedShape,
    pub rep: VirtualTaggedRep,
}

/// Parked return payload for a callee returning [`crate::plan::abi_flat::ByValueOptRefResultShape`].
pub(super) enum PendingByValueOptRefReturn {
    None,
    Some(Expr),
    Virtual(Expr),
    Canonical {
        value: Expr,
        shape: crate::plan::abi_flat::ByValueOptRefResultShape,
    },
}

/// How a virtual [`crate::plan::abi_flat::ByValueOptRefResultShape`] value is represented in [`JsCx`].
#[derive(Clone, Debug)]
pub(super) enum VirtualByValueOptRefRep {
    /// Materialized in 1 scalar local variable (`null` signals `none_variant`, non-null holds `*p`).
    Slot { val_var: String },
    /// Inline `Move`/`Copy` alias forwarding lazily to `source`.
    InlineAlias(ValueId),
    /// Inline `Aggregate` or `Const(ConstTree::Variant)` emitted directly at `Return` or a
    /// virtual `Phi` edge copy.
    InlineConstruct,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualByValueOptRef {
    pub shape: crate::plan::abi_flat::ByValueOptRefResultShape,
    pub rep: VirtualByValueOptRefRep,
}

/// How a virtual [`crate::plan::abi_flat::NicheProductResultShape`] value is represented in [`JsCx`].
#[derive(Clone, Debug)]
pub(super) enum VirtualNicheProductRep {
    /// Materialized in `k` scalar local variables (`lane_vars[0] === $se` signals `none_variant`,
    /// and `lane_vars[0..k]` hold the payload lanes when `lane_vars[0] !== $se`).
    Slot { lane_vars: Vec<String> },
    /// Inline `Move`/`Copy` alias forwarding lazily to `source`.
    InlineAlias(ValueId),
    /// Inline `Aggregate` or `Const(ConstTree::Variant)` emitted directly at `Return` or a
    /// virtual `Phi` edge copy.
    InlineConstruct,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualNicheProduct {
    pub shape: crate::plan::abi_flat::NicheProductResultShape,
    pub rep: VirtualNicheProductRep,
}

/// How a virtual [`crate::plan::abi_flat::SentinelResultShape`] value is represented in [`JsCx`].
#[derive(Clone, Debug)]
pub(super) enum VirtualSentinelRep {
    /// Materialized in local variables (`lane_vars[0] === $se` signals `err_variant`; `lane_vars`
    /// holds `1` lane for `Zst`/`Single` or `2..=8` lanes for `Multi`, and `err_var` holds the
    /// captured error payload when non-ZST and used). When `shape.shares_err_slot()` (`k == 2 &&
    /// err_field.is_some()`), `err_var` aliases `lane_vars[1]`.
    Slot {
        lane_vars: Vec<String>,
        err_var: Option<String>,
        deferred_err: bool,
    },
    /// Inline `Move`/`Copy` alias forwarding lazily to `source`.
    InlineAlias(ValueId),
    /// Inline `Aggregate` or `Const(ConstTree::Variant)` emitted directly at `Return` or a
    /// virtual `Phi` edge copy.
    InlineConstruct,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualSentinel {
    pub shape: crate::plan::abi_flat::SentinelResultShape,
    pub rep: VirtualSentinelRep,
}

/// Scalarized local SoA element reference (`&T` / `&mut T`) kept in `(buf, off)` form.
#[derive(Clone, Debug)]
pub(super) struct SoaElemRef {
    pub buf: Expr,
    pub off: Expr,
}

/// Scalarized local SoA nested sub-aggregate reference (`&Sub` / `&mut Sub`).
#[derive(Clone, Debug)]
pub(super) struct SoaSubFieldRef {
    pub buf: Expr,
    pub off: Expr,
    pub elem_ty: TypeId,
    pub sub_path: Vec<u32>,
}

/// Scalarized local SoA `bool` field reference (`&bool` / `&mut bool`).
#[derive(Clone, Debug)]
pub(super) struct SoaBoolRef {
    pub buf: Expr,
    pub col: String,
    pub off: Expr,
}

/// Unified scalarized SoA reference binding for an SSA [`ValueId`].
///
/// Keeping all three scalarized SoA forms in one sum type makes it structurally impossible for a
/// single `ValueId` to appear in multiple SoA maps simultaneously.
#[derive(Clone, Debug)]
pub(super) enum SoaBinding {
    Elem(SoaElemRef),
    SubField(SoaSubFieldRef),
    BoolElem(SoaBoolRef),
}

/// Non-default SSA value representation overlay stored in [`EmitState::special_values`].
///
/// Unifies the mutually-exclusive virtual carrier and split-value representations for an SSA
/// [`ValueId`] so lowering dispatches via one exhaustive `match` instead of probing separate maps.
#[derive(Clone, Debug)]
pub(super) enum SpecialValueRepr {
    /// Virtual `SentinelResult` value kept unboxed across calls, phis, and returns.
    VirtualSentinel(VirtualSentinel),
    /// Virtual `NicheProduct` value kept unboxed across calls, phis, and returns.
    VirtualNicheProduct(VirtualNicheProduct),
    /// Non-inline `Field(v, some_variant, some_field)` unwrap of a `VirtualNicheProduct` whose
    /// uses are all unboxed and which transitions to [`Self::TaggedExpr`] when lowered.
    VirtualNichePayload,
    /// Virtual `ByValueOptRef` (`Option<&T>` returning `null | *p`) kept unboxed across calls,
    /// phis, and returns.
    VirtualByValueOptRef(VirtualByValueOptRef),
    /// Unwrapped `&T` (or `Copy`/`Move`/`&*r` alias) extracted from a `VirtualByValueOptRef`:
    /// holds the already-dereferenced `pointee` value directly so `Deref` is an identity read.
    VirtualByValueOptRefUnwrap,
    /// Virtual small 2..=4-variant `Tagged` enum kept unboxed across calls, phis, and returns.
    VirtualTagged(VirtualTagged),
    /// Tagged direct-call result or unwrapped niche payload kept as a virtual canonical object
    /// description backed by captured scalar locals.
    TaggedExpr(Expr),
    /// Normalized signed-`Int32` `(lo, hi)` pair expressions for a 64-bit integer value.
    I64Pair(i64_pair::I64PairExpr),
    /// Carried 64-bit `*WithOverflow` result `(pair, overflow_flag)` keyed by the pair value.
    I64Overflow {
        pair: i64_pair::I64PairExpr,
        ovf: Expr,
    },
    /// Normalized signed-`Int32` `[l0, l1, l2, l3]` limbs for a 128-bit integer value.
    I128Limbs(Box<i128_limbs::I128LimbsExpr>),
    /// Carried 128-bit `AddWithOverflow`/`SubWithOverflow` result `([l0..l3], overflow_flag)`.
    I128Overflow(Box<(i128_limbs::I128LimbsExpr, Expr)>),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum VirtualCandKind {
    Call,
    Phi,
    Construct,
    Alias(ValueId),
}

type VirtualCandMap<S> = BTreeMap<ValueId, (S, VirtualCandKind)>;

struct VirtualCandidates<S> {
    target: Option<S>,
    cands: VirtualCandMap<S>,
}

/// Parameterizes virtual-carrier candidate collection, alias/use fixpoint pruning, and slot
/// materialization across `SentinelResultShape`, `NicheProductResultShape`,
/// `ByValueOptRefResultShape`, and small `TaggedShape` enums.
trait VirtualCarrierShape: Clone + PartialEq {
    type Virtual;

    fn ty(&self) -> TypeId;
    fn target_shape(env: &LowerEnv<'_>) -> Option<Self>;
    fn variant_valid(&self, table: &TypeTable, variant: u32, field_count: usize) -> bool;
    fn payload_needs_clone(&self, table: &TypeTable) -> bool;
    fn field_read_allowed(&self, variant: u32, field: u32, res_zst: bool) -> bool;
    fn field_result_uses_allowed(
        &self,
        _env: &LowerEnv<'_>,
        _variant: u32,
        _field: u32,
        _result: Option<ValueId>,
        _cands: &VirtualCandMap<Self>,
    ) -> bool {
        true
    }
    fn build_slot(
        self,
        primary: String,
        env: &LowerEnv<'_>,
        state: &mut EmitState,
    ) -> Self::Virtual;
    fn build_inline_construct(self) -> Self::Virtual;
    fn build_inline_alias(self, src: ValueId) -> Self::Virtual;
}

impl VirtualCarrierShape for crate::plan::abi_flat::SentinelResultShape {
    type Virtual = VirtualSentinel;

    fn ty(&self) -> TypeId {
        self.ty
    }

    fn target_shape(env: &LowerEnv<'_>) -> Option<Self> {
        env.target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.sentinel())
            .cloned()
    }

    fn variant_valid(&self, _table: &TypeTable, variant: u32, field_count: usize) -> bool {
        (variant == self.ok_variant
            && self
                .ok_payload
                .field()
                .is_none_or(|fi| (fi as usize) < field_count))
            || (variant == self.err_variant
                && self
                    .err_field
                    .is_none_or(|(fi, _)| (fi as usize) < field_count))
    }

    fn payload_needs_clone(&self, table: &TypeTable) -> bool {
        self.payload_needs_clone(table)
    }

    fn field_read_allowed(&self, variant: u32, field: u32, res_zst: bool) -> bool {
        (variant == self.ok_variant && (self.ok_payload.field() == Some(field) || res_zst))
            || (variant == self.err_variant
                && (self.err_field.is_some_and(|(f, _)| f == field) || res_zst))
    }

    fn build_slot(
        self,
        primary: String,
        env: &LowerEnv<'_>,
        state: &mut EmitState,
    ) -> Self::Virtual {
        let ok_lanes = self.ok_lanes() as usize;
        let mut lane_vars = Vec::with_capacity(ok_lanes);
        lane_vars.push(primary);
        for _ in 1..ok_lanes {
            lane_vars.push(state.alloc_temp(&env.plan.globals));
        }
        let err_var = if self.shares_err_slot() {
            Some(lane_vars[1].clone())
        } else {
            self.err_field.map(|_| state.alloc_temp(&env.plan.globals))
        };
        VirtualSentinel {
            shape: self,
            rep: VirtualSentinelRep::Slot {
                lane_vars,
                err_var,
                deferred_err: false,
            },
        }
    }

    fn build_inline_construct(self) -> Self::Virtual {
        VirtualSentinel {
            shape: self,
            rep: VirtualSentinelRep::InlineConstruct,
        }
    }

    fn build_inline_alias(self, src: ValueId) -> Self::Virtual {
        VirtualSentinel {
            shape: self,
            rep: VirtualSentinelRep::InlineAlias(src),
        }
    }
}

impl VirtualCarrierShape for crate::plan::abi_flat::NicheProductResultShape {
    type Virtual = VirtualNicheProduct;

    fn ty(&self) -> TypeId {
        self.ty
    }

    fn target_shape(env: &LowerEnv<'_>) -> Option<Self> {
        env.target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.niche_product())
            .cloned()
    }

    fn variant_valid(&self, _table: &TypeTable, variant: u32, field_count: usize) -> bool {
        variant == self.none_variant
            || (variant == self.some_variant && (self.some_field as usize) < field_count)
    }

    fn payload_needs_clone(&self, table: &TypeTable) -> bool {
        crate::plan::abi_flat::niche_payload_needs_clone(table, &self.payload)
    }

    fn field_read_allowed(&self, variant: u32, field: u32, res_zst: bool) -> bool {
        (variant == self.some_variant && (field == self.some_field || res_zst))
            || (variant == self.none_variant && res_zst)
    }

    fn build_slot(
        self,
        primary: String,
        env: &LowerEnv<'_>,
        state: &mut EmitState,
    ) -> Self::Virtual {
        let lane_count = self.fields() as usize;
        let mut lane_vars = Vec::with_capacity(lane_count);
        lane_vars.push(primary);
        for _ in 1..lane_count {
            lane_vars.push(state.alloc_temp(&env.plan.globals));
        }
        VirtualNicheProduct {
            shape: self,
            rep: VirtualNicheProductRep::Slot { lane_vars },
        }
    }

    fn build_inline_construct(self) -> Self::Virtual {
        VirtualNicheProduct {
            shape: self,
            rep: VirtualNicheProductRep::InlineConstruct,
        }
    }

    fn build_inline_alias(self, src: ValueId) -> Self::Virtual {
        VirtualNicheProduct {
            shape: self,
            rep: VirtualNicheProductRep::InlineAlias(src),
        }
    }
}

impl VirtualCarrierShape for crate::plan::abi_flat::ByValueOptRefResultShape {
    type Virtual = VirtualByValueOptRef;

    fn ty(&self) -> TypeId {
        self.ty
    }

    fn target_shape(env: &LowerEnv<'_>) -> Option<Self> {
        env.target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.by_value_opt_ref_shape())
    }

    fn variant_valid(&self, _table: &TypeTable, variant: u32, field_count: usize) -> bool {
        variant == self.none_variant
            || (variant == self.some_variant && (self.some_field as usize) < field_count)
    }

    fn payload_needs_clone(&self, _table: &TypeTable) -> bool {
        false
    }

    fn field_read_allowed(&self, variant: u32, field: u32, res_zst: bool) -> bool {
        (variant == self.some_variant && (field == self.some_field || res_zst))
            || (variant == self.none_variant && res_zst)
    }

    fn field_result_uses_allowed(
        &self,
        env: &LowerEnv<'_>,
        variant: u32,
        field: u32,
        result: Option<ValueId>,
        cands: &VirtualCandMap<Self>,
    ) -> bool {
        if variant != self.some_variant || field != self.some_field {
            return true;
        }
        let Some(unwrapped) = result else {
            return true;
        };
        env.by_value_opt_ref_unwrap_uses_allowed(*self, unwrapped, cands)
    }

    fn build_slot(
        self,
        primary: String,
        _env: &LowerEnv<'_>,
        _state: &mut EmitState,
    ) -> Self::Virtual {
        VirtualByValueOptRef {
            shape: self,
            rep: VirtualByValueOptRefRep::Slot { val_var: primary },
        }
    }

    fn build_inline_construct(self) -> Self::Virtual {
        VirtualByValueOptRef {
            shape: self,
            rep: VirtualByValueOptRefRep::InlineConstruct,
        }
    }

    fn build_inline_alias(self, src: ValueId) -> Self::Virtual {
        VirtualByValueOptRef {
            shape: self,
            rep: VirtualByValueOptRefRep::InlineAlias(src),
        }
    }
}

impl VirtualCarrierShape for crate::plan::abi_flat::TaggedShape {
    type Virtual = VirtualTagged;

    fn ty(&self) -> TypeId {
        self.ty
    }

    fn target_shape(env: &LowerEnv<'_>) -> Option<Self> {
        env.target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.tagged())
            .filter(|shape| shape.is_small_virtual_enum(env.table))
            .cloned()
    }

    fn variant_valid(&self, table: &TypeTable, variant: u32, field_count: usize) -> bool {
        value::enum_variants(table, self.ty)
            .get(variant as usize)
            .is_some_and(|vdesc| vdesc.fields.len() <= field_count)
    }

    fn payload_needs_clone(&self, table: &TypeTable) -> bool {
        self.payload_needs_clone(table)
    }

    fn field_read_allowed(&self, variant: u32, field: u32, res_zst: bool) -> bool {
        res_zst || self.fields.contains(&(variant, field))
    }

    fn build_slot(
        self,
        primary: String,
        env: &LowerEnv<'_>,
        state: &mut EmitState,
    ) -> Self::Virtual {
        let lane_count = 1 + self.payload_lanes as usize;
        let mut lane_vars = Vec::with_capacity(lane_count);
        lane_vars.push(primary);
        for _ in 1..lane_count {
            lane_vars.push(state.alloc_temp(&env.plan.globals));
        }
        VirtualTagged {
            shape: self,
            rep: VirtualTaggedRep::Slot { lane_vars },
        }
    }

    fn build_inline_construct(self) -> Self::Virtual {
        VirtualTagged {
            shape: self,
            rep: VirtualTaggedRep::InlineConstruct,
        }
    }

    fn build_inline_alias(self, src: ValueId) -> Self::Virtual {
        VirtualTagged {
            shape: self,
            rep: VirtualTaggedRep::InlineAlias(src),
        }
    }
}

/// Whole-program ZST-erasure facts attached to [`LowerEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum ErasedCastInfo<'a> {
    /// Conservative default: assume any offset-0 prefix may be recovered and no ZST eraser is
    /// proven non-arithmetic.
    #[default]
    Conservative,
    /// Targets-only mode (selective `__rt.note_prefix` elision only; used by unit tests).
    #[cfg(test)]
    TargetsOnly(&'a BTreeSet<TypeId>),
    /// Full whole-program facts (`erased_cast_targets` + `non_arith_zst_erasers`).
    Facts(&'a ptr::cast_aggregate::ErasedCastFacts),
}

impl<'a> ErasedCastInfo<'a> {
    pub(crate) fn erased_cast_targets(self) -> Option<&'a BTreeSet<TypeId>> {
        match self {
            Self::Conservative => None,
            #[cfg(test)]
            Self::TargetsOnly(targets) => Some(targets),
            Self::Facts(facts) => Some(&facts.erased_cast_targets),
        }
    }

    pub(crate) fn non_arith_zst_erasers(self) -> Option<&'a BTreeSet<TypeId>> {
        match self {
            Self::Conservative => None,
            #[cfg(test)]
            Self::TargetsOnly(_) => None,
            Self::Facts(facts) => Some(&facts.non_arith_zst_erasers),
        }
    }
}

/// Direct-call flat virtual-carrier result shape returned by [`LowerEnv::flat_virtual_call_shape`].
pub(super) enum FlatVirtualCallShape<'a> {
    Sentinel(&'a crate::plan::abi_flat::SentinelResultShape),
    NicheProduct(&'a crate::plan::abi_flat::NicheProductResultShape),
    ByValueOptRef(crate::plan::abi_flat::ByValueOptRefResultShape),
    Tagged(&'a crate::plan::abi_flat::TaggedShape),
}

/// Per-test lowering overrides passed to [`JsCx::for_test`].
#[cfg(test)]
#[derive(Clone, Copy)]
pub struct TestLowerConfig<'a> {
    pub plans: &'a crate::lower::WholeProgramPlans<'a>,
    pub phase: crate::lower::LoweringPhase<'a>,
    pub origins: Option<&'a OriginTable>,
    pub origin_object: Option<&'a mires_object::object::Object>,
    pub call_retargets: &'a crate::lower::CallRetargets,
    pub str_repr: crate::lower::StrWireRepr,
    pub ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
}

#[cfg(test)]
impl Default for TestLowerConfig<'_> {
    fn default() -> Self {
        Self {
            plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
            phase: crate::lower::LoweringPhase::Final {
                abi: None,
                bigints: None,
            },
            origins: None,
            origin_object: None,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            ascii: None,
        }
    }
}

/// Compact 1-byte bitset of cached per-function presence flags on [`LowerEnv`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct LowerEnvFlags(u8);

impl LowerEnvFlags {
    const NON_BASELINE_CARRIER: u8 = 1 << 0;
    const INVOKE: u8 = 1 << 1;
    const ANY_CALL: u8 = 1 << 2;
    const I64_VALUES: u8 = 1 << 3;
    const I64_OPS: u8 = 1 << 4;
    const I128_LIMBS: u8 = 1 << 5;
    const PTR_TO_INT_OPS: u8 = 1 << 6;
    const SCALAR_COMPARE_EQ_SKIPPED: u8 = 1 << 7;

    #[inline]
    fn set_if(&mut self, bit: u8, cond: bool) {
        if cond {
            self.0 |= bit;
        }
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Immutable inputs and precomputed per-function analyses for JavaScript lowering.
///
/// [`JsCx`] implements [`std::ops::Deref<Target = LowerEnv<'a>>`], so read-only fields and
/// queries work directly on `&JsCx` / `&mut JsCx` while mutating methods can borrow `&self.env`
/// and `&mut self.state` disjointly with zero interior mutability.
pub struct LowerEnv<'a> {
    pub func: &'a Func,
    pub plan: &'a Plan,
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
    pub opts: &'a Opts,
    pub summary: &'a ItemSummary,
    pub origins: Option<&'a OriginTable>,
    origin_object: Option<&'a mires_object::object::Object>,
    lazy_origins: std::cell::OnceCell<Option<OriginTable>>,
    /// Shared whole-program indexes, analyses, and committed representation plans.
    pub plans: &'a crate::lower::WholeProgramPlans<'a>,
    /// Explicit lifecycle phase (`SizeProbe` vs `Final { abi, bigints }`).
    pub phase: crate::lower::LoweringPhase<'a>,
    /// Private native-version targets selected for direct calls in this body.
    pub call_retargets: &'a crate::lower::CallRetargets,
    /// Derived nested-container clone requirements (`plans.nested_clone()`).
    pub nested_clone: crate::lower::NestedClone,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    pub str_repr: crate::lower::StrWireRepr,
    /// Per-function cache mapping source-file [`StrId`]s to shared [`Arc<str>`]s so every
    /// `Stmt::Loc` from the same source file shares one allocation.
    loc_files: BTreeMap<StrId, Arc<str>>,
    /// The defining op of every value an op defines: `(block, index)`, indexed O(1) by
    /// [`ValueId`].
    pub(super) defs: IndexVec<ValueId, Option<(u32, u32)>>,
    /// Overflow pairs that are never built, and how each is spelled
    /// (`rvalue::carried_overflow_pairs`).
    carried_pairs: BTreeMap<ValueId, rvalue::CarriedPair>,
    /// Packed per-value boolean flags (`VF_*`) unifying ZST, 64/128-bit integer, inline,
    /// `U32Repr` (`Uint32` / `SmiI31` / `Word32`), BigInt-native, and 128-bit limb facts.
    value_flags: IndexVec<ValueId, u16>,
    /// Function-local `[u32; N]` TypedArray write pointers and non-escaping `Int32Array` promotions.
    local_u32_ta: rvalue::LocalU32TypedArrays,
    /// Dense O(1) mirror of `plan.names` (empty when `plan.names` is empty).
    value_names: IndexVec<ValueId, Option<&'a str>>,
    /// Dense O(1) mirror of `plan.cell_names` (empty when `plan.cell_names` is empty).
    cell_names: IndexVec<CellId, Option<&'a str>>,
    /// Per-function typed SSA `PtrToInt` lowering plan (`ptr_align_mask`, `addr_zero_eq`,
    /// `addr_diff`, `odd_tag_only`).
    ptr_to_int: ptr::PtrToIntAnalysis,
    /// Per-function typed SSA scalar `compare_bytes == 0 / != 0` lowering plan.
    scalar_compare_eq: ptr::ScalarCompareEqAnalysis,
    byte_string_views: IndexVec<ValueId, Option<ByteView>>,
    /// Per-escaping-value lazy `bstr_bytes` materialization plans computed alongside
    /// `byte_string_views` (empty when all byte views are non-escaping).
    lazy_byte_views: BTreeMap<ValueId, LazyByteViewMat>,
    /// Boxed scalar cells whose borrows only feed read-only `Deref` or `HostPayload::Map` key
    /// reads (`has`/`get`/`getmut`/`set`/`del`) when optimized (`opts.is_optimized()`), allowing
    /// the `[k]` box array to be elided completely (empty when none exist).
    unboxed_map_key_cells: IndexVec<CellId, bool>,
    unboxed_map_key_views: IndexVec<ValueId, Option<CellId>>,
    /// Per-function typed `i64`/`u64` SSA analyses: non-escaping `[u64; N]`/`[i64; N]` pair-array
    /// scalarization, BigInt-native passthrough values, and same-block `Div`+`Rem` fusion.
    i64_analysis: i64_pair::I64FuncAnalysis,
    /// Per-function typed `i128`/`u128` 4-limb SSA analysis (`limb_values`, carried overflows,
    /// and monotonic forward `known_zero_limbs`).
    i128_analysis: i128_limbs::I128FuncAnalysis,
    /// Cached per-function presence flags (non-baseline carrier, `Invoke`, calls, `i64`/`i128`,
    /// `PtrToInt`, and skipped `compare_bytes` ops).
    env_flags: LowerEnvFlags,
    /// Per-function `Utf16StrPlan` subslice/reverse chains and skipped raw/mut-slice intermediates.
    pub(super) utf16_chains: crate::analysis::utf16_str::Utf16FuncChains,
    /// Cells of an SoA element type `T` whose address is taken via a root `BorrowView`/`RawView`
    /// (`path.is_empty()`), stored as 1-element `SoaCols` buffers so `&c` / `&mut c` yields
    /// `{ $b: c, $o: 0 }`.
    pub(super) soa_boxed_cells: BTreeSet<CellId>,
    /// Per-function plan of non-escaping `StdHashMap::entry` sites lowered directly to scalar locals.
    scalar_entries: map_entry::ScalarEntryPlan,
    /// Per-function resolved connected-component pointer-world and byte-view facts.
    pub(super) fn_ptr_world: Option<crate::analysis::ptr_world::FnPtrWorld>,
    /// Joined per-identifier `ComponentSummary` lookup for lowered `Expr::Ident` pointer queries.
    ident_ptr_world: BTreeMap<String, crate::analysis::ptr_world::ComponentSummary>,
    /// Set of boxed-cell JS identifier names (so `c[0]` can peel to `c`'s joined summary).
    boxed_cell_ident_names: BTreeSet<String>,
    /// Lazily-built O(1) reverse map from unique JS SSA identifier names to their defining
    /// [`ValueId`], replacing repeated O(N) linear scans of `plan.names`.
    pub(super) unique_ssa_idents: std::cell::OnceCell<HashMap<&'a str, ValueId>>,
}

const VF_ZST: u16 = 1 << 0;
const VF_I64: u16 = 1 << 1;
const VF_I64_SIGNED: u16 = 1 << 2;
const VF_INLINE: u16 = 1 << 3;
// Bits 4..=5 store the 2-bit `word32::U32Repr` tag (`U32Repr::FLAG_MASK`).
const VF_BIGINT_NATIVE: u16 = 1 << 7;
const VF_I128: u16 = 1 << 8;
const VF_I128_SIGNED: u16 = 1 << 9;
const VF_I128_LIMBS: u16 = 1 << 10;
const VF_SOA_BOXED: u16 = 1 << 11;

#[inline]
fn set_dense_value<T>(vec: &mut IndexVec<ValueId, Option<T>>, v: ValueId, val: T) {
    let idx = v.0 as usize;
    if idx >= vec.len() {
        vec.reserve(idx + 1 - vec.len());
        while vec.len() <= idx {
            vec.push(None);
        }
    }
    vec[v] = Some(val);
}

#[inline]
fn set_value_flag(flags: &mut IndexVec<ValueId, u16>, v: ValueId, bit: u16) {
    let idx = v.0 as usize;
    if idx >= flags.len() {
        flags.resize(idx + 1, 0);
    }
    flags[v] |= bit;
}

fn compute_soa_boxed(
    func: &Func,
    table: &TypeTable,
    value_flags: &mut IndexVec<ValueId, u16>,
    soa_plan: &crate::plan::soa_vec::SoaPlan,
) -> BTreeSet<CellId> {
    let mut soa_boxed_cells: BTreeSet<CellId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) =
                &op.kind
            else {
                continue;
            };
            if !path.is_empty() {
                continue;
            }
            match *root {
                Root::Value(v) => {
                    let is_inline = value_flags.get(v).is_some_and(|&f| (f & VF_INLINE) != 0);
                    if !is_inline
                        && func
                            .ty(v)
                            .is_some_and(|ty| soa_plan.get(table, ty).is_some())
                    {
                        set_value_flag(value_flags, v, VF_SOA_BOXED);
                    }
                }
                Root::Cell(c) => {
                    if func
                        .cells
                        .get(c)
                        .is_some_and(|cell| soa_plan.get(table, cell.ty).is_some())
                    {
                        soa_boxed_cells.insert(c);
                    }
                }
            }
        }
    }
    soa_boxed_cells
}

/// Typed SSA placement of boxed-cell (`let c = [];`) allocations into non-cycle dominating blocks
/// (e.g., cold panic branches and non-entry `if`/`switch` arms), folding dominating first
/// `CellStore`s directly to `c = [v];` and eliding prelude `= []` initializers for dead cells.
#[derive(Default)]
pub(super) struct BoxedCellInits {
    pub(super) prelude_elided: BTreeSet<CellId>,
    pub(super) at_block_start: BTreeMap<RBlockId, Vec<CellId>>,
    pub(super) before_op: BTreeMap<(RBlockId, u32), Vec<CellId>>,
    pub(super) fold_store: BTreeMap<(RBlockId, u32), CellId>,
}

/// Scalarized local reference (`BorrowView`/`RawView`) to a `HeapPlan::split_i64_fields`
/// `(f$lo, f$hi)` struct field whose parent object expression is pinned at view definition.
#[derive(Clone, Debug)]
pub(super) struct SplitI64ViewBinding {
    pub(super) base: Expr,
    pub(super) key_lo: String,
    pub(super) key_hi: String,
    pub(super) signed: bool,
}

/// Lazily computed cell summary for eliding known-`Option::None` drops during JS lowering.
#[derive(Default)]
pub(super) struct KnownNoneOptionCells {
    pub(super) escaped: IndexVec<CellId, bool>,
    pub(super) all_stores_none: IndexVec<CellId, bool>,
}

/// Mutable per-function emission state accumulated while lowering a body.
#[derive(Default)]
pub(super) struct EmitState {
    /// Scalarized local SoA references (`&T`, `&Sub`, `&bool` and `&mut` siblings), lazily
    /// allocated on first binding.
    soa_bindings: IndexVec<ValueId, Option<SoaBinding>>,
    /// Scalarized non-inline `BorrowView`/`RawView` bindings to `split_i64_fields` fields.
    split_i64_views: IndexVec<ValueId, Option<SplitI64ViewBinding>>,
    /// The inline expression of every value the plan inlined, lazily allocated on first binding.
    exprs: IndexVec<ValueId, Option<Expr>>,
    /// Non-default SSA value representation overlays (virtual sentinels, virtual niche products,
    /// unwrapped niche payloads, virtual tagged descriptions, `i64` pairs, and carried `i64`
    /// overflow tuples), lazily allocated on first binding.
    special_values: IndexVec<ValueId, Option<SpecialValueRepr>>,
    /// Whether virtual `SentinelResult` / `NicheProduct` carriers have been lazily populated into
    /// `special_values` (delayed until first query so temp allocation order matches emission).
    virtual_carriers_initialized: bool,
    /// Exact JavaScript formal parameter names in the emitted `function` signature (excluding
    /// expanded logical parameter names whose formal lanes are `<name>$lo`/`$buf`/etc.).
    pub(super) formal_param_names: HashSet<String>,
    /// Allocation-bearing expressions paired with the JIR value that produced them. The final
    /// JavaScript allocation walker uses these only for provenance; they never affect emission.
    pub(super) allocation_origins: Vec<(ValueId, Expr)>,
    /// Per-base hoisted lazy-materialization temps for `LazyByteViewMat`:
    /// `(val_temp, optional_key_temp)` keyed by the dominating base string `ValueId`.
    pub(super) lazy_bstr_temps: BTreeMap<ValueId, (String, Option<String>)>,
    /// The hoisted `$tN` temporaries this body has asked for, in allocation order.
    pub(super) temps: Vec<String>,
    /// The zombies this body carries.
    pub(super) zombies: Vec<Zombie>,
    /// Pure immutable promoted constant references hoisted to module-level `const` bindings.
    pub(super) hoisted_consts: BTreeMap<JsName, Expr>,
    /// The origin lowering is currently at, for zombies and source map markers.
    pub(super) origin: Option<OriginId>,
    /// The payload the last returning block parked for the `Region::Return` that follows it.
    pub(super) pending_return: Option<PendingReturn>,
    /// Companion lane temps (`(temp_index, lane_idx >= 1)`) for `CopyOperand::Temp` edge-copy
    /// cycles on multi-lane virtual carriers (sentinels use lane 1; niche products use `1..k`).
    pub(super) copy_temp_lanes: HashMap<(u32, usize), String>,
    /// Cached `usize`-shaped `TypeId` lookup from `TypeTable::descriptors()`.
    pub(super) usize_ty_cache: Option<TypeId>,
    /// Single-use `Cast(&T -> *const T)` values feeding a constant-1 `copy`/`copy_nonoverlapping`
    /// under Tier A without raw allocs; lowered without `__rt.box` (populated lazily on first use).
    pub(super) direct_ref_copy_casts: Option<BTreeSet<ValueId>>,
    /// Single-use `Cast(&mut T -> *mut T)` / `RawView` values feeding only a direct bare-aggregate
    /// `typed_swap_nonoverlapping` intrinsic; lowered without `__rt.box` (populated lazily).
    pub(super) direct_swap_bare_args: Option<BTreeSet<ValueId>>,
    /// Lazily-built O(N) per-function SSA use & pointer-cast seed index for `ptr.rs` analyses.
    ptr_use_index: Option<ptr::PtrUseIndex>,
    /// Precomputed `(lo, hi)` partner expressions for the second op of a fused same-block
    /// `i64`/`u64` `Div`+`Rem` pair when the partner was not eagerly assigned at the first op.
    pub(super) fused_divrem_pairs: BTreeMap<ValueId, i64_pair::I64PairExpr>,
    /// Cached `panic_location` field keys `(file, file_is_mut_str, line, col)` for this function.
    pub(super) location_field_keys: Option<Res<(String, bool, String, String)>>,
    /// Lazily-built table of whether each `ValueId`'s first op use in block/op order reads a
    /// pointer record more than once (`emit/places.rs::reads_pointer_twice`).
    pub(super) first_use_reads_ptr_twice: Option<IndexVec<ValueId, bool>>,
    /// Lazily-built table of whether each `CellId` preserves object identity across stores
    /// (`emit/places.rs::cell_preserves_identity`).
    pub(super) cell_preserves_identity: Option<IndexVec<CellId, bool>>,
    /// Lazily-built set of `PodFlat` `SubBytes` `OpKind::Field` results whose uses are all
    /// read-only/cloned within a same-block write-free window, allowing zero-copy projection.
    pub(super) pod_flat_alias_fields: Option<BTreeSet<ValueId>>,
    /// Per-block cached immutable `(lo16, hi16)` 16-bit split temps for `i128_limbs` multiply
    /// operands, keyed by `(canonical_ssa_value, limb_idx)` and cleared at every block boundary.
    pub(super) mul128_u16_halves: BTreeMap<(ValueId, u8), (String, String)>,
    /// Typed SSA boxed-cell initialization placement computed before structured emission.
    pub(super) boxed_cell_inits: BoxedCellInits,
    /// Trivial `Return(phi)` sentinel blocks whose every incoming edge emits a direct `return`.
    pub(super) eliminated_sentinel_return_blocks: BTreeSet<RBlockId>,
    /// Set when `payload_into` skips an eliminated trivial sentinel return block so the
    /// immediately following `Region::Return` emits nothing.
    pub(super) skip_next_return: bool,
    /// Block and op index currently being lowered by `payload_into`, if any.
    pub(super) cur_op_loc: Option<(RBlockId, u32)>,
    /// Lazily-built unique CFG predecessor map (`None` for entry block or multi-predecessor joins).
    pub(super) single_preds: Option<IndexVec<RBlockId, Option<RBlockId>>>,
    /// Lazily-built non-escaping cell summary for known-`Option::None` drop elision.
    pub(super) known_none_option_cells: Option<KnownNoneOptionCells>,
    /// JIR-R blocks whose statements have already been emitted in structured traversal order.
    pub(super) emitted_blocks: BTreeSet<RBlockId>,
    /// Lazily-computed CFG dominator tree used by Phase-C loop-preheader hoisting.
    pub(super) dominators: Option<mires_jir_ssa::repr::Dominators>,
    /// Lazily-built map from block-parameter [`ValueId`]s to their defining [`RBlockId`].
    pub(super) block_param_defs: Option<BTreeMap<ValueId, RBlockId>>,
    /// Scoped active loop-preheader hoisted bindings for the currently emitting `Region::Loop` stack.
    pub(in crate::lower::js) loop_hoist: emit::loop_preheader::LoopHoistState,
}

impl EmitState {
    /// Allocates a hoisted `$tN` temporary name declared in the function prelude.
    pub(super) fn alloc_temp(&mut self, globals: &BTreeSet<String>) -> String {
        let base = emit::prefixed_u32("$t", self.temps.len() as u32);
        let mut name = if globals.is_empty() || !globals.contains(&base) {
            base
        } else {
            let mut suffix = 1u32;
            loop {
                let cand = format!("{base}${suffix}");
                if !globals.contains(&cand) {
                    break cand;
                }
                suffix += 1;
            }
        };
        if self.temps.capacity() == 0 {
            self.temps.reserve(4);
        }
        let ret = name.clone();
        self.temps.push(std::mem::take(&mut name));
        ret
    }

    #[inline]
    pub(super) fn get_expr(&self, v: ValueId) -> Option<&Expr> {
        self.exprs.get(v).and_then(Option::as_ref)
    }

    #[inline]
    pub(super) fn insert_expr(&mut self, v: ValueId, expr: Expr) {
        set_dense_value(&mut self.exprs, v, expr);
    }

    #[inline]
    pub(super) fn has_special_values(&self) -> bool {
        !self.special_values.is_empty()
    }

    #[inline]
    pub(super) fn special_value(&self, v: ValueId) -> Option<&SpecialValueRepr> {
        self.special_values.get(v).and_then(Option::as_ref)
    }

    #[inline]
    pub(super) fn insert_special_value(&mut self, v: ValueId, repr: SpecialValueRepr) {
        set_dense_value(&mut self.special_values, v, repr);
    }

    /// Returns the unified scalarized SoA reference binding for `v`, if any.
    #[inline]
    pub(super) fn soa_binding(&self, v: ValueId) -> Option<&SoaBinding> {
        self.soa_bindings.get(v).and_then(Option::as_ref)
    }

    /// Returns the scalarized SoA element reference `(buf, off)` for `v`, if any.
    #[inline]
    pub(super) fn soa_ref(&self, v: ValueId) -> Option<&SoaElemRef> {
        match self.soa_binding(v) {
            Some(SoaBinding::Elem(r)) => Some(r),
            _ => None,
        }
    }

    /// Returns the scalarized SoA nested sub-aggregate reference for `v`, if any.
    #[inline]
    pub(super) fn soa_sub_ref(&self, v: ValueId) -> Option<&SoaSubFieldRef> {
        match self.soa_binding(v) {
            Some(SoaBinding::SubField(r)) => Some(r),
            _ => None,
        }
    }

    /// Returns the scalarized SoA `bool` field reference for `v`, if any.
    #[expect(
        dead_code,
        reason = "canonical typed accessor alongside soa_ref/soa_sub_ref on EmitState"
    )]
    pub(super) fn soa_bool_ref(&self, v: ValueId) -> Option<&SoaBoolRef> {
        match self.soa_binding(v) {
            Some(SoaBinding::BoolElem(r)) => Some(r),
            _ => None,
        }
    }

    /// Whether `v` is bound to a scalarized SoA element or nested sub-aggregate reference.
    #[inline]
    pub(super) fn has_soa_elem_or_sub(&self, v: ValueId) -> bool {
        matches!(
            self.soa_binding(v),
            Some(SoaBinding::Elem(_) | SoaBinding::SubField(_))
        )
    }

    /// Records a scalarized SoA binding for `v`.
    #[inline]
    pub(super) fn bind_soa(&mut self, v: ValueId, binding: SoaBinding) {
        set_dense_value(&mut self.soa_bindings, v, binding);
    }

    pub(super) fn split_i64_view(&self, v: ValueId) -> Option<&SplitI64ViewBinding> {
        self.split_i64_views.get(v).and_then(Option::as_ref)
    }

    pub(super) fn bind_split_i64_view(&mut self, v: ValueId, binding: SplitI64ViewBinding) {
        set_dense_value(&mut self.split_i64_views, v, binding);
    }

    /// Records a carried 64-bit `*WithOverflow` result `(pair, ovf)` for `v`.
    #[inline]
    pub(super) fn bind_i64_overflow(&mut self, v: ValueId, pair: i64_pair::I64PairExpr, ovf: Expr) {
        self.insert_special_value(v, SpecialValueRepr::I64Overflow { pair, ovf });
    }

    /// Returns the cached `(lo, hi)` pair for a 64-bit SSA value, if bound.
    #[inline]
    pub(super) fn i64_pair(&self, v: ValueId) -> Option<&i64_pair::I64PairExpr> {
        match self.special_value(v) {
            Some(SpecialValueRepr::I64Pair(pair)) => Some(pair),
            _ => None,
        }
    }

    /// Returns the carried 64-bit `*WithOverflow` payload `(pair, ovf)` for `v`, if bound.
    #[inline]
    pub(super) fn i64_overflow(&self, v: ValueId) -> Option<(&i64_pair::I64PairExpr, &Expr)> {
        match self.special_value(v) {
            Some(SpecialValueRepr::I64Overflow { pair, ovf }) => Some((pair, ovf)),
            _ => None,
        }
    }

    /// Records a carried 128-bit `AddWithOverflow`/`SubWithOverflow` result `([l0..l3], ovf)`.
    #[inline]
    pub(super) fn bind_i128_overflow(
        &mut self,
        v: ValueId,
        limbs: i128_limbs::I128LimbsExpr,
        ovf: Expr,
    ) {
        self.insert_special_value(v, SpecialValueRepr::I128Overflow(Box::new((limbs, ovf))));
    }

    /// Returns the cached `[l0, l1, l2, l3]` limbs for a 128-bit SSA value, if bound.
    #[inline]
    pub(super) fn i128_limbs(&self, v: ValueId) -> Option<&i128_limbs::I128LimbsExpr> {
        match self.special_value(v) {
            Some(SpecialValueRepr::I128Limbs(limbs)) => Some(limbs.as_ref()),
            _ => None,
        }
    }

    /// Returns the carried 128-bit `*WithOverflow` payload `([l0..l3], ovf)` for `v`, if bound.
    #[inline]
    pub(super) fn i128_overflow(&self, v: ValueId) -> Option<(&i128_limbs::I128LimbsExpr, &Expr)> {
        match self.special_value(v) {
            Some(SpecialValueRepr::I128Overflow(boxed)) => Some((&boxed.0, &boxed.1)),
            _ => None,
        }
    }

    /// Lazily builds and returns the per-function O(N) pointer use & cast-seed index.
    pub(in crate::lower::js) fn ptr_use_index(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: &Interns,
    ) -> &mut ptr::PtrUseIndex {
        self.ptr_use_index
            .get_or_insert_with(|| ptr::PtrUseIndex::build(func, table, interns))
    }
}

/// The state of one function's lowering.
pub struct JsCx<'a> {
    /// Immutable lowering environment and precomputed read-only analyses.
    pub env: LowerEnv<'a>,
    /// Mutable per-function emission state (plain Rust fields, statically borrow-checked).
    pub(super) state: EmitState,
}

impl<'a> std::ops::Deref for JsCx<'a> {
    type Target = LowerEnv<'a>;

    fn deref(&self) -> &Self::Target {
        &self.env
    }
}

fn compute_byte_string_views(
    args: &JsCxBuildArgs<'_>,
    target_abi: Option<&crate::plan::abi_flat::FlatSig>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
) -> byte_view_analysis::ByteViewAnalysis {
    let param_roots = target_abi.map_or_else(Vec::new, |sig| sig.byte_str_jir_positions());
    let rc_cell_ops = args.plans.repr.rc_cell_ops;
    let map_inline_ops = args.plans.repr.map_inline_ops;
    byte_view_analysis::analyze_with_lazy(
        args.func,
        Some(args.plan),
        args.table,
        args.interns,
        &param_roots,
        false,
        &|op, arg_idx| {
            let OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            else {
                return None;
            };
            if semantic.is_host() {
                return None;
            }
            let sig = abi?.call_signature(*item)?;
            sig.byte_str_jir_positions()
                .into_iter()
                .find_map(|(pos, mode)| (pos == arg_idx).then_some(mode))
        },
        &|op| {
            let OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct { item, link_name },
                ..
            } = &op.kind
            else {
                return false;
            };
            if args.plans.items.get(item).is_some_and(|entry| {
                entry.is_core && emit::names_lang_fn(&entry.name, "mires_pad_float")
            }) {
                return true;
            }
            args.interns.str(*link_name).is_some_and(|name| {
                rc_cell_ops.is_some_and(|ops| ops.contains_key(name))
                    || map_inline_ops.is_some_and(|ops| ops.contains_key(name))
            })
        },
    )
}

#[inline]
fn map_key_call_idx(
    callee: &mires_jir_ssa::repr::RCallee,
    semantic: &mires_object::jir::semantic::CallSemantic,
    interns: &Interns,
) -> Option<usize> {
    use mires_jir_ssa::repr::RCallee;
    use mires_object::jir::semantic::HostPayload;
    let marker = match semantic.host_payload() {
        Some(HostPayload::Map { marker }) => interns.str(*marker),
        None => match callee {
            RCallee::Direct { link_name, .. } => interns
                .str(*link_name)
                .and_then(|s| s.strip_prefix("mires.map.")),
            _ => None,
        },
        _ => None,
    }?;
    match marker {
        "has" | "set" | "get" | "getmut" | "try_get" | "try_getmut" | "del" => Some(1),
        _ => None,
    }
}

fn compute_unboxed_map_keys(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
) -> (IndexVec<CellId, bool>, IndexVec<ValueId, Option<CellId>>) {
    use mires_jir_ssa::repr::{Carrier, Proj, Root};
    use mires_object::jir::semantic::DropGlue;
    let n_cells = func.cells.len();
    let n_vals = func.values.len();
    let mut store_counts = vec![0usize; n_cells];
    let mut bad_cells = vec![false; n_cells];
    let mut cell_views: Vec<Vec<ValueId>> = vec![Vec::new(); n_cells];
    let mut term_uses = vec![false; n_vals];
    let mut value_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_vals];

    for (bi, block) in func.blocks.iter_enumerated() {
        block.term.for_each_use(|v| {
            if let Some(slot) = term_uses.get_mut(v.0 as usize) {
                *slot = true;
            }
        });
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                if let Some(list) = value_uses.get_mut(v.0 as usize) {
                    if list.last().copied() != Some((bi, oi)) {
                        list.push((bi, oi));
                    }
                }
            });
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    if let Some(slot) = store_counts.get_mut(cell.0 as usize) {
                        *slot += 1;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    if let Some(slot) = bad_cells.get_mut(c.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    if let Some(slot) = bad_cells.get_mut(c.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable,
                } => {
                    let ci = c.0 as usize;
                    if ci >= n_cells {
                        continue;
                    }
                    let Some(res) = op.result else {
                        bad_cells[ci] = true;
                        continue;
                    };
                    let res_def = func.values[res];
                    if !path.is_empty()
                        || *mutable
                        || res_def.carrier != Carrier::Baseline
                        || !value::is_slot(table, res_def.ty)
                        || plan.physical_slots.contains(&res)
                    {
                        bad_cells[ci] = true;
                    } else {
                        cell_views[ci].push(res);
                    }
                }
                _ => {}
            }
        }
    }

    let mut cells_out = IndexVec::new();
    let mut views_out = IndexVec::new();
    let mut alias_marks = vec![0u32; n_vals];
    let mut stamp = 0u32;
    let mut aliases: Vec<ValueId> = Vec::new();
    let mut queue: Vec<ValueId> = Vec::new();

    for (ci, cell_def) in func.cells.iter().enumerate() {
        let cell = CellId(ci as u32);
        if !cell_def.boxed
            || bad_cells[ci]
            || cell_views[ci].is_empty()
            || table.is_indirect(cell_def.ty)
            || table.needs_clone(cell_def.ty)
        {
            continue;
        }
        if plan.param_cells.contains_key(&cell) && store_counts[ci] > 1 {
            continue;
        }
        stamp += 1;
        aliases.clear();
        queue.clear();
        for &r in &cell_views[ci] {
            if alias_marks[r.0 as usize] != stamp {
                alias_marks[r.0 as usize] = stamp;
                aliases.push(r);
                queue.push(r);
            }
        }
        let mut saw_map_key = false;
        let mut ok = true;
        while let Some(ptr) = queue.pop() {
            if term_uses[ptr.0 as usize] || plan.physical_slots.contains(&ptr) {
                ok = false;
                break;
            }
            for &(bi, oi) in &value_uses[ptr.0 as usize] {
                let Some(use_op) = func.blocks[bi].op(oi) else {
                    ok = false;
                    break;
                };
                match &use_op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == ptr => {
                        if let Some(res) = use_op.result {
                            let res_def = func.values[res];
                            if res_def.carrier != Carrier::Baseline
                                || !value::is_slot(table, res_def.ty)
                            {
                                ok = false;
                                break;
                            }
                            if alias_marks[res.0 as usize] != stamp {
                                alias_marks[res.0 as usize] = stamp;
                                aliases.push(res);
                                queue.push(res);
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if *src == ptr && path.as_slice() == [Proj::Deref] => {
                        if let Some(res) = use_op.result {
                            let res_def = func.values[res];
                            if res_def.carrier != Carrier::Baseline
                                || !value::is_slot(table, res_def.ty)
                            {
                                ok = false;
                                break;
                            }
                            if alias_marks[res.0 as usize] != stamp {
                                alias_marks[res.0 as usize] = stamp;
                                aliases.push(res);
                                queue.push(res);
                            }
                        }
                    }
                    OpKind::Deref(p) if *p == ptr => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        let Some(ki) = map_key_call_idx(callee, semantic, interns) else {
                            ok = false;
                            break;
                        };
                        let only_at_key =
                            args.iter().enumerate().all(|(i, a)| *a != ptr || i == ki);
                        if !only_at_key {
                            ok = false;
                            break;
                        }
                        saw_map_key = true;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if ok && saw_map_key {
            if cells_out.is_empty() {
                cells_out = IndexVec::from_elem(false, n_cells);
                views_out = IndexVec::from_elem(None, n_vals);
            }
            cells_out[cell] = true;
            for &v in &aliases {
                views_out[v] = Some(cell);
            }
        }
    }
    (cells_out, views_out)
}

impl<'a> LowerEnv<'a> {
    /// Returns the active whole-program flat ABI plan, if present.
    #[inline]
    pub(super) const fn abi_plan(&self) -> Option<&'a crate::plan::abi_flat::AbiPlan> {
        match self.phase.abi() {
            Some(active) => Some(active.plan()),
            None => None,
        }
    }

    /// Returns this body's selected physical signature, if present.
    #[inline]
    pub(super) const fn target_abi(&self) -> Option<&'a crate::plan::abi_flat::FlatSig> {
        match self.phase.abi() {
            Some(active) => active.target(),
            None => None,
        }
    }

    /// Returns the allocated spill register names from the active ABI (empty when absent).
    #[inline]
    pub(super) fn spills(&self) -> &'a [JsName] {
        self.phase.spills()
    }

    /// Whether `Stmt::Loc` source-map markers should be emitted.
    #[inline]
    pub(super) const fn emit_locs(&self) -> bool {
        self.opts.source_map() && self.phase.is_final()
    }

    /// Whether allocation-site provenance tracking is active for lane telemetry.
    #[inline]
    pub(super) fn track_alloc_origins(&self) -> bool {
        self.phase.is_final() && self.opts.needs_lane_telemetry()
    }

    /// Whether this lowering holds a `str` as a byte string (`StrWireRepr::Bytes`).
    #[inline]
    pub(super) const fn bstr_enabled(&self) -> bool {
        self.str_repr.is_bytes()
    }

    /// Whether selective `&str` provenance promoted `&str` to `{ $b, $o, $l }` fat slices.
    #[inline]
    pub(super) const fn is_fat_str(&self) -> bool {
        self.str_repr.is_fat()
    }

    /// Whether this lowering holds `&str` / `NativeString.s` as well-formed JS UTF-16 strings.
    #[inline]
    pub(super) const fn is_host_utf16(&self) -> bool {
        self.str_repr.is_host_utf16()
    }

    /// Whether a pointer to `str` (`ty`) is held as a `{ $b, $o, $l }` UTF-8 fat slice: always
    /// true for `&mut str` / `*const str` / `*mut str` / `NonNull<str>` / `Unique<str>` /
    /// `Box<str>`, and also true for shared `&str` when `self.str_repr` is `FatSlice`.
    pub(super) fn is_fat_str_ptr(&self, ty: TypeId) -> bool {
        value::is_mut_str_ptr(self.table, ty)
            || (self.is_fat_str() && value::is_const_str_ptr(self.table, ty))
    }

    pub fn is_smi_u32_field(&self, struct_ty: TypeId, field: u32) -> bool {
        let fields = self.heap().smi_u32_fields();
        !fields.is_empty() && fields.contains(&(self.table.peeled(struct_ty), field))
    }

    pub fn is_smi_u32_ptr(&self, ptr: ValueId) -> bool {
        let fields = self.heap().smi_u32_fields();
        if fields.is_empty() {
            return false;
        }
        let Some(def) = self.def_of(ptr) else {
            return false;
        };
        let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) =
            &def.kind
        else {
            return false;
        };
        crate::analysis::heap::view_final_struct_field(self.func, self.table, root, path)
            .is_some_and(|pair| fields.contains(&pair))
    }

    pub fn is_split_i64_field(&self, struct_ty: TypeId, field: u32) -> bool {
        let fields = self.heap().split_i64_fields();
        !fields.is_empty() && fields.contains(&(self.table.peeled(struct_ty), field))
    }

    pub fn struct_has_split_i64_fields(&self, struct_ty: TypeId) -> bool {
        let fields = self.heap().split_i64_fields();
        if fields.is_empty() {
            return false;
        }
        let peeled = self.table.peeled(struct_ty);
        fields
            .range((peeled, 0)..=(peeled, u32::MAX))
            .next()
            .is_some()
    }

    pub fn split_i64_field_keys_for(
        &self,
        struct_ty: TypeId,
        field: u32,
    ) -> Option<(String, String, bool)> {
        if !self.is_split_i64_field(struct_ty, field) {
            return None;
        }
        let desc = self
            .table
            .field(struct_ty, None, mires_object::jir::types::FieldIdx(field))?;
        let key = value::key_name(self.interns, desc.key)?;
        let signed = i64_pair::i64_signedness(self.table, desc.ty)?;
        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
        Some((k_lo, k_hi, signed))
    }

    pub fn is_split_i64_ptr(&self, ptr: ValueId) -> bool {
        let fields = self.heap().split_i64_fields();
        if fields.is_empty() {
            return false;
        }
        let Some(def) = self.def_of(ptr) else {
            return false;
        };
        let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) =
            &def.kind
        else {
            return false;
        };
        crate::analysis::heap::view_final_struct_field(self.func, self.table, root, path)
            .is_some_and(|pair| fields.contains(&pair))
    }

    /// Algebraic JS representation of an unsigned 32-bit (`u32`/`usize`) SSA value.
    #[inline]
    pub fn u32_repr(&self, v: ValueId) -> word32::U32Repr {
        self.value_flags
            .get(v)
            .copied()
            .map_or(word32::U32Repr::Uint32, word32::U32Repr::from_flag_bits)
    }

    #[inline]
    pub fn is_word32_u32(&self, v: ValueId) -> bool {
        self.u32_repr(v).is_word32()
    }

    pub fn const_u32_bits(&self, v: ValueId) -> Option<u128> {
        let ty = self.ty_of(v).ok()?;
        if self.table.int_repr(ty) != mires_object::jir::types::IntRepr::Number
            || self.table.int_info(ty) != Some((false, 32))
        {
            return None;
        }
        match &self.def_of(v)?.kind {
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { bits, .. }) => {
                Some(*bits)
            }
            _ => None,
        }
    }

    /// Returns the unboxed scalar cell backing `value` when `value` is a read-only `Map` key view.
    #[inline]
    pub fn unboxed_map_key_cell(&self, value: ValueId) -> Option<CellId> {
        self.unboxed_map_key_views.get(value).copied().flatten()
    }

    /// Whether `cell` had its `[v]` box array elided because its borrows only feed read-only
    /// `Deref` or `HostPayload::Map` key reads.
    #[inline]
    pub(super) fn is_unboxed_map_key_cell(&self, cell: CellId) -> bool {
        self.unboxed_map_key_cells
            .get(cell)
            .copied()
            .unwrap_or(false)
    }

    /// Whether producing `value` (`u32`/`usize`) may emit signed `| 0` instead of `>>> 0`.
    #[inline]
    pub(super) fn uses_i32_wrap(&self, value: ValueId) -> bool {
        self.u32_repr(value).uses_i32_wrap()
    }

    /// Whether `value` is a 32-bit unsigned SSA value proven in `[0, i32::MAX]`.
    #[inline]
    pub(super) fn is_smi_i31_u32(&self, value: ValueId) -> bool {
        self.u32_repr(value).is_smi_i31()
    }

    /// Algebraic 32-bit unsigned normalization mode for `value` in binary operations.
    pub(super) fn u32_norm(&self, value: ValueId) -> rvalue::U32Norm {
        rvalue::U32Norm::from_repr(self.u32_repr(value))
    }

    /// Whether `value` is a strictly function-local non-escaping `[u32; N]` promoted to `Int32Array`.
    #[inline]
    pub(super) fn is_local_i32_u32_array(&self, value: ValueId) -> bool {
        self.local_u32_ta
            .i32_array_vals
            .get(value)
            .copied()
            .unwrap_or(false)
    }

    /// Whether `ptr` is an element pointer into a promoted local `Int32Array` `[u32; N]`.
    #[inline]
    pub(super) fn is_local_i32_u32_elem_ptr(&self, ptr: ValueId) -> bool {
        self.local_u32_ta
            .i32_elem_ptrs
            .get(ptr)
            .copied()
            .unwrap_or(false)
    }

    /// Per-function typed SSA `PtrToInt` lowering plan (`ptr_align_mask`, `addr_zero_eq`,
    /// `addr_diff`, `odd_tag_only`).
    fn ptr_to_int(&self) -> &ptr::PtrToIntAnalysis {
        &self.ptr_to_int
    }

    /// Per-function typed SSA scalar `compare_bytes == 0 / != 0` lowering plan.
    fn scalar_compare_eq(&self) -> &ptr::ScalarCompareEqAnalysis {
        &self.scalar_compare_eq
    }

    /// Whether `value` is a deferred `PtrToInt` or scalar `compare_bytes` op whose `let` binding
    /// can be skipped.
    pub(super) fn is_skipped_ptr_to_int_decl(&self, value: ValueId) -> bool {
        self.ptr_to_int.is_skipped_decl(value)
            || self.scalar_compare_eq.is_skipped_decl(value)
            || self.utf16_chains.skipped_values.contains(&value)
    }

    /// Whether byte-slice references need the `__rt.byte_slice_ref` runtime barrier.
    ///
    /// Under unregistered Tier A (`is_unregistered_typed_heap`):
    /// - When `!raw_byte_derefs`, `_bv` is `null` and only functions that touch an isolated raw
    ///   allocator component (`isolated_raw_alloc_needs_byte_slice_ref && func_may_touch_raw_alloc`)
    ///   can observe a fresh 1-byte raw `_blocks` entry.
    /// - When `raw_byte_derefs`, pure `World1Managed` + non-`RawByteDerefs` functions omit the
    ///   barrier while straddling/raw-byte functions keep it.
    pub(super) fn needs_byte_slice_ref(&self) -> bool {
        if !self.heap().is_unregistered_typed_heap() {
            return true;
        }
        if !self.plans.byte_views.raw_byte_derefs() {
            return self.heap().isolated_raw_alloc_needs_byte_slice_ref()
                && self.func_may_touch_raw_alloc();
        }
        if self.fn_ptr_world.is_some() {
            let s = self.func_ptr_summary();
            return s.byte_view.raw_byte_derefs() || s.may_be_raw_alloc;
        }
        true
    }

    #[inline]
    fn fallback_ptr_summary(&self) -> crate::analysis::ptr_world::ComponentSummary {
        use crate::analysis::ptr_world::{ComponentByteView, ComponentSummary};
        let world2_active = self.heap().world2_mode().is_all_raw()
            || self
                .plans
                .ptr_world()
                .is_some_and(|pw| pw.any_world2_linear);
        ComponentSummary::conservative(
            ComponentByteView::from_mode(self.plans.byte_views.mode()),
            self.heap().raw_alloc_reachable(),
            self.has_int_to_ptr(),
            world2_active,
        )
    }

    #[inline]
    pub(super) fn func_ptr_summary(&self) -> crate::analysis::ptr_world::ComponentSummary {
        self.fn_ptr_world
            .as_ref()
            .map_or_else(|| self.fallback_ptr_summary(), |fpw| fpw.func_join())
    }

    #[inline]
    pub(super) fn ptr_summary_of_val(
        &self,
        v: Option<ValueId>,
    ) -> crate::analysis::ptr_world::ComponentSummary {
        match (self.fn_ptr_world.as_ref(), v) {
            (Some(fpw), Some(vid)) => fpw.summary_of(vid),
            (Some(fpw), None) => fpw.func_join(),
            (None, _) => self.fallback_ptr_summary(),
        }
    }

    pub(super) fn ptr_summary_of_expr(
        &self,
        expr: &Expr,
    ) -> crate::analysis::ptr_world::ComponentSummary {
        if self.fn_ptr_world.is_none() {
            return self.fallback_ptr_summary();
        }
        let mut cur = expr;
        loop {
            match cur {
                Expr::Ident(name) => {
                    return self
                        .ident_ptr_world
                        .get(name.as_str())
                        .copied()
                        .unwrap_or_else(|| self.func_ptr_summary());
                }
                Expr::Member(object, property) if property == "$b" => {
                    cur = object;
                }
                Expr::Index(object, index) if matches!(index.as_ref(), Expr::Num(n) if *n == 0.0) =>
                {
                    if let Expr::Ident(name) = object.as_ref() {
                        if self.boxed_cell_ident_names.contains(name.as_str()) {
                            return self
                                .ident_ptr_world
                                .get(name.as_str())
                                .copied()
                                .unwrap_or_else(|| self.func_ptr_summary());
                        }
                    }
                    return self.func_ptr_summary();
                }
                _ => return self.func_ptr_summary(),
            }
        }
    }

    #[inline]
    pub(super) fn ptr_byte_view_of_expr(
        &self,
        expr: &Expr,
    ) -> crate::analysis::ptr_world::ComponentByteView {
        self.ptr_summary_of_expr(expr).byte_view
    }

    #[inline]
    pub(super) fn ptr_world_of_val(
        &self,
        v: Option<ValueId>,
    ) -> crate::analysis::ptr_world::PtrWorldKind {
        self.ptr_summary_of_val(v).world
    }

    #[inline]
    pub(super) fn ptr_world_of_expr(
        &self,
        expr: &Expr,
    ) -> crate::analysis::ptr_world::PtrWorldKind {
        self.ptr_summary_of_expr(expr).world
    }

    #[inline]
    pub(super) fn ptr_has_int_to_ptr_of_val(&self, v: Option<ValueId>) -> bool {
        self.ptr_summary_of_val(v).has_int_to_ptr
    }

    #[inline]
    pub(super) fn ptr_may_be_raw_alloc_of_val(&self, v: Option<ValueId>) -> bool {
        self.ptr_summary_of_val(v).may_be_raw_alloc
    }

    #[inline]
    pub(super) fn ptr_may_be_raw_alloc_of_expr(&self, expr: &Expr) -> bool {
        self.ptr_summary_of_expr(expr).may_be_raw_alloc
    }

    #[inline]
    pub(super) fn func_may_touch_raw_alloc(&self) -> bool {
        self.func_ptr_summary().may_be_raw_alloc
    }

    /// Whether every value in this function uses the baseline carrier (no `NativeVec`,
    /// `SliceView`, `HostString`, `StringBuilder`, or `NativeMap` carriers).
    #[inline]
    pub(super) const fn all_baseline_carriers(&self) -> bool {
        !self.has_non_baseline_carrier()
    }

    /// Whether any value in this function carries a non-baseline representation mark.
    #[inline]
    pub(super) const fn has_non_baseline_carrier(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::NON_BASELINE_CARRIER)
    }

    /// Whether this function contains any `Invoke` terminator.
    #[inline]
    pub(super) const fn has_invoke(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::INVOKE)
    }

    /// Whether this function contains any `OpKind::Call`.
    #[inline]
    const fn has_any_call(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::ANY_CALL)
    }

    /// Whether any SSA value in `func.values` has a 64-bit integer type (`i64`/`u64`).
    #[inline]
    pub(super) const fn has_i64_values(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::I64_VALUES)
    }

    /// Whether `emit::i64::try_i64_op_stmts` can match any op in this function.
    #[inline]
    pub(super) const fn has_i64_ops(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::I64_OPS)
    }

    /// Whether any SSA value in this function is lowered as 4 signed-`Int32` 128-bit limbs.
    #[inline]
    pub(super) const fn has_i128_limbs(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::I128_LIMBS)
    }

    /// Whether `emit::places::try_ptr_to_int_op_stmts` can match any op in this function.
    #[inline]
    pub(super) const fn has_ptr_to_int_ops(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::PTR_TO_INT_OPS)
    }

    /// Whether `scalar_compare_eq` has any skipped cast/length ops in this function.
    #[inline]
    pub(super) const fn has_scalar_compare_eq_skipped(&self) -> bool {
        self.env_flags.has(LowerEnvFlags::SCALAR_COMPARE_EQ_SKIPPED)
    }

    /// Returns the active whole-program [`crate::analysis::heap::HeapPlan`].
    #[inline]
    pub fn heap(&self) -> &'a crate::analysis::heap::HeapPlan {
        self.plans.heap()
    }

    /// Resolves the authoritative [`crate::plan::vec_repr::VecTier`] for `vec_ty` (peeling
    /// transparent wrappers), enforcing `Baseline` -> `Soa` -> `Native` precedence.
    #[inline]
    pub(crate) fn vec_tier(&self, vec_ty: TypeId) -> crate::plan::vec_repr::VecTier<'a> {
        self.plans.vec_tier(self.table, vec_ty)
    }

    /// Resolves the authoritative [`crate::plan::vec_repr::VecTier`] strictly for a direct
    /// (unpeeled) `alloc::vec::Vec<T, Global>`.
    #[inline]
    pub(crate) fn direct_vec_tier(&self, ty: TypeId) -> crate::plan::vec_repr::VecTier<'a> {
        self.plans.direct_vec_tier(self.table, ty)
    }

    /// Resolves the full authoritative [`crate::plan::vec_repr::VecRepr`] for `vec_ty` (peeling
    /// transparent wrappers), including [`crate::plan::vec_repr::NativeVecStorage`].
    #[inline]
    pub(crate) fn vec_repr(&self, vec_ty: TypeId) -> crate::plan::vec_repr::VecRepr<'a> {
        self.plans.vec_repr(self.table, self.interns, vec_ty)
    }

    /// Whether `vec_ty` lowers as a bare JS `Array` (`[]`, `.length`) rather than `{ buf, len }`.
    ///
    /// Always `false` for `SoaPlan`-committed vectors because [`crate::plan::vec_repr::VecTier`]
    /// enforces `Soa` precedence over `bare_arr_vec_types`.
    #[inline]
    pub(super) fn is_bare_arr_vec(&self, vec_ty: TypeId) -> bool {
        self.vec_tier(vec_ty).is_bare_array()
    }

    /// Whether whole-program lossless UTF-16 JS-string container lowering (`Utf16StrPlan`) is active.
    #[inline]
    pub(super) fn utf16_str_enabled(&self) -> bool {
        self.plans.utf16_str_enabled()
    }

    /// Whether `ty` is `[u16]` under active `Utf16StrPlan` (backed by a bare JS `string`).
    #[inline]
    pub(super) fn is_utf16_str_slice_ty(&self, ty: TypeId) -> bool {
        self.utf16_str_enabled() && crate::analysis::utf16_str::is_u16_slice_ty(self.table, ty)
    }

    /// Whole-program peeled non-ZST target pointee types cast out of ZST pointers, if available.
    pub(crate) fn erased_cast_targets(&self) -> Option<&'a BTreeSet<TypeId>> {
        self.plans.erased_cast_info.erased_cast_targets()
    }

    /// Whole-program peeled ZST pointee types proven non-arithmetic across the program, if available.
    pub(crate) fn non_arith_zst_erasers(&self) -> Option<&'a BTreeSet<TypeId>> {
        self.plans.erased_cast_info.non_arith_zst_erasers()
    }

    /// Returns the `PodFlatLayout` for `ty` (after peeling), if `ty` is flattened to a byte
    /// TypedArray under the active [`crate::plan::pod_flat::PodFlatPlan`].
    pub fn pod_flat_layout(&self, ty: TypeId) -> Option<&'a crate::plan::pod_flat::PodFlatLayout> {
        self.plans.pod_flat?.get(self.table, ty)
    }

    pub(super) fn flat_i64_array(
        &self,
    ) -> Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan> {
        self.plans.flat_i64_array
    }

    pub(super) fn flat_i64_array_info(
        &self,
        ty: TypeId,
    ) -> Option<crate::plan::flat_i64_array::FlatI64ArrayInfo> {
        self.flat_i64_array()?.info(self.table, ty)
    }

    /// Returns `(elem_ty, len)` when `ty` is a fixed-length Rust array OR a flattened `PodFlat`
    /// struct/tuple whose byte element type exists in `self.table`.
    pub fn flat_array_shape(&self, ty: TypeId) -> Option<(TypeId, u64)> {
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(self.table, self.plans.pod_flat, ty)
    }

    /// Returns `(signed, len)` when `ty` is a `[u8; N]`/`[i8; N]` array OR a flattened `PodFlat`
    /// struct/tuple.
    pub fn flat_byte_shape(&self, ty: TypeId) -> Option<(bool, u64)> {
        crate::plan::pod_flat::PodFlatPlan::flat_byte_shape(self.table, self.plans.pod_flat, ty)
    }

    #[inline]
    pub fn is_soa_boxed_value(&self, v: ValueId) -> bool {
        self.value_flags
            .get(v)
            .is_some_and(|&f| (f & VF_SOA_BOXED) != 0)
    }

    #[inline]
    pub fn is_soa_boxed_cell(&self, cell: CellId) -> bool {
        !self.soa_boxed_cells.is_empty() && self.soa_boxed_cells.contains(&cell)
    }

    #[inline]
    fn flat_plans(&self) -> value::FlatPlans<'_> {
        value::FlatPlans {
            pod_flat: self.plans.pod_flat,
            flat_i64_array: self.plans.flat_i64_array,
            flat_fields: self.plans.flat_fields,
            split_i64_fields: Some(self.heap().split_i64_fields()),
            soa: self.plans.soa,
            native_map_iters: self.plans.repr.native_map_iters,
            committed_collections: self.plans.repr.committed_collections,
            heap: Some(self.heap()),
            string_capacity_observed: Some(self.heap().string_capacity_observed()),
        }
    }

    pub(super) fn clone_value(&self, ty: TypeId, val: Expr) -> Expr {
        value::clone_expr_with_flat_plans(
            self.table,
            self.interns,
            ty,
            val,
            self.nested_clone,
            value::ClonePolicy::Speed,
            self.flat_plans(),
        )
    }

    pub(super) fn clone_value_with_policy(
        &self,
        ty: TypeId,
        val: Expr,
        policy: value::ClonePolicy,
    ) -> Expr {
        value::clone_expr_with_flat_plans(
            self.table,
            self.interns,
            ty,
            val,
            self.nested_clone,
            policy,
            self.flat_plans(),
        )
    }

    pub(super) fn uninit_value(&self, ty: TypeId) -> Expr {
        value::uninit_with_flat_plans(self.table, ty, self.flat_plans())
    }

    pub(super) fn fresh_container_value(&self, ty: TypeId, optimized: bool) -> Option<Expr> {
        value::fresh_container_for_with_flat_plans(
            self.table,
            self.interns,
            ty,
            optimized,
            self.flat_plans(),
        )
    }

    pub(super) fn zero_value_for_heap_plan(
        &self,
        ty: TypeId,
        heap: &crate::analysis::heap::HeapPlan,
    ) -> Option<Expr> {
        value::zero_value_for_heap_plan_with_flat_plans(
            self.table,
            self.interns,
            ty,
            heap,
            self.flat_plans(),
        )
    }

    pub(super) fn classify_pod_byte_dag(
        &self,
        ty: TypeId,
    ) -> Option<(pod_codec::PodByteKind, u64, Expr)> {
        pod_codec::classify_pod_byte_dag_with_pod_flat(
            self.table,
            self.interns,
            ty,
            self.plans.pod_flat,
        )
    }

    pub(super) fn classify_pod_elem_dag(
        &self,
        agg_ty: TypeId,
        elem_ty: TypeId,
        require_array_like: bool,
    ) -> Option<(u64, Expr)> {
        pod_codec::classify_pod_elem_dag_with_pod_flat(
            self.table,
            self.interns,
            agg_ty,
            elem_ty,
            require_array_like,
            self.plans.pod_flat,
        )
    }

    pub(super) fn classify_pod_elem_dag_auto(&self, agg_ty: TypeId) -> Option<(TypeId, u64, Expr)> {
        pod_codec::classify_pod_elem_dag_auto_with_pod_flat(
            self.table,
            self.interns,
            agg_ty,
            self.plans.pod_flat,
        )
    }

    /// Returns the bitmask of parameters of `callee` proven safe to receive windowed chunk slices
    /// (`{ $b, $o, $l, $w: N }`), or `0` when absent.
    pub fn windowed_chunk_slice_param_mask(&self, callee: &str) -> u64 {
        self.plans
            .windowed_chunk_slice_params
            .and_then(|map| map.get(callee))
            .copied()
            .unwrap_or(0)
    }

    /// Whether any reachable code can forge a numeric pointer `>= 4096`, requiring
    /// `NativeStrFromVec` to emit `__rt.resolve_addr`.
    pub fn has_int_to_ptr(&self) -> bool {
        self.plans.has_int_to_ptr
    }

    /// Whether this lowering hoists BigInt constants.
    pub fn hoists_bigints(&self) -> bool {
        self.phase.hoists_bigints()
    }

    /// Whole-program ASCII facts for this item, when available.
    pub fn ascii(&self) -> Option<crate::analysis::ascii::FuncAsciiFacts<'a>> {
        self.ascii
    }

    /// Whether `value` is statically proven to hold only ASCII bytes (`b < 0x80`).
    pub fn is_known_ascii(&self, value: ValueId) -> bool {
        self.ascii.is_some_and(|ascii| ascii.is_known_ascii(value))
    }

    /// `BigInt(value)`, the widening of a number to a BigInt (`jsast::to_bigint`). When this
    /// lowering hoists BigInt constants and `value` is an integer literal, the widening is done
    /// here instead: the result is the BigInt literal, which the hoist then names like any other
    /// constant. Without the hoist the call is kept, so `js-ecma-target=latest` and the cost trials
    /// print what they always printed.
    pub fn to_bigint(&self, value: Expr) -> Expr {
        match crate::lower::bigint::integer_literal(&value) {
            Some(integer) if self.hoists_bigints() => jsast::bigint(integer),
            _ => jsast::to_bigint(value),
        }
    }

    /// Whether `ty` is a 64-bit integer lowered to signed-`Int32` `(lo, hi)` lanes.
    pub(super) fn is_i64_ty(&self, ty: TypeId) -> bool {
        i64_pair::is_i64(self.table, ty)
    }

    /// Whether `ty` is a 128-bit integer (`i128`/`u128` or transparent wrapper).
    pub(super) fn is_i128_ty(&self, ty: TypeId) -> bool {
        i128_limbs::is_i128(self.table, ty)
    }

    /// Whether `v` is a 128-bit integer SSA value lowered to 4 signed-`Int32` limbs.
    #[inline]
    pub(super) fn is_i128_limbs_value(&self, v: ValueId) -> bool {
        self.value_flags
            .get(v)
            .is_some_and(|&f| (f & (VF_I128 | VF_I128_LIMBS)) == (VF_I128 | VF_I128_LIMBS))
    }

    /// Whether `v`'s type is zero-sized (cached in `value_flags` from Pass 1).
    #[inline]
    pub(super) fn is_zst_value(&self, v: ValueId) -> bool {
        self.value_flags.get(v).is_some_and(|&f| (f & VF_ZST) != 0)
    }

    /// Whether `v`'s type is a 64-bit integer (`i64`/`u64` or transparent wrapper).
    ///
    /// Synthetic place views (`BorrowView`/`RawView`/`SliceView`) may carry their pointee type
    /// (`u64`/`i64`) as a placeholder when no reference type exists in the `TypeTable`; their
    /// `VF_I64` bit is cleared during [`JsCx::with_plans_inner`] because they always represent
    /// pointers/places, never 64-bit integer values.
    #[inline]
    pub(super) fn is_i64_value(&self, v: ValueId) -> bool {
        self.value_flags.get(v).is_some_and(|&f| (f & VF_I64) != 0)
    }

    /// Whether `v` is a 64-bit integer SSA value kept as canonical JS `BigInt` end-to-end
    /// because both its producer and every consumer are BigInt-native.
    #[inline]
    pub(super) fn is_bigint_native(&self, v: ValueId) -> bool {
        self.value_flags
            .get(v)
            .is_some_and(|&f| (f & VF_BIGINT_NATIVE) != 0)
    }

    /// Whether `v` is a 64-bit integer SSA value lowered to signed-`Int32` `(lo, hi)` lanes
    /// (excludes BigInt-native passthrough values).
    #[inline]
    pub(super) fn is_i64_pair_value(&self, v: ValueId) -> bool {
        self.value_flags
            .get(v)
            .is_some_and(|&f| (f & (VF_I64 | VF_BIGINT_NATIVE)) == VF_I64)
    }

    /// Same-block `Div` + `Rem` fusion role for a 64-bit `BinaryOp::{Div, Rem}` result, if any.
    fn fused_divrem_role(&self, v: ValueId) -> Option<i64_pair::FusedDivRemRole> {
        self.i64_analysis.fused_divrem.get(&v).copied()
    }

    /// Per-function scalarization plan for non-escaping `[u64; N]` / `[i64; N]` arrays.
    fn pair_arrays(&self) -> &i64_pair::PairArrayAnalysis {
        &self.i64_analysis.pair_arrays
    }

    /// Returns the low 32-bit signed-`Int32` value when `v` is defined by a constant scalar integer.
    pub(super) fn const_scalar_i32(&self, v: ValueId) -> Option<i32> {
        let mut cur = v;
        for _ in 0..8 {
            let def = self.def_of(cur)?;
            match &def.kind {
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { bits, .. }) => {
                    return Some((*bits as u32) as i32);
                }
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                _ => return None,
            }
        }
        None
    }

    /// Returns `true` when `v` resolves (through `Copy`/`Move` hops) to a constant scalar `0`.
    pub(super) fn is_const_zero_val(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0, ..
                }) => {
                    return true;
                }
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return false,
            }
        }
        false
    }

    /// The `(block, op_index)` coordinates of the op defining `v`, if an op defines it.
    pub(super) fn def_loc(&self, v: ValueId) -> Option<(u32, u32)> {
        self.defs.get(v).copied().flatten()
    }

    /// The op defining `v`, if an op (rather than a block parameter) does.
    pub fn def_of(&self, v: ValueId) -> Option<&'a Op> {
        let (block, index) = self.def_loc(v)?;
        self.func.blocks.get(RBlockId(block))?.op(index as usize)
    }

    /// The type of an SSA value.
    pub fn ty_of(&self, v: ValueId) -> Res<TypeId> {
        self.func.ty(v).ok_or_else(|| {
            decline(
                OpClass::Operand,
                format!("value {} is not in the function", v.0),
            )
        })
    }

    /// Whether the plan inlined `v` (its op becomes an expression consumed at its use site).
    #[inline]
    pub fn is_inline(&self, v: ValueId) -> bool {
        self.value_flags
            .get(v)
            .is_some_and(|&f| (f & VF_INLINE) != 0)
    }

    #[inline]
    pub fn byte_view(&self, v: ValueId) -> Option<ByteView> {
        self.byte_string_views.get(v).copied().flatten()
    }

    #[inline]
    pub fn lazy_byte_view_mat(&self, v: ValueId) -> Option<LazyByteViewMat> {
        if self.lazy_byte_views.is_empty() {
            return None;
        }
        self.lazy_byte_views.get(&v).copied()
    }

    /// The `let` name of a value the plan named.
    #[inline]
    pub fn name_of(&self, v: ValueId) -> Option<&'a str> {
        self.value_names.get(v).copied().flatten()
    }

    /// The type of a cell.
    pub fn cell_ty(&self, cell: CellId) -> Res<TypeId> {
        self.func.cells.get(cell).map(|def| def.ty).ok_or_else(|| {
            decline(
                OpClass::Place,
                format!("cell {} is not in the function", cell.0),
            )
        })
    }

    /// Whether a cell is a `[v]` box.
    #[inline]
    pub fn cell_boxed(&self, cell: CellId) -> bool {
        if self.is_unboxed_map_key_cell(cell) {
            return false;
        }
        self.func.cells.get(cell).is_some_and(|def| def.boxed)
    }

    /// The `let` name of a cell.
    #[inline]
    pub fn cell_name(&self, cell: CellId) -> Res<&'a str> {
        self.cell_names.get(cell).copied().flatten().ok_or_else(|| {
            decline(
                OpClass::Place,
                format!("cell {} has no name in the plan", cell.0),
            )
        })
    }

    /// How a cell is read: `x`, or `x[0]` when it is boxed (`place.rs::local_expr`).
    pub fn cell_expr(&self, cell: CellId) -> Res<Expr> {
        let name = jsast::id(self.cell_name(cell)?);
        Ok(if self.cell_boxed(cell) {
            jsast::index(name, jsast::num(0))
        } else {
            name
        })
    }

    /// How a cell is written: `x`, or `x[0]` when it is boxed.
    pub fn cell_target(&self, cell: CellId) -> Res<jsast::AssignTarget> {
        let name = self.cell_name(cell)?;
        Ok(if self.cell_boxed(cell) {
            jsast::AssignTarget::index(jsast::id(name), jsast::num(0))
        } else {
            jsast::AssignTarget::ident(name)
        })
    }

    /// The private module-scope sentinel expression (`$sn`) for
    /// [`mires_object::jir::types::SpecializedEnumRepr::SentinelNiche`].
    #[expect(
        dead_code,
        reason = "sentinel helper exposed for SentinelNiche lowering tests"
    )]
    pub fn sentinel_none_expr(&self) -> Option<Expr> {
        value::sentinel_none_expr(self.table)
    }

    /// The private module-scope sentinel expression (`$se`) for `SentinelResult` flat returns.
    pub fn sentinel_err_expr(&self) -> Option<Expr> {
        self.phase
            .abi()
            .and_then(crate::lower::ActiveAbi::sentinel_err_name)
            .map(|name| jsast::id(name.as_str()))
    }

    /// Returns the flat virtual-carrier result shape if `op` is a direct non-host call to a
    /// `SentinelResult` or `NicheProduct` callee, with a single ABI table lookup.
    pub(super) fn flat_virtual_call_shape(&self, op: &Op) -> Option<FlatVirtualCallShape<'a>> {
        let OpKind::Call {
            callee: mires_jir_ssa::repr::RCallee::Direct { item, .. },
            semantic,
            ..
        } = &op.kind
        else {
            return None;
        };
        if semantic.is_host() {
            return None;
        }
        let result = self.abi_plan()?.call_signature(*item)?.result.as_ref()?;
        if let Some(shape) = result.sentinel() {
            Some(FlatVirtualCallShape::Sentinel(shape))
        } else if let Some(shape) = result.niche_product() {
            Some(FlatVirtualCallShape::NicheProduct(shape))
        } else if let Some(shape) = result.by_value_opt_ref_shape() {
            Some(FlatVirtualCallShape::ByValueOptRef(shape))
        } else {
            result
                .tagged()
                .filter(|shape| shape.is_small_virtual_enum(self.table))
                .map(FlatVirtualCallShape::Tagged)
        }
    }

    /// Whether a Phase-C `Recursive` or `Slice` direct-call result `value` is consumed without
    /// escaping in this function (so it may stay virtual via `Lowered::Virtual` instead of
    /// materializing once via `Lowered::Value`).
    pub(super) fn is_flat_result_unboxed_at_site(&self, value: ValueId, is_slice: bool) -> bool {
        use mires_jir_ssa::repr::{Proj, RCallee, RTerm};
        use mires_object::jir::semantic::{CastKind, DropGlue, UnaryOp};

        let Some(def) = self.func.values.get(value) else {
            return false;
        };
        let root_ty = def.ty;
        let mut aliases = BTreeSet::from([value]);
        loop {
            let before = aliases.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let propagates = matches!(
                        &op.kind,
                        OpKind::Move(src) | OpKind::Copy(src) if aliases.contains(src)
                    );
                    if propagates {
                        let Some(res) = op.result else {
                            return false;
                        };
                        aliases.insert(res);
                    }
                }
            }
            if aliases.len() == before {
                break;
            }
        }
        let target_matches_return = self
            .target_abi()
            .and_then(|sig| sig.result.as_ref())
            .is_some_and(|res| {
                res.ty == root_ty
                    && ((is_slice && res.is_slice()) || (!is_slice && res.recursive().is_some()))
            });
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let mut uses_alias = false;
                op.kind.for_each_use(|u| {
                    if aliases.contains(&u) {
                        uses_alias = true;
                    }
                });
                if !uses_alias {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) if aliases.contains(src) => true,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if aliases.contains(r) && path.is_empty() => true,
                    OpKind::Field {
                        base,
                        variant: None,
                        ..
                    } if !is_slice && aliases.contains(base) => true,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } if is_slice && aliases.contains(v) => true,
                    OpKind::BorrowView {
                        root: Root::Value(root),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root),
                        path,
                        ..
                    } if is_slice
                        && aliases.contains(root)
                        && crate::analysis::param_use::slice_path(path)
                        && !path.iter().any(|p| matches!(p, Proj::Subslice { .. }))
                        && path.len() > 1 =>
                    {
                        true
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v,
                        to,
                        ..
                    } if is_slice
                        && aliases.contains(v)
                        && crate::analysis::param_use::is_sized_ptr_ty(self.table, *to) =>
                    {
                        true
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        semantic,
                        ..
                    } if !semantic.is_host() => {
                        let Some(sig) = self.abi_plan().and_then(|abi| abi.call_signature(*item))
                        else {
                            return false;
                        };
                        let positions: Vec<(usize, &crate::plan::abi_flat::FlatParam)> =
                            sig.jir_param_positions().collect();
                        let mut forwarded = false;
                        for (pos, arg) in args.iter().enumerate() {
                            if !aliases.contains(arg) {
                                continue;
                            }
                            let Some((_, param)) = positions.iter().find(|(p, _)| *p == pos) else {
                                return false;
                            };
                            let matches = if is_slice {
                                param.is_slice()
                            } else {
                                param.recursive().is_some()
                            };
                            if !matches {
                                return false;
                            }
                            forwarded = true;
                        }
                        forwarded
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) if aliases.contains(v) => {
                    if !target_matches_return {
                        return false;
                    }
                }
                _ => {
                    let mut term_uses_alias = false;
                    block.term.for_each_use(|u| {
                        if aliases.contains(&u) {
                            term_uses_alias = true;
                        }
                    });
                    if term_uses_alias {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The source fact of an origin, when it has one. Falls back to decoding compressed S5
    /// origins lazily from `origin_object` so minified builds under `OriginPolicy::None` still
    /// resolve cold diagnostics (`zombie`), `core::slice::align_to` origins, and untracked
    /// `Location::caller()` sites without eagerly decoding every item's S5 table.
    pub fn fact_of(&self, origin: Option<OriginId>) -> Option<&'a SourceFact> {
        let origin_id = origin?;
        let source = if let Some(origins) = self.origins {
            super::plan::resolve_origin(origins, origin_id)?.source?
        } else {
            super::plan::resolve_origin(self.lazy_origins()?, origin_id)?.source?
        };
        self.interns.source_fact(source)
    }

    fn lazy_origins(&self) -> Option<&OriginTable> {
        self.lazy_origins
            .get_or_init(|| {
                self.origin_object
                    .and_then(|obj| obj.origins(self.summary).ok().flatten())
            })
            .as_ref()
    }

    /// The `Loc` of an origin, or `None` without a fact or with source maps off.
    pub fn loc_of(&self, origin: Option<OriginId>) -> Option<Loc> {
        if !self.emit_locs() {
            return None;
        }
        let origin = self.origins?.origin(origin?)?;
        self.loc_of_fact(origin.source?)
    }

    /// The `Loc` of an explicit source fact carried by a semantic payload.
    pub fn loc_of_fact(&self, source: SourceFactId) -> Option<Loc> {
        if !self.emit_locs() {
            return None;
        }
        let fact = self.interns.source_fact(source)?;
        let file = if let Some(cached) = self.loc_files.get(&fact.file) {
            if cached.is_empty() {
                return None;
            }
            Arc::clone(cached)
        } else {
            let file = self.interns.str(fact.file)?;
            if file.is_empty() {
                return None;
            }
            Arc::from(file)
        };
        Some(Loc {
            file,
            line: fact.line,
            col: fact.col,
        })
    }

    fn finish_virtual_carriers<S: VirtualCarrierShape>(
        &self,
        target: Option<S>,
        call_shapes: BTreeMap<ValueId, S>,
        relevant_shapes: BTreeMap<TypeId, S>,
        state: &mut EmitState,
    ) -> BTreeMap<ValueId, S::Virtual> {
        let mut collected =
            self.collect_virtual_carrier_candidates_from(target, call_shapes, relevant_shapes);
        self.propagate_virtual_carrier_aliases(collected.target.as_ref(), &mut collected.cands);
        self.build_virtual_carriers(collected.cands, state)
    }

    fn collect_virtual_carrier_candidates_from<S: VirtualCarrierShape>(
        &self,
        target: Option<S>,
        call_shapes: BTreeMap<ValueId, S>,
        relevant_shapes: BTreeMap<TypeId, S>,
    ) -> VirtualCandidates<S> {
        use mires_jir_ssa::repr::{Carrier, RBlockId};
        use mires_object::jir::semantic::ConstTree;

        let mut cands: VirtualCandMap<S> = BTreeMap::new();
        let has_slot_or_inline = |v: ValueId| self.is_inline(v) || self.name_of(v).is_some();

        for (res, shape) in call_shapes {
            let Some(def) = self.func.values.get(res) else {
                continue;
            };
            if def.ty == shape.ty()
                && def.carrier == Carrier::Baseline
                && has_slot_or_inline(res)
                && self.byte_view(res).is_none()
            {
                cands.insert(res, (shape, VirtualCandKind::Call));
            }
        }
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if block_id == RBlockId(0) {
                continue;
            }
            for &param in &block.params {
                let Some(def) = self.func.values.get(param) else {
                    continue;
                };
                let Some(shape) = relevant_shapes.get(&def.ty) else {
                    continue;
                };
                if def.carrier == Carrier::Baseline
                    && !self.plan.physical_slices.contains(&param)
                    && !self.plan.physical_slots.contains(&param)
                    && self.byte_view(param).is_none()
                    && self.name_of(param).is_some()
                {
                    cands.insert(param, (shape.clone(), VirtualCandKind::Phi));
                }
            }
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if cands.contains_key(&res)
                    || !has_slot_or_inline(res)
                    || self.byte_view(res).is_some()
                {
                    continue;
                }
                let Some(def) = self.func.values.get(res) else {
                    continue;
                };
                if def.carrier != Carrier::Baseline {
                    continue;
                }
                let Some(shape) = relevant_shapes.get(&def.ty) else {
                    continue;
                };
                match &op.kind {
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if *ty == shape.ty()
                        && shape.variant_valid(self.table, *variant, fields.len())
                        && fields.iter().all(|&f| self.byte_view(f).is_none()) =>
                    {
                        cands.insert(res, (shape.clone(), VirtualCandKind::Construct));
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields })
                        if shape.variant_valid(self.table, variant.as_u32(), fields.len()) =>
                    {
                        cands.insert(res, (shape.clone(), VirtualCandKind::Construct));
                    }
                    OpKind::Move(src) => {
                        cands.insert(res, (shape.clone(), VirtualCandKind::Alias(*src)));
                    }
                    OpKind::Copy(src) if !shape.payload_needs_clone(self.table) => {
                        cands.insert(res, (shape.clone(), VirtualCandKind::Alias(*src)));
                    }
                    _ => {}
                }
            }
        }

        VirtualCandidates { target, cands }
    }

    fn resolves_to_inline_virtual_construct<S>(
        &self,
        mut v: ValueId,
        cands: &VirtualCandMap<S>,
    ) -> bool {
        for _ in 0..32 {
            match cands.get(&v) {
                Some((_, VirtualCandKind::Construct)) => return self.is_inline(v),
                Some((_, VirtualCandKind::Alias(src))) if self.is_inline(v) => v = *src,
                _ => return false,
            }
        }
        true
    }

    fn virtual_carrier_op_use_allowed<S: VirtualCarrierShape>(
        &self,
        op: &Op,
        u: ValueId,
        shape: &S,
        kind: VirtualCandKind,
        cands: &VirtualCandMap<S>,
        construct_used: &mut BTreeSet<ValueId>,
    ) -> bool {
        use mires_object::jir::semantic::DropGlue;

        match &op.kind {
            OpKind::Discriminant(base) if *base == u => {
                !self.resolves_to_inline_virtual_construct(u, cands)
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == u => {
                if self.resolves_to_inline_virtual_construct(u, cands)
                    || op.result.is_some_and(|r| self.byte_view(r).is_some())
                {
                    return false;
                }
                let vi = variant.unwrap_or(0);
                let res_zst = op
                    .result
                    .and_then(|r| self.func.ty(r))
                    .is_some_and(|t| self.table.is_zst(t));
                shape.field_read_allowed(vi, *field, res_zst)
                    && (res_zst
                        || shape.field_result_uses_allowed(self, vi, *field, op.result, cands))
            }
            OpKind::Move(src) | OpKind::Copy(src) if *src == u => {
                let ok = op
                    .result
                    .is_some_and(|r| cands.get(&r).is_some_and(|(rs, _)| rs == shape));
                if ok && kind == VirtualCandKind::Construct {
                    construct_used.insert(u);
                }
                ok
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == u && path.is_empty() => true,
            _ => false,
        }
    }

    fn propagate_virtual_carrier_aliases<S: VirtualCarrierShape>(
        &self,
        target: Option<&S>,
        cands: &mut VirtualCandMap<S>,
    ) {
        use mires_jir_ssa::repr::{RBlockId, RTerm};

        let mut incoming: IndexVec<RBlockId, Vec<&[ValueId]>> =
            IndexVec::from_elem(Vec::new(), self.func.blocks.len());
        for block in &self.func.blocks {
            for (target_block, args) in block.term.edges() {
                if let Some(slot) = incoming.get_mut(target_block) {
                    slot.push(args);
                }
            }
        }

        loop {
            let mut remove: BTreeSet<ValueId> = BTreeSet::new();

            // 1. Prune Phis whose incoming edges do not all supply matching candidates.
            for (block_id, block) in self.func.blocks.iter_enumerated() {
                if block_id == RBlockId(0) {
                    continue;
                }
                let edges = incoming.get(block_id).map(Vec::as_slice);
                for (pos, &param) in block.params.iter().enumerate() {
                    let Some((shape, VirtualCandKind::Phi)) = cands.get(&param) else {
                        continue;
                    };
                    let Some(edges) = edges.filter(|e| !e.is_empty()) else {
                        remove.insert(param);
                        continue;
                    };
                    let all_ok = edges.iter().all(|args| {
                        args.get(pos)
                            .and_then(|arg| cands.get(arg))
                            .is_some_and(|(s, _)| s == shape)
                    });
                    if !all_ok {
                        remove.insert(param);
                    }
                }
            }

            // 2. Prune Aliases whose source is no longer a matching candidate.
            for (&v, (shape, kind)) in cands.iter() {
                if let VirtualCandKind::Alias(src) = *kind {
                    if !cands.get(&src).is_some_and(|(s, _)| s == shape) {
                        remove.insert(v);
                    }
                }
            }

            // 3. Prune any candidate that has a disallowed use (and track Construct uses).
            let mut construct_used: BTreeSet<ValueId> = BTreeSet::new();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    op.kind.for_each_use(|u| {
                        let Some((shape, kind)) = cands.get(&u) else {
                            return;
                        };
                        if !self.virtual_carrier_op_use_allowed(
                            op,
                            u,
                            shape,
                            *kind,
                            cands,
                            &mut construct_used,
                        ) {
                            remove.insert(u);
                        }
                    });
                }
                match &block.term {
                    RTerm::Return(Some(u)) => {
                        if let Some((shape, kind)) = cands.get(u) {
                            if target != Some(shape) {
                                remove.insert(*u);
                            } else if *kind == VirtualCandKind::Construct {
                                construct_used.insert(*u);
                            }
                        }
                    }
                    RTerm::Switch { scrut, .. } if cands.contains_key(scrut) => {
                        remove.insert(*scrut);
                    }
                    RTerm::Throw(Some(u)) if cands.contains_key(u) => {
                        remove.insert(*u);
                    }
                    _ => {}
                }
                for (target_block, args) in block.term.edges() {
                    let target_params = self
                        .func
                        .blocks
                        .get(target_block)
                        .map(|b| b.params.as_slice());
                    for (pos, arg) in args.iter().enumerate() {
                        let Some((shape, kind)) = cands.get(arg) else {
                            continue;
                        };
                        let ok = target_block != RBlockId(0)
                            && target_params
                                .and_then(|ps| ps.get(pos))
                                .and_then(|p| cands.get(p))
                                .is_some_and(|(ps, _)| ps == shape);
                        if !ok {
                            remove.insert(*arg);
                        } else if *kind == VirtualCandKind::Construct {
                            construct_used.insert(*arg);
                        }
                    }
                }
            }

            // 4. Do not virtualize Construct values that never flow to a virtual Alias/Phi/Return.
            for (&v, (_, kind)) in cands.iter() {
                if *kind == VirtualCandKind::Construct && !construct_used.contains(&v) {
                    remove.insert(v);
                }
            }

            if remove.is_empty() {
                break;
            }
            for v in remove {
                cands.remove(&v);
            }
        }
    }

    fn build_virtual_carriers<S: VirtualCarrierShape>(
        &self,
        cands: VirtualCandMap<S>,
        state: &mut EmitState,
    ) -> BTreeMap<ValueId, S::Virtual> {
        let mut out = BTreeMap::new();
        for (v, (shape, kind)) in cands {
            let virt = match kind {
                VirtualCandKind::Call => {
                    let primary = if self.is_inline(v) {
                        state.alloc_temp(&self.plan.globals)
                    } else {
                        self.name_of(v).expect("checked name").to_owned()
                    };
                    shape.build_slot(primary, self, state)
                }
                VirtualCandKind::Phi => {
                    let primary = self.name_of(v).expect("checked name").to_owned();
                    shape.build_slot(primary, self, state)
                }
                VirtualCandKind::Construct if self.is_inline(v) => shape.build_inline_construct(),
                VirtualCandKind::Alias(src) if self.is_inline(v) => shape.build_inline_alias(src),
                VirtualCandKind::Construct | VirtualCandKind::Alias(_) => {
                    let primary = self.name_of(v).expect("checked name").to_owned();
                    shape.build_slot(primary, self, state)
                }
            };
            out.insert(v, virt);
        }
        out
    }

    /// Audits every transitive use of an unwrapped `&T` (`Field(opt, Some, 0)`) extracted from a
    /// `VirtualByValueOptRef` candidate. Because the unwrapped value carries the bare dereferenced
    /// `pointee` at runtime (never a `{ $b, $o }` `SlotPtr`), every alias must stay within the
    /// lowered deref/re-wrap operations and must never escape to a terminator/phi, call, store,
    /// cast, or physical-slot lane.
    fn by_value_opt_ref_unwrap_uses_allowed(
        &self,
        shape: crate::plan::abi_flat::ByValueOptRefResultShape,
        unwrapped: ValueId,
        cands: &VirtualCandMap<crate::plan::abi_flat::ByValueOptRefResultShape>,
    ) -> bool {
        use mires_jir_ssa::repr::{Carrier, Proj, Root};
        use mires_object::jir::semantic::DropGlue;
        use mires_object::jir::types::TypeKind;

        let valid_ref_alias = |v: ValueId| -> bool {
            if self.byte_view(v).is_some()
                || self.plan.physical_slots.contains(&v)
                || self.plan.physical_slices.contains(&v)
            {
                return false;
            }
            let Some(def) = self.func.values.get(v) else {
                return false;
            };
            if def.carrier != Carrier::Baseline {
                return false;
            }
            def.ty == shape.ref_ty
                || matches!(
                    self.table.get(def.ty).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }) if *pointee == shape.pointee
                )
        };

        if !valid_ref_alias(unwrapped) {
            return false;
        }

        // Compute the exact alias closure matched by `compute_virtual_by_value_opt_ref_unwraps`.
        let mut aliases = BTreeSet::from([unwrapped]);
        loop {
            let before = aliases.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let propagates = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => aliases.contains(s),
                        OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            mutable: false,
                        } => aliases.contains(s) && path.as_slice() == [Proj::Deref],
                        _ => false,
                    };
                    if !propagates {
                        continue;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    if !valid_ref_alias(res) {
                        return false;
                    }
                    aliases.insert(res);
                }
            }
            if aliases.len() == before {
                break;
            }
        }

        for block in &self.func.blocks {
            let mut term_uses_alias = false;
            block.term.for_each_use(|u| {
                if aliases.contains(&u) {
                    term_uses_alias = true;
                }
            });
            if term_uses_alias {
                return false;
            }
            for op in block.all_ops() {
                let mut op_uses_alias = false;
                op.kind.for_each_use(|u| {
                    if aliases.contains(&u) {
                        op_uses_alias = true;
                    }
                });
                if !op_uses_alias {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Deref(p) if aliases.contains(p) => op.result.is_none_or(|r| {
                        self.byte_view(r).is_none()
                            && self.func.values.get(r).is_some_and(|d| {
                                d.ty == shape.pointee && d.carrier == Carrier::Baseline
                            })
                    }),
                    OpKind::Copy(s) | OpKind::Move(s) if aliases.contains(s) => {
                        op.result.is_some_and(|r| aliases.contains(&r))
                    }
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        mutable: false,
                    } if aliases.contains(s) && path.as_slice() == [Proj::Deref] => {
                        op.result.is_some_and(|r| aliases.contains(&r))
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if aliases.contains(r) && path.is_empty() => true,
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if *ty == shape.ty && *variant == shape.some_variant => {
                        op.result.is_some_and(|agg_res| {
                            cands.get(&agg_res).is_some_and(|(s, _)| *s == shape)
                        }) && fields
                            .iter()
                            .enumerate()
                            .all(|(i, f)| !aliases.contains(f) || i == shape.some_field as usize)
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
        }
        true
    }

    fn compute_virtual_by_value_opt_ref_unwraps(
        &self,
        virtuals: &BTreeMap<ValueId, VirtualByValueOptRef>,
    ) -> BTreeSet<ValueId> {
        use mires_jir_ssa::repr::{Proj, Root};

        let mut out = BTreeSet::new();
        if virtuals.is_empty() {
            return out;
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if let OpKind::Field {
                    base,
                    variant,
                    field,
                } = &op.kind
                {
                    if let Some(vb) = virtuals.get(base) {
                        let vi = variant.unwrap_or(0);
                        if vi == vb.shape.some_variant
                            && *field == vb.shape.some_field
                            && !self.func.ty(res).is_some_and(|t| self.table.is_zst(t))
                        {
                            out.insert(res);
                        }
                    }
                }
            }
        }
        if out.is_empty() {
            return out;
        }
        loop {
            let before = out.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if out.contains(&res) {
                        continue;
                    }
                    let propagates = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => out.contains(s),
                        OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            mutable: false,
                        } => out.contains(s) && path.as_slice() == [Proj::Deref],
                        _ => false,
                    };
                    if propagates {
                        out.insert(res);
                    }
                }
            }
            if out.len() == before {
                break;
            }
        }
        out
    }

    fn collect_virtual_niche_aliases(
        &self,
        root: ValueId,
        needs_clone: bool,
    ) -> Option<BTreeSet<ValueId>> {
        let mut aliases = BTreeSet::from([root]);
        loop {
            let before = aliases.len();
            for b in &self.func.blocks {
                for use_op in b.all_ops() {
                    let propagates = match &use_op.kind {
                        OpKind::Move(src) if aliases.contains(src) => true,
                        OpKind::Copy(src) if !needs_clone && aliases.contains(src) => true,
                        _ => false,
                    };
                    if propagates {
                        let res = use_op.result?;
                        if self.byte_view(res).is_some() {
                            return None;
                        }
                        aliases.insert(res);
                    }
                }
            }
            if aliases.len() == before {
                break;
            }
        }
        Some(aliases)
    }

    fn virtual_niche_use_allowed(&self, use_op: &Op, ctx: &VirtualNicheUseCtx<'_>) -> bool {
        use crate::plan::abi_flat::SentinelOkPayload;
        use mires_jir_ssa::repr::{Proj, RCallee};
        use mires_object::jir::semantic::{CastKind, DropGlue, UnaryOp};

        match &use_op.kind {
            OpKind::Move(src) if ctx.aliases.contains(src) => true,
            OpKind::Copy(src) if !ctx.needs_clone && ctx.aliases.contains(src) => true,
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if ctx.aliases.contains(r) && path.is_empty() => true,
            OpKind::Field { base, variant, .. } if ctx.aliases.contains(base) => match ctx.kind {
                VirtualNicheKind::Product => variant.is_none(),
                VirtualNicheKind::Tagged => true,
                VirtualNicheKind::Slice => false,
            },
            OpKind::Discriminant(base)
                if ctx.kind == VirtualNicheKind::Tagged && ctx.aliases.contains(base) =>
            {
                true
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if ctx.kind == VirtualNicheKind::Slice && ctx.aliases.contains(v) => true,
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(root),
                path,
                ..
            } if ctx.kind == VirtualNicheKind::Slice
                && ctx.aliases.contains(root)
                && crate::analysis::param_use::slice_path(path)
                && !path.iter().any(|p| matches!(p, Proj::Subslice { .. }))
                && path.len() > 1 =>
            {
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v,
                to,
                ..
            } if ctx.kind == VirtualNicheKind::Slice
                && ctx.aliases.contains(v)
                && crate::analysis::param_use::is_sized_ptr_ty(self.table, *to) =>
            {
                true
            }
            OpKind::Aggregate {
                variant,
                active_field: None,
                fields,
                ..
            } => use_op.result.is_some_and(|agg_res| {
                if let Some(dst_vs) = ctx.sentinels.get(&agg_res) {
                    if *variant == dst_vs.shape.ok_variant {
                        if let SentinelOkPayload::Multi {
                            field: ok_f,
                            payload: dst_payload,
                        } = &dst_vs.shape.ok_payload
                        {
                            return dst_payload == ctx.payload
                                && fields
                                    .iter()
                                    .enumerate()
                                    .all(|(i, f)| !ctx.aliases.contains(f) || i as u32 == *ok_f);
                        }
                    }
                }
                if let Some(dst_vnp) = ctx.virtuals.get(&agg_res) {
                    if *variant == dst_vnp.shape.some_variant
                        && &dst_vnp.shape.payload == ctx.payload
                    {
                        return fields.iter().enumerate().all(|(i, f)| {
                            !ctx.aliases.contains(f) || i as u32 == dst_vnp.shape.some_field
                        });
                    }
                }
                false
            }),
            OpKind::Call {
                callee: RCallee::Direct { item, .. },
                args,
                semantic,
                ..
            } if !semantic.is_host() => {
                let Some(sig) = self.abi_plan().and_then(|abi| abi.call_signature(*item)) else {
                    return false;
                };
                let positions: Vec<(usize, &crate::plan::abi_flat::FlatParam)> =
                    sig.jir_param_positions().collect();
                let mut forwarded = false;
                for (pos, arg) in args.iter().enumerate() {
                    if !ctx.aliases.contains(arg) {
                        continue;
                    }
                    let Some((_, param)) = positions.iter().find(|(p, _)| *p == pos) else {
                        return false;
                    };
                    let matches = match ctx.kind {
                        VirtualNicheKind::Slice => param.is_slice(),
                        VirtualNicheKind::Tagged => param.tagged().is_some(),
                        VirtualNicheKind::Product => param.recursive().is_some(),
                    };
                    if !matches {
                        return false;
                    }
                    forwarded = true;
                }
                forwarded
            }
            _ => false,
        }
    }

    fn compute_virtual_niche_payloads(
        &self,
        sentinels: &BTreeMap<ValueId, VirtualSentinel>,
        virtuals: &BTreeMap<ValueId, VirtualNicheProduct>,
    ) -> BTreeSet<ValueId> {
        use crate::plan::abi_flat::{
            LaneComponent, NichePayloadShape, ProductNode, SentinelOkPayload,
        };
        use mires_jir_ssa::repr::RTerm;

        let mut out = BTreeSet::new();
        if sentinels.is_empty() && virtuals.is_empty() {
            return out;
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let Some(x) = op.result else { continue };
                let OpKind::Field {
                    base,
                    variant,
                    field,
                } = &op.kind
                else {
                    continue;
                };
                if self.is_inline(x)
                    || self.plan.physical_slices.contains(&x)
                    || self.plan.physical_slots.contains(&x)
                    || self.byte_view(x).is_some()
                    || self.name_of(x).is_none()
                {
                    continue;
                }
                let vi = variant.unwrap_or(0);
                let payload = if let Some(vnp) = virtuals.get(base) {
                    if vi != vnp.shape.some_variant || *field != vnp.shape.some_field {
                        continue;
                    }
                    &vnp.shape.payload
                } else if let Some(vs) = sentinels.get(base) {
                    if vi != vs.shape.ok_variant {
                        continue;
                    }
                    let SentinelOkPayload::Multi {
                        field: ok_f,
                        payload,
                    } = &vs.shape.ok_payload
                    else {
                        continue;
                    };
                    if *field != *ok_f {
                        continue;
                    }
                    payload
                } else {
                    continue;
                };
                let needs_clone =
                    crate::plan::abi_flat::niche_payload_needs_clone(self.table, payload);
                let kind = match payload {
                    NichePayloadShape::Tagged(_) => VirtualNicheKind::Tagged,
                    NichePayloadShape::Product(ProductNode::Leaf { components, .. })
                        if components.as_slice()
                            == [
                                LaneComponent::Buffer,
                                LaneComponent::Offset,
                                LaneComponent::Length,
                            ] =>
                    {
                        VirtualNicheKind::Slice
                    }
                    NichePayloadShape::Product(ProductNode::Product { .. }) => {
                        VirtualNicheKind::Product
                    }
                    _ => continue,
                };
                let Some(aliases) = self.collect_virtual_niche_aliases(x, needs_clone) else {
                    continue;
                };
                let x_ty = self.func.values[x].ty;
                let target_matches_return = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .is_some_and(|res| {
                        res.ty == x_ty
                            && match kind {
                                VirtualNicheKind::Slice => res.is_slice(),
                                VirtualNicheKind::Tagged => res.tagged().is_some(),
                                VirtualNicheKind::Product => res.recursive().is_some(),
                            }
                    });
                let use_ctx = VirtualNicheUseCtx {
                    aliases: &aliases,
                    payload,
                    needs_clone,
                    kind,
                    sentinels,
                    virtuals,
                };
                let mut ok = true;
                for b in &self.func.blocks {
                    for use_op in b.all_ops() {
                        let mut uses_alias = false;
                        use_op.kind.for_each_use(|u| {
                            if aliases.contains(&u) {
                                uses_alias = true;
                            }
                        });
                        if uses_alias && !self.virtual_niche_use_allowed(use_op, &use_ctx) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    match &b.term {
                        RTerm::Return(Some(v)) if aliases.contains(v) => {
                            if !target_matches_return {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            let mut term_uses_alias = false;
                            b.term.for_each_use(|u| {
                                if aliases.contains(&u) {
                                    term_uses_alias = true;
                                }
                            });
                            if term_uses_alias {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    out.insert(x);
                }
            }
        }
        out
    }

    fn deferred_sentinel_switch_site(
        &self,
        v: ValueId,
        vs: &VirtualSentinel,
        pred_counts: &[u32],
    ) -> Option<DeferredSentinelSwitchSite> {
        use crate::lower::plan::EdgeKey;
        use mires_jir_ssa::repr::RTerm;
        use mires_object::jir::semantic::{ConstTree, DropGlue};

        let (call_block_u32, call_idx_u32) = self.def_loc(v)?;
        let call_block = RBlockId(call_block_u32);
        let call_idx = call_idx_u32 as usize;
        let cb = &self.func.blocks[call_block];
        let (sw_block, scan_start, unwind_block) = if cb.is_invoke_op(call_idx) {
            let RTerm::Invoke { normal, unwind, .. } = &cb.term else {
                return None;
            };
            if normal.block == unwind.block
                || !normal.args.is_empty()
                || !self.func.blocks[normal.block].params.is_empty()
                || pred_counts.get(normal.block.0 as usize).copied() != Some(1)
                || self
                    .plan
                    .copies
                    .get(&EdgeKey::new(call_block, 0))
                    .is_some_and(|c| !c.is_empty())
            {
                return None;
            }
            (normal.block, 0usize, Some(unwind.block))
        } else if call_idx < cb.plain_ops.len() {
            (call_block, call_idx + 1, None)
        } else {
            return None;
        };

        let sb = &self.func.blocks[sw_block];
        let RTerm::Switch {
            scrut: d,
            scrut_ty,
            cases,
            default,
        } = &sb.term
        else {
            return None;
        };
        if !self.plan.tag_values.contains(d) {
            return None;
        }
        let (d_blk, d_idx) = self.def_loc(*d)?;
        if RBlockId(d_blk) != sw_block
            || (d_idx as usize) < scan_start
            || (d_idx as usize) >= sb.plain_ops.len()
        {
            return None;
        }
        if !matches!(sb.plain_ops[d_idx as usize].kind, OpKind::Discriminant(base) if base == v) {
            return None;
        }

        // Every op between the call and `Switch(d)` must be pure, non-throwing, non-clobbering,
        // and must not use `v` except for `d = Discriminant(v)` or a no-op drop.
        for (i, op) in sb.plain_ops.iter().enumerate().skip(scan_start) {
            let pure_safe = matches!(
                &op.kind,
                OpKind::Discriminant(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Str(_))
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            );
            if !pure_safe {
                return None;
            }
            let mut bad_v_use = false;
            op.kind.for_each_use(|u| {
                if u == v {
                    let ok_use = i == d_idx as usize
                        || matches!(
                            &op.kind,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if *r == v && path.is_empty()
                        );
                    if !ok_use {
                        bad_v_use = true;
                    }
                }
            });
            if bad_v_use {
                return None;
            }
        }

        // Verify `Switch(d)` separates `ok_variant` and `err_variant` onto distinct targets.
        let variants = value::enum_variants(self.table, vs.shape.ty);
        let ok_vd = variants.get(vs.shape.ok_variant as usize)?;
        let err_vd = variants.get(vs.shape.err_variant as usize)?;
        let (_, bits) = self.table.int_info(*scrut_ty)?;
        let mask_discr = |logical: i128| -> u128 {
            if bits == 0 {
                0
            } else if bits < 128 {
                (logical as u128) & ((1u128 << bits) - 1)
            } else {
                logical as u128
            }
        };
        let ok_raw = mask_discr(ok_vd.logical_discr);
        let err_raw = mask_discr(err_vd.logical_discr);
        let ok_target = cases
            .iter()
            .find(|c| c.value == ok_raw)
            .map_or(default.block, |c| c.target.block);
        let err_target = cases
            .iter()
            .find(|c| c.value == err_raw)
            .map_or(default.block, |c| c.target.block);
        if ok_target == err_target {
            return None;
        }
        Some(DeferredSentinelSwitchSite {
            call_block,
            sw_block,
            discr: *d,
            ok_target,
            unwind_block,
        })
    }

    fn audit_deferred_sentinel_uses(
        &self,
        v: ValueId,
        vs: &VirtualSentinel,
        site: &DeferredSentinelSwitchSite,
    ) -> Option<bool> {
        use mires_jir_ssa::repr::RTerm;
        use mires_object::jir::semantic::DropGlue;

        let mut err_used = false;
        let mut err_field_blocks = BTreeSet::new();
        for (bi, blk) in self.func.blocks.iter_enumerated() {
            for op in blk.all_ops() {
                let mut uses_d = false;
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == site.discr {
                        uses_d = true;
                    }
                    if u == v {
                        uses_v = true;
                    }
                });
                if uses_d {
                    return None;
                }
                if uses_v {
                    match &op.kind {
                        OpKind::Discriminant(base)
                            if *base == v
                                && op.result == Some(site.discr)
                                && bi == site.sw_block => {}
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == v && path.is_empty() => {}
                        OpKind::Field {
                            base,
                            variant,
                            field,
                        } if *base == v => {
                            let vi = variant.unwrap_or(0);
                            if vi == vs.shape.err_variant
                                && vs.shape.err_field.is_some_and(|(f, _)| f == *field)
                            {
                                err_used = true;
                                err_field_blocks.insert(bi);
                            }
                        }
                        _ => return None,
                    }
                }
            }
            // `v` must never appear in any terminator (no Phi flow, no direct Return/Throw).
            let mut bad_term = false;
            blk.term.for_each_use(|u| {
                if u == v {
                    bad_term = true;
                }
                if u == site.discr {
                    let is_the_switch = bi == site.sw_block
                        && matches!(&blk.term, RTerm::Switch { scrut, .. } if *scrut == site.discr)
                        && blk
                            .term
                            .edges()
                            .iter()
                            .all(|(_, args)| !args.contains(&site.discr));
                    if !is_the_switch {
                        bad_term = true;
                    }
                }
            });
            if bad_term {
                return None;
            }
        }

        // Prove no `Field(v, err_variant, err_field)` is reachable without taking the `Err` edge.
        if !err_field_blocks.is_empty() {
            if err_field_blocks.contains(&site.call_block)
                || err_field_blocks.contains(&site.sw_block)
            {
                return None;
            }
            let mut visited = BTreeSet::new();
            let mut stack = vec![site.ok_target];
            if let Some(ub) = site.unwind_block {
                stack.push(ub);
            }
            while let Some(cur) = stack.pop() {
                if cur == site.call_block || !visited.insert(cur) {
                    continue;
                }
                if err_field_blocks.contains(&cur) {
                    return None;
                }
                if let Some(b) = self.func.blocks.get(cur) {
                    b.term.for_each_target(|t| {
                        if t.block != site.call_block && !visited.contains(&t.block) {
                            stack.push(t.block);
                        }
                    });
                }
            }
        }
        Some(err_used)
    }

    /// Marks single-lane (`Zst`/`Single` `Ok`, non-ZST `Err`) `VirtualSentinel` call results whose
    /// `Err` capture can safely be deferred from the call site to the `Err` branch of the
    /// immediately following `Switch(Discriminant(v))`.
    fn mark_deferred_sentinel_captures(
        &self,
        sentinels: &mut BTreeMap<ValueId, VirtualSentinel>,
        call_values: &BTreeSet<ValueId>,
    ) {
        use crate::plan::abi_flat::SentinelOkPayload;

        if call_values.is_empty() {
            return;
        }
        let mut pred_counts = vec![0u32; self.func.blocks.len()];
        for b in &self.func.blocks {
            b.term.for_each_target(|t| {
                if let Some(c) = pred_counts.get_mut(t.block.0 as usize) {
                    *c = c.saturating_add(1);
                }
            });
        }

        for &v in call_values {
            let Some(vs) = sentinels.get(&v) else {
                continue;
            };
            if vs.shape.err_field.is_none()
                || matches!(vs.shape.ok_payload, SentinelOkPayload::Multi { .. })
                || !matches!(vs.rep, VirtualSentinelRep::Slot { .. })
            {
                continue;
            }
            let Some(site) = self.deferred_sentinel_switch_site(v, vs, &pred_counts) else {
                continue;
            };
            let Some(err_used) = self.audit_deferred_sentinel_uses(v, vs, &site) else {
                continue;
            };
            if let Some(VirtualSentinel {
                rep:
                    VirtualSentinelRep::Slot {
                        err_var,
                        deferred_err,
                        ..
                    },
                ..
            }) = sentinels.get_mut(&v)
            {
                *deferred_err = true;
                if !err_used {
                    *err_var = None;
                }
            }
        }
    }

    /// Identifies trivial `Return(phi)` sentinel blocks where every incoming edge carries a single
    /// `EdgeCopy` to `phi` and direct per-edge returns avoid merging through a ternary.
    fn compute_eliminated_sentinel_return_blocks(
        &self,
        target_shape: Option<&crate::plan::abi_flat::SentinelResultShape>,
        sentinels: &BTreeMap<ValueId, VirtualSentinel>,
    ) -> BTreeSet<RBlockId> {
        use crate::lower::plan::{CopyOperand, EdgeKey};
        use mires_jir_ssa::repr::RTerm;

        let mut eliminated = BTreeSet::new();
        let Some(target_shape) = target_shape else {
            return eliminated;
        };
        let resolve = |mut v: ValueId| -> Option<&VirtualSentinel> {
            for _ in 0..32 {
                match sentinels.get(&v) {
                    Some(VirtualSentinel {
                        rep: VirtualSentinelRep::InlineAlias(src),
                        ..
                    }) => v = *src,
                    other => return other,
                }
            }
            sentinels.get(&v)
        };
        let slot_needs_ternary = !target_shape.shares_err_slot()
            && (target_shape.err_field.is_some() || target_shape.ok_lanes() > 1);

        for (bid, blk) in self.func.blocks.iter_enumerated() {
            if bid == RBlockId(0) || !blk.plain_ops.is_empty() || blk.params.len() != 1 {
                continue;
            }
            let phi = blk.params[0];
            if !matches!(blk.term, RTerm::Return(Some(v)) if v == phi) {
                continue;
            }
            if !sentinels
                .get(&phi)
                .is_some_and(|vs| &vs.shape == target_shape)
            {
                continue;
            }
            let mut has_incoming = false;
            let mut all_copied = true;
            let mut has_construct = false;
            let mut ternary_slots = 0usize;
            'scan: for (from_id, from_blk) in self.func.blocks.iter_enumerated() {
                for (edge_idx, (to_blk, _)) in from_blk.term.edges().into_iter().enumerate() {
                    if to_blk != bid {
                        continue;
                    }
                    has_incoming = true;
                    let key = EdgeKey::new(from_id, edge_idx as u32);
                    let Some(copies) = self.plan.copies.get(&key) else {
                        all_copied = false;
                        break 'scan;
                    };
                    let [copy] = copies.as_slice() else {
                        all_copied = false;
                        break 'scan;
                    };
                    let (CopyOperand::Value(dst), CopyOperand::Value(src_v)) = (copy.dst, copy.src)
                    else {
                        all_copied = false;
                        break 'scan;
                    };
                    if dst != phi {
                        all_copied = false;
                        break 'scan;
                    }
                    let Some(src_vs) = resolve(src_v) else {
                        all_copied = false;
                        break 'scan;
                    };
                    if &src_vs.shape != target_shape {
                        all_copied = false;
                        break 'scan;
                    }
                    match &src_vs.rep {
                        VirtualSentinelRep::InlineConstruct => has_construct = true,
                        VirtualSentinelRep::Slot { .. } => {
                            if slot_needs_ternary {
                                ternary_slots += 1;
                            }
                        }
                        VirtualSentinelRep::InlineAlias(_) => {
                            all_copied = false;
                            break 'scan;
                        }
                    }
                }
            }
            if has_incoming
                && all_copied
                && (has_construct || !slot_needs_ternary)
                && ternary_slots <= 1
            {
                eliminated.insert(bid);
            }
        }
        eliminated
    }
}

/// Mutually exclusive payload shape classification for virtual niche-product uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VirtualNicheKind {
    Tagged,
    Slice,
    Product,
}

struct VirtualNicheUseCtx<'a> {
    aliases: &'a BTreeSet<ValueId>,
    payload: &'a crate::plan::abi_flat::NichePayloadShape,
    needs_clone: bool,
    kind: VirtualNicheKind,
    sentinels: &'a BTreeMap<ValueId, VirtualSentinel>,
    virtuals: &'a BTreeMap<ValueId, VirtualNicheProduct>,
}

struct DeferredSentinelSwitchSite {
    call_block: RBlockId,
    sw_block: RBlockId,
    discr: ValueId,
    ok_target: RBlockId,
    unwind_block: Option<RBlockId>,
}

struct JsCxBuildArgs<'a> {
    func: &'a Func,
    plan: &'a Plan,
    table: &'a TypeTable,
    interns: &'a Interns,
    opts: &'a Opts,
    summary: &'a ItemSummary,
    origins: Option<&'a OriginTable>,
    origin_object: Option<&'a mires_object::object::Object>,
    plans: &'a crate::lower::WholeProgramPlans<'a>,
    phase: crate::lower::LoweringPhase<'a>,
    call_retargets: &'a crate::lower::CallRetargets,
    str_repr: crate::lower::StrWireRepr,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
}

/// Compact bitset of per-function value/cell facts discovered in [`scan_func_value_flags`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ValueFlagSummary(u8);

impl ValueFlagSummary {
    const NON_BASELINE_CARRIER: u8 = 1 << 0;
    const U32_VALUE: u8 = 1 << 1;
    const I64_VALUES: u8 = 1 << 2;
    const I128_VALUES: u8 = 1 << 3;
    const I64_ANALYSIS_SEED: u8 = 1 << 4;
    const BOXED_CELL: u8 = 1 << 5;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

struct ValueFlagScan {
    value_flags: IndexVec<ValueId, u16>,
    summary: ValueFlagSummary,
}

fn scan_func_value_flags(
    func: &Func,
    table: &TypeTable,
    flat_plan: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> ValueFlagScan {
    let mut value_flags = IndexVec::from_elem(0u16, func.values.len());
    let mut summary = ValueFlagSummary::default();
    let classify_ty = |ty: TypeId, check_i64_seed: bool| -> (u16, bool, bool) {
        use mires_object::jir::types::{AdtKind, EnumTagLayout, IntWidth, TypeKind};
        let Some(desc) = table.get(ty) else {
            return (0, false, false);
        };
        let zst = desc.layout.is_zst();
        let mut flags = if zst { VF_ZST } else { 0 };
        let mut is_u32 = false;
        let mut i64_signed: Option<bool> = None;
        let mut i128_signed: Option<bool> = None;
        if let Some(int) = desc.js.int() {
            if !int.signed && int.width == IntWidth::W32 {
                is_u32 = true;
            } else if int.width == IntWidth::W64 {
                i64_signed = Some(int.signed);
            } else if int.width == IntWidth::W128 {
                i128_signed = Some(int.signed);
            }
        }
        let peeled_desc = if desc.js.peeled == ty {
            Some(desc)
        } else {
            table.get(desc.js.peeled)
        };
        if i64_signed.is_none() && i128_signed.is_none() {
            if let Some(pd) = peeled_desc {
                match pd.kind {
                    TypeKind::Integer {
                        signed,
                        width: IntWidth::W64,
                    } => {
                        i64_signed = Some(signed);
                    }
                    TypeKind::Integer {
                        signed,
                        width: IntWidth::W128,
                    } => {
                        i128_signed = Some(signed);
                    }
                    _ => {}
                }
            }
        }
        if let Some(signed) = i128_signed {
            flags |= VF_I128;
            if signed {
                flags |= VF_I128_SIGNED;
            }
        }
        let mut is_i64_seed = false;
        if let Some(signed) = i64_signed {
            flags |= VF_I64;
            if signed {
                flags |= VF_I64_SIGNED;
            }
            is_i64_seed = true;
        } else if check_i64_seed {
            if let Some(pd) = peeled_desc {
                match &pd.kind {
                    TypeKind::Array { element, .. } if i64_pair::is_i64(table, *element) => {
                        is_i64_seed = true;
                    }
                    TypeKind::Adt {
                        kind:
                            AdtKind::Enum {
                                tag_layout: EnumTagLayout::Niche(_),
                                ..
                            },
                        ..
                    } if !zst
                        && !desc.js.crosses_transparent_union
                        && i64_pair::null_niche_i64_info(table, ty).is_some() =>
                    {
                        is_i64_seed = true;
                    }
                    _ => {}
                }
            }
            if !is_i64_seed {
                if let Some(fp) = flat_plan {
                    if fp.contains(table, ty)
                        || value::pointee_of(table, ty)
                            .is_some_and(|pt| fp.contains(table, pt) || i64_pair::is_i64(table, pt))
                    {
                        is_i64_seed = true;
                    }
                }
            }
        }
        (flags, is_u32, is_i64_seed)
    };
    let mut last_ty: Option<(TypeId, u16, bool, bool)> = None;
    for (vi, v) in func.values.iter().enumerate() {
        if v.carrier != mires_jir_ssa::repr::Carrier::Baseline {
            summary.set(ValueFlagSummary::NON_BASELINE_CARRIER);
        }
        let ty = v.ty;
        let (flags, is_u32, is_i64_seed) = match last_ty {
            Some((prev_ty, pf, pu, ps)) if prev_ty == ty => (pf, pu, ps),
            _ => {
                let res = classify_ty(ty, !summary.has(ValueFlagSummary::I64_ANALYSIS_SEED));
                last_ty = Some((ty, res.0, res.1, res.2));
                res
            }
        };
        value_flags[ValueId(vi as u32)] = flags;
        if is_u32 {
            summary.set(ValueFlagSummary::U32_VALUE);
        }
        if (flags & VF_I128) != 0 {
            summary.set(ValueFlagSummary::I128_VALUES);
        }
        if (flags & VF_I64) != 0 {
            summary.set(ValueFlagSummary::I64_VALUES);
            summary.set(ValueFlagSummary::I64_ANALYSIS_SEED);
        } else if is_i64_seed {
            summary.set(ValueFlagSummary::I64_ANALYSIS_SEED);
        }
    }

    for c in &func.cells {
        if c.boxed {
            summary.set(ValueFlagSummary::BOXED_CELL);
        }
        if !summary.has(ValueFlagSummary::I64_ANALYSIS_SEED) {
            let (_, _, is_i64_seed) = match last_ty {
                Some((prev_ty, pf, pu, ps)) if prev_ty == c.ty => (pf, pu, ps),
                _ => {
                    let res = classify_ty(c.ty, true);
                    last_ty = Some((c.ty, res.0, res.1, res.2));
                    res
                }
            };
            if is_i64_seed {
                summary.set(ValueFlagSummary::I64_ANALYSIS_SEED);
            }
        }
    }

    ValueFlagScan {
        value_flags,
        summary,
    }
}

struct OpFeatureScanInputs<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    bstr_check: bool,
    check_map_keys: bool,
    initial_byte_view_seed: bool,
}

/// Compact bitset of per-op feature gates discovered in [`scan_func_op_features`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct OpFeatureFlags(u16);

impl OpFeatureFlags {
    const INVOKE: u16 = 1 << 0;
    const OVERFLOW_BINARY: u16 = 1 << 1;
    const PTR_TO_INT_CANDIDATE: u16 = 1 << 2;
    const COMPARE_BYTES: u16 = 1 << 3;
    const ANY_CALL: u16 = 1 << 4;
    const I64_BINARY: u16 = 1 << 5;
    const BSWAP: u16 = 1 << 6;
    const BYTE_VIEW_SEED: u16 = 1 << 7;
    const MAP_CALL: u16 = 1 << 8;

    #[inline]
    fn set(&mut self, bit: u16) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
}

struct FuncOpFeatures {
    defs: IndexVec<ValueId, Option<(u32, u32)>>,
    flags: OpFeatureFlags,
}

fn scan_func_op_features(
    inputs: OpFeatureScanInputs<'_>,
    value_flags: &mut IndexVec<ValueId, u16>,
) -> FuncOpFeatures {
    let mut defs = IndexVec::from_elem(None, inputs.func.values.len());
    let mut flags = OpFeatureFlags::default();
    if inputs.initial_byte_view_seed {
        flags.set(OpFeatureFlags::BYTE_VIEW_SEED);
    }
    for (b, block) in inputs.func.blocks.iter().enumerate() {
        if matches!(block.term, mires_jir_ssa::repr::RTerm::Invoke { .. }) {
            flags.set(OpFeatureFlags::INVOKE);
        }
        for (i, op) in block.all_ops().enumerate() {
            if let Some(result) = op.result {
                if result.0 as usize >= defs.len() {
                    defs.resize(result.0 as usize + 1, None);
                }
                defs[result] = Some((b as u32, i as u32));
                if matches!(
                    op.kind,
                    OpKind::BorrowView { .. } | OpKind::RawView { .. } | OpKind::SliceView { .. }
                ) {
                    if let Some(slot) = value_flags.get_mut(result) {
                        *slot &= !(VF_I64 | VF_I64_SIGNED | VF_I128 | VF_I128_SIGNED);
                    }
                }
            }
            match &op.kind {
                OpKind::Const(
                    mires_object::jir::semantic::ConstTree::SliceAddress { length: 0, .. }
                    | mires_object::jir::semantic::ConstTree::Reference(_),
                ) if inputs.bstr_check
                    && !flags.has(OpFeatureFlags::BYTE_VIEW_SEED)
                    && op.result.is_some() =>
                {
                    flags.set(OpFeatureFlags::BYTE_VIEW_SEED);
                }
                OpKind::Binary { op: bin, ty, .. } => {
                    if op.result.is_some()
                        && matches!(
                            bin,
                            mires_object::jir::semantic::BinaryOp::AddWithOverflow
                                | mires_object::jir::semantic::BinaryOp::SubWithOverflow
                                | mires_object::jir::semantic::BinaryOp::MulWithOverflow
                        )
                    {
                        flags.set(OpFeatureFlags::OVERFLOW_BINARY);
                    }
                    if !flags.has(OpFeatureFlags::I64_BINARY)
                        && op.result.is_some()
                        && i64_pair::is_i64(inputs.table, *ty)
                    {
                        flags.set(OpFeatureFlags::I64_BINARY);
                    }
                }
                OpKind::Cast { kind, .. } if op.result.is_some() => {
                    use mires_object::jir::semantic::CastKind;
                    if matches!(
                        kind,
                        CastKind::PointerExposeProvenance | CastKind::Transmute
                    ) {
                        flags.set(OpFeatureFlags::PTR_TO_INT_CANDIDATE);
                    }
                    if inputs.bstr_check
                        && !flags.has(OpFeatureFlags::BYTE_VIEW_SEED)
                        && matches!(
                            kind,
                            CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion
                        )
                    {
                        flags.set(OpFeatureFlags::BYTE_VIEW_SEED);
                    }
                }
                OpKind::RawView {
                    root: mires_jir_ssa::repr::Root::Value(_),
                    path,
                    mutable: false,
                } if inputs.bstr_check
                    && !flags.has(OpFeatureFlags::BYTE_VIEW_SEED)
                    && op.result.is_some()
                    && path.as_slice() == [mires_jir_ssa::repr::Proj::Deref] =>
                {
                    flags.set(OpFeatureFlags::BYTE_VIEW_SEED);
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => {
                    if !flags.has(OpFeatureFlags::BSWAP)
                        && inputs.interns.str(*name) == Some("bswap")
                    {
                        flags.set(OpFeatureFlags::BSWAP);
                    }
                    if !flags.has(OpFeatureFlags::COMPARE_BYTES)
                        && args.len() == 3
                        && op.result.is_some()
                        && inputs.interns.str(*name) == Some("compare_bytes")
                    {
                        flags.set(OpFeatureFlags::COMPARE_BYTES);
                    }
                    if op.result.is_some() && args.len() == 1 {
                        flags.set(OpFeatureFlags::PTR_TO_INT_CANDIDATE);
                        if inputs.bstr_check
                            && !flags.has(OpFeatureFlags::BYTE_VIEW_SEED)
                            && types.len() == 2
                        {
                            flags.set(OpFeatureFlags::BYTE_VIEW_SEED);
                        }
                    }
                }
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    flags.set(OpFeatureFlags::ANY_CALL);
                    if inputs.check_map_keys
                        && !flags.has(OpFeatureFlags::MAP_CALL)
                        && map_key_call_idx(callee, semantic, inputs.interns).is_some()
                    {
                        flags.set(OpFeatureFlags::MAP_CALL);
                    }
                }
                _ => {}
            }
        }
    }
    FuncOpFeatures { defs, flags }
}

fn build_ident_ptr_world(
    func: &Func,
    plan: &Plan,
    fn_ptr_world: Option<&crate::analysis::ptr_world::FnPtrWorld>,
) -> (
    BTreeMap<String, crate::analysis::ptr_world::ComponentSummary>,
    BTreeSet<String>,
) {
    let mut ident_ptr_world: BTreeMap<String, crate::analysis::ptr_world::ComponentSummary> =
        BTreeMap::new();
    let mut boxed_cell_ident_names: BTreeSet<String> = BTreeSet::new();
    if let Some(fpw) = fn_ptr_world {
        for (&v, name) in &plan.names {
            let s = fpw.summary_of(v);
            ident_ptr_world
                .entry(name.clone())
                .and_modify(|prev| *prev = prev.join(s))
                .or_insert(s);
        }
        for (&c, name) in &plan.cell_names {
            let s = fpw.cell_summary_of(c);
            ident_ptr_world
                .entry(name.clone())
                .and_modify(|prev| *prev = prev.join(s))
                .or_insert(s);
            if func.cells.get(c).is_some_and(|def| def.boxed) {
                boxed_cell_ident_names.insert(name.clone());
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                if let (
                    Some(res),
                    OpKind::BorrowView {
                        root: mires_jir_ssa::repr::Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: mires_jir_ssa::repr::Root::Cell(c),
                        ..
                    },
                ) = (op.result, &op.kind)
                {
                    if let Some(name) = plan.cell_names.get(c) {
                        let s = fpw.summary_of(res);
                        ident_ptr_world
                            .entry(name.clone())
                            .and_modify(|prev| *prev = prev.join(s))
                            .or_insert(s);
                    }
                }
            }
        }
    }
    (ident_ptr_world, boxed_cell_ident_names)
}

fn build_loc_files(
    emit_locs: bool,
    origins: Option<&OriginTable>,
    interns: &Interns,
) -> BTreeMap<StrId, Arc<str>> {
    let mut loc_files: BTreeMap<StrId, Arc<str>> = BTreeMap::new();
    if emit_locs {
        if let Some(origins) = origins {
            let mut cache_fact = |source: SourceFactId| {
                let Some(fact) = interns.source_fact(source) else {
                    return;
                };
                loc_files.entry(fact.file).or_insert_with(|| {
                    interns
                        .str(fact.file)
                        .map_or_else(|| Arc::from(""), Arc::from)
                });
            };
            if let Some(root) = origins.root {
                cache_fact(root);
            }
            for origin in &origins.origins {
                if let Some(source) = origin.source {
                    cache_fact(source);
                }
            }
        }
    }
    loc_files
}

fn build_dense_names<I: mires_object::index_vec::Idx + Ord>(
    map: &BTreeMap<I, String>,
    min_len: usize,
) -> IndexVec<I, Option<&str>> {
    if let Some((last, _)) = map.last_key_value() {
        let mut names = IndexVec::from_elem(None, (last.index() + 1).max(min_len));
        for (&id, name) in map {
            names[id] = Some(name.as_str());
        }
        names
    } else {
        IndexVec::new()
    }
}

struct PtrAndByteAnalyses {
    byte_string_views: IndexVec<ValueId, Option<ByteView>>,
    lazy_byte_views: BTreeMap<ValueId, LazyByteViewMat>,
    ptr_to_int: ptr::PtrToIntAnalysis,
    scalar_compare_eq: ptr::ScalarCompareEqAnalysis,
    unboxed_map_key_cells: IndexVec<CellId, bool>,
    unboxed_map_key_views: IndexVec<ValueId, Option<CellId>>,
}

fn build_ptr_and_byte_analyses(
    args: &JsCxBuildArgs<'_>,
    op_features: &FuncOpFeatures,
    carried_pairs: &BTreeMap<ValueId, rvalue::CarriedPair>,
) -> PtrAndByteAnalyses {
    let abi_plan = args.phase.abi().map(crate::lower::ActiveAbi::plan);
    let target_abi = args.phase.abi().and_then(crate::lower::ActiveAbi::target);
    let byte_view_analysis::ByteViewAnalysis {
        views: byte_string_views_map,
        lazy_mats: lazy_byte_views,
    } = if op_features.flags.has(OpFeatureFlags::BYTE_VIEW_SEED) {
        compute_byte_string_views(args, target_abi, abi_plan)
    } else {
        byte_view_analysis::ByteViewAnalysis::default()
    };
    let ptr_to_int = if op_features.flags.has(OpFeatureFlags::PTR_TO_INT_CANDIDATE) {
        ptr::analyze_ptr_to_int(&ptr::PtrToIntInputs {
            func: args.func,
            plan: args.plan,
            table: args.table,
            interns: args.interns,
            defs: &op_features.defs,
            byte_views: &byte_string_views_map,
            carried_pairs,
            byte_views_plan: args.plans.byte_views,
        })
    } else {
        ptr::PtrToIntAnalysis::default()
    };
    let byte_string_views = if let Some((&last, _)) = byte_string_views_map.last_key_value() {
        let mut dense =
            IndexVec::from_elem(None, (last.0 as usize + 1).max(args.func.values.len()));
        for (v, bv) in byte_string_views_map {
            dense[v] = Some(bv);
        }
        dense
    } else {
        IndexVec::new()
    };
    let scalar_compare_eq = if op_features.flags.has(OpFeatureFlags::COMPARE_BYTES) {
        ptr::analyze_scalar_compare_eq(&ptr::ScalarCompareEqInputs {
            func: args.func,
            plan: args.plan,
            table: args.table,
            interns: args.interns,
            opts: args.opts,
            heap: args.plans.heap,
            byte_views_plan: args.plans.byte_views,
            defs: &op_features.defs,
            byte_string_views: &byte_string_views,
        })
    } else {
        ptr::ScalarCompareEqAnalysis::default()
    };
    let (unboxed_map_key_cells, unboxed_map_key_views) =
        if op_features.flags.has(OpFeatureFlags::MAP_CALL) {
            compute_unboxed_map_keys(args.func, args.plan, args.table, args.interns)
        } else {
            (IndexVec::new(), IndexVec::new())
        };
    PtrAndByteAnalyses {
        byte_string_views,
        lazy_byte_views,
        ptr_to_int,
        scalar_compare_eq,
        unboxed_map_key_cells,
        unboxed_map_key_views,
    }
}

fn compute_local_u32_reprs(
    args: &JsCxBuildArgs<'_>,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, rvalue::CarriedPair>,
    i128_analysis: &i128_limbs::I128FuncAnalysis,
    i64_analysis: &i64_pair::I64FuncAnalysis,
    value_flags: &mut IndexVec<ValueId, u16>,
) -> rvalue::LocalU32TypedArrays {
    let range_smi_i31 = if args.opts.is_optimized() {
        crate::opt::range::nonneg_i31_u32_values(
            args.func,
            args.table,
            args.interns,
            args.plans.bounds_facts,
        )
    } else {
        BTreeSet::new()
    };
    let i64_pair_values: IndexVec<ValueId, bool> = value_flags
        .iter()
        .map(|&f| (f & (VF_I64 | VF_BIGINT_NATIVE)) == VF_I64)
        .collect();
    let u32_analysis = rvalue::compute_u32_reprs(&rvalue::U32ReprInputs {
        func: args.func,
        table: args.table,
        interns: args.interns,
        defs,
        carried_pairs,
        smi_u32_fields: args.plans.heap.smi_u32_fields(),
        range_smi_i31: &range_smi_i31,
        i64_pair_values: &i64_pair_values,
        i128_limb_values: &i128_analysis.limb_values,
        fused_be_bytes: &i64_analysis.fused_be_bytes,
        native_vec_enabled: args.plans.heap.native_vec_enabled(),
        smi_arr_vec_types: Some(args.plans.heap.smi_arr_vec_types()),
        optimized: args.opts.is_optimized(),
    });
    for (v, &repr) in u32_analysis.reprs.iter_enumerated() {
        if repr != word32::U32Repr::Uint32 {
            set_value_flag(value_flags, v, repr.to_flag_bits());
        }
    }
    u32_analysis.local_ta
}

/// Initializer for an empty boxed scalar cell (`let c = ...;`).
///
/// V8 allocates `[]` as `PACKED_SMI_ELEMENTS`; the cold `c[0] = float` elements transition into
/// `FixedDoubleArray` canonicalizes `-NaN` and NaN payloads to positive quiet NaN. Initializing
/// float cells as `[undefined]` starts in `PACKED_ELEMENTS` (tagged `HeapNumber`s), preserving all
/// IEEE-754 bits verbatim while keeping non-float cells on fast `PACKED_SMI_ELEMENTS`.
pub(super) fn boxed_cell_empty_init(table: &TypeTable, ty: TypeId) -> Expr {
    if value::float_bits(table, ty).is_some() {
        jsast::array(vec![jsast::undefined()])
    } else {
        jsast::array(Vec::new())
    }
}

impl<'a> JsCx<'a> {
    /// Resolves an interned string or fails cleanly with a [`Decline`].
    #[track_caller]
    pub(super) fn interned_str(&self, id: StrId, op: OpClass, role: &str) -> Res<&'a str> {
        require_interned_str(self.interns, id, op, role)
    }

    /// Resolves a [`mires_object::jir::types::FieldKey`] via the intern table, failing loudly with
    /// [`Decline`] if a named key's [`StrId`] is missing.
    #[track_caller]
    pub(super) fn field_key(
        &self,
        key: mires_object::jir::types::FieldKey,
        op: OpClass,
    ) -> Res<ResolvedFieldKey<'a>> {
        match key {
            mires_object::jir::types::FieldKey::Name(id) => Ok(ResolvedFieldKey::Name(
                self.interned_str(id, op, "field name")?,
            )),
            mires_object::jir::types::FieldKey::Index(i) => Ok(ResolvedFieldKey::Index(i)),
            mires_object::jir::types::FieldKey::Transparent => Ok(ResolvedFieldKey::Transparent),
        }
    }

    /// Constructs a final-emission lowering context bound to a verified post-ABI function.
    pub(crate) fn for_final(
        func: &'a VerifiedFunc<AbiRewritten>,
        plan: &'a Plan,
        input: &crate::lower::LowerInput<'a>,
        phase: crate::lower::FinalPhase<'a>,
    ) -> Self {
        let phase = phase.for_target(input.name, func.item).into_phase();
        Self::build_from_input(func.as_func(), plan, input, phase)
    }

    /// Constructs a non-final probe lowering context generic over any verified stage.
    pub(crate) fn for_probe<S: FuncStage>(
        func: &'a VerifiedFunc<S>,
        plan: &'a Plan,
        input: &crate::lower::LowerInput<'a>,
    ) -> Self {
        Self::build_from_input(
            func.as_func(),
            plan,
            input,
            crate::lower::LoweringPhase::SizeProbe,
        )
    }

    /// Constructs a lowering context for a `static` initializer sharing `&input.plans`.
    pub(crate) fn for_static(
        func: &'a Func,
        plan: &'a Plan,
        input: &crate::lower::LowerInput<'a>,
        phase: crate::lower::LoweringPhase<'a>,
    ) -> Self {
        Self::build_from_input(func, plan, input, phase.without_bigints())
    }

    #[cfg(test)]
    pub(super) fn for_raw_test(
        func: &'a Func,
        plan: &'a Plan,
        input: &crate::lower::LowerInput<'a>,
        phase: crate::lower::LoweringPhase<'a>,
    ) -> Self {
        let phase = phase.for_target(input.name, func.item);
        Self::build_from_input(func, plan, input, phase)
    }

    fn build_from_input(
        func: &'a Func,
        plan: &'a Plan,
        input: &crate::lower::LowerInput<'a>,
        phase: crate::lower::LoweringPhase<'a>,
    ) -> Self {
        Self::build(JsCxBuildArgs {
            func,
            plan,
            table: input.table,
            interns: input.interns,
            opts: input.opts,
            summary: input.summary,
            origins: input.origins,
            origin_object: input.origin_object,
            plans: input.plans,
            phase,
            call_retargets: input.call_retargets,
            str_repr: input.str_repr,
            ascii: input.ascii,
        })
    }

    fn build(args: JsCxBuildArgs<'a>) -> Self {
        let emit_locs = args.opts.source_map() && args.phase.is_final();

        // Single pass over `func.values` with single `table.get(ty)` per unique type (plus 1-entry
        // consecutive-type cache) to populate `value_flags` and collect cheap per-function gates.
        let flat_plan = args.plans.flat_i64_array.filter(|fp| !fp.is_empty());
        let ValueFlagScan {
            mut value_flags,
            summary: val_summary,
        } = scan_func_value_flags(args.func, args.table, flat_plan);

        // Fused `defs` + per-op feature pass over `func.blocks`.
        let abi_plan = args.phase.abi().map(crate::lower::ActiveAbi::plan);
        let target_abi = args.phase.abi().and_then(crate::lower::ActiveAbi::target);
        let bstr_check = args.str_repr.is_bytes()
            && crate::opt::pass_config::PassConfig::from_opts(args.opts).bstr_opt();
        let check_map_keys =
            args.opts.is_optimized() && val_summary.has(ValueFlagSummary::BOXED_CELL);
        let initial_byte_view_seed =
            bstr_check && target_abi.is_some_and(|sig| !sig.byte_str_jir_positions().is_empty());
        let op_features = scan_func_op_features(
            OpFeatureScanInputs {
                func: args.func,
                table: args.table,
                interns: args.interns,
                bstr_check,
                check_map_keys,
                initial_byte_view_seed,
            },
            &mut value_flags,
        );

        let carried_pairs = if op_features.flags.has(OpFeatureFlags::OVERFLOW_BINARY) {
            rvalue::carried_overflow_pairs(args.func, args.table)
        } else {
            BTreeMap::new()
        };
        let effective_heap = args.plans.heap;
        let nested_clone = args.plans.nested_clone();
        let PtrAndByteAnalyses {
            byte_string_views,
            lazy_byte_views,
            ptr_to_int,
            scalar_compare_eq,
            unboxed_map_key_cells,
            unboxed_map_key_views,
        } = build_ptr_and_byte_analyses(&args, &op_features, &carried_pairs);
        let FuncOpFeatures {
            defs,
            flags: op_flags,
        } = op_features;
        // Run `i128_limbs` analysis BEFORE `i64_pair` analysis so `64 <-> 128` casts with a
        // limb-lowered 128-bit partner keep the 64-bit side in `i64_pair` instead of `bigint_native`.
        let i128_analysis = if val_summary.has(ValueFlagSummary::I128_VALUES)
            && i128_limbs::i128_limbs_enabled(args.opts)
        {
            i128_limbs::analyze_i128_function(
                args.func,
                args.table,
                args.interns,
                &defs,
                &carried_pairs,
            )
        } else {
            i128_limbs::I128FuncAnalysis::default()
        };
        let has_i128_limbs = i128_analysis.has_any_limbs;
        for (v, &bit) in i128_analysis.limb_values.iter_enumerated() {
            if bit {
                set_value_flag(&mut value_flags, v, VF_I128_LIMBS);
            }
        }
        let i64_analysis = if !carried_pairs.is_empty()
            || val_summary.has(ValueFlagSummary::I64_ANALYSIS_SEED)
            || op_flags.has(OpFeatureFlags::BSWAP)
        {
            i64_pair::analyze_i64_function_with_flat(
                &i64_pair::I64AnalysisInputs {
                    func: args.func,
                    plan: args.plan,
                    table: args.table,
                    interns: args.interns,
                    defs: &defs,
                    carried_pairs: &carried_pairs,
                    abi: abi_plan,
                    target_abi,
                    i128_limb_values: has_i128_limbs.then_some(&i128_analysis.limb_values),
                    split_i64_fields: effective_heap.split_i64_fields(),
                },
                args.plans.flat_i64_array,
            )
        } else {
            i64_pair::I64FuncAnalysis::default()
        };
        for (v, &bit) in i64_analysis.bigint_native.iter_enumerated() {
            if bit {
                set_value_flag(&mut value_flags, v, VF_BIGINT_NATIVE);
            }
        }
        let local_u32_ta = if val_summary.has(ValueFlagSummary::U32_VALUE) {
            compute_local_u32_reprs(
                &args,
                &defs,
                &carried_pairs,
                &i128_analysis,
                &i64_analysis,
                &mut value_flags,
            )
        } else {
            rvalue::LocalU32TypedArrays::default()
        };
        let JsCxBuildArgs {
            func,
            plan,
            table,
            interns,
            opts,
            summary,
            origins,
            origin_object,
            plans,
            phase,
            call_retargets,
            str_repr,
            ascii,
        } = args;
        for &v in &plan.inline {
            set_value_flag(&mut value_flags, v, VF_INLINE);
        }
        let soa_boxed_cells = plans
            .soa
            .filter(|s| !s.is_empty())
            .map(|soa_plan| compute_soa_boxed(func, table, &mut value_flags, soa_plan))
            .unwrap_or_default();
        let value_names = build_dense_names(&plan.names, func.values.len());
        let cell_names = build_dense_names(&plan.cell_names, func.cells.len());
        let has_i64_values = val_summary.has(ValueFlagSummary::I64_VALUES);
        let has_i64_ops = has_i64_values
            || op_flags.has(OpFeatureFlags::I64_BINARY)
            || !i64_analysis.null_niche_i64.values.is_empty()
            || !i64_analysis.fused_be_bytes.is_empty()
            || !i64_analysis.pair_arrays.is_empty();
        let has_ptr_to_int_ops = !ptr_to_int.skipped_aliases.is_empty()
            || !ptr_to_int.roots.is_empty()
            || !ptr_to_int.addr_diffs.is_empty()
            || !ptr_to_int.addr_zero_eqs.is_empty();
        let utf16_chains = if effective_heap.utf16_str_enabled() {
            crate::analysis::utf16_str::analyze_func_utf16_chains_with_native_string(
                func,
                table,
                interns,
                effective_heap.native_string_enabled() && !str_repr.is_fat(),
            )
        } else {
            crate::analysis::utf16_str::Utf16FuncChains::default()
        };
        let mut env_flags = LowerEnvFlags::default();
        env_flags.set_if(
            LowerEnvFlags::NON_BASELINE_CARRIER,
            val_summary.has(ValueFlagSummary::NON_BASELINE_CARRIER),
        );
        env_flags.set_if(LowerEnvFlags::INVOKE, op_flags.has(OpFeatureFlags::INVOKE));
        env_flags.set_if(
            LowerEnvFlags::ANY_CALL,
            op_flags.has(OpFeatureFlags::ANY_CALL),
        );
        env_flags.set_if(LowerEnvFlags::I64_VALUES, has_i64_values);
        env_flags.set_if(LowerEnvFlags::I64_OPS, has_i64_ops);
        env_flags.set_if(LowerEnvFlags::I128_LIMBS, has_i128_limbs);
        env_flags.set_if(LowerEnvFlags::PTR_TO_INT_OPS, has_ptr_to_int_ops);
        env_flags.set_if(
            LowerEnvFlags::SCALAR_COMPARE_EQ_SKIPPED,
            !scalar_compare_eq.skipped_ops.is_empty(),
        );
        let scalar_entries =
            map_entry::ScalarEntryPlan::analyze(func, table, interns, plans.repr.map_inline_ops);
        let fn_ptr_world = plans.ptr_world().and_then(|pw| {
            let item_id = summary.key.item?;
            Some(pw.resolve_func(item_id, func, interns, plans.items, effective_heap))
        });
        let (ident_ptr_world, boxed_cell_ident_names) =
            build_ident_ptr_world(func, plan, fn_ptr_world.as_ref());
        let loc_files = build_loc_files(emit_locs, origins, interns);
        JsCx {
            env: LowerEnv {
                func,
                plan,
                table,
                interns,
                opts,
                summary,
                origins,
                origin_object,
                lazy_origins: std::cell::OnceCell::new(),
                plans,
                phase,
                call_retargets,
                nested_clone,
                ascii,
                str_repr,
                loc_files,
                defs,
                carried_pairs,
                value_flags,
                local_u32_ta,
                value_names,
                cell_names,
                ptr_to_int,
                scalar_compare_eq,
                byte_string_views,
                lazy_byte_views,
                unboxed_map_key_cells,
                unboxed_map_key_views,
                i64_analysis,
                i128_analysis,
                env_flags,
                utf16_chains,
                soa_boxed_cells,
                scalar_entries,
                fn_ptr_world,
                ident_ptr_world,
                boxed_cell_ident_names,
                unique_ssa_idents: std::cell::OnceCell::new(),
            },
            state: EmitState::default(),
        }
    }

    #[cfg(test)]
    pub fn new(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        origins: Option<&'a OriginTable>,
    ) -> Self {
        Self::for_test(
            func,
            plan,
            table,
            interns,
            opts,
            summary,
            TestLowerConfig {
                origins,
                ..TestLowerConfig::default()
            },
        )
    }

    /// Constructs a test lowering context against a finalized `&WholeProgramPlans` and phase.
    #[cfg(test)]
    pub fn for_test(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        config: TestLowerConfig<'a>,
    ) -> Self {
        Self::build(JsCxBuildArgs {
            func,
            plan,
            table,
            interns,
            opts,
            summary,
            origins: config.origins,
            origin_object: config.origin_object,
            plans: config.plans,
            phase: config.phase,
            call_retargets: config.call_retargets,
            str_repr: config.str_repr,
            ascii: config.ascii,
        })
    }

    pub fn smi_i32_store(expr: Expr) -> Expr {
        if let Expr::Num(n) = expr {
            if n.is_finite() && n.fract() == 0.0 && n >= 0.0 && n <= f64::from(u32::MAX) {
                return jsast::num(f64::from((n as u32) as i32));
            }
        }
        value::simplify_i32_wrap(expr)
    }

    /// Whether `value` is a single-use `Cast(&T -> *const T)` whose sole use is as `src` of a
    /// constant-1 `copy`/`copy_nonoverlapping`, eligible to bypass `__rt.box` under Tier A without
    /// non-RC raw allocations.
    pub(super) fn is_direct_ref_copy_cast(&mut self, value: ValueId) -> bool {
        let heap = self.env.heap();
        if !heap.is_unregistered_typed_heap() || !self.env.plans.byte_views.proxy_free() {
            return false;
        }
        let env = &self.env;
        self.state
            .direct_ref_copy_casts
            .get_or_insert_with(|| {
                crate::analysis::heap::direct_ref_copy_one_casts_with_plans(
                    env.func,
                    env.table,
                    env.interns,
                    env.plans.pod_flat,
                    env.plans.soa,
                )
            })
            .contains(&value)
    }

    /// True when `value` is a single-use `Cast` or `RawView` whose sole consumer is a direct
    /// bare-aggregate `typed_swap_nonoverlapping` intrinsic, so it can bypass `__rt.box`.
    pub(super) fn is_direct_swap_bare_arg(&mut self, value: ValueId) -> bool {
        if !self.env.opts.is_optimized() {
            return false;
        }
        if self.state.direct_swap_bare_args.is_none() {
            let set = intrinsics::direct_swap_bare_args(self);
            self.state.direct_swap_bare_args = Some(set);
        }
        self.state
            .direct_swap_bare_args
            .as_ref()
            .is_some_and(|set| set.contains(&value))
    }

    /// Gives a semantic value a physical JavaScript expression. Slice-lane parameters use this
    /// to remain one JIR value while their declaration carries three scalar lanes.
    pub(super) fn bind_expr(&mut self, value: ValueId, expression: Expr) {
        self.state.insert_expr(value, expression);
    }

    /// Gives a proven field-only tagged value its virtual canonical description.
    pub(super) fn bind_tagged_expr(&mut self, value: ValueId, expression: Expr) {
        self.state.insert_expr(value, expression.clone());
        self.state
            .insert_special_value(value, SpecialValueRepr::TaggedExpr(expression));
    }

    /// Binds a 64-bit integer SSA value to its normalized signed-`Int32` `(lo, hi)` pair.
    pub(super) fn bind_pair(&mut self, value: ValueId, pair: i64_pair::I64PairExpr) {
        self.state
            .insert_special_value(value, SpecialValueRepr::I64Pair(pair));
    }

    /// Binds a 128-bit integer SSA value to its normalized signed-`Int32` `[l0, l1, l2, l3]` limbs.
    pub(super) fn bind_limbs(&mut self, value: ValueId, limbs: i128_limbs::I128LimbsExpr) {
        self.state
            .insert_special_value(value, SpecialValueRepr::I128Limbs(Box::new(limbs)));
    }

    /// Records the exact JavaScript formal parameter names in the emitted signature.
    pub(super) fn set_formal_param_names(&mut self, names: HashSet<String>) {
        self.state.formal_param_names = names;
    }

    /// Computes typed SSA placement for boxed-cell (`let c = [];`) initializations: drops dead
    /// prelude `= []` initializers, sinks non-entry boxed cells into their deepest non-cycle
    /// dominator block (including cold diverging panic blocks inside loops, which have no path
    /// back into any cycle), and folds dominating first plain `CellStore`s directly to `c = [v];`.
    pub(super) fn init_boxed_cell_inits(&mut self, formal_param_names: &HashSet<String>) {
        if !self.opts.is_optimized() || self.func.cells.is_empty() {
            return;
        }
        let mut eligible: Vec<CellId> = Vec::new();
        for (cell, name) in &self.plan.cell_names {
            if !self.cell_boxed(*cell)
                || self.is_soa_boxed_cell(*cell)
                || self
                    .pair_arrays()
                    .get(i64_pair::PairArrayRoot::Cell(*cell))
                    .is_some()
                || formal_param_names.contains(name)
            {
                continue;
            }
            eligible.push(*cell);
        }
        if eligible.is_empty() {
            return;
        }

        let n_cells = self.func.cells.len();
        let mut is_eligible = vec![false; n_cells];
        for &c in &eligible {
            is_eligible[c.0 as usize] = true;
        }
        let mut has_raw_view = vec![false; n_cells];
        let mut used_in_entry = vec![false; n_cells];
        let mut use_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); n_cells];
        let mut first_use_in_block: BTreeMap<(RBlockId, CellId), (u32, bool)> = BTreeMap::new();

        for (bb, block) in self.func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                let (cell, is_raw, can_fold_store) = match &op.kind {
                    OpKind::CellLoad(c) => (*c, false, false),
                    OpKind::CellStore { cell, v } => {
                        let foldable = !block.is_invoke_op(oi)
                            && !self.plan.param_cells.get(cell).is_some_and(|p| p == v)
                            && !self.is_dead_encode_utf8_scratch_cell(*cell)
                            && self
                                .func
                                .cells
                                .get(*cell)
                                .is_none_or(|d| value::float_bits(self.table, d.ty).is_none());
                        (*cell, false, foldable)
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    } => (*c, false, false),
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => (*c, true, false),
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if !matches!(glue, mires_object::jir::semantic::DropGlue::None) => {
                        (*c, false, false)
                    }
                    OpKind::CellAlloc(c) if self.plan.fresh_allocs.contains(&(bb, oi as u32)) => {
                        (*c, false, false)
                    }
                    _ => continue,
                };
                let ci = cell.0 as usize;
                if ci >= n_cells || !is_eligible[ci] {
                    continue;
                }
                if is_raw {
                    has_raw_view[ci] = true;
                }
                if bb == RBlockId(0) {
                    used_in_entry[ci] = true;
                }
                let blocks = &mut use_blocks[ci];
                if blocks.last().copied() != Some(bb) {
                    blocks.push(bb);
                }
                first_use_in_block
                    .entry((bb, cell))
                    .or_insert((oi as u32, can_fold_store));
            }
        }

        // Fast skip: if every boxed cell is used in `ENTRY`, none can be sunk or dropped, so skip
        // building `Cfg` and SCC cycles.
        if eligible.iter().all(|&c| used_in_entry[c.0 as usize]) {
            return;
        }

        let cfg = crate::opt::cfg::Cfg::of(self.func);
        let in_cycle = cfg.looping_blocks();
        let mut inits = BoxedCellInits::default();

        for cell in eligible {
            let ci = cell.0 as usize;
            if used_in_entry[ci] {
                continue;
            }
            let mut lca: Option<RBlockId> = None;
            for &bb in &use_blocks[ci] {
                if cfg.doms.order.get(bb).copied().flatten().is_none() {
                    continue;
                }
                lca = Some(match lca {
                    None => bb,
                    Some(prev) => cfg.dom_lca(prev, bb).unwrap_or(RBlockId(0)),
                });
            }
            let Some(mut target_bb) = lca else {
                // Reachably unused boxed cell: omit prelude `= []`.
                if !has_raw_view[ci] {
                    inits.prelude_elided.insert(cell);
                }
                continue;
            };
            while target_bb != RBlockId(0) && in_cycle[target_bb.0 as usize] {
                target_bb = cfg.doms.idom[target_bb].unwrap_or(RBlockId(0));
            }
            if target_bb == RBlockId(0) {
                continue;
            }
            let first_use = first_use_in_block.get(&(target_bb, cell)).copied();
            // Cells with a `RawView` (such as `MaybeUninit<CopyStruct>` buffers consumed by
            // `pod_init_slot`) stay in the prelude unless their dominating first use is a plain
            // `CellStore` (e.g. `mem::swap` on an initialized local), which never uses
            // `pod_init_slot` and safely folds directly to `c = [v];`.
            if has_raw_view[ci] && !matches!(first_use, Some((_, true))) {
                continue;
            }
            inits.prelude_elided.insert(cell);
            match first_use {
                Some((store_op, true)) => {
                    inits.fold_store.insert((target_bb, store_op), cell);
                }
                Some((before_op, false)) => {
                    inits
                        .before_op
                        .entry((target_bb, before_op))
                        .or_default()
                        .push(cell);
                }
                None => {
                    inits
                        .at_block_start
                        .entry(target_bb)
                        .or_default()
                        .push(cell);
                }
            }
        }
        self.state.boxed_cell_inits = inits;
    }

    /// Whether `name` is bound directly by a formal parameter in the emitted JS parameter list.
    pub(super) fn is_formal_param_name(&self, name: &str) -> bool {
        self.state.formal_param_names.contains(name)
    }

    /// Returns the normalized signed-`Int32` `(lo, hi)` pair for a 64-bit SSA value.
    pub fn pair_of(&mut self, v: ValueId) -> Res<i64_pair::I64PairExpr> {
        if let Some(pair) = self.state.i64_pair(v) {
            return Ok(pair.clone());
        }
        if self.env.is_bigint_native(v) {
            let expr = self.expr_of(v)?;
            if i64_pair::is_trivial(&expr) {
                return Ok(i64_pair::BigIntExpr::from_bigint(expr).unpack_to_pair());
            }
            return Err(decline(
                OpClass::Operand,
                format!(
                    "BigInt-native 64-bit value {} requires trivial expression for pair_of fallback",
                    v.0
                ),
            ));
        }
        if !self.env.i64_analysis.setfield_bases.contains(&v) {
            if let Some(Op {
                kind: OpKind::Const(tree),
                ..
            }) = self.env.def_of(v)
            {
                if let Some(pair) = self.const_i64_pair_expr(tree, self.env.ty_of(v)?) {
                    return Ok(pair);
                }
            }
        }
        if self.env.is_inline(v) {
            let Some(def) = self.env.def_of(v) else {
                return Err(decline(
                    OpClass::Operand,
                    format!("inline 64-bit value {} has no defining op", v.0),
                ));
            };
            match &def.kind {
                OpKind::Const(tree) => {
                    let ty = self.env.ty_of(v)?;
                    if let Some(pair) = self.const_i64_pair_expr(tree, ty) {
                        self.bind_pair(v, pair.clone());
                        return Ok(pair);
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    return self.pair_of(*src);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => {
                    let mut root = *base;
                    while let Some(def) = self.env.def_of(root) {
                        match &def.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => root = *src,
                            _ => break,
                        }
                    }
                    if let Some((pair, _)) = self.state.i64_overflow(root) {
                        return Ok(pair.clone());
                    }
                }
                _ => {}
            }
            let saved =
                std::mem::replace(&mut self.state.origin, super::plan::origin_opt(def.origin));
            let expr = self.op_expr(def, v);
            self.state.origin = saved;
            let expr = expr?;
            let pair = if i64_pair::is_trivial(&expr) {
                i64_pair::BigIntExpr::from_bigint(expr).unpack_to_pair()
            } else {
                return Err(decline(
                    OpClass::Operand,
                    format!(
                        "inline 64-bit value {} requires statement lowering before pair_of",
                        v.0
                    ),
                ));
            };
            self.bind_pair(v, pair.clone());
            return Ok(pair);
        }
        match self.env.name_of(v) {
            Some(name) => {
                let (lo, hi) = i64_pair::pair_names(name);
                Ok(i64_pair::I64PairExpr::from_names(lo, hi))
            }
            None => Err(decline(
                OpClass::Operand,
                format!("64-bit value {} has neither a name nor a cached pair", v.0),
            )),
        }
    }

    /// Returns the normalized signed-`Int32` `[l0, l1, l2, l3]` limbs for a 128-bit SSA value
    /// when it is already limb-lowered, constant, or backed by a trivial canonical `BigInt`.
    pub fn limbs_of(&mut self, v: ValueId) -> Res<i128_limbs::I128LimbsExpr> {
        if let Some(limbs) = self.state.i128_limbs(v) {
            return Ok(limbs.clone());
        }
        if !self.env.i128_analysis.setfield_bases.contains(&v) {
            if let Some(Op {
                kind: OpKind::Const(tree),
                ..
            }) = self.env.def_of(v)
            {
                if let Some(raw) =
                    i128_limbs::const_u128_from_tree(self.env.table, tree, self.env.ty_of(v)?)
                {
                    return Ok(i128_limbs::I128LimbsExpr::literal(raw));
                }
            }
        }
        if !self.env.is_i128_limbs_value(v) {
            let expr = self.expr_of(v)?;
            if i64_pair::is_trivial(&expr) {
                return Ok(i128_limbs::I128LimbsExpr::unpack_bigint(
                    i64_pair::BigIntExpr::from_bigint(expr),
                ));
            }
            return Err(self.decline_missing_i128_limbs(v));
        }
        if self.env.is_inline(v) {
            let Some(def) = self.env.def_of(v) else {
                return Err(self.decline_missing_i128_limbs(v));
            };
            match &def.kind {
                OpKind::Const(tree) => {
                    let ty = self.env.ty_of(v)?;
                    if let Some(raw) = i128_limbs::const_u128_from_tree(self.env.table, tree, ty) {
                        let limbs = i128_limbs::I128LimbsExpr::literal(raw);
                        self.bind_limbs(v, limbs.clone());
                        return Ok(limbs);
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    return self.limbs_of(*src);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => {
                    let mut root = *base;
                    while let Some(def) = self.env.def_of(root) {
                        match &def.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => root = *src,
                            _ => break,
                        }
                    }
                    if let Some((limbs, _)) = self.state.i128_overflow(root) {
                        return Ok(limbs.clone());
                    }
                }
                _ => {}
            }
            let saved =
                std::mem::replace(&mut self.state.origin, super::plan::origin_opt(def.origin));
            let expr = self.op_expr(def, v);
            self.state.origin = saved;
            let expr = expr?;
            if i64_pair::is_trivial(&expr) {
                let limbs = i128_limbs::I128LimbsExpr::unpack_bigint(
                    i64_pair::BigIntExpr::from_bigint(expr),
                );
                self.bind_limbs(v, limbs.clone());
                return Ok(limbs);
            }
            return Err(self.decline_missing_i128_limbs(v));
        }
        match self.env.name_of(v) {
            Some(name) => Ok(i128_limbs::I128LimbsExpr::from_names(
                i128_limbs::limb_names(name),
            )),
            None => Err(self.decline_missing_i128_limbs(v)),
        }
    }

    /// Returns the normalized signed-`Int32` `[l0, l1, l2, l3]` limbs for any 128-bit SSA value,
    /// materializing and unpacking a non-limb canonical `BigInt` expression into `stmts` if needed.
    pub fn limbs_of_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        v: ValueId,
    ) -> Res<i128_limbs::I128LimbsExpr> {
        if self.env.is_i128_limbs_value(v) || self.state.i128_limbs(v).is_some() {
            return self.limbs_of(v);
        }
        if !self.env.i128_analysis.setfield_bases.contains(&v) {
            if let Some(Op {
                kind: OpKind::Const(tree),
                ..
            }) = self.env.def_of(v)
            {
                if let Some(raw) =
                    i128_limbs::const_u128_from_tree(self.env.table, tree, self.env.ty_of(v)?)
                {
                    return Ok(i128_limbs::I128LimbsExpr::literal(raw));
                }
            }
        }
        let expr = self.expr_of(v)?;
        Ok(i128_limbs::I128LimbsExpr::unpack_bigint_stmts(
            self,
            stmts,
            i64_pair::BigIntExpr::from_bigint(expr),
        ))
    }

    /// The JavaScript expression of an SSA value: the inline expression the plan chose, or the
    /// name the value was declared under.
    ///
    /// An inline value is lowered **lazily**, at its one use site: the plan promises the use is
    /// in the same block, after the definition, with only commuting ops in between, so evaluating
    /// there is evaluating in order. Laziness is what lets a synthetic view be spelled as the
    /// walked place by the `Deref`/`StoreThrough` that consumes it rather than as a pointer.
    /// Reads `v` in its canonical JS representation. For any `u32`/`usize` SSA value kept in
    /// [`word32::U32Repr::Word32`], this automatically coerces signed `Int32` -> unsigned `Uint32`
    /// (`>>> 0`) so unsigned sinks can never observe negative two's-complement values.
    pub fn expr_of(&mut self, v: ValueId) -> Res<Expr> {
        let raw = self.expr_of_raw(v)?;
        if self.env.is_word32_u32(v) {
            Ok(word32::Word32Expr::from_raw(raw).into_uint32().into_expr())
        } else {
            Ok(raw)
        }
    }

    /// Reads `v` (`u32`/`usize`) as a strictly normalized signed `Int32` (`Word32Expr`): zero-cost
    /// for `Word32` / `SmiI31`, re-signed literal for `Const`, `| 0` for canonical `Uint32`.
    pub(crate) fn word32_of(&mut self, v: ValueId) -> Res<word32::Word32Expr> {
        if let Some(bits) = self.const_u32_bits(v) {
            return Ok(word32::Word32Expr::from_const_u32(bits as u32));
        }
        let raw = self.expr_of_raw(v)?;
        match self.env.u32_repr(v) {
            word32::U32Repr::Word32 | word32::U32Repr::SmiI31 => {
                Ok(word32::Word32Expr::from_raw(raw))
            }
            word32::U32Repr::Uint32 => Ok(word32::Word32Expr::coerce_from_expr(raw)),
        }
    }

    /// Reads `v` for a consumer that only observes the low 32 bits under JS `ToInt32`/`ToUint32`
    /// (`&`, `|`, `^`, `<<`, `>>>`, `~`, `Math.imul`, wrapped `+`/`-`, `Int32Array`/`Uint32Array`
    /// store, narrow `u8`/`u16`/`i8`/`i16` cast, `i64_pair` widening).
    #[inline]
    pub(super) fn bit32_of(&mut self, v: ValueId) -> Res<Expr> {
        self.expr_of_raw(v)
    }

    /// Evaluates `v` in its raw `U32Repr`-native form (caching inline expressions raw in
    /// `self.state.exprs`).
    pub(super) fn expr_of_raw(&mut self, v: ValueId) -> Res<Expr> {
        if let Some(expr) = self.state.get_expr(v) {
            return Ok(expr.clone());
        }
        if !self.env.ptr_to_int.sunk_addrs.is_empty() {
            if let Some(&(source, signed)) = self.env.ptr_to_int.sunk_addrs.get(&v) {
                let ptr_expr = self.expr_of(source.ptr)?;
                let addr = shim_call(
                    ShimHelper::Addr,
                    vec![ptr_expr, jsast::num(source.stride as f64)],
                );
                return Ok(if signed || self.env.uses_i32_wrap(v) {
                    jsast::i32_wrap(addr)
                } else {
                    jsast::u32_wrap(addr)
                });
            }
        }
        let flags = self.env.value_flags.get(v).copied().unwrap_or(0);
        // Fast path: non-ZST, non-i64, non-i128-limbs, non-inline, non-SoA-boxed named SSA value.
        if (flags & (VF_ZST | VF_I64 | VF_I128_LIMBS | VF_INLINE | VF_SOA_BOXED)) == 0 {
            if let Some(name) = self.env.name_of(v) {
                return Ok(jsast::id(name));
            }
        }
        if (flags & VF_SOA_BOXED) != 0 {
            let name = self.env.name_of(v).ok_or_else(|| {
                decline(
                    OpClass::Place,
                    format!("SoA-boxed value {} has no name in the plan", v.0),
                )
            })?;
            let ty = self.ty_of(v)?;
            let layout = self
                .soa_layout(ty)
                .ok_or_else(|| decline(OpClass::Place, "SoA-boxed value missing SoA layout"))?;
            return Ok(self.soa_read_elem(layout, jsast::id(name), jsast::num(0)));
        }
        if (flags & (VF_I64 | VF_BIGINT_NATIVE)) == VF_I64 {
            let signed = (flags & VF_I64_SIGNED) != 0;
            let pair = self.pair_of(v)?;
            let packed = pair.into_bigint(signed).into_expr();
            if (flags & VF_INLINE) != 0 {
                self.state.insert_expr(v, packed.clone());
            }
            return Ok(packed);
        }
        if (flags & (VF_I128 | VF_I128_LIMBS)) == (VF_I128 | VF_I128_LIMBS) {
            let signed = (flags & VF_I128_SIGNED) != 0;
            let limbs = self.limbs_of(v)?;
            let packed = limbs.into_bigint(signed).into_expr();
            if (flags & VF_INLINE) != 0 {
                self.state.insert_expr(v, packed.clone());
            }
            return Ok(packed);
        }
        // Every zero-sized value is `undefined`, whatever defined it and whatever it is called:
        // naming one would only emit redundant `x = undefined; .. x ..` bindings.
        if (flags & VF_ZST) != 0 {
            return Ok(jsast::undefined());
        }
        if (flags & VF_INLINE) != 0 {
            let Some(def) = self.env.def_of(v) else {
                return Err(decline(
                    OpClass::Operand,
                    format!("inline value {} has no defining op", v.0),
                ));
            };
            let saved =
                std::mem::replace(&mut self.state.origin, super::plan::origin_opt(def.origin));
            let expr = self.op_expr(def, v);
            self.state.origin = saved;
            let expr = expr?;
            self.record_allocation_origin(v, &expr);
            self.state.insert_expr(v, expr.clone());
            return Ok(expr);
        }
        let _ = self.env.ty_of(v)?;
        match self.env.name_of(v) {
            Some(name) => Ok(jsast::id(name)),
            None => Err(decline(
                OpClass::Operand,
                format!("value {} has neither a name nor an inline expression", v.0),
            )),
        }
    }

    /// Caches the expression of an inlined value, for a lowering that had to run statements at
    /// the definition site (a call whose prelude cannot be an expression, `emit.rs::op_stmts`).
    /// The use site then reads the value back rather than lowering the op a second time.
    pub(super) fn cache_expr(&mut self, v: ValueId, expr: Expr) {
        self.state.insert_expr(v, expr);
    }

    /// Records an expression when its defining JIR op is itself an allocation site.
    pub(super) fn record_allocation_origin(&mut self, value: ValueId, expression: &Expr) {
        if !self.env.track_alloc_origins() {
            return;
        }
        let Some(op) = self.env.def_of(value) else {
            return;
        };
        if crate::analysis::alloc_sites::classify(self.env.func, op, self.env.table).is_none() {
            return;
        }
        if !self
            .state
            .allocation_origins
            .iter()
            .any(|(seen, candidate)| *seen == value && candidate == expression)
        {
            self.state
                .allocation_origins
                .push((value, expression.clone()));
        }
    }

    /// Takes the allocation-expression provenance captured while emitting this item.
    pub(super) fn take_allocation_origins(&mut self) -> Vec<(ValueId, Expr)> {
        std::mem::take(&mut self.state.allocation_origins)
    }

    /// Allocates a hoisted `$tN` temporary name declared in the function prelude.
    pub fn alloc_temp(&mut self) -> String {
        self.state.alloc_temp(&self.env.plan.globals)
    }

    /// Allocates a hoisted temporary holding `value`: the statement that fills
    /// it and the expression that reads it. Declared in the prelude.
    pub fn temp(&mut self, value: Expr) -> (Stmt, Expr) {
        let (stmt, name) = self.temp_var(value);
        (stmt, jsast::id(name))
    }

    /// Allocates a hoisted temporary holding `value` and returns its initializing statement and
    /// identifier name, for callers that also assign to the temporary via [`jsast::AssignTarget`].
    pub fn temp_var(&mut self, value: Expr) -> (Stmt, String) {
        let name = self.alloc_temp();
        (
            jsast::assign_stmt(jsast::AssignTarget::ident(name.clone()), value),
            name,
        )
    }

    /// Binds `expr` into a hoisted temporary in `stmts` unless it is already a bare identifier.
    pub fn bind_temp_if_needed(&mut self, expr: Expr, stmts: &mut Vec<Stmt>) -> Expr {
        if matches!(expr, Expr::Ident(_)) {
            expr
        } else {
            let (bind, id) = self.temp(expr);
            stmts.push(bind);
            id
        }
    }

    /// Binds `expr` into a hoisted temporary in `stmts` unless it is already a simple atomic
    /// expression (identifier or primitive literal), returning a reusable [`Atom`] carrier.
    pub fn bind_atom(&mut self, stmts: &mut Vec<Stmt>, expr: Expr) -> Atom {
        match Atom::try_new(expr) {
            Ok(atom) => atom,
            Err(expr) => {
                let (bind, name) = self.temp_var(expr);
                stmts.push(bind);
                Atom::ident(name)
            }
        }
    }

    /// Comma-sequence counterpart to [`Self::bind_atom`]: appends `$tN = expr` to `seq` unless
    /// `expr` is already a simple atomic expression, returning a reusable [`Atom`] carrier.
    pub fn bind_atom_seq(&mut self, seq: &mut Vec<Expr>, expr: Expr) -> Atom {
        match Atom::try_new(expr) {
            Ok(atom) => atom,
            Err(expr) => {
                let name = self.alloc_temp();
                seq.push(jsast::assign(
                    jsast::AssignTarget::ident(name.clone()),
                    expr,
                ));
                Atom::ident(name)
            }
        }
    }

    /// Companion lane temp (`lane_idx >= 1`) for `CopyOperand::Temp(index)` during parallel
    /// edge-copy cycles on multi-lane virtual carriers (sentinels use lane 1; niche products use
    /// `1..k`).
    pub(super) fn copy_temp_lane_var(&mut self, temp_index: u32, lane_idx: usize) -> String {
        if let Some(existing) = self.state.copy_temp_lanes.get(&(temp_index, lane_idx)) {
            return existing.clone();
        }
        let name = self.alloc_temp();
        self.state
            .copy_temp_lanes
            .insert((temp_index, lane_idx), name.clone());
        name
    }

    /// Lazily populates virtual `SentinelResult` and `NicheProduct` carriers (plus unwrapped
    /// niche payload markers) into [`EmitState::special_values`] once per function.
    pub(super) fn ensure_virtual_carriers(&mut self) {
        if self.state.virtual_carriers_initialized {
            return;
        }
        self.state.virtual_carriers_initialized = true;
        if self.env.abi_plan().is_none() {
            return;
        }
        let has_sentinel_err = self.env.sentinel_err_expr().is_some();
        let sentinel_target = has_sentinel_err
            .then(|| {
                <crate::plan::abi_flat::SentinelResultShape as VirtualCarrierShape>::target_shape(
                    &self.env,
                )
            })
            .flatten();
        let niche_target = has_sentinel_err
            .then(|| {
                <crate::plan::abi_flat::NicheProductResultShape as VirtualCarrierShape>::target_shape(
                    &self.env,
                )
            })
            .flatten();
        let by_value_opt_ref_target =
            <crate::plan::abi_flat::ByValueOptRefResultShape as VirtualCarrierShape>::target_shape(
                &self.env,
            );
        let tagged_target =
            <crate::plan::abi_flat::TaggedShape as VirtualCarrierShape>::target_shape(&self.env);
        let mut sentinel_calls = BTreeMap::new();
        let mut sentinel_relevant = BTreeMap::new();
        if let Some(ref shape) = sentinel_target {
            sentinel_relevant.insert(shape.ty, shape.clone());
        }
        let mut niche_calls = BTreeMap::new();
        let mut niche_relevant = BTreeMap::new();
        if let Some(ref shape) = niche_target {
            niche_relevant.insert(shape.ty, shape.clone());
        }
        let mut by_value_opt_ref_calls = BTreeMap::new();
        let mut by_value_opt_ref_relevant = BTreeMap::new();
        if let Some(shape) = by_value_opt_ref_target {
            by_value_opt_ref_relevant.insert(shape.ty, shape);
        }
        let mut tagged_calls = BTreeMap::new();
        let mut tagged_relevant = BTreeMap::new();
        if let Some(ref shape) = tagged_target {
            tagged_relevant.insert(shape.ty, shape.clone());
        }
        if self.env.has_any_call() {
            if let Some(abi) = self.env.abi_plan() {
                for block in &self.env.func.blocks {
                    for op in block.all_ops() {
                        let OpKind::Call {
                            callee: mires_jir_ssa::repr::RCallee::Direct { item, .. },
                            semantic,
                            ..
                        } = &op.kind
                        else {
                            continue;
                        };
                        if semantic.is_host() {
                            continue;
                        }
                        let Some(result) = abi
                            .call_signature(*item)
                            .and_then(|sig| sig.result.as_ref())
                        else {
                            continue;
                        };
                        if has_sentinel_err {
                            if let Some(shape) = result.sentinel() {
                                sentinel_relevant.insert(shape.ty, shape.clone());
                                if let Some(res) = op.result {
                                    sentinel_calls.insert(res, shape.clone());
                                }
                                continue;
                            } else if let Some(shape) = result.niche_product() {
                                niche_relevant.insert(shape.ty, shape.clone());
                                if let Some(res) = op.result {
                                    niche_calls.insert(res, shape.clone());
                                }
                                continue;
                            }
                        }
                        if let Some(shape) = result.by_value_opt_ref_shape() {
                            by_value_opt_ref_relevant.insert(shape.ty, shape);
                            if let Some(res) = op.result {
                                by_value_opt_ref_calls.insert(res, shape);
                            }
                            continue;
                        }
                        if let Some(shape) = result
                            .tagged()
                            .filter(|shape| shape.is_small_virtual_enum(self.env.table))
                        {
                            tagged_relevant.insert(shape.ty, shape.clone());
                            if let Some(res) = op.result {
                                tagged_calls.insert(res, shape.clone());
                            }
                        }
                    }
                }
            }
        }
        let mut sentinels = BTreeMap::new();
        if !sentinel_relevant.is_empty() {
            let call_ids: BTreeSet<ValueId> = sentinel_calls.keys().copied().collect();
            sentinels = self.env.finish_virtual_carriers(
                sentinel_target.clone(),
                sentinel_calls,
                sentinel_relevant,
                &mut self.state,
            );
            self.env
                .mark_deferred_sentinel_captures(&mut sentinels, &call_ids);
            self.state.eliminated_sentinel_return_blocks = self
                .env
                .compute_eliminated_sentinel_return_blocks(sentinel_target.as_ref(), &sentinels);
        }
        let mut niche_products = BTreeMap::new();
        if !niche_relevant.is_empty() {
            niche_products = self.env.finish_virtual_carriers(
                niche_target,
                niche_calls,
                niche_relevant,
                &mut self.state,
            );
        }
        if !sentinels.is_empty() || !niche_products.is_empty() {
            let niche_payloads = self
                .env
                .compute_virtual_niche_payloads(&sentinels, &niche_products);
            for (v, vs) in sentinels {
                debug_assert!(
                    self.state.special_value(v).is_none(),
                    "SSA value {:?} cannot hold both a VirtualSentinel and another SpecialValueRepr",
                    v
                );
                self.state
                    .insert_special_value(v, SpecialValueRepr::VirtualSentinel(vs));
            }
            for (v, vnp) in niche_products {
                debug_assert!(
                    self.state.special_value(v).is_none(),
                    "SSA value {:?} cannot hold both a VirtualNicheProduct and another SpecialValueRepr",
                    v
                );
                self.state
                    .insert_special_value(v, SpecialValueRepr::VirtualNicheProduct(vnp));
            }
            for x in niche_payloads {
                debug_assert!(
                    self.state.special_value(x).is_none(),
                    "SSA value {:?} cannot hold both a VirtualNichePayload and another SpecialValueRepr",
                    x
                );
                self.state
                    .insert_special_value(x, SpecialValueRepr::VirtualNichePayload);
            }
        }
        if !by_value_opt_ref_relevant.is_empty() {
            let opt_refs = self.env.finish_virtual_carriers(
                by_value_opt_ref_target,
                by_value_opt_ref_calls,
                by_value_opt_ref_relevant,
                &mut self.state,
            );
            let unwraps = self.env.compute_virtual_by_value_opt_ref_unwraps(&opt_refs);
            for (v, vb) in opt_refs {
                debug_assert!(
                    self.state.special_value(v).is_none(),
                    "SSA value {:?} cannot hold both a VirtualByValueOptRef and another SpecialValueRepr",
                    v
                );
                self.state
                    .insert_special_value(v, SpecialValueRepr::VirtualByValueOptRef(vb));
            }
            for x in unwraps {
                debug_assert!(
                    self.state.special_value(x).is_none(),
                    "SSA value {:?} cannot hold both a VirtualByValueOptRefUnwrap and another SpecialValueRepr",
                    x
                );
                self.state
                    .insert_special_value(x, SpecialValueRepr::VirtualByValueOptRefUnwrap);
            }
        }
        if !tagged_relevant.is_empty() {
            let tagged_virtuals = self.env.finish_virtual_carriers(
                tagged_target,
                tagged_calls,
                tagged_relevant,
                &mut self.state,
            );
            for (v, vt) in tagged_virtuals {
                debug_assert!(
                    self.state.special_value(v).is_none(),
                    "SSA value {:?} cannot hold both a VirtualTagged and another SpecialValueRepr",
                    v
                );
                self.state
                    .insert_special_value(v, SpecialValueRepr::VirtualTagged(vt));
            }
        }
    }

    /// Returns the unified special representation overlay for `v`, initializing virtual carriers
    /// lazily on first query.
    #[inline]
    pub(super) fn special_value(&mut self, v: ValueId) -> Option<&SpecialValueRepr> {
        self.ensure_virtual_carriers();
        self.state.special_value(v)
    }

    /// Returns virtual `SentinelResult` metadata for `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_sentinel(&mut self, v: ValueId) -> Option<VirtualSentinel> {
        match self.special_value(v) {
            Some(SpecialValueRepr::VirtualSentinel(vs)) => Some(vs.clone()),
            _ => None,
        }
    }

    /// Whether `block` is a trivial `Return(phi)` sentinel block eliminated by direct edge returns.
    pub(super) fn is_eliminated_sentinel_return_block(&mut self, block: RBlockId) -> bool {
        self.ensure_virtual_carriers();
        self.state
            .eliminated_sentinel_return_blocks
            .contains(&block)
    }

    /// Follows any `InlineAlias` chain to its backing `Slot` or `InlineConstruct` value.
    pub(super) fn resolve_virtual_sentinel(&mut self, mut v: ValueId) -> ValueId {
        self.ensure_virtual_carriers();
        for _ in 0..32 {
            match self.state.special_value(v) {
                Some(SpecialValueRepr::VirtualSentinel(VirtualSentinel {
                    rep: VirtualSentinelRep::InlineAlias(src),
                    ..
                })) => v = *src,
                _ => break,
            }
        }
        v
    }

    /// Returns virtual `NicheProduct` metadata for `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_niche_product(&mut self, v: ValueId) -> Option<VirtualNicheProduct> {
        match self.special_value(v) {
            Some(SpecialValueRepr::VirtualNicheProduct(vnp)) => Some(vnp.clone()),
            _ => None,
        }
    }

    /// Returns virtual `ByValueOptRef` metadata for `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_by_value_opt_ref(&mut self, v: ValueId) -> Option<VirtualByValueOptRef> {
        match self.special_value(v) {
            Some(SpecialValueRepr::VirtualByValueOptRef(vb)) => Some(vb.clone()),
            _ => None,
        }
    }

    /// Follows any `InlineAlias` chain for `VirtualByValueOptRef` to its backing `Slot` or `InlineConstruct`.
    pub(super) fn resolve_virtual_by_value_opt_ref(&mut self, mut v: ValueId) -> ValueId {
        self.ensure_virtual_carriers();
        for _ in 0..32 {
            match self.state.special_value(v) {
                Some(SpecialValueRepr::VirtualByValueOptRef(VirtualByValueOptRef {
                    rep: VirtualByValueOptRefRep::InlineAlias(src),
                    ..
                })) => v = *src,
                _ => break,
            }
        }
        v
    }

    /// Whether `v` is an unwrapped `&T` (or `Copy`/`Move`/`&*r` alias) extracted from a
    /// `VirtualByValueOptRef` whose runtime JS value is already the dereferenced `pointee`.
    pub(super) fn is_by_value_opt_ref_unwrap(&mut self, v: ValueId) -> bool {
        matches!(
            self.special_value(v),
            Some(SpecialValueRepr::VirtualByValueOptRefUnwrap)
        )
    }

    /// Follows any `InlineAlias` chain to its backing `Slot` or `InlineConstruct` value.
    pub(super) fn resolve_virtual_niche_product(&mut self, mut v: ValueId) -> ValueId {
        self.ensure_virtual_carriers();
        for _ in 0..32 {
            match self.state.special_value(v) {
                Some(SpecialValueRepr::VirtualNicheProduct(VirtualNicheProduct {
                    rep: VirtualNicheProductRep::InlineAlias(src),
                    ..
                })) => v = *src,
                _ => break,
            }
        }
        v
    }

    /// Returns virtual small-enum `TaggedShape` metadata for `v`, if `v` is kept unboxed in this
    /// body.
    pub(super) fn virtual_tagged(&mut self, v: ValueId) -> Option<VirtualTagged> {
        match self.special_value(v) {
            Some(SpecialValueRepr::VirtualTagged(vt)) => Some(vt.clone()),
            _ => None,
        }
    }

    /// Follows any `InlineAlias` chain for `VirtualTagged` to its backing `Slot` or
    /// `InlineConstruct` value.
    pub(super) fn resolve_virtual_tagged(&mut self, mut v: ValueId) -> ValueId {
        self.ensure_virtual_carriers();
        for _ in 0..32 {
            match self.state.special_value(v) {
                Some(SpecialValueRepr::VirtualTagged(VirtualTagged {
                    rep: VirtualTaggedRep::InlineAlias(src),
                    ..
                })) => v = *src,
                _ => break,
            }
        }
        v
    }

    /// The hoisted temporaries allocated so far.
    pub fn temps(&self) -> Vec<String> {
        self.state.temps.clone()
    }

    /// Sets the origin lowering is at.
    pub fn at(&mut self, origin: Option<OriginId>) {
        self.state.origin = origin;
    }

    /// The source fact of the origin lowering is at, when it has one. What
    /// `intrinsics.rs::caller_location` spells `Location::caller()` from outside a
    /// `#[track_caller]` body.
    pub fn current_fact(&self) -> Option<&'a SourceFact> {
        self.env.fact_of(self.state.origin)
    }

    /// Records something the lowering cannot translate and stands in for it with a runtime abort.
    pub fn zombie(&mut self, message: String) -> Expr {
        let loc = self
            .env
            .fact_of(self.state.origin)
            .and_then(|fact| {
                let file = self.env.interns.str(fact.file)?;
                Some(format!("{file}:{}:{}", fact.line, fact.col + 1))
            })
            .unwrap_or_default();
        self.state.zombies.push(Zombie {
            loc,
            message: message.clone(),
        });
        shim_call(ShimHelper::JsAbort, vec![jsast::string(message)])
    }

    /// The zombies recorded so far.
    pub fn take_zombies(&mut self) -> Vec<Zombie> {
        std::mem::take(&mut self.state.zombies)
    }

    pub fn take_hoisted_consts(&mut self) -> BTreeMap<JsName, Expr> {
        std::mem::take(&mut self.state.hoisted_consts)
    }
}

#[cfg(test)]
mod phase_tests {
    use super::*;
    use crate::jir::repr::{FuncBuilder, RTerm};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

    #[test]
    fn with_plans_for_phase_disables_loc_emission_outside_final() {
        const U32: TypeId = TypeId(1);
        const O: OriginId = OriginId(0);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_freeze: false,
            },
        });
        let file = interns.intern_str("probe.rs");
        let fact = interns.intern_source_fact(SourceFact {
            file,
            line: 7,
            col: 2,
        });
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 43,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let x = b.param(U32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        let func = b.finish();

        let opts = crate::opts::Opts::default().with_source_map(true);
        let verified_pre = func
            .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
            .expect("verify pre-ABI");
        let plan = crate::lower::fuse::plan(&verified_pre, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let body = crate::jir::Body::Static(mires_object::jir::semantic::StaticBody {
            item: verified_pre.item,
            ty: U32,
            init: mires_object::jir::semantic::ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            },
            mutable: false,
        });
        let name = JsName::from("f");
        let input = crate::lower::LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };

        let probe_cx = JsCx::for_probe(&verified_pre, &plan, &input);
        assert!(probe_cx.loc_of_fact(fact).is_none());

        let verified_final = verified_pre.into_abi_rewritten_unchanged();
        let final_cx = JsCx::for_final(
            &verified_final,
            &plan,
            &input,
            crate::lower::FinalPhase::default(),
        );
        let loc = final_cx
            .loc_of_fact(fact)
            .expect("Final phase with source_map=true must emit locs");
        assert_eq!(loc.file.as_ref(), "probe.rs");
        assert_eq!(loc.line, 7);
        assert_eq!(loc.col, 2);
    }

    fn by_value_opt_ref_u32_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId) {
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, JsShape, NominalAbi,
            PinnedBoundary, PointerForm, SpecializedEnumRepr, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };

        const U32: TypeId = TypeId(1);
        const REF_U32: TypeId = TypeId(2);
        const OPT_REF_U32: TypeId = TypeId(3);
        const U8: TypeId = TypeId(4);
        const BOOL: TypeId = TypeId(5);

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("0");
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align1 = std::num::NonZeroU64::MIN;

        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(REF_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_REF_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                args: vec![REF_U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: REF_U32,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_REF_U32)
            },
        });
        interns.types.set_specialized_enum_repr(
            OPT_REF_U32,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.intern_type(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, align1),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(U8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, align1),
            js: JsFacts::plain(BOOL),
        });
        (interns, U32, REF_U32, OPT_REF_U32, U8, BOOL)
    }

    #[test]
    fn by_value_opt_ref_disqualifies_carrier_when_unwrapped_ref_escapes_to_phi() {
        use crate::lower::{ActiveAbi, FinalPhase};
        use crate::plan::abi_flat::{AbiPlan, ByValueOptRefResultShape, FlatResult, FlatSig};
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::semantic::{BinaryOp, ConstTree};
        use mires_object::jir::types::VariantIdx;

        const O: OriginId = OriginId(0);
        let (interns, u32_ty, ref_u32_ty, opt_ref_u32_ty, u8_ty, bool_ty) =
            by_value_opt_ref_u32_interns();
        let func_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 101,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            func_id,
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![bool_ty, ref_u32_ty, ref_u32_ty],
                result: opt_ref_u32_ty,
            },
        );
        let cond = b.param(bool_ty, O);
        let e_ref = b.param(ref_u32_ty, O);
        let init_ref = b.param(ref_u32_ty, O);
        let bb_check = b.block();
        let b_phi = b.block_param(bb_check, opt_ref_u32_ty, O);
        let bb_some = b.block();
        let bb_merge = b.block();
        let d_ref = b.block_param(bb_merge, ref_u32_ty, O);

        let opt_none = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: Vec::new(),
            }),
            opt_ref_u32_ty,
            O,
        );
        let opt_some = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_ref_u32_ty,
                variant: 1,
                active_field: None,
                fields: vec![init_ref],
            },
            opt_ref_u32_ty,
            O,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(bb_check, vec![opt_some]),
                )],
                default: BlockTarget::new(bb_check, vec![opt_none]),
            },
        );

        let discr = b.op(bb_check, OpKind::Discriminant(b_phi), u8_ty, O);
        b.terminate(
            bb_check,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: u8_ty,
                cases: vec![SwitchCase::bare(1, bb_some)],
                default: BlockTarget::new(bb_merge, vec![e_ref]),
            },
        );

        // Models `Iterator::max()`: `b_ref` (unwrapped from `b_phi`) merges into `d_ref`
        // alongside canonical `SlotPtr` `e_ref`, then `bb_merge` wraps `Some(d_ref)`.
        let b_ref = b.op(
            bb_some,
            OpKind::Field {
                base: b_phi,
                variant: Some(1),
                field: 0,
            },
            ref_u32_ty,
            O,
        );
        let e_val = b.op(bb_some, OpKind::Deref(e_ref), u32_ty, O);
        let b_val = b.op(bb_some, OpKind::Deref(b_ref), u32_ty, O);
        let lt = b.op(
            bb_some,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: e_val,
                r: b_val,
                ty: u32_ty,
            },
            bool_ty,
            O,
        );
        b.terminate(
            bb_some,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::new(1, BlockTarget::new(bb_merge, vec![b_ref]))],
                default: BlockTarget::new(bb_merge, vec![e_ref]),
            },
        );

        let res_opt = b.op(
            bb_merge,
            OpKind::Aggregate {
                ty: opt_ref_u32_ty,
                variant: 1,
                active_field: None,
                fields: vec![d_ref],
            },
            opt_ref_u32_ty,
            O,
        );
        b.terminate(bb_merge, RTerm::Return(Some(res_opt)));
        let func = b.finish();

        let opts = crate::opts::Opts::default();
        let verified_pre = func
            .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
            .expect("verify pre-ABI");
        let plan = crate::lower::fuse::plan(&verified_pre, None, &interns.types, &interns, &opts);
        let verified_final = verified_pre.into_abi_rewritten_unchanged();

        let shape = ByValueOptRefResultShape {
            ty: opt_ref_u32_ty,
            none_variant: 0,
            some_variant: 1,
            some_field: 0,
            ref_ty: ref_u32_ty,
            pointee: u32_ty,
        };
        let target_sig = FlatSig {
            params: vec![None, None, None],
            result: Some(FlatResult::by_value_opt_ref(opt_ref_u32_ty, shape)),
            spill: 0,
            returns_out_field: false,
        };
        let name = JsName::from("iter_max_merge");
        let abi = AbiPlan::for_target_test(func_id, name.clone(), target_sig);
        let phase = FinalPhase {
            abi: Some(ActiveAbi::new(&abi).for_target(&name, func_id)),
            bigints: None,
        };
        let summary = ItemSummary::synthetic_available(name.clone(), None);
        let body = crate::jir::Body::Static(mires_object::jir::semantic::StaticBody {
            item: verified_final.item,
            ty: u32_ty,
            init: ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            },
            mutable: false,
        });
        let input = crate::lower::LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };

        let mut cx = JsCx::for_final(&verified_final, &plan, &input, phase);
        assert!(
            cx.virtual_by_value_opt_ref(b_phi).is_none(),
            "b_phi must not stay VirtualByValueOptRef when unwrapped b_ref escapes to a phi"
        );
        assert!(
            !cx.is_by_value_opt_ref_unwrap(b_ref),
            "b_ref must remain a canonical SlotPtr when merged into d_ref"
        );

        let structured = crate::lower::structure::structure(&verified_final, &plan, &interns.types)
            .expect("structure");
        let lowered = function::lower_structured_final(
            &input,
            &verified_final,
            &plan,
            structured.region,
            phase,
        )
        .expect("canonical fallback must lower cleanly");
        let js = jsast::stmt_to_string(&lowered.item.decl);
        assert!(
            js.contains(".$b["),
            "lowered function must keep canonical SlotPtr dereference, got:\n{js}"
        );
    }

    #[test]
    fn by_value_opt_ref_keeps_virtual_carrier_for_deref_and_virtual_rewrap() {
        use crate::lower::{ActiveAbi, FinalPhase};
        use crate::plan::abi_flat::{AbiPlan, ByValueOptRefResultShape, FlatResult, FlatSig};
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::semantic::{BinaryOp, ConstTree};
        use mires_object::jir::types::VariantIdx;

        const O: OriginId = OriginId(0);
        let (interns, u32_ty, ref_u32_ty, opt_ref_u32_ty, u8_ty, bool_ty) =
            by_value_opt_ref_u32_interns();
        let func_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 102,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            func_id,
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![bool_ty, ref_u32_ty, ref_u32_ty],
                result: opt_ref_u32_ty,
            },
        );
        let cond = b.param(bool_ty, O);
        let e_ref = b.param(ref_u32_ty, O);
        let init_ref = b.param(ref_u32_ty, O);
        let bb_check = b.block();
        let b_phi = b.block_param(bb_check, opt_ref_u32_ty, O);
        let bb_some = b.block();
        let bb_keep_b = b.block();
        let bb_pick_e = b.block();

        let opt_none = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: Vec::new(),
            }),
            opt_ref_u32_ty,
            O,
        );
        let opt_some = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_ref_u32_ty,
                variant: 1,
                active_field: None,
                fields: vec![init_ref],
            },
            opt_ref_u32_ty,
            O,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(bb_check, vec![opt_some]),
                )],
                default: BlockTarget::new(bb_check, vec![opt_none]),
            },
        );

        let discr = b.op(bb_check, OpKind::Discriminant(b_phi), u8_ty, O);
        b.terminate(
            bb_check,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: u8_ty,
                cases: vec![SwitchCase::bare(1, bb_some)],
                default: BlockTarget::bare(bb_pick_e),
            },
        );

        let b_ref = b.op(
            bb_some,
            OpKind::Field {
                base: b_phi,
                variant: Some(1),
                field: 0,
            },
            ref_u32_ty,
            O,
        );
        let e_val = b.op(bb_some, OpKind::Deref(e_ref), u32_ty, O);
        let b_val = b.op(bb_some, OpKind::Deref(b_ref), u32_ty, O);
        let lt = b.op(
            bb_some,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: e_val,
                r: b_val,
                ty: u32_ty,
            },
            bool_ty,
            O,
        );
        b.terminate(
            bb_some,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(1, bb_keep_b)],
                default: BlockTarget::bare(bb_pick_e),
            },
        );

        let rewrap_b = b.op(
            bb_keep_b,
            OpKind::Aggregate {
                ty: opt_ref_u32_ty,
                variant: 1,
                active_field: None,
                fields: vec![b_ref],
            },
            opt_ref_u32_ty,
            O,
        );
        b.terminate(bb_keep_b, RTerm::Return(Some(rewrap_b)));

        let wrap_e = b.op(
            bb_pick_e,
            OpKind::Aggregate {
                ty: opt_ref_u32_ty,
                variant: 1,
                active_field: None,
                fields: vec![e_ref],
            },
            opt_ref_u32_ty,
            O,
        );
        b.terminate(bb_pick_e, RTerm::Return(Some(wrap_e)));
        let func = b.finish();

        let opts = crate::opts::Opts::default();
        let verified_pre = func
            .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
            .expect("verify pre-ABI");
        let plan = crate::lower::fuse::plan(&verified_pre, None, &interns.types, &interns, &opts);
        let verified_final = verified_pre.into_abi_rewritten_unchanged();

        let shape = ByValueOptRefResultShape {
            ty: opt_ref_u32_ty,
            none_variant: 0,
            some_variant: 1,
            some_field: 0,
            ref_ty: ref_u32_ty,
            pointee: u32_ty,
        };
        let target_sig = FlatSig {
            params: vec![None, None, None],
            result: Some(FlatResult::by_value_opt_ref(opt_ref_u32_ty, shape)),
            spill: 0,
            returns_out_field: false,
        };
        let name = JsName::from("iter_max_rewrap");
        let abi = AbiPlan::for_target_test(func_id, name.clone(), target_sig);
        let phase = FinalPhase {
            abi: Some(ActiveAbi::new(&abi).for_target(&name, func_id)),
            bigints: None,
        };
        let summary = ItemSummary::synthetic_available(name.clone(), None);
        let body = crate::jir::Body::Static(mires_object::jir::semantic::StaticBody {
            item: verified_final.item,
            ty: u32_ty,
            init: ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            },
            mutable: false,
        });
        let input = crate::lower::LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };

        let mut cx = JsCx::for_final(&verified_final, &plan, &input, phase);
        assert!(
            cx.virtual_by_value_opt_ref(b_phi).is_some(),
            "b_phi should remain VirtualByValueOptRef when b_ref only derefs and re-wraps virtually"
        );
        assert!(
            cx.is_by_value_opt_ref_unwrap(b_ref),
            "b_ref should remain VirtualByValueOptRefUnwrap when all uses are deref / virtual re-wrap"
        );
    }
}
