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
pub mod soa;
pub mod unsize;
pub mod value;
pub mod verify_ast;
pub mod word32;

pub(crate) use byte_view as byte_view_analysis;
pub use byte_view::{ByteView, ByteViewBase, ByteViewMode, ThinPtrSource};

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RBlockId, Root, ValueId};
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
/// materialization across `SentinelResultShape` and `NicheProductResultShape`.
trait VirtualCarrierShape: Clone + PartialEq {
    type Virtual;

    fn ty(&self) -> TypeId;
    fn target_shape(env: &LowerEnv<'_>) -> Option<Self>;
    fn variant_valid(&self, variant: u32, field_count: usize) -> bool;
    fn payload_needs_clone(&self, table: &TypeTable) -> bool;
    fn field_read_allowed(&self, variant: u32, field: u32, res_zst: bool) -> bool;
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

    fn variant_valid(&self, variant: u32, field_count: usize) -> bool {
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

    fn variant_valid(&self, variant: u32, field_count: usize) -> bool {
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

    fn variant_valid(&self, variant: u32, field_count: usize) -> bool {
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
}

/// Optional whole-program driver and analysis plans passed into [`JsCx::with_plans`].
///
/// Bundling these inputs into a single parameter struct eliminates the multi-call `.with_*()`
/// builder chain and ensures `heap` is already finalized before [`JsCx`] is constructed, so
/// `strict_i32_u32` and `nested_clone` are always computed against the final `HeapPlan`.
pub struct ProgramPlans<'a> {
    pub origins: Option<&'a OriginTable>,
    pub origin_object: Option<&'a mires_object::object::Object>,
    pub items: &'a host::ItemIndex,
    pub drop_glue: &'a host::DropGlueIndex,
    pub vtables: &'a unsize::VtableIndex,
    pub vtable_pics: &'a unsize::VtablePicIndex,
    pub active_abi: Option<crate::lower::ActiveAbi<'a>>,
    pub call_retargets: &'a crate::lower::CallRetargets,
    pub hoists_bigints: bool,
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    pub heap: Option<&'a crate::analysis::heap::HeapPlan>,
    pub windowed_chunk_slice_params: Option<&'a BTreeMap<JsName, u64>>,
    pub has_int_to_ptr: bool,
    pub soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    pub pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    pub rc_cell_ops: Option<&'a BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp>>,
    pub map_inline_ops: Option<&'a BTreeMap<JsName, crate::lower::semantic_ops::map::MapInlineOp>>,
    pub native_map_iters: Option<&'a BTreeSet<TypeId>>,
    pub bounds_facts: Option<&'a crate::analysis::arena::ProgramBoundsFacts>,
    pub flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    pub nested_clone: crate::lower::NestedClone,
    pub ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    pub str_repr: crate::lower::StrWireRepr,
    pub track_alloc_origins: bool,
    pub track_panic_unwind: bool,
}

impl ProgramPlans<'_> {
    /// Default plans with `StrWireRepr::Bytes` (`fat_str` inactive).
    #[cfg(test)]
    #[must_use]
    pub fn for_opts(_opts: &Opts) -> Self {
        Self::default()
    }
}

impl Default for ProgramPlans<'_> {
    fn default() -> Self {
        Self {
            origins: None,
            origin_object: None,
            items: host::EMPTY_ITEMS,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &unsize::EMPTY_VTABLES,
            vtable_pics: &unsize::EMPTY_VTABLE_PICS,
            active_abi: None,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            hoists_bigints: false,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: None,
            windowed_chunk_slice_params: None,
            has_int_to_ptr: true,
            soa: None,
            pod_flat: None,
            rc_cell_ops: None,
            map_inline_ops: None,
            native_map_iters: None,
            bounds_facts: None,
            flat_i64_array: None,
            nested_clone: crate::lower::NestedClone::default(),
            ascii: None,
            str_repr: crate::lower::StrWireRepr::default(),
            track_alloc_origins: false,
            track_panic_unwind: false,
        }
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
    /// Every item of the program by its [`ItemId`], which is how a host lowering names the body
    /// of a closure it is handed (`host.rs`). Empty unless the driver supplied one.
    pub items: &'a host::ItemIndex,
    /// The drop glue of every type the program drops anywhere, which is how a host marker names
    /// the one-shot drop of a closure or a future it is handed (`host.rs`).
    pub drop_glue: &'a host::DropGlueIndex,
    /// Every vtable item of the program by the `(concrete, trait)` pair it is the vtable of,
    /// which is what an unsizing coercion to `dyn` names (`unsize.rs`). Empty unless the driver
    /// supplied one.
    pub vtables: &'a unsize::VtableIndex,
    /// Guarded 1..=4 target polymorphic inline caches by `dyn` principal trait (`ReleaseSpeed`).
    pub vtable_pics: &'a unsize::VtablePicIndex,
    /// Active whole-program flat direct-call ABI, coupled with its spill register names and this
    /// body's optional physical target signature.
    pub active_abi: Option<crate::lower::ActiveAbi<'a>>,
    /// Private native-version targets selected for direct calls in this body.
    pub call_retargets: &'a crate::lower::CallRetargets,
    /// Whether this lowering hoists BigInt constants (`LoweringPhase::Final`), and so widens an
    /// integer literal at compile time ([`LowerEnv::to_bigint`]).
    hoists_bigints: bool,
    /// Whether whole-program analysis determined that wide (`size > 1`) storage may be observed
    /// through 1-byte pointers/slices (`MIRES-008` lazy-proxy path).
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    /// Whole-program Tier A typed-heap and `_boxes` tracking plan (`analysis::heap`).
    pub heap: Option<&'a crate::analysis::heap::HeapPlan>,
    /// Per-function bitmask (bits `0..64`) of `&[[E; N]]` / `&mut [[E; N]]` chunk-slice
    /// parameters proven safe to receive windowed `{ $b, $o, $l, $w: N }` records directly.
    pub windowed_chunk_slice_params: Option<&'a BTreeMap<JsName, u64>>,
    /// Whether any reachable code can forge a pointer from an integer (`>= 4096`), requiring
    /// `NativeStrFromVec` to resolve numeric raw pointers via `__rt.resolve_addr`.
    pub has_int_to_ptr: bool,
    /// Whole-program Structure-of-Arrays (SoA) plan for non-escaping `Vec<FlatStruct, Global>`.
    pub soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    /// Whole-program homogeneous-byte POD flattening plan (`Uint8Array` / `Int8Array` carriers).
    pub pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    /// Committed direct call-site inline lowerings for `rcfree` (`Rc`/`Arc`) and `cell_form` (`RefCell`).
    pub rc_cell_ops: Option<&'a BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp>>,
    /// Committed direct call-site lowering metadata for `StdHashMap::entry` + `OccupiedEntry` /
    /// `VacantEntry` scalarization.
    pub(crate) map_inline_ops:
        Option<&'a BTreeMap<JsName, crate::lower::semantic_ops::map::MapInlineOp>>,
    /// Committed native map iterator/entry `TypeId`s cloned via `shallow_clone`.
    pub native_map_iters: Option<&'a BTreeSet<TypeId>>,
    /// Whole-program flat interleaved `Int32Array(2 * N)` layout plan for `[u64; N]`/`[i64; N]`.
    pub flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    /// Whether this function carries nested native Vec/String fields needing carrier-safe clone.
    pub nested_clone: crate::lower::NestedClone,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    pub str_repr: crate::lower::StrWireRepr,
    /// Whether emitted cleanup landing pads bracket `Drop` execution with `__rt.unwind_enter` /
    /// `__rt.unwind_exit` (`mires-std` unwinding panic tracking).
    pub track_panic_unwind: bool,
    track_alloc_origins: bool,
    /// Whether `Stmt::Loc` source-map markers should be emitted (only during final emission or
    /// direct phase-less unit tests with `opts.source_map`).
    pub(super) emit_locs: bool,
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
    /// Boxed scalar cells whose borrows only feed read-only `Deref` or `HostPayload::Map` key
    /// reads (`has`/`get`/`getmut`/`set`/`del`) when optimized (`opts.is_optimized()`), allowing
    /// the `[k]` box array to be elided completely (empty when none exist).
    unboxed_map_key_cells: IndexVec<CellId, bool>,
    unboxed_map_key_views: IndexVec<ValueId, Option<CellId>>,
    /// Whole-program ZST-erasure facts (`erased_cast_targets` for selective `__rt.note_prefix`
    /// elision and `non_arith_zst_erasers` for `pod_elem_view` elision on erased field pointers).
    pub(crate) erased_cast_info: ErasedCastInfo<'a>,
    /// Per-function typed `i64`/`u64` SSA analyses: non-escaping `[u64; N]`/`[i64; N]` pair-array
    /// scalarization, BigInt-native passthrough values, and same-block `Div`+`Rem` fusion.
    i64_analysis: i64_pair::I64FuncAnalysis,
    /// Per-function typed `i128`/`u128` 4-limb SSA analysis (`limb_values`, carried overflows,
    /// and monotonic forward `known_zero_limbs`).
    i128_analysis: i128_limbs::I128FuncAnalysis,
    /// Cached `func.values.iter().any(|v| v.carrier != Carrier::Baseline)` so hot call lowering
    /// can skip carrier-gated interceptors (notably `fmt_kernel::intercept`) in O(1).
    has_non_baseline_carrier: bool,
    /// Cached `func.has_invoke()` so `Region::Throw` emission does not rescan all blocks.
    has_invoke: bool,
    /// Cached presence of any `OpKind::Call` in `func.blocks` so `ensure_virtual_carriers` skips
    /// scanning blocks when no calls exist.
    has_any_call: bool,
    /// Whether any SSA value in `func.values` has a 64-bit integer type (`i64`/`u64`).
    pub(super) has_i64_values: bool,
    /// Whether `emit::i64::try_i64_op_stmts` can match any op in this function.
    pub(super) has_i64_ops: bool,
    /// Whether any SSA value in this function is lowered as 4 signed-`Int32` 128-bit limbs.
    pub(super) has_i128_limbs: bool,
    /// Whether `emit::places::try_ptr_to_int_op_stmts` can match any op in this function.
    pub(super) has_ptr_to_int_ops: bool,
    /// Whether `scalar_compare_eq` has any skipped cast/length ops in this function.
    pub(super) has_scalar_compare_eq_skipped: bool,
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
    /// Lazily-built non-escaping cell summary for known-`Option::None` drop elision.
    pub(super) known_none_option_cells: Option<KnownNoneOptionCells>,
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
    fn ptr_use_index(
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
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    target_abi: Option<&crate::plan::abi_flat::FlatSig>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
) -> BTreeMap<ValueId, ByteView> {
    let param_roots = target_abi.map_or_else(Vec::new, |sig| sig.byte_str_jir_positions());
    byte_view_analysis::analyze_with(
        func,
        Some(plan),
        table,
        interns,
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
        match self.active_abi {
            Some(active) => Some(active.plan()),
            None => None,
        }
    }

    /// Returns this body's selected physical signature, if present.
    #[inline]
    pub(super) const fn target_abi(&self) -> Option<&'a crate::plan::abi_flat::FlatSig> {
        match self.active_abi {
            Some(active) => active.target(),
            None => None,
        }
    }

    /// Returns the allocated spill register names from the active ABI (empty when absent).
    #[inline]
    pub(super) fn spills(&self) -> &'a [JsName] {
        self.active_abi.map_or(&[], crate::lower::ActiveAbi::spills)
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
        let fields = &self.heap().smi_u32_fields;
        !fields.is_empty() && fields.contains(&(self.table.peeled(struct_ty), field))
    }

    pub fn is_smi_u32_ptr(&self, ptr: ValueId) -> bool {
        let fields = &self.heap().smi_u32_fields;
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
        let fields = &self.heap().split_i64_fields;
        !fields.is_empty() && fields.contains(&(self.table.peeled(struct_ty), field))
    }

    pub fn struct_has_split_i64_fields(&self, struct_ty: TypeId) -> bool {
        let fields = &self.heap().split_i64_fields;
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
        let desc = self.table.field(struct_ty, None, field)?;
        let key = value::key_name(self.interns, desc.key)?;
        let signed = i64_pair::i64_signedness(self.table, desc.ty)?;
        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
        Some((k_lo, k_hi, signed))
    }

    pub fn is_split_i64_ptr(&self, ptr: ValueId) -> bool {
        let fields = &self.heap().split_i64_fields;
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
        if !self.byte_views.raw_byte_derefs() {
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
        ComponentSummary::conservative(
            ComponentByteView::from_mode(self.byte_views.mode()),
            self.heap().raw_alloc_reachable,
            self.has_int_to_ptr(),
            self.heap().world2_mode.is_all_raw(),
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
        !self.has_non_baseline_carrier
    }

    /// Whether any value in this function carries a non-baseline representation mark.
    #[inline]
    pub(super) const fn has_non_baseline_carrier(&self) -> bool {
        self.has_non_baseline_carrier
    }

    /// Whether this function contains any `Invoke` terminator.
    #[inline]
    pub(super) const fn has_invoke(&self) -> bool {
        self.has_invoke
    }

    /// Returns the active whole-program [`crate::analysis::heap::HeapPlan`] (conservative default
    /// when `None`).
    pub fn heap(&self) -> &'a crate::analysis::heap::HeapPlan {
        self.heap
            .unwrap_or(&crate::analysis::heap::DEFAULT_HEAP_PLAN)
    }

    /// Whether whole-program lossless UTF-16 JS-string container lowering (`Utf16StrPlan`) is active.
    #[inline]
    pub(super) fn utf16_str_enabled(&self) -> bool {
        self.heap().utf16_str_enabled
    }

    /// Whether `ty` is `[u16]` under active `Utf16StrPlan` (backed by a bare JS `string`).
    #[inline]
    pub(super) fn is_utf16_str_slice_ty(&self, ty: TypeId) -> bool {
        self.utf16_str_enabled() && crate::analysis::utf16_str::is_u16_slice_ty(self.table, ty)
    }

    /// Whole-program peeled non-ZST target pointee types cast out of ZST pointers, if available.
    pub(crate) fn erased_cast_targets(&self) -> Option<&'a BTreeSet<TypeId>> {
        self.erased_cast_info.erased_cast_targets()
    }

    /// Whole-program peeled ZST pointee types proven non-arithmetic across the program, if available.
    pub(crate) fn non_arith_zst_erasers(&self) -> Option<&'a BTreeSet<TypeId>> {
        self.erased_cast_info.non_arith_zst_erasers()
    }

    /// Returns the `PodFlatLayout` for `ty` (after peeling), if `ty` is flattened to a byte
    /// TypedArray under the active [`crate::plan::pod_flat::PodFlatPlan`].
    pub fn pod_flat_layout(&self, ty: TypeId) -> Option<&'a crate::plan::pod_flat::PodFlatLayout> {
        self.pod_flat?.get(self.table, ty)
    }

    pub(super) fn flat_i64_array(
        &self,
    ) -> Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan> {
        self.flat_i64_array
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
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(self.table, self.pod_flat, ty)
    }

    /// Returns `(signed, len)` when `ty` is a `[u8; N]`/`[i8; N]` array OR a flattened `PodFlat`
    /// struct/tuple.
    pub fn flat_byte_shape(&self, ty: TypeId) -> Option<(bool, u64)> {
        crate::plan::pod_flat::PodFlatPlan::flat_byte_shape(self.table, self.pod_flat, ty)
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
            pod_flat: self.pod_flat,
            flat_i64_array: self.flat_i64_array,
            split_i64_fields: Some(&self.heap().split_i64_fields),
            soa: self.soa,
            native_map_iters: self.native_map_iters,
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
        pod_codec::classify_pod_byte_dag_with_pod_flat(self.table, self.interns, ty, self.pod_flat)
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
            self.pod_flat,
        )
    }

    pub(super) fn classify_pod_elem_dag_auto(&self, agg_ty: TypeId) -> Option<(TypeId, u64, Expr)> {
        pod_codec::classify_pod_elem_dag_auto_with_pod_flat(
            self.table,
            self.interns,
            agg_ty,
            self.pod_flat,
        )
    }

    /// Returns the bitmask of parameters of `callee` proven safe to receive windowed chunk slices
    /// (`{ $b, $o, $l, $w: N }`), or `0` when absent.
    pub fn windowed_chunk_slice_param_mask(&self, callee: &str) -> u64 {
        self.windowed_chunk_slice_params
            .and_then(|map| map.get(callee))
            .copied()
            .unwrap_or(0)
    }

    /// Whether any reachable code can forge a numeric pointer `>= 4096`, requiring
    /// `NativeStrFromVec` to emit `__rt.resolve_addr`.
    pub fn has_int_to_ptr(&self) -> bool {
        self.has_int_to_ptr
    }

    /// Whether this lowering hoists BigInt constants.
    pub fn hoists_bigints(&self) -> bool {
        self.hoists_bigints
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
            Some(integer) if self.hoists_bigints => jsast::bigint(integer),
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

    /// The private module-scope sentinel expression (`$sn`) for [`EnumRepr::SentinelNiche`].
    #[expect(
        dead_code,
        reason = "sentinel helper exposed for SentinelNiche lowering tests"
    )]
    pub fn sentinel_none_expr(&self) -> Option<Expr> {
        value::sentinel_none_expr(self.table)
    }

    /// The private module-scope sentinel expression (`$se`) for `SentinelResult` flat returns.
    pub fn sentinel_err_expr(&self) -> Option<Expr> {
        self.active_abi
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
        } else {
            result
                .by_value_opt_ref_shape()
                .map(FlatVirtualCallShape::ByValueOptRef)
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
        if !self.emit_locs {
            return None;
        }
        let origin = self.origins?.origin(origin?)?;
        self.loc_of_fact(origin.source?)
    }

    /// The `Loc` of an explicit source fact carried by a semantic payload.
    pub fn loc_of_fact(&self, source: SourceFactId) -> Option<Loc> {
        if !self.emit_locs {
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
                        && shape.variant_valid(*variant, fields.len())
                        && fields.iter().all(|&f| self.byte_view(f).is_none()) =>
                    {
                        cands.insert(res, (shape.clone(), VirtualCandKind::Construct));
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields })
                        if shape.variant_valid(*variant, fields.len()) =>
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

    #[expect(
        clippy::too_many_lines,
        reason = "validates virtual niche payload unwrap and use-site eligibility for both VirtualNicheProduct and multi-lane VirtualSentinel sources"
    )]
    fn compute_virtual_niche_payloads(
        &self,
        sentinels: &BTreeMap<ValueId, VirtualSentinel>,
        virtuals: &BTreeMap<ValueId, VirtualNicheProduct>,
    ) -> BTreeSet<ValueId> {
        use crate::plan::abi_flat::{
            LaneComponent, NichePayloadShape, ProductNode, SentinelOkPayload,
        };
        use mires_jir_ssa::repr::{Proj, RCallee, RTerm};
        use mires_object::jir::semantic::{CastKind, DropGlue, UnaryOp};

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
                let is_tagged = matches!(payload, NichePayloadShape::Tagged(_));
                let is_slice = matches!(
                    payload,
                    NichePayloadShape::Product(ProductNode::Leaf { components, .. })
                        if components.as_slice()
                            == [
                                LaneComponent::Buffer,
                                LaneComponent::Offset,
                                LaneComponent::Length,
                            ]
                );
                let is_product = matches!(
                    payload,
                    NichePayloadShape::Product(ProductNode::Product { .. })
                );
                if !is_tagged && !is_slice && !is_product {
                    continue;
                }
                let x_ty = self.func.values[x].ty;
                let mut aliases = BTreeSet::from([x]);
                let mut ok = true;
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
                                if let Some(res) = use_op.result {
                                    if self.byte_view(res).is_some() {
                                        ok = false;
                                    } else {
                                        aliases.insert(res);
                                    }
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    if !ok || aliases.len() == before {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let target_matches_return = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .is_some_and(|res| {
                        res.ty == x_ty
                            && ((is_slice && res.is_slice())
                                || (is_tagged && res.tagged().is_some())
                                || (is_product && res.recursive().is_some()))
                    });
                for b in &self.func.blocks {
                    for use_op in b.all_ops() {
                        let mut uses_alias = false;
                        use_op.kind.for_each_use(|u| {
                            if aliases.contains(&u) {
                                uses_alias = true;
                            }
                        });
                        if !uses_alias {
                            continue;
                        }
                        let allowed = match &use_op.kind {
                            OpKind::Move(src) if aliases.contains(src) => true,
                            OpKind::Copy(src) if !needs_clone && aliases.contains(src) => true,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if aliases.contains(r) && path.is_empty() => true,
                            OpKind::Field { base, variant, .. } if aliases.contains(base) => {
                                if is_product {
                                    variant.is_none()
                                } else {
                                    is_tagged
                                }
                            }
                            OpKind::Discriminant(base) if is_tagged && aliases.contains(base) => {
                                true
                            }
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
                                kind:
                                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                                v,
                                to,
                                ..
                            } if is_slice
                                && aliases.contains(v)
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
                                if let Some(dst_vs) = sentinels.get(&agg_res) {
                                    if *variant == dst_vs.shape.ok_variant {
                                        if let SentinelOkPayload::Multi {
                                            field: ok_f,
                                            payload: dst_payload,
                                        } = &dst_vs.shape.ok_payload
                                        {
                                            return dst_payload == payload
                                                && fields.iter().enumerate().all(|(i, f)| {
                                                    !aliases.contains(f) || i as u32 == *ok_f
                                                });
                                        }
                                    }
                                }
                                if let Some(dst_vnp) = virtuals.get(&agg_res) {
                                    if *variant == dst_vnp.shape.some_variant
                                        && &dst_vnp.shape.payload == payload
                                    {
                                        return fields.iter().enumerate().all(|(i, f)| {
                                            !aliases.contains(f)
                                                || i as u32 == dst_vnp.shape.some_field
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
                                let Some(sig) =
                                    self.abi_plan().and_then(|abi| abi.call_signature(*item))
                                else {
                                    ok = false;
                                    break;
                                };
                                let positions: Vec<(usize, &crate::plan::abi_flat::FlatParam)> =
                                    sig.jir_param_positions().collect();
                                let mut forwarded = false;
                                for (pos, arg) in args.iter().enumerate() {
                                    if !aliases.contains(arg) {
                                        continue;
                                    }
                                    let Some((_, param)) =
                                        positions.iter().find(|(p, _)| *p == pos)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let matches = (is_slice && param.is_slice())
                                        || (is_tagged && param.tagged().is_some())
                                        || (is_product && param.recursive().is_some());
                                    if !matches {
                                        ok = false;
                                        break;
                                    }
                                    forwarded = true;
                                }
                                ok && forwarded
                            }
                            _ => false,
                        };
                        if !allowed {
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

    /// Marks single-lane (`Zst`/`Single` `Ok`, non-ZST `Err`) `VirtualSentinel` call results whose
    /// `Err` capture can safely be deferred from the call site to the `Err` branch of the
    /// immediately following `Switch(Discriminant(v))`.
    #[expect(
        clippy::too_many_lines,
        reason = "proves deferred $r1 capture soundness across call/invoke blocks, intervening pure ops, switch targets, and err-field reachability"
    )]
    fn mark_deferred_sentinel_captures(
        &self,
        sentinels: &mut BTreeMap<ValueId, VirtualSentinel>,
        call_values: &BTreeSet<ValueId>,
    ) {
        use crate::lower::plan::EdgeKey;
        use crate::plan::abi_flat::SentinelOkPayload;
        use mires_jir_ssa::repr::RTerm;
        use mires_object::jir::semantic::{ConstTree, DropGlue};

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
            let Some((call_block_u32, call_idx_u32)) = self.def_loc(v) else {
                continue;
            };
            let call_block = RBlockId(call_block_u32);
            let call_idx = call_idx_u32 as usize;
            let cb = &self.func.blocks[call_block];
            let (sw_block, scan_start, unwind_block) = if cb.is_invoke_op(call_idx) {
                let RTerm::Invoke { normal, unwind, .. } = &cb.term else {
                    continue;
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
                    continue;
                }
                (normal.block, 0usize, Some(unwind.block))
            } else if call_idx < cb.plain_ops.len() {
                (call_block, call_idx + 1, None)
            } else {
                continue;
            };

            let sb = &self.func.blocks[sw_block];
            let RTerm::Switch {
                scrut: d,
                scrut_ty,
                cases,
                default,
            } = &sb.term
            else {
                continue;
            };
            if !self.plan.tag_values.contains(d) {
                continue;
            }
            let Some((d_blk, d_idx)) = self.def_loc(*d) else {
                continue;
            };
            if RBlockId(d_blk) != sw_block
                || (d_idx as usize) < scan_start
                || (d_idx as usize) >= sb.plain_ops.len()
            {
                continue;
            }
            if !matches!(sb.plain_ops[d_idx as usize].kind, OpKind::Discriminant(base) if base == v)
            {
                continue;
            }

            // Every op between the call and `Switch(d)` must be pure, non-throwing, non-clobbering,
            // and must not use `v` except for `d = Discriminant(v)` or a no-op drop.
            let mut intervening_ok = true;
            for (i, op) in sb.plain_ops.iter().enumerate().skip(scan_start) {
                let pure_safe = matches!(
                    &op.kind,
                    OpKind::Discriminant(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Const(
                            ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Str(_)
                        )
                        | OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                );
                if !pure_safe {
                    intervening_ok = false;
                    break;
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
                    intervening_ok = false;
                    break;
                }
            }
            if !intervening_ok {
                continue;
            }

            // Verify `Switch(d)` separates `ok_variant` and `err_variant` onto distinct targets.
            let variants = value::enum_variants(self.table, vs.shape.ty);
            let Some(ok_vd) = variants.get(vs.shape.ok_variant as usize) else {
                continue;
            };
            let Some(err_vd) = variants.get(vs.shape.err_variant as usize) else {
                continue;
            };
            let Some((_, bits)) = self.table.int_info(*scrut_ty) else {
                continue;
            };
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
                continue;
            }

            // Audit every use of `d` and `v` across the entire function.
            let mut uses_ok = true;
            let mut err_used = false;
            let mut err_field_blocks = BTreeSet::new();
            for (bi, blk) in self.func.blocks.iter_enumerated() {
                for op in blk.all_ops() {
                    op.kind.for_each_use(|u| {
                        if u == *d {
                            uses_ok = false;
                        }
                    });
                    let mut uses_v = false;
                    op.kind.for_each_use(|u| {
                        if u == v {
                            uses_v = true;
                        }
                    });
                    if uses_v {
                        match &op.kind {
                            OpKind::Discriminant(base)
                                if *base == v && op.result == Some(*d) && bi == sw_block => {}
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
                            _ => {
                                uses_ok = false;
                            }
                        }
                    }
                    if !uses_ok {
                        break;
                    }
                }
                if !uses_ok {
                    break;
                }
                // `v` must never appear in any terminator (no Phi flow, no direct Return/Throw).
                blk.term.for_each_use(|u| {
                    if u == v {
                        uses_ok = false;
                    }
                    if u == *d {
                        let is_the_switch = bi == sw_block
                            && matches!(&blk.term, RTerm::Switch { scrut, .. } if *scrut == *d)
                            && blk.term.edges().iter().all(|(_, args)| !args.contains(d));
                        if !is_the_switch {
                            uses_ok = false;
                        }
                    }
                });
                if !uses_ok {
                    break;
                }
            }
            if !uses_ok {
                continue;
            }

            // Prove no `Field(v, err_variant, err_field)` is reachable without taking the `Err` edge.
            if !err_field_blocks.is_empty() {
                if err_field_blocks.contains(&call_block) || err_field_blocks.contains(&sw_block) {
                    continue;
                }
                let mut visited = BTreeSet::new();
                let mut stack = vec![ok_target];
                if let Some(ub) = unwind_block {
                    stack.push(ub);
                }
                let mut reachable_from_non_err = false;
                while let Some(cur) = stack.pop() {
                    if cur == call_block || !visited.insert(cur) {
                        continue;
                    }
                    if err_field_blocks.contains(&cur) {
                        reachable_from_non_err = true;
                        break;
                    }
                    if let Some(b) = self.func.blocks.get(cur) {
                        b.term.for_each_target(|t| {
                            if t.block != call_block && !visited.contains(&t.block) {
                                stack.push(t.block);
                            }
                        });
                    }
                }
                if reachable_from_non_err {
                    continue;
                }
            }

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
    /// Constructs a lowering context with all whole-program driver and analysis plans upfront.
    pub fn with_plans(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        plans: ProgramPlans<'a>,
    ) -> Self {
        Self::with_plans_inner(func, plan, table, interns, opts, summary, plans, None)
    }

    /// Constructs a lowering context for an explicit [`crate::lower::LoweringPhase`], disabling
    /// `Stmt::Loc` markers outside [`crate::lower::LoweringPhase::Final`].
    #[expect(
        clippy::too_many_arguments,
        reason = "phase-aware wrapper around with_plans until phase moves into ProgramPlans"
    )]
    pub(crate) fn with_plans_for_phase(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        plans: ProgramPlans<'a>,
        phase: crate::lower::LoweringPhase<'_>,
    ) -> Self {
        Self::with_plans_inner(
            func,
            plan,
            table,
            interns,
            opts,
            summary,
            plans,
            Some(phase),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "internal helper shared by with_plans and with_plans_for_phase with fused feature scan"
    )]
    fn with_plans_inner(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        plans: ProgramPlans<'a>,
        phase: Option<crate::lower::LoweringPhase<'_>>,
    ) -> Self {
        let emit_locs = opts.source_map && phase.is_none_or(crate::lower::LoweringPhase::is_final);

        // Single pass over `func.values` with single `table.get(ty)` per unique type (plus 1-entry
        // consecutive-type cache) to populate `value_flags` and collect cheap per-function gates.
        let mut value_flags = IndexVec::from_elem(0u16, func.values.len());
        let mut has_non_baseline_carrier = false;
        let mut has_u32_value = false;
        let mut has_i64_values = false;
        let mut has_i128_values = false;
        let mut has_i64_analysis_seed = false;
        let flat_plan = plans.flat_i64_array.filter(|fp| !fp.is_empty());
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
            if let Some(int) = desc.js.int {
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
                            || value::pointee_of(table, ty).is_some_and(|pt| {
                                fp.contains(table, pt) || i64_pair::is_i64(table, pt)
                            })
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
                has_non_baseline_carrier = true;
            }
            let ty = v.ty;
            let (flags, is_u32, is_i64_seed) = match last_ty {
                Some((prev_ty, pf, pu, ps)) if prev_ty == ty => (pf, pu, ps),
                _ => {
                    let res = classify_ty(ty, !has_i64_analysis_seed);
                    last_ty = Some((ty, res.0, res.1, res.2));
                    res
                }
            };
            value_flags[ValueId(vi as u32)] = flags;
            if is_u32 {
                has_u32_value = true;
            }
            if (flags & VF_I128) != 0 {
                has_i128_values = true;
            }
            if (flags & VF_I64) != 0 {
                has_i64_values = true;
                has_i64_analysis_seed = true;
            } else if is_i64_seed {
                has_i64_analysis_seed = true;
            }
        }

        let mut has_boxed_cell = false;
        for c in &func.cells {
            if c.boxed {
                has_boxed_cell = true;
            }
            if !has_i64_analysis_seed {
                let (_, _, is_i64_seed) = match last_ty {
                    Some((prev_ty, pf, pu, ps)) if prev_ty == c.ty => (pf, pu, ps),
                    _ => {
                        let res = classify_ty(c.ty, true);
                        last_ty = Some((c.ty, res.0, res.1, res.2));
                        res
                    }
                };
                if is_i64_seed {
                    has_i64_analysis_seed = true;
                }
            }
        }

        // Fused `defs` + per-op feature pass over `func.blocks`.
        let abi_plan = plans.active_abi.map(crate::lower::ActiveAbi::plan);
        let target_abi = plans.active_abi.and_then(crate::lower::ActiveAbi::target);
        let bstr_check = plans.str_repr.is_bytes()
            && crate::opt::pass_config::PassConfig::from_opts(opts).bstr_opt();
        let check_map_keys = opts.is_optimized() && has_boxed_cell;
        let mut defs = IndexVec::from_elem(None, func.values.len());
        let mut has_invoke = false;
        let mut has_overflow_binary = false;
        let mut has_ptr_to_int_candidate = false;
        let mut has_compare_bytes = false;
        let mut has_any_call = false;
        let mut has_i64_binary = false;
        let mut has_bswap = false;
        let mut has_byte_view_seed =
            bstr_check && target_abi.is_some_and(|sig| !sig.byte_str_jir_positions().is_empty());
        let mut has_map_call = false;
        for (b, block) in func.blocks.iter().enumerate() {
            if matches!(block.term, mires_jir_ssa::repr::RTerm::Invoke { .. }) {
                has_invoke = true;
            }
            for (i, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    if result.0 as usize >= defs.len() {
                        defs.resize(result.0 as usize + 1, None);
                    }
                    defs[result] = Some((b as u32, i as u32));
                    if matches!(
                        op.kind,
                        OpKind::BorrowView { .. }
                            | OpKind::RawView { .. }
                            | OpKind::SliceView { .. }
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
                    ) if bstr_check && !has_byte_view_seed && op.result.is_some() => {
                        has_byte_view_seed = true;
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
                            has_overflow_binary = true;
                        }
                        if !has_i64_binary && op.result.is_some() && i64_pair::is_i64(table, *ty) {
                            has_i64_binary = true;
                        }
                    }
                    OpKind::Cast { kind, .. } if op.result.is_some() => {
                        use mires_object::jir::semantic::CastKind;
                        if matches!(
                            kind,
                            CastKind::PointerExposeProvenance | CastKind::Transmute
                        ) {
                            has_ptr_to_int_candidate = true;
                        }
                        if bstr_check
                            && !has_byte_view_seed
                            && matches!(
                                kind,
                                CastKind::Transmute
                                    | CastKind::PtrToPtr
                                    | CastKind::PointerCoercion
                            )
                        {
                            has_byte_view_seed = true;
                        }
                    }
                    OpKind::RawView {
                        root: mires_jir_ssa::repr::Root::Value(_),
                        path,
                        mutable: false,
                    } if bstr_check
                        && !has_byte_view_seed
                        && op.result.is_some()
                        && path.as_slice() == [mires_jir_ssa::repr::Proj::Deref] =>
                    {
                        has_byte_view_seed = true;
                    }
                    OpKind::Intrinsic {
                        name, types, args, ..
                    } => {
                        if !has_bswap && interns.str(*name) == Some("bswap") {
                            has_bswap = true;
                        }
                        if !has_compare_bytes
                            && args.len() == 3
                            && op.result.is_some()
                            && interns.str(*name) == Some("compare_bytes")
                        {
                            has_compare_bytes = true;
                        }
                        if op.result.is_some() && args.len() == 1 {
                            has_ptr_to_int_candidate = true;
                            if bstr_check && !has_byte_view_seed && types.len() == 2 {
                                has_byte_view_seed = true;
                            }
                        }
                    }
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        has_any_call = true;
                        if check_map_keys
                            && !has_map_call
                            && map_key_call_idx(callee, semantic, interns).is_some()
                        {
                            has_map_call = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let carried_pairs = if has_overflow_binary {
            rvalue::carried_overflow_pairs(func, table)
        } else {
            BTreeMap::new()
        };
        let effective_heap = plans
            .heap
            .unwrap_or(&crate::analysis::heap::DEFAULT_HEAP_PLAN);
        let mut nested_clone = plans.nested_clone;
        if effective_heap.native_string_enabled {
            nested_clone.native_string = true;
        }
        if effective_heap.native_vec_enabled {
            nested_clone.native_vec = true;
        }
        let byte_string_views_map = if has_byte_view_seed {
            compute_byte_string_views(func, plan, table, interns, target_abi, abi_plan)
        } else {
            BTreeMap::new()
        };
        let ptr_to_int = if has_ptr_to_int_candidate {
            ptr::analyze_ptr_to_int(
                func,
                plan,
                table,
                interns,
                &defs,
                &byte_string_views_map,
                &carried_pairs,
                plans.byte_views,
            )
        } else {
            ptr::PtrToIntAnalysis::default()
        };
        let byte_string_views = if let Some((&last, _)) = byte_string_views_map.last_key_value() {
            let mut dense = IndexVec::from_elem(None, (last.0 as usize + 1).max(func.values.len()));
            for (v, bv) in byte_string_views_map {
                dense[v] = Some(bv);
            }
            dense
        } else {
            IndexVec::new()
        };
        let scalar_compare_eq = if has_compare_bytes {
            ptr::analyze_scalar_compare_eq(
                func,
                plan,
                table,
                interns,
                opts,
                effective_heap,
                plans.byte_views,
                &defs,
                &byte_string_views,
            )
        } else {
            ptr::ScalarCompareEqAnalysis::default()
        };
        let (unboxed_map_key_cells, unboxed_map_key_views) = if has_map_call {
            compute_unboxed_map_keys(func, plan, table, interns)
        } else {
            (IndexVec::new(), IndexVec::new())
        };
        // Run `i128_limbs` analysis BEFORE `i64_pair` analysis so `64 <-> 128` casts with a
        // limb-lowered 128-bit partner keep the 64-bit side in `i64_pair` instead of `bigint_native`.
        let i128_analysis = if has_i128_values && i128_limbs::i128_limbs_enabled(opts) {
            i128_limbs::analyze_i128_function(func, table, interns, &defs, &carried_pairs)
        } else {
            i128_limbs::I128FuncAnalysis::default()
        };
        let has_i128_limbs = i128_analysis.has_any_limbs;
        for (v, &bit) in i128_analysis.limb_values.iter_enumerated() {
            if bit {
                set_value_flag(&mut value_flags, v, VF_I128_LIMBS);
            }
        }
        let i64_analysis = if !carried_pairs.is_empty() || has_i64_analysis_seed || has_bswap {
            i64_pair::analyze_i64_function_with_flat(
                func,
                plan,
                table,
                interns,
                &defs,
                &carried_pairs,
                abi_plan,
                target_abi,
                plans.flat_i64_array,
                has_i128_limbs.then_some(&i128_analysis.limb_values),
                &effective_heap.split_i64_fields,
            )
        } else {
            i64_pair::I64FuncAnalysis::default()
        };
        for (v, &bit) in i64_analysis.bigint_native.iter_enumerated() {
            if bit {
                set_value_flag(&mut value_flags, v, VF_BIGINT_NATIVE);
            }
        }
        let local_u32_ta = if has_u32_value {
            let range_smi_i31 = if opts.is_optimized() {
                crate::opt::range::nonneg_i31_u32_values(func, table, interns, plans.bounds_facts)
            } else {
                BTreeSet::new()
            };
            let i64_pair_values: IndexVec<ValueId, bool> = value_flags
                .iter()
                .map(|&f| (f & (VF_I64 | VF_BIGINT_NATIVE)) == VF_I64)
                .collect();
            let u32_analysis = rvalue::compute_u32_reprs(&rvalue::U32ReprInputs {
                func,
                table,
                interns,
                defs: &defs,
                carried_pairs: &carried_pairs,
                smi_u32_fields: &effective_heap.smi_u32_fields,
                range_smi_i31: &range_smi_i31,
                i64_pair_values: &i64_pair_values,
                i128_limb_values: &i128_analysis.limb_values,
                fused_be_bytes: &i64_analysis.fused_be_bytes,
                native_vec_enabled: effective_heap.native_vec_enabled,
                optimized: opts.is_optimized(),
            });
            for (v, &repr) in u32_analysis.reprs.iter_enumerated() {
                if repr != word32::U32Repr::Uint32 {
                    set_value_flag(&mut value_flags, v, repr.to_flag_bits());
                }
            }
            u32_analysis.local_ta
        } else {
            rvalue::LocalU32TypedArrays::default()
        };
        for &v in &plan.inline {
            set_value_flag(&mut value_flags, v, VF_INLINE);
        }
        let soa_boxed_cells = plans
            .soa
            .filter(|s| !s.is_empty())
            .map(|soa_plan| compute_soa_boxed(func, table, &mut value_flags, soa_plan))
            .unwrap_or_default();
        let value_names = if let Some((&last, _)) = plan.names.last_key_value() {
            let mut names = IndexVec::from_elem(None, (last.0 as usize + 1).max(func.values.len()));
            for (&v, name) in &plan.names {
                names[v] = Some(name.as_str());
            }
            names
        } else {
            IndexVec::new()
        };
        let cell_names = if let Some((&last, _)) = plan.cell_names.last_key_value() {
            let mut names = IndexVec::from_elem(None, (last.0 as usize + 1).max(func.cells.len()));
            for (&c, name) in &plan.cell_names {
                names[c] = Some(name.as_str());
            }
            names
        } else {
            IndexVec::new()
        };
        let has_i64_ops = has_i64_values
            || has_i64_binary
            || !i64_analysis.null_niche_i64.values.is_empty()
            || !i64_analysis.fused_be_bytes.is_empty()
            || !i64_analysis.pair_arrays.is_empty();
        let has_ptr_to_int_ops = !ptr_to_int.skipped_aliases.is_empty()
            || !ptr_to_int.roots.is_empty()
            || !ptr_to_int.addr_diffs.is_empty()
            || !ptr_to_int.addr_zero_eqs.is_empty();
        let utf16_chains = if effective_heap.utf16_str_enabled {
            crate::analysis::utf16_str::analyze_func_utf16_chains(func, table, interns)
        } else {
            crate::analysis::utf16_str::Utf16FuncChains::default()
        };
        let has_scalar_compare_eq_skipped = !scalar_compare_eq.skipped_ops.is_empty();
        let scalar_entries =
            map_entry::ScalarEntryPlan::analyze(func, table, interns, plans.map_inline_ops);
        let fn_ptr_world = plans.heap.and_then(|hp| {
            let pw = hp.ptr_world()?;
            let item_id = summary.key.item?;
            Some(pw.resolve_func(item_id, func, interns, plans.items, hp))
        });
        let mut ident_ptr_world: BTreeMap<String, crate::analysis::ptr_world::ComponentSummary> =
            BTreeMap::new();
        let mut boxed_cell_ident_names: BTreeSet<String> = BTreeSet::new();
        if let Some(ref fpw) = fn_ptr_world {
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
        let mut loc_files: BTreeMap<StrId, Arc<str>> = BTreeMap::new();
        if emit_locs {
            if let Some(origins) = plans.origins {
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
        JsCx {
            env: LowerEnv {
                func,
                plan,
                table,
                interns,
                opts,
                summary,
                origins: plans.origins,
                origin_object: plans.origin_object,
                lazy_origins: std::cell::OnceCell::new(),
                items: plans.items,
                drop_glue: plans.drop_glue,
                vtables: plans.vtables,
                vtable_pics: plans.vtable_pics,
                active_abi: plans.active_abi,
                call_retargets: plans.call_retargets,
                hoists_bigints: plans.hoists_bigints,
                byte_views: plans.byte_views,
                heap: plans.heap,
                windowed_chunk_slice_params: plans.windowed_chunk_slice_params,
                has_int_to_ptr: plans.has_int_to_ptr,
                soa: plans.soa,
                pod_flat: plans.pod_flat,
                rc_cell_ops: plans.rc_cell_ops,
                map_inline_ops: plans.map_inline_ops,
                native_map_iters: plans.native_map_iters,
                flat_i64_array: plans.flat_i64_array,
                nested_clone,
                ascii: plans.ascii,
                str_repr: plans.str_repr,
                track_alloc_origins: plans.track_alloc_origins,
                track_panic_unwind: plans.track_panic_unwind,
                emit_locs,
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
                unboxed_map_key_cells,
                unboxed_map_key_views,
                erased_cast_info: ErasedCastInfo::Conservative,
                i64_analysis,
                i128_analysis,
                has_non_baseline_carrier,
                has_invoke,
                has_any_call,
                has_i64_values,
                has_i64_ops,
                has_i128_limbs,
                has_ptr_to_int_ops,
                has_scalar_compare_eq_skipped,
                utf16_chains,
                soa_boxed_cells,
                scalar_entries,
                fn_ptr_world,
                ident_ptr_world,
                boxed_cell_ident_names,
            },
            state: EmitState::default(),
        }
    }

    /// Attaches whole-program ZST-erasure facts (`ErasedCastInfo`) to this lowering context.
    pub(crate) fn set_erased_cast_info(&mut self, info: ErasedCastInfo<'a>) {
        self.env.erased_cast_info = info;
    }

    /// Attaches whole-program ZST-to-non-ZST cast targets for selective `__rt.note_prefix`
    /// elision (`None` restores the conservative default).
    #[cfg(test)]
    pub(crate) fn set_erased_cast_targets(&mut self, targets: Option<&'a BTreeSet<TypeId>>) {
        self.env.erased_cast_info =
            targets.map_or(ErasedCastInfo::Conservative, ErasedCastInfo::TargetsOnly);
    }

    /// Attaches full whole-program ZST-erasure facts (`erased_cast_targets` +
    /// `non_arith_zst_erasers`, `None` restores the conservative default).
    #[cfg(test)]
    pub(crate) fn set_erased_cast_facts(
        &mut self,
        facts: Option<&'a ptr::cast_aggregate::ErasedCastFacts>,
    ) {
        self.env.erased_cast_info =
            facts.map_or(ErasedCastInfo::Conservative, ErasedCastInfo::Facts);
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
        Self::with_plans(
            func,
            plan,
            table,
            interns,
            opts,
            summary,
            ProgramPlans {
                origins,
                ..ProgramPlans::for_opts(opts)
            },
        )
    }

    #[cfg(test)]
    pub fn with_soa(mut self, soa: Option<&'a crate::plan::soa_vec::SoaPlan>) -> Self {
        self.env.soa = soa;
        for f in &mut self.env.value_flags {
            *f &= !VF_SOA_BOXED;
        }
        self.env.soa_boxed_cells = soa
            .filter(|s| !s.is_empty())
            .map(|soa_plan| {
                compute_soa_boxed(
                    self.env.func,
                    self.env.table,
                    &mut self.env.value_flags,
                    soa_plan,
                )
            })
            .unwrap_or_default();
        self
    }

    #[cfg(test)]
    #[expect(
        dead_code,
        reason = "PodFlat test builder helper for JS op lowering unit tests"
    )]
    pub fn with_pod_flat(
        mut self,
        pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    ) -> Self {
        self.env.pod_flat = pod_flat;
        self.env.scalar_compare_eq = ptr::analyze_scalar_compare_eq(
            self.env.func,
            self.env.plan,
            self.env.table,
            self.env.interns,
            self.env.opts,
            self.env.heap(),
            self.env.byte_views,
            &self.env.defs,
            &self.env.byte_string_views,
        );
        self.env.has_scalar_compare_eq_skipped = !self.env.scalar_compare_eq.skipped_ops.is_empty();
        self.env.utf16_chains = if self.env.heap().utf16_str_enabled {
            crate::analysis::utf16_str::analyze_func_utf16_chains(
                self.env.func,
                self.env.table,
                self.env.interns,
            )
        } else {
            crate::analysis::utf16_str::Utf16FuncChains::default()
        };
        self.state.direct_ref_copy_casts = None;
        self.state.pod_flat_alias_fields = None;
        self
    }

    /// The same context, carrying the whole-program Tier A typed-heap and `_boxes` plan.
    #[cfg(test)]
    pub fn with_heap(mut self, heap: Option<&'a crate::analysis::heap::HeapPlan>) -> Self {
        self.env.heap = heap;
        if self.env.heap().native_string_enabled {
            self.env.nested_clone.native_string = true;
        }
        if self.env.heap().native_vec_enabled {
            self.env.nested_clone.native_vec = true;
        }
        for slot in &mut self.env.value_flags {
            *slot &= !word32::U32Repr::FLAG_MASK;
        }
        let range_smi_i31 = if self.env.opts.is_optimized() {
            crate::opt::range::nonneg_i31_u32_values(
                self.env.func,
                self.env.table,
                self.env.interns,
                None,
            )
        } else {
            BTreeSet::new()
        };
        let i64_pair_values: IndexVec<ValueId, bool> = self
            .env
            .value_flags
            .iter()
            .map(|&f| (f & (VF_I64 | VF_BIGINT_NATIVE)) == VF_I64)
            .collect();
        let u32_analysis = rvalue::compute_u32_reprs(&rvalue::U32ReprInputs {
            func: self.env.func,
            table: self.env.table,
            interns: self.env.interns,
            defs: &self.env.defs,
            carried_pairs: &self.env.carried_pairs,
            smi_u32_fields: &self.env.heap().smi_u32_fields,
            range_smi_i31: &range_smi_i31,
            i64_pair_values: &i64_pair_values,
            i128_limb_values: &self.env.i128_analysis.limb_values,
            fused_be_bytes: &self.env.i64_analysis.fused_be_bytes,
            native_vec_enabled: self.env.heap().native_vec_enabled,
            optimized: self.env.opts.is_optimized(),
        });
        for (v, &repr) in u32_analysis.reprs.iter_enumerated() {
            if repr != word32::U32Repr::Uint32 {
                set_value_flag(&mut self.env.value_flags, v, repr.to_flag_bits());
            }
        }
        self.env.local_u32_ta = u32_analysis.local_ta;
        self.env.scalar_compare_eq = ptr::analyze_scalar_compare_eq(
            self.env.func,
            self.env.plan,
            self.env.table,
            self.env.interns,
            self.env.opts,
            self.env.heap(),
            self.env.byte_views,
            &self.env.defs,
            &self.env.byte_string_views,
        );
        self.env.has_scalar_compare_eq_skipped = !self.env.scalar_compare_eq.skipped_ops.is_empty();
        self.env.utf16_chains = if self.env.heap().utf16_str_enabled {
            crate::analysis::utf16_str::analyze_func_utf16_chains(
                self.env.func,
                self.env.table,
                self.env.interns,
            )
        } else {
            crate::analysis::utf16_str::Utf16FuncChains::default()
        };
        self.state.direct_ref_copy_casts = None;
        self.state.direct_swap_bare_args = None;
        self.state.ptr_use_index = None;
        self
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
        if !heap.is_unregistered_typed_heap() || !self.env.byte_views.proxy_free() {
            return false;
        }
        let env = &self.env;
        self.state
            .direct_ref_copy_casts
            .get_or_insert_with(|| {
                crate::analysis::heap::direct_ref_copy_one_casts_with_pod_flat(
                    env.func,
                    env.table,
                    env.interns,
                    env.pod_flat,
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
        if !self.env.track_alloc_origins {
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
    /// expression (identifier or primitive literal) that is free and side-effect-free to re-read.
    pub fn bind_atom(&mut self, expr: Expr, stmts: &mut Vec<Stmt>) -> Expr {
        if ast_util::is_simple_atom(&expr) {
            expr
        } else {
            let (bind, id) = self.temp(expr);
            stmts.push(bind);
            id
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
        if self.env.has_any_call {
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
    use crate::lower::LoweringPhase;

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
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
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

        let opts = crate::opts::Opts {
            source_map: true,
            ..crate::opts::Opts::default()
        };
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);

        let build_cx = JsCx::with_plans_for_phase(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans::for_opts(&opts),
            LoweringPhase::BuildOnly,
        );
        assert!(build_cx.loc_of_fact(fact).is_none());

        let final_cx = JsCx::with_plans_for_phase(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans::for_opts(&opts),
            LoweringPhase::Final {
                abi: None,
                bigints: None,
            },
        );
        let loc = final_cx
            .loc_of_fact(fact)
            .expect("Final phase with source_map=true must emit locs");
        assert_eq!(loc.file.as_ref(), "probe.rs");
        assert_eq!(loc.line, 7);
        assert_eq!(loc.col, 2);
    }
}
