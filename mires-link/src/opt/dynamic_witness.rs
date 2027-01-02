//! Opt-in dynamic shadow witness verification (`MIRES_DYNAMIC_WITNESS=1`).
//!
//! When enabled, optimizer, planning, and lowering passes (`opt::range` BCE, `opt::gvn`,
//! `opt::licm`, `opt::slice_forward`, `plan::abi_flat`, `plan::enum_repr`, `plan::pod_flat`,
//! `opt::dead_static_once`, pure `JsString` opts, monomorphized `slice_sort`, and scalar
//! `compare_bytes`) materialize their proof claims as cold runtime checks into an uncatchable
//! trap (`__rt.js_abort(...)` + `RTerm::Unreachable`, or direct `RTerm::Unreachable` when
//! `"js_abort"` is absent from the CGU's immutable `Interns`). Both forms throw an
//! `__rt.abort_error` that `js_catch_unwind` cannot swallow.
//!
//! Strictly inert when `MIRES_DYNAMIC_WITNESS` is unset or falsy.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_runtime::rt_helper::ShimHelper;

use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, Carrier, Func, Op, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root,
    SwitchCase, ValueDef, ValueId,
};
use crate::jir::semantic::{BinaryOp, CallSemantic, ConstTree, TypeId, UnaryOp};
use crate::jir::types::{
    AdtKind, EnumTagLayout, IntWidth, SpecializedEnumRepr, TypeKind, TypeTable, VariantDescriptor,
};
use crate::jir::OriginId;

#[cfg(test)]
std::thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Test-only RAII scope guard toggling dynamic shadow witnesses on the current thread without
/// racing concurrent unit tests or mutating process environment variables.
#[cfg(test)]
pub struct ScopedDynamicWitness {
    prev: Option<bool>,
}

#[cfg(test)]
impl ScopedDynamicWitness {
    pub fn enable() -> Self {
        Self::set(Some(true))
    }

    pub fn disable() -> Self {
        Self::set(Some(false))
    }

    fn set(next: Option<bool>) -> Self {
        let prev = TEST_OVERRIDE.with(|cell| cell.replace(next));
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for ScopedDynamicWitness {
    fn drop(&mut self) {
        let prev = self.prev.take();
        TEST_OVERRIDE.with(|cell| cell.set(prev));
    }
}

/// Whether `MIRES_DYNAMIC_WITNESS` dynamic shadow check emission is enabled.
///
/// Strictly `false` by default (zero overhead when unset or `"0"` / `"false"`).
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(override_val) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return override_val;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::DynamicWitness))
}

/// Which optimizer/planner/lowering pass emitted a dynamic shadow witness check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WitnessPass {
    Bce,
    Gvn,
    Licm,
    SliceForward,
    AbiFlat,
    EnumRepr,
    PodFlat,
    StaticFold,
    JsString,
    SliceSort,
    ScalarCmp,
    NativeRc,
    NativeVec,
    SoaVec,
}

impl WitnessPass {
    pub const fn short_message(self) -> &'static str {
        match self {
            Self::Bce => "dynamic witness [bce]",
            Self::Gvn => "dynamic witness [gvn]",
            Self::Licm => "dynamic witness [licm]",
            Self::SliceForward => "dynamic witness [slice_forward]",
            Self::AbiFlat => "dynamic witness [abi_flat]",
            Self::EnumRepr => "dynamic witness [enum_repr]",
            Self::PodFlat => "dynamic witness [pod_flat]",
            Self::StaticFold => "dynamic witness [static_fold]",
            Self::JsString => "dynamic witness [js_string]",
            Self::SliceSort => "dynamic witness [slice_sort]",
            Self::ScalarCmp => "dynamic witness [scalar_cmp]",
            Self::NativeRc => "dynamic witness [native_rc]",
            Self::NativeVec => "dynamic witness [native_vec]",
            Self::SoaVec => "dynamic witness [soa_vec]",
        }
    }

    pub const fn default_message(self) -> &'static str {
        match self {
            Self::Bce => "dynamic witness [bce]: bounds-check elision violated",
            Self::Gvn => "dynamic witness [gvn]: forwarded load mismatch",
            Self::Licm => "dynamic witness [licm]: hoisted read mutated",
            Self::SliceForward => {
                "mires dynamic witness [slice_forward]: forwarded slice view violated"
            }
            Self::AbiFlat => "mires dynamic witness [abi_flat]: flat ABI invariant violated",
            Self::EnumRepr => {
                "mires dynamic witness [enum_repr]: specialized enum repr invariant violated"
            }
            Self::PodFlat => {
                "mires dynamic witness [pod_flat]: flattened POD array invariant violated"
            }
            Self::StaticFold => "mires dynamic witness [static_fold]: folded static value mutated",
            Self::JsString => {
                "mires dynamic witness [js_string]: pure JsString assumption violated"
            }
            Self::SliceSort => {
                "mires dynamic witness [slice_sort]: monomorphized slice_sort invariant violated"
            }
            Self::ScalarCmp => {
                "mires dynamic witness [scalar_cmp]: scalar compare_bytes invariant violated"
            }
            Self::NativeRc => {
                "mires dynamic witness [native_rc]: NativeRc refcount invariant violated"
            }
            Self::NativeVec => {
                "mires dynamic witness [native_vec]: NativeVec storage invariant violated"
            }
            Self::SoaVec => "mires dynamic witness [soa_vec]: SoA Vec column invariant violated",
        }
    }

    /// Deterministic diagnostic tag passed to `__rt.js_abort` when no string message is interned:
    /// `1_000_000+` for BCE, `2_000_000+` for GVN, `3_000_000+` for LICM, `4_000_000+` for
    /// SliceForward, `5_000_000+` for AbiFlat, `6_000_000+` for EnumRepr, `7_000_000+` for
    /// PodFlat, `8_000_000+` for StaticFold, `9_000_000+` for JsString, `10_000_000+` for
    /// SliceSort, `11_000_000+` for ScalarCmp, `12_000_000+` for NativeRc, `13_000_000+` for
    /// NativeVec, `14_000_000+` for SoaVec (scaled for narrower integer types).
    pub const fn numeric_code(self, site_id: u32, bytes: u8) -> u128 {
        let prefix: u128 = match self {
            Self::Bce => 1,
            Self::Gvn => 2,
            Self::Licm => 3,
            Self::SliceForward => 4,
            Self::AbiFlat => 5,
            Self::EnumRepr => 6,
            Self::PodFlat => 7,
            Self::StaticFold => 8,
            Self::JsString => 9,
            Self::SliceSort => 10,
            Self::ScalarCmp => 11,
            Self::NativeRc => 12,
            Self::NativeVec => 13,
            Self::SoaVec => 14,
        };
        match bytes {
            4.. => prefix * 1_000_000 + (site_id as u128 % 1_000_000),
            2 => prefix * 1_000 + (site_id as u128 % 1_000),
            _ => prefix,
        }
    }
}

/// Builds `if (!(cond)) { __rt.js_abort("mires dynamic witness [<pass>]: <detail>"); }` for
/// JS-lowering-level dynamic shadow checks.
pub fn js_shadow_abort_stmt(pass: WitnessPass, detail: &str, cond: jsast::Expr) -> jsast::Stmt {
    let msg = format!("mires {}: {detail}", pass.short_message());
    jsast::if_(
        jsast::not(cond),
        vec![jsast::expr_stmt(jsast::rt_call(
            ShimHelper::JsAbort.js_name(),
            vec![jsast::string(msg)],
        ))],
    )
}

/// Builds `(cond ? 0 : __rt.js_abort("mires dynamic witness [<pass>]: <detail>"))` for
/// expression-position JS-lowering dynamic shadow checks.
pub fn js_shadow_abort_expr(pass: WitnessPass, detail: &str, cond: jsast::Expr) -> jsast::Expr {
    let msg = format!("mires {}: {detail}", pass.short_message());
    jsast::cond(
        cond,
        jsast::num(0.0),
        jsast::rt_call(ShimHelper::JsAbort.js_name(), vec![jsast::string(msg)]),
    )
}

/// A bounds-check `Assert` eliminated by `opt::range` scheduled for post-witness materialization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BceShadowSite {
    pub block: RBlockId,
    pub insert_at: usize,
    pub cond: ValueId,
    pub index: ValueId,
    pub length: ValueId,
    pub origin: OriginId,
}

/// Single-use helper op (such as an immutable `BorrowView`) cloned alongside a shadow re-read.
#[derive(Clone, Debug)]
pub struct ClonedHelper {
    pub orig_val: ValueId,
    pub kind: OpKind,
    pub ty: TypeId,
    pub origin: OriginId,
}

/// Payload for emitting a fresh scalar read (and optional single-use helper) before comparison.
#[derive(Clone, Debug)]
pub struct EmitReadSpec {
    pub helper: Option<ClonedHelper>,
    pub read_kind: OpKind,
}

/// Payload for emitting a fresh scalar read preceded by a topologically ordered chain of cloned
/// helper ops (such as `BorrowView -> Deref -> Field`).
#[derive(Clone, Debug)]
pub struct EmitReadChainSpec {
    pub helpers: Vec<ClonedHelper>,
    pub read_kind: OpKind,
}

/// Source of the live slice value whose `PtrMetadata` length is compared against a forwarded or
/// hoisted slice's `PtrMetadata`.
#[derive(Clone, Debug)]
pub enum SliceSource {
    /// Existing live slice SSA value already defined in the block.
    Existing(ValueId),
    /// Re-emit a slice-producing op preceded by a topologically ordered chain of cloned helpers.
    Emit {
        helpers: Vec<ClonedHelper>,
        kind: OpKind,
    },
}

/// Payload for comparing `PtrMetadata(live_slice) == PtrMetadata(expected_slice)`.
#[derive(Clone, Debug)]
pub struct EmitSliceLenSpec {
    pub source: SliceSource,
    pub slice_ty: TypeId,
}

/// Source of the live ("actual") scalar value checked against an optimizer-forwarded value.
#[derive(Clone, Debug)]
pub enum ActualSource {
    /// Existing SSA value already defined in the block (e.g. a kept GVN load).
    Existing(ValueId),
    /// Emit a fresh read (plus optional helper op) right before the shadow comparison.
    EmitRead(Box<EmitReadSpec>),
    /// Emit a fresh read preceded by a topologically ordered chain of helper ops.
    EmitReadChain(Box<EmitReadChainSpec>),
    /// Compare `PtrMetadata(live_slice)` against `PtrMetadata(expected)` (where `expected` is a
    /// slice or `&str` reference).
    EmitSliceLen(Box<EmitSliceLenSpec>),
}

/// Location and diagnostic metadata for one materialized dynamic shadow check.
#[derive(Clone, Copy, Debug)]
pub struct ShadowCheckSite<'a> {
    pub block: RBlockId,
    pub split_idx: usize,
    pub pass: WitnessPass,
    pub detail: Option<&'a str>,
    pub site_id: u32,
    pub origin: OriginId,
}

/// A GVN load-forwarding site scheduled for post-walk shadow check materialization.
#[derive(Clone, Debug)]
pub struct GvnShadowSite {
    pub pass: WitnessPass,
    pub block: RBlockId,
    /// Anchor value identifying the exact op in `block.plain_ops` (or a block param of `block`
    /// for `split_idx == 0` checks) even after dead-store sweeping.
    pub anchor_val: ValueId,
    pub actual: ActualSource,
    pub expected: ValueId,
    pub ty: TypeId,
    pub origin: OriginId,
}

/// How a [`LicmShadowSite`] compares the live in-loop re-read against `hoisted_val`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LicmCheckMode {
    /// Direct scalar equality (`live_val == hoisted_val`).
    Scalar,
    /// Slice/str metadata length equality (`PtrMetadata(live_slice) == PtrMetadata(hoisted_val)`).
    SlicePtrMetadata { len_ty: TypeId },
}

/// A LICM hoisted-read site scheduled for post-loop shadow check materialization.
#[derive(Clone, Debug)]
pub struct LicmShadowSite {
    pub pass: WitnessPass,
    pub block: RBlockId,
    pub insert_at: usize,
    pub seq: usize,
    pub hoisted_val: ValueId,
    pub helpers: Vec<ClonedHelper>,
    pub read_kind: OpKind,
    pub ty: TypeId,
    pub mode: LicmCheckMode,
    pub origin: OriginId,
}

/// A `slice_forward` indexed-borrow forwarding site scheduled for shadow check materialization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SliceForwardShadowSite {
    pub block: RBlockId,
    pub split_idx: usize,
    pub orig_view: ValueId,
    pub expected_len: ValueId,
    pub index: ValueId,
    pub forwarded_ref: Option<ValueId>,
    pub origin: OriginId,
}

/// A `dead_static_once` folded scalar read site scheduled for shadow check materialization.
#[derive(Clone, Debug)]
pub struct StaticFoldShadowSite {
    pub block: RBlockId,
    pub anchor_val: ValueId,
    pub live_read_kind: OpKind,
    pub expected: ValueId,
    pub ty: TypeId,
    pub origin: OriginId,
}

/// Shadow-check blocks and values produced by earlier passes that later passes (`opt::gvn`,
/// `opt::range`) must leave un-folded and excluded from value numbering so checks stay live.
#[derive(Clone, Debug, Default)]
pub struct ShadowProtected {
    pub blocks: BTreeSet<RBlockId>,
    pub values: BTreeSet<ValueId>,
}

/// Direct non-peeled scalar types accepted by `lower::js::value::compares_by_value` for
/// `BinaryOp::Eq` (integers, `bool`, `char`, and floats with NaN-safe equality).
pub fn is_checkable_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(ty).map(|d| &d.kind),
        Some(TypeKind::Integer { .. } | TypeKind::Bool | TypeKind::Char | TypeKind::Float(..))
    )
}

pub fn is_float_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(table.get(ty).map(|d| &d.kind), Some(TypeKind::Float(..)))
}

pub fn find_bool_ty(table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find(|d| {
            matches!(d.kind, TypeKind::Bool) && d.js.transparent.is_none() && d.js.peeled == d.id
        })
        .map(|d| d.id)
}

/// Finds a non-transparent unsigned 32-bit integer type (`u32`/`usize` on mires's 32-bit target)
/// suitable for `UnaryOp::PtrMetadata` shadow checks.
pub fn find_u32_ty(table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find(|d| {
            d.js.transparent.is_none()
                && d.js.peeled == d.id
                && !table.crosses_transparent_union(d.id)
                && matches!(
                    d.kind,
                    TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    }
                )
        })
        .map(|d| d.id)
}

/// Whether `ty` is a slice or `str` pointer/reference whose `UnaryOp::PtrMetadata` yields a
/// comparable `u32`/`usize` length.
pub fn is_ptr_metadata_len_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(pointee) = table.pointee(ty) else {
        return false;
    };
    matches!(
        table.get(table.peeled(pointee)).map(|d| &d.kind),
        Some(TypeKind::Slice(_) | TypeKind::Str)
    )
}

fn find_ref_str_ty(table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find(|d| {
            d.js.transparent.is_none()
                && d.js.peeled == d.id
                && !table.crosses_transparent_union(d.id)
                && matches!(
                    d.kind,
                    TypeKind::Reference {
                        mutable: false,
                        pointee,
                    } if matches!(
                        table.get(table.peeled(pointee)).map(|p| &p.kind),
                        Some(TypeKind::Str)
                    )
                )
        })
        .map(|d| d.id)
}

/// Finds a JS-number integer type (`<= 32` bits, preferring 32-bit) for numeric `js_abort` tags.
fn find_tag_int_ty(table: &TypeTable) -> Option<(TypeId, IntWidth)> {
    let mut best: Option<(IntWidth, TypeId)> = None;
    for d in table.iter() {
        if d.js.transparent.is_none()
            && d.js.peeled == d.id
            && !table.crosses_transparent_union(d.id)
        {
            if let TypeKind::Integer { width, .. } = d.kind {
                if matches!(width, IntWidth::W64 | IntWidth::W128) {
                    continue;
                }
                if best.is_none_or(|(w, _)| width.bytes() > w.bytes()) {
                    best = Some((width, d.id));
                    if width == IntWidth::W32 {
                        break;
                    }
                }
            }
        }
    }
    best.map(|(width, id)| (id, width))
}

enum TrapArg {
    Str {
        str_id: StrId,
        ty: TypeId,
    },
    Int {
        bits: u128,
        width: IntWidth,
        ty: TypeId,
    },
}

fn resolve_trap_call(
    table: &TypeTable,
    interns: Option<&Interns>,
    pass: WitnessPass,
    detail: Option<&str>,
    site_id: u32,
) -> Option<(StrId, TrapArg)> {
    let interns = interns?;
    let js_abort_id = interns.str_id("js_abort")?;
    if let Some(str_ty) = find_ref_str_ty(table) {
        let candidates = [
            detail,
            Some(pass.default_message()),
            Some(pass.short_message()),
        ];
        for candidate in candidates.into_iter().flatten() {
            if let Some(str_id) = interns.str_id(candidate) {
                return Some((js_abort_id, TrapArg::Str { str_id, ty: str_ty }));
            }
        }
    }
    let (int_ty, width) = find_tag_int_ty(table)?;
    Some((
        js_abort_id,
        TrapArg::Int {
            bits: pass.numeric_code(site_id, width.bytes()),
            width,
            ty: int_ty,
        },
    ))
}

fn alloc_value(func: &mut Func, ty: TypeId, origin: OriginId) -> ValueId {
    func.values.push(ValueDef {
        ty,
        origin,
        carrier: Carrier::Baseline,
    })
}

pub fn build_trap_block(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    pass: WitnessPass,
    detail: Option<&str>,
    site_id: u32,
    origin: OriginId,
) -> RBlock {
    let mut plain_ops = Vec::new();
    if let Some((js_abort_id, arg)) = resolve_trap_call(table, interns, pass, detail, site_id) {
        let (const_tree, arg_ty) = match arg {
            TrapArg::Str { str_id, ty } => (ConstTree::Str(str_id), ty),
            TrapArg::Int { bits, width, ty } => (ConstTree::Scalar { bits, width }, ty),
        };
        let arg_val = alloc_value(func, arg_ty, origin);
        plain_ops.push(Op {
            result: Some(arg_val),
            kind: OpKind::Const(const_tree),
            origin,
        });
        plain_ops.push(Op {
            result: None,
            kind: OpKind::Call {
                callee: RCallee::Runtime {
                    member: js_abort_id,
                    sysroot: true,
                },
                args: vec![arg_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            origin,
        });
    }
    RBlock {
        params: Vec::new(),
        plain_ops,
        term: RTerm::Unreachable,
    }
}

/// Splits `site.block` at `site.split_idx`, appends `setup_ops`, and terminates the block with a
/// boolean `RTerm::Switch` continuing to `cont_bb` when `cond == true` and trapping to a fresh
/// cold `trap_bb` otherwise. Returns `Some((cont_bb, trap_bb))`.
pub fn emit_shadow_abort_check(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    site: ShadowCheckSite<'_>,
    setup_ops: Vec<Op>,
    cond: ValueId,
) -> Option<(RBlockId, RBlockId)> {
    let bool_ty = func.values[cond].ty;
    if !matches!(table.get(bool_ty).map(|d| &d.kind), Some(TypeKind::Bool)) {
        return None;
    }
    if site.split_idx > func.blocks[site.block].plain_ops.len() {
        return None;
    }

    let trap_block = build_trap_block(
        func,
        table,
        interns,
        site.pass,
        site.detail,
        site.site_id,
        site.origin,
    );
    let tail_ops = func.blocks[site.block].plain_ops.split_off(site.split_idx);
    let orig_term = std::mem::replace(&mut func.blocks[site.block].term, RTerm::Unreachable);
    func.blocks[site.block].plain_ops.extend(setup_ops);

    let cont_bb = RBlockId(func.blocks.len() as u32);
    let trap_bb = RBlockId(cont_bb.0 + 1);
    func.blocks[site.block].term = RTerm::Switch {
        scrut: cond,
        scrut_ty: bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::bare(cont_bb),
        }],
        default: BlockTarget::bare(trap_bb),
    };
    let pushed_cont = func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: tail_ops,
        term: orig_term,
    });
    let pushed_trap = func.blocks.push(trap_block);
    debug_assert_eq!(pushed_cont, cont_bb);
    debug_assert_eq!(pushed_trap, trap_bb);
    Some((cont_bb, trap_bb))
}

struct ScalarEqCmp {
    actual: ValueId,
    expected: ValueId,
    ty: TypeId,
    bool_ty: TypeId,
    origin: OriginId,
}

fn push_scalar_eq_ops(
    func: &mut Func,
    table: &TypeTable,
    setup_ops: &mut Vec<Op>,
    cmp: ScalarEqCmp,
) -> ValueId {
    let ScalarEqCmp {
        actual,
        expected,
        ty,
        bool_ty,
        origin,
    } = cmp;
    if !is_float_ty(table, ty) {
        let eq = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(eq),
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: actual,
                r: expected,
                ty,
            },
            origin,
        });
        eq
    } else {
        // NaN-safe float equivalence: `(actual == expected) | ((actual != actual) & (expected != expected))`.
        let eq = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(eq),
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: actual,
                r: expected,
                ty,
            },
            origin,
        });
        let a_nan = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(a_nan),
            kind: OpKind::Binary {
                op: BinaryOp::Ne,
                l: actual,
                r: actual,
                ty,
            },
            origin,
        });
        let e_nan = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(e_nan),
            kind: OpKind::Binary {
                op: BinaryOp::Ne,
                l: expected,
                r: expected,
                ty,
            },
            origin,
        });
        let both_nan = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(both_nan),
            kind: OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: a_nan,
                r: e_nan,
                ty: bool_ty,
            },
            origin,
        });
        let ok = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(ok),
            kind: OpKind::Binary {
                op: BinaryOp::BitOr,
                l: eq,
                r: both_nan,
                ty: bool_ty,
            },
            origin,
        });
        ok
    }
}

fn emit_cloned_helper_chain(
    func: &mut Func,
    setup_ops: &mut Vec<Op>,
    helpers: Vec<ClonedHelper>,
    read_kind: &mut OpKind,
) {
    let mut remap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for mut h in helpers {
        if !remap.is_empty() {
            h.kind.visit_values_mut(|v| {
                if let Some(&mapped) = remap.get(v) {
                    *v = mapped;
                }
            });
        }
        let helper_val = alloc_value(func, h.ty, h.origin);
        setup_ops.push(Op {
            result: Some(helper_val),
            kind: h.kind,
            origin: h.origin,
        });
        remap.insert(h.orig_val, helper_val);
    }
    if !remap.is_empty() {
        read_kind.visit_values_mut(|v| {
            if let Some(&mapped) = remap.get(v) {
                *v = mapped;
            }
        });
    }
}

/// Emits a scalar equality check (`actual == expected`, or NaN-safe float equivalence) at `site`
/// trapping via [`emit_shadow_abort_check`] on mismatch.
pub fn emit_scalar_eq_shadow_check(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    site: ShadowCheckSite<'_>,
    actual_source: ActualSource,
    expected: ValueId,
    ty: TypeId,
) -> Option<(RBlockId, RBlockId)> {
    let bool_ty = find_bool_ty(table)?;
    if !is_checkable_scalar_ty(table, ty) {
        return None;
    }
    let exp_def = func.values.get(expected).copied()?;
    if exp_def.carrier != Carrier::Baseline {
        return None;
    }

    let origin = site.origin;
    let mut setup_ops = Vec::with_capacity(6);
    let (actual, expected_val) = match actual_source {
        ActualSource::Existing(val) => {
            if exp_def.ty != ty {
                return None;
            }
            let val_def = func.values.get(val).copied()?;
            if val_def.ty != ty || val_def.carrier != Carrier::Baseline {
                return None;
            }
            (val, expected)
        }
        ActualSource::EmitRead(spec) => {
            if exp_def.ty != ty {
                return None;
            }
            let EmitReadSpec {
                helper,
                mut read_kind,
            } = *spec;
            if let Some(h) = helper {
                emit_cloned_helper_chain(func, &mut setup_ops, vec![h], &mut read_kind);
            }
            let live_val = alloc_value(func, ty, origin);
            setup_ops.push(Op {
                result: Some(live_val),
                kind: read_kind,
                origin,
            });
            (live_val, expected)
        }
        ActualSource::EmitReadChain(spec) => {
            if exp_def.ty != ty {
                return None;
            }
            let EmitReadChainSpec {
                helpers,
                mut read_kind,
            } = *spec;
            emit_cloned_helper_chain(func, &mut setup_ops, helpers, &mut read_kind);
            let live_val = alloc_value(func, ty, origin);
            setup_ops.push(Op {
                result: Some(live_val),
                kind: read_kind,
                origin,
            });
            (live_val, expected)
        }
        ActualSource::EmitSliceLen(spec) => {
            let EmitSliceLenSpec { source, slice_ty } = *spec;
            if !is_ptr_metadata_len_ty(table, exp_def.ty)
                || !is_ptr_metadata_len_ty(table, slice_ty)
            {
                return None;
            }
            let live_slice = match source {
                SliceSource::Existing(val) => {
                    let val_def = func.values.get(val).copied()?;
                    if val_def.ty != slice_ty || val_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    val
                }
                SliceSource::Emit { helpers, mut kind } => {
                    emit_cloned_helper_chain(func, &mut setup_ops, helpers, &mut kind);
                    let s = alloc_value(func, slice_ty, origin);
                    setup_ops.push(Op {
                        result: Some(s),
                        kind,
                        origin,
                    });
                    s
                }
            };
            let actual_len = alloc_value(func, ty, origin);
            setup_ops.push(Op {
                result: Some(actual_len),
                kind: OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: live_slice,
                    ty: slice_ty,
                },
                origin,
            });
            let expected_len = alloc_value(func, ty, origin);
            setup_ops.push(Op {
                result: Some(expected_len),
                kind: OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: expected,
                    ty: exp_def.ty,
                },
                origin,
            });
            (actual_len, expected_len)
        }
    };

    let cond = push_scalar_eq_ops(
        func,
        table,
        &mut setup_ops,
        ScalarEqCmp {
            actual,
            expected: expected_val,
            ty,
            bool_ty,
            origin,
        },
    );
    emit_shadow_abort_check(func, table, interns, site, setup_ops, cond)
}

/// Materializes BCE shadow witnesses recorded during `opt::range` after static witness checks
/// complete so `Witness::BoundsRemoved` observes the unsplit CFG.
pub fn materialize_bce_checks(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    sites: &[BceShadowSite],
) -> bool {
    if sites.is_empty() {
        return false;
    }
    let mut ordered: Vec<(usize, BceShadowSite)> = sites.iter().copied().enumerate().collect();
    // Reverse split order within each block keeps lower `insert_at` indices valid.
    ordered.sort_by(|(sa, a), (sb, b)| {
        b.block
            .0
            .cmp(&a.block.0)
            .then_with(|| b.insert_at.cmp(&a.insert_at))
            .then_with(|| sb.cmp(sa))
    });

    let mut changed = false;
    for (seq, site) in ordered {
        let bool_ty = if matches!(
            table.get(func.values[site.cond].ty).map(|d| &d.kind),
            Some(TypeKind::Bool)
        ) {
            func.values[site.cond].ty
        } else if let Some(bt) = find_bool_ty(table) {
            bt
        } else {
            continue;
        };

        let idx_def = func.values[site.index];
        let len_def = func.values[site.length];
        let mut setup_ops = Vec::new();
        // Re-emit a fresh `index < length` comparison when types agree so an earlier Phase-2 fold
        // of a shared `site.cond` value cannot turn the shadow check into `Switch(true)`.
        let cond = if idx_def.ty == len_def.ty
            && idx_def.carrier == Carrier::Baseline
            && len_def.carrier == Carrier::Baseline
            && table.int_info(idx_def.ty).is_some()
        {
            let cmp = alloc_value(func, bool_ty, site.origin);
            setup_ops.push(Op {
                result: Some(cmp),
                kind: OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: site.index,
                    r: site.length,
                    ty: idx_def.ty,
                },
                origin: site.origin,
            });
            cmp
        } else {
            site.cond
        };

        if emit_shadow_abort_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block: site.block,
                split_idx: site.insert_at,
                pass: WitnessPass::Bce,
                detail: None,
                site_id: seq as u32,
                origin: site.origin,
            },
            setup_ops,
            cond,
        )
        .is_some()
        {
            changed = true;
        }
    }
    changed
}

/// Materializes GVN load-forwarding shadow witnesses after the dominator walk and dead-store sweep.
pub fn materialize_gvn_checks(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    sites: Vec<GvnShadowSite>,
) -> bool {
    if sites.is_empty() {
        return false;
    }
    // Resolve current op positions via `anchor_val` (immune to dead-store compaction), falling
    // back to `split_idx == 0` when `anchor_val` is a block parameter of `site.block` (e.g.
    // diamond-load merges). Group per block in descending index order so splitting never
    // invalidates earlier indices.
    let mut resolved: Vec<(RBlockId, usize, usize, GvnShadowSite)> =
        Vec::with_capacity(sites.len());
    for (seq, site) in sites.into_iter().enumerate() {
        let split_idx = if let Some(pos) = func.blocks[site.block]
            .plain_ops
            .iter()
            .position(|op| op.result == Some(site.anchor_val))
        {
            pos + 1
        } else if func.blocks[site.block].params.contains(&site.anchor_val) {
            0
        } else {
            continue;
        };
        resolved.push((site.block, split_idx, seq, site));
    }
    resolved.sort_by(|a, b| {
        b.0 .0
            .cmp(&a.0 .0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    let mut changed = false;
    for (block, split_idx, seq, site) in resolved {
        if emit_scalar_eq_shadow_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block,
                split_idx,
                pass: site.pass,
                detail: None,
                site_id: seq as u32,
                origin: site.origin,
            },
            site.actual,
            site.expected,
            site.ty,
        )
        .is_some()
        {
            changed = true;
        }
    }
    changed
}

/// Materializes LICM hoisted-read shadow witnesses after all nested loops finish hoisting.
pub fn materialize_licm_checks(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    mut sites: Vec<LicmShadowSite>,
) -> bool {
    if sites.is_empty() {
        return false;
    }
    // Reverse `(block, insert_at, seq)` preserves exact in-block execution order when consecutive
    // hoisted ops share the same post-removal `insert_at`.
    sites.sort_by(|a, b| {
        b.block
            .0
            .cmp(&a.block.0)
            .then_with(|| b.insert_at.cmp(&a.insert_at))
            .then_with(|| b.seq.cmp(&a.seq))
    });

    let mut changed = false;
    for site in sites {
        let (actual_source, cmp_ty) = match site.mode {
            LicmCheckMode::Scalar => (
                ActualSource::EmitReadChain(Box::new(EmitReadChainSpec {
                    helpers: site.helpers,
                    read_kind: site.read_kind,
                })),
                site.ty,
            ),
            LicmCheckMode::SlicePtrMetadata { len_ty } => (
                ActualSource::EmitSliceLen(Box::new(EmitSliceLenSpec {
                    source: SliceSource::Emit {
                        helpers: site.helpers,
                        kind: site.read_kind,
                    },
                    slice_ty: site.ty,
                })),
                len_ty,
            ),
        };
        if emit_scalar_eq_shadow_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block: site.block,
                split_idx: site.insert_at,
                pass: site.pass,
                detail: None,
                site_id: site.seq as u32,
                origin: site.origin,
            },
            actual_source,
            site.hoisted_val,
            cmp_ty,
        )
        .is_some()
        {
            changed = true;
        }
    }
    changed
}

/// Materializes `slice_forward` shadow witnesses checking live slice metadata equality, index
/// bounds (`index < PtrMetadata(orig_view)`), and (for checkable scalar elements) forwarded vs.
/// original fat-slice element read equivalence.
pub fn materialize_slice_forward_checks(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    sites: &[SliceForwardShadowSite],
) -> bool {
    if sites.is_empty() {
        return false;
    }
    let Some(bool_ty) = find_bool_ty(table) else {
        return false;
    };
    let mut ordered: Vec<(usize, SliceForwardShadowSite)> =
        sites.iter().copied().enumerate().collect();
    ordered.sort_by(|(sa, a), (sb, b)| {
        b.block
            .0
            .cmp(&a.block.0)
            .then_with(|| b.split_idx.cmp(&a.split_idx))
            .then_with(|| sb.cmp(sa))
    });

    let mut changed = false;
    for (seq, site) in ordered {
        let Some(view_def) = func.values.get(site.orig_view).copied() else {
            continue;
        };
        let Some(len_def) = func.values.get(site.expected_len).copied() else {
            continue;
        };
        if view_def.carrier != Carrier::Baseline
            || len_def.carrier != Carrier::Baseline
            || table.int_info(len_def.ty).is_none()
        {
            continue;
        }
        let origin = site.origin;
        let mut setup_ops = Vec::with_capacity(8);

        let live_len = alloc_value(func, len_def.ty, origin);
        setup_ops.push(Op {
            result: Some(live_len),
            kind: OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: site.orig_view,
                ty: view_def.ty,
            },
            origin,
        });
        let mut cond = alloc_value(func, bool_ty, origin);
        setup_ops.push(Op {
            result: Some(cond),
            kind: OpKind::Binary {
                op: BinaryOp::Eq,
                l: live_len,
                r: site.expected_len,
                ty: len_def.ty,
            },
            origin,
        });

        if let Some(idx_def) = func.values.get(site.index).copied() {
            if idx_def.ty == len_def.ty && idx_def.carrier == Carrier::Baseline {
                let in_bounds = alloc_value(func, bool_ty, origin);
                setup_ops.push(Op {
                    result: Some(in_bounds),
                    kind: OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: site.index,
                        r: live_len,
                        ty: len_def.ty,
                    },
                    origin,
                });
                let next = alloc_value(func, bool_ty, origin);
                setup_ops.push(Op {
                    result: Some(next),
                    kind: OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l: cond,
                        r: in_bounds,
                        ty: bool_ty,
                    },
                    origin,
                });
                cond = next;
            }
        }

        if let Some(fwd_ref) = site.forwarded_ref {
            if let Some(fwd_def) = func.values.get(fwd_ref).copied() {
                if fwd_def.carrier == Carrier::Baseline {
                    if let Some(elem_ty) = table.pointee(fwd_def.ty) {
                        if is_checkable_scalar_ty(table, elem_ty) {
                            let fwd_val = alloc_value(func, elem_ty, origin);
                            setup_ops.push(Op {
                                result: Some(fwd_val),
                                kind: OpKind::Deref(fwd_ref),
                                origin,
                            });
                            let orig_ref = alloc_value(func, fwd_def.ty, origin);
                            setup_ops.push(Op {
                                result: Some(orig_ref),
                                kind: OpKind::BorrowView {
                                    root: Root::Value(site.orig_view),
                                    path: vec![Proj::Deref, Proj::Index(site.index)],
                                    mutable: false,
                                },
                                origin,
                            });
                            let orig_val = alloc_value(func, elem_ty, origin);
                            setup_ops.push(Op {
                                result: Some(orig_val),
                                kind: OpKind::Deref(orig_ref),
                                origin,
                            });
                            let val_eq = push_scalar_eq_ops(
                                func,
                                table,
                                &mut setup_ops,
                                ScalarEqCmp {
                                    actual: orig_val,
                                    expected: fwd_val,
                                    ty: elem_ty,
                                    bool_ty,
                                    origin,
                                },
                            );
                            let next = alloc_value(func, bool_ty, origin);
                            setup_ops.push(Op {
                                result: Some(next),
                                kind: OpKind::Binary {
                                    op: BinaryOp::BitAnd,
                                    l: cond,
                                    r: val_eq,
                                    ty: bool_ty,
                                },
                                origin,
                            });
                            cond = next;
                        }
                    }
                }
            }
        }

        if emit_shadow_abort_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block: site.block,
                split_idx: site.split_idx,
                pass: WitnessPass::SliceForward,
                detail: None,
                site_id: seq as u32,
                origin,
            },
            setup_ops,
            cond,
        )
        .is_some()
        {
            changed = true;
        }
    }
    changed
}

/// Materializes `dead_static_once` folded scalar read shadow checks verifying live static/cell reads
/// still agree with their folded constants.
pub fn materialize_static_fold_checks(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    sites: Vec<StaticFoldShadowSite>,
) -> bool {
    if sites.is_empty() {
        return false;
    }
    let mut resolved: Vec<(RBlockId, usize, usize, StaticFoldShadowSite)> =
        Vec::with_capacity(sites.len());
    for (seq, site) in sites.into_iter().enumerate() {
        let Some(pos) = func.blocks[site.block]
            .plain_ops
            .iter()
            .position(|op| op.result == Some(site.anchor_val))
        else {
            continue;
        };
        resolved.push((site.block, pos + 1, seq, site));
    }
    resolved.sort_by(|a, b| {
        b.0 .0
            .cmp(&a.0 .0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    let mut changed = false;
    for (block, split_idx, seq, site) in resolved {
        if emit_scalar_eq_shadow_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block,
                split_idx,
                pass: WitnessPass::StaticFold,
                detail: None,
                site_id: seq as u32,
                origin: site.origin,
            },
            ActualSource::EmitRead(Box::new(EmitReadSpec {
                helper: None,
                read_kind: site.live_read_kind,
            })),
            site.expected,
            site.ty,
        )
        .is_some()
        {
            changed = true;
        }
    }
    changed
}

fn int_range_fits(signed: bool, bytes: u8, min_val: i128, max_val: i128) -> bool {
    let bits = u32::from(bytes) * 8;
    if signed {
        let lo = -(1i128 << (bits - 1));
        let hi = (1i128 << (bits - 1)) - 1;
        min_val >= lo && max_val <= hi
    } else {
        let hi = (1i128 << bits) - 1;
        min_val >= 0 && max_val <= hi
    }
}

fn mask_discr_bits(discr: i128, bytes: u8) -> u128 {
    let shift = u32::from(bytes) * 8;
    if shift >= 128 {
        discr as u128
    } else {
        (discr as u128) & ((1u128 << shift) - 1)
    }
}

fn find_discr_int_ty(
    table: &TypeTable,
    variants: &[VariantDescriptor],
) -> Option<(TypeId, IntWidth)> {
    let mut min_d = i128::MAX;
    let mut max_d = i128::MIN;
    for v in variants {
        min_d = min_d.min(v.logical_discr);
        max_d = max_d.max(v.logical_discr);
    }
    if min_d > max_d {
        return None;
    }
    let mut best: Option<(IntWidth, bool, TypeId)> = None;
    for d in table.iter() {
        if d.js.transparent.is_some()
            || d.js.peeled != d.id
            || table.crosses_transparent_union(d.id)
        {
            continue;
        }
        let TypeKind::Integer { signed, width } = d.kind else {
            continue;
        };
        if matches!(width, IntWidth::W64 | IntWidth::W128) {
            continue;
        }
        if !int_range_fits(signed, width.bytes(), min_d, max_d) {
            continue;
        }
        if best.is_none_or(|(w, _, _)| width.bytes() > w.bytes()) {
            best = Some((width, signed, d.id));
            if width == IntWidth::W32 {
                break;
            }
        }
    }
    best.map(|(width, _, id)| (id, width))
}

fn specialized_enum_info(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(SpecializedEnumRepr, &[VariantDescriptor])> {
    if table.transparent_field(ty).is_some()
        || table.peeled(ty) != ty
        || table.crosses_transparent_union(ty)
    {
        return None;
    }
    let spec = table.specialized_enum_repr(ty)?;
    if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) && table.sentinel_none().is_none()
    {
        return None;
    }
    if matches!(spec, SpecializedEnumRepr::ErrBox { .. }) && table.err_box_ctor().is_none() {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum {
            variants,
            tag_layout,
            ..
        },
        ..
    } = &table.get(ty)?.kind
    else {
        return None;
    };
    if matches!(tag_layout, EnumTagLayout::None) {
        return None;
    }
    let inhabited_count = variants
        .iter()
        .filter(|v| {
            !v.fields
                .iter()
                .any(|f| crate::lower::js::value::is_uninhabited(table, f.ty))
        })
        .count();
    (inhabited_count >= 2).then_some((spec, variants.as_slice()))
}

enum EnumReprShadowSite {
    MatchVariant {
        block: RBlockId,
        split_idx: usize,
        enum_val: ValueId,
        expected_discr: u128,
        discr_ty: TypeId,
        width: IntWidth,
        origin: OriginId,
    },
    ValidDiscrSet {
        block: RBlockId,
        split_idx: usize,
        discr_val: ValueId,
        discr_ty: TypeId,
        width: IntWidth,
        valid_discrs: Vec<u128>,
        origin: OriginId,
    },
    ValidDiscrRange {
        block: RBlockId,
        split_idx: usize,
        discr_val: ValueId,
        discr_ty: TypeId,
        width: IntWidth,
        signed: bool,
        count: u128,
        origin: OriginId,
    },
}

impl EnumReprShadowSite {
    fn key(&self) -> (u32, usize) {
        match *self {
            Self::MatchVariant {
                block, split_idx, ..
            }
            | Self::ValidDiscrSet {
                block, split_idx, ..
            }
            | Self::ValidDiscrRange {
                block, split_idx, ..
            } => (block.0, split_idx),
        }
    }
}

/// Materializes `plan::enum_repr` runtime shadow witnesses for specialized `NullNiche`,
/// `SentinelNiche`, and `IntTag` enums:
/// - `NullNiche` / `SentinelNiche` payload construction: checks payload did not collide with the
///   niche sentinel (`Discriminant(agg) == some_discr`).
/// - Specialized enum downcast payload extraction (`Field { base, variant: Some(v) }`): checks
///   `Discriminant(base) == v_discr` before extracting the payload.
/// - `IntTag` discriminant reads (`Discriminant(base)`): checks the decoded integer tag belongs to
///   the enum's valid variant discriminant set (catching mismatched string tags across boundaries).
#[expect(
    clippy::too_many_lines,
    reason = "single-pass scan and reverse-order materialization for niche construction, downcast extraction, and IntTag membership checks"
)]
pub fn materialize_enum_repr_checks(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let Some(bool_ty) = find_bool_ty(table) else {
        return false;
    };
    let protected = collect_shadow_protected(func, interns);
    let mut sites: Vec<EnumReprShadowSite> = Vec::new();

    for (bb, block) in func.blocks.iter_enumerated() {
        if protected.blocks.contains(&bb) || is_shadow_trap_block(func, bb, interns) {
            continue;
        }
        let mut checked_downcasts: BTreeSet<(ValueId, u32)> = BTreeSet::new();
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if op.result.is_some_and(|r| protected.values.contains(&r)) {
                continue;
            }
            match &op.kind {
                OpKind::Aggregate { ty, variant, .. } => {
                    let Some(res) = op.result else {
                        continue;
                    };
                    let res_def = func.values[res];
                    if res_def.carrier != Carrier::Baseline || res_def.ty != *ty {
                        continue;
                    }
                    let Some((spec, variants)) = specialized_enum_info(table, *ty) else {
                        continue;
                    };
                    let is_niche_some = matches!(
                        spec,
                        SpecializedEnumRepr::NullNiche { some_variant, .. }
                        | SpecializedEnumRepr::SentinelNiche { some_variant, .. }
                        | SpecializedEnumRepr::ZeroNicheU32 { some_variant, .. }
                            if *variant == some_variant.0
                    ) || matches!(
                        spec,
                        SpecializedEnumRepr::ErrBox { ok_variant, .. } if *variant == ok_variant.0
                    ) || matches!(
                        spec,
                        SpecializedEnumRepr::TypeofUnion(tu)
                            if tu
                                .variant(mires_object::jir::types::VariantIdx(*variant))
                                .is_some_and(|v| {
                                    v.tag != mires_object::jir::types::TypeofTag::Null
                                })
                    ) || matches!(
                        spec,
                        SpecializedEnumRepr::TaggedInt(ti)
                            if ti
                                .variant(mires_object::jir::types::VariantIdx(*variant))
                                .is_some_and(|v| !v.is_unit())
                    );
                    if !is_niche_some {
                        continue;
                    }
                    let Some(vdesc) = variants.get(*variant as usize) else {
                        continue;
                    };
                    let Some((discr_ty, width)) = find_discr_int_ty(table, variants) else {
                        continue;
                    };
                    sites.push(EnumReprShadowSite::MatchVariant {
                        block: bb,
                        split_idx: oi + 1,
                        enum_val: res,
                        expected_discr: mask_discr_bits(vdesc.logical_discr, width.bytes()),
                        discr_ty,
                        width,
                        origin: op.origin,
                    });
                }
                OpKind::Field {
                    base,
                    variant: Some(v),
                    ..
                } => {
                    let base_def = func.values[*base];
                    if base_def.carrier != Carrier::Baseline {
                        continue;
                    }
                    let Some((_, variants)) = specialized_enum_info(table, base_def.ty) else {
                        continue;
                    };
                    let Some(vdesc) = variants.get(*v as usize) else {
                        continue;
                    };
                    if !checked_downcasts.insert((*base, *v)) {
                        continue;
                    }
                    let Some((discr_ty, width)) = find_discr_int_ty(table, variants) else {
                        continue;
                    };
                    sites.push(EnumReprShadowSite::MatchVariant {
                        block: bb,
                        split_idx: oi,
                        enum_val: *base,
                        expected_discr: mask_discr_bits(vdesc.logical_discr, width.bytes()),
                        discr_ty,
                        width,
                        origin: op.origin,
                    });
                }
                OpKind::Discriminant(base) => {
                    let Some(res) = op.result else {
                        continue;
                    };
                    let base_def = func.values[*base];
                    let res_def = func.values[res];
                    if base_def.carrier != Carrier::Baseline || res_def.carrier != Carrier::Baseline
                    {
                        continue;
                    }
                    let Some((
                        SpecializedEnumRepr::IntTag { .. } | SpecializedEnumRepr::TaggedInt(_),
                        variants,
                    )) = specialized_enum_info(table, base_def.ty)
                    else {
                        continue;
                    };
                    let Some((signed, bits)) = table.int_info(res_def.ty) else {
                        continue;
                    };
                    let width = match bits {
                        32 => IntWidth::W32,
                        16 => IntWidth::W16,
                        8 => IntWidth::W8,
                        _ => continue,
                    };
                    let mut min_d = i128::MAX;
                    let mut max_d = i128::MIN;
                    for v in variants {
                        min_d = min_d.min(v.logical_discr);
                        max_d = max_d.max(v.logical_discr);
                    }
                    if !int_range_fits(signed, width.bytes(), min_d, max_d) {
                        continue;
                    }
                    if variants.len() <= 8 {
                        let valid_discrs = variants
                            .iter()
                            .map(|v| mask_discr_bits(v.logical_discr, width.bytes()))
                            .collect();
                        sites.push(EnumReprShadowSite::ValidDiscrSet {
                            block: bb,
                            split_idx: oi + 1,
                            discr_val: res,
                            discr_ty: res_def.ty,
                            width,
                            valid_discrs,
                            origin: op.origin,
                        });
                    } else if variants
                        .iter()
                        .enumerate()
                        .all(|(i, v)| v.logical_discr == i as i128)
                    {
                        sites.push(EnumReprShadowSite::ValidDiscrRange {
                            block: bb,
                            split_idx: oi + 1,
                            discr_val: res,
                            discr_ty: res_def.ty,
                            width,
                            signed,
                            count: variants.len() as u128,
                            origin: op.origin,
                        });
                    }
                }
                OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::StoreThrough { .. }
                | OpKind::CellStore { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. } => {
                    checked_downcasts.clear();
                }
                OpKind::NativeVec(nv) if nv.effects().may_mutate_memory() => {
                    checked_downcasts.clear();
                }
                OpKind::SoaVec(soa) if soa.effects().may_mutate_memory() => {
                    checked_downcasts.clear();
                }
                _ => {}
            }
        }
    }

    if sites.is_empty() {
        return false;
    }

    let mut ordered: Vec<(usize, EnumReprShadowSite)> = sites.into_iter().enumerate().collect();
    ordered.sort_by(|(sa, a), (sb, b)| b.key().cmp(&a.key()).then_with(|| sb.cmp(sa)));

    let mut changed = false;
    for (seq, site) in ordered {
        let (block, split_idx, origin, setup_ops, cond) = match site {
            EnumReprShadowSite::MatchVariant {
                block,
                split_idx,
                enum_val,
                expected_discr,
                discr_ty,
                width,
                origin,
            } => {
                let mut setup_ops = Vec::with_capacity(3);
                let live_discr = alloc_value(func, discr_ty, origin);
                setup_ops.push(Op {
                    result: Some(live_discr),
                    kind: OpKind::Discriminant(enum_val),
                    origin,
                });
                let expected = alloc_value(func, discr_ty, origin);
                setup_ops.push(Op {
                    result: Some(expected),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: expected_discr,
                        width,
                    }),
                    origin,
                });
                let ok = alloc_value(func, bool_ty, origin);
                setup_ops.push(Op {
                    result: Some(ok),
                    kind: OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: live_discr,
                        r: expected,
                        ty: discr_ty,
                    },
                    origin,
                });
                (block, split_idx, origin, setup_ops, ok)
            }
            EnumReprShadowSite::ValidDiscrSet {
                block,
                split_idx,
                discr_val,
                discr_ty,
                width,
                valid_discrs,
                origin,
            } => {
                let mut setup_ops = Vec::with_capacity(valid_discrs.len() * 3);
                let mut acc: Option<ValueId> = None;
                for bits in valid_discrs {
                    let c = alloc_value(func, discr_ty, origin);
                    setup_ops.push(Op {
                        result: Some(c),
                        kind: OpKind::Const(ConstTree::Scalar { bits, width }),
                        origin,
                    });
                    let eq = alloc_value(func, bool_ty, origin);
                    setup_ops.push(Op {
                        result: Some(eq),
                        kind: OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: discr_val,
                            r: c,
                            ty: discr_ty,
                        },
                        origin,
                    });
                    acc = Some(match acc {
                        None => eq,
                        Some(prev) => {
                            let or_v = alloc_value(func, bool_ty, origin);
                            setup_ops.push(Op {
                                result: Some(or_v),
                                kind: OpKind::Binary {
                                    op: BinaryOp::BitOr,
                                    l: prev,
                                    r: eq,
                                    ty: bool_ty,
                                },
                                origin,
                            });
                            or_v
                        }
                    });
                }
                let Some(ok) = acc else {
                    continue;
                };
                (block, split_idx, origin, setup_ops, ok)
            }
            EnumReprShadowSite::ValidDiscrRange {
                block,
                split_idx,
                discr_val,
                discr_ty,
                width,
                signed,
                count,
                origin,
            } => {
                let mut setup_ops = Vec::with_capacity(5);
                let lim = alloc_value(func, discr_ty, origin);
                setup_ops.push(Op {
                    result: Some(lim),
                    kind: OpKind::Const(ConstTree::Scalar { bits: count, width }),
                    origin,
                });
                let lt = alloc_value(func, bool_ty, origin);
                setup_ops.push(Op {
                    result: Some(lt),
                    kind: OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: discr_val,
                        r: lim,
                        ty: discr_ty,
                    },
                    origin,
                });
                let ok = if signed {
                    let zero = alloc_value(func, discr_ty, origin);
                    setup_ops.push(Op {
                        result: Some(zero),
                        kind: OpKind::Const(ConstTree::Scalar { bits: 0, width }),
                        origin,
                    });
                    let ge = alloc_value(func, bool_ty, origin);
                    setup_ops.push(Op {
                        result: Some(ge),
                        kind: OpKind::Binary {
                            op: BinaryOp::Ge,
                            l: discr_val,
                            r: zero,
                            ty: discr_ty,
                        },
                        origin,
                    });
                    let both = alloc_value(func, bool_ty, origin);
                    setup_ops.push(Op {
                        result: Some(both),
                        kind: OpKind::Binary {
                            op: BinaryOp::BitAnd,
                            l: ge,
                            r: lt,
                            ty: bool_ty,
                        },
                        origin,
                    });
                    both
                } else {
                    lt
                };
                (block, split_idx, origin, setup_ops, ok)
            }
        };

        if emit_shadow_abort_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block,
                split_idx,
                pass: WitnessPass::EnumRepr,
                detail: None,
                site_id: seq as u32,
                origin,
            },
            setup_ops,
            cond,
        )
        .is_some()
        {
            changed = true;
        }
    }
    changed
}

/// Whether `block` has the exact shape of a cold dynamic-witness trap block (`Unreachable`,
/// optionally preceded by `Const` + `RCallee::Runtime { member: "js_abort", sysroot: true }`).
pub fn is_shadow_trap_block(func: &Func, block: RBlockId, interns: Option<&Interns>) -> bool {
    let Some(blk) = func.blocks.get(block) else {
        return false;
    };
    if !blk.params.is_empty() || !matches!(blk.term, RTerm::Unreachable) {
        return false;
    }
    match blk.plain_ops.as_slice() {
        [] => true,
        [const_op, call_op] => {
            let Some(arg_val) = const_op.result else {
                return false;
            };
            let const_ok = matches!(
                const_op.kind,
                OpKind::Const(ConstTree::Str(_) | ConstTree::Scalar { .. })
            );
            let call_ok = match &call_op.kind {
                OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } if call_op.result.is_none() && args.as_slice() == [arg_val] => {
                    interns.is_none_or(|i| i.str(*member) == Some("js_abort"))
                }
                _ => false,
            };
            const_ok && call_ok
        }
        _ => false,
    }
}

/// Collects all shadow-check `Switch` blocks and their private comparison/re-read SSA values so
/// subsequent `opt::gvn`, `opt::licm`, and `opt::range` passes never deduplicate, hoist, or fold
/// away shadow checks.
pub fn collect_shadow_protected(func: &Func, interns: Option<&Interns>) -> ShadowProtected {
    let mut protected = ShadowProtected::default();
    let mut candidate_blocks: Vec<(RBlockId, ValueId)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &block.term
        else {
            continue;
        };
        if default.args.is_empty() && is_shadow_trap_block(func, default.block, interns) {
            protected.blocks.insert(bb);
            protected.blocks.insert(default.block);
            if cases.len() == 1 && cases[0].value == 1 && cases[0].target.args.is_empty() {
                protected.values.insert(*scrut);
                candidate_blocks.push((bb, *scrut));
            }
        }
    }
    if candidate_blocks.is_empty() {
        return protected;
    }

    let mut total_uses: IndexVec<ValueId, u32> = IndexVec::from_elem(0u32, func.values.len());
    for block in &func.blocks {
        block.for_each_use(|v| {
            total_uses[v] = total_uses[v].saturating_add(1);
        });
    }

    for (bb, scrut) in candidate_blocks {
        let ops = &func.blocks[bb].plain_ops;
        let mut cmp_tree_vals: BTreeSet<ValueId> = BTreeSet::new();
        cmp_tree_vals.insert(scrut);
        let mut shadow_use_counts: BTreeMap<ValueId, u32> = BTreeMap::new();
        *shadow_use_counts.entry(scrut).or_insert(0) += 1;

        let mut leaf_candidates: Vec<ValueId> = Vec::new();
        for op in ops.iter().rev() {
            let Some(res) = op.result else {
                continue;
            };
            if !cmp_tree_vals.contains(&res) {
                continue;
            }
            protected.values.insert(res);
            match &op.kind {
                OpKind::Binary {
                    op: BinaryOp::BitOr | BinaryOp::BitAnd,
                    l,
                    r,
                    ..
                } => {
                    for operand in [*l, *r] {
                        *shadow_use_counts.entry(operand).or_insert(0) += 1;
                        if total_uses[operand] == 1 {
                            cmp_tree_vals.insert(operand);
                        }
                    }
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                    l,
                    r,
                    ..
                } => {
                    *shadow_use_counts.entry(*l).or_insert(0) += 1;
                    *shadow_use_counts.entry(*r).or_insert(0) += 1;
                    leaf_candidates.push(*l);
                    leaf_candidates.push(*r);
                }
                _ => {}
            }
        }

        // Protect shadow re-reads and private helper ops feeding comparisons when ALL uses in the
        // entire function live inside this block's shadow check tree.
        let mut private_reads: BTreeSet<ValueId> = BTreeSet::new();
        for cand in leaf_candidates {
            if let Some(&sc) = shadow_use_counts.get(&cand) {
                if sc > 0 && sc == total_uses[cand] {
                    private_reads.insert(cand);
                }
            }
        }
        for op in ops.iter().rev() {
            let Some(res) = op.result else {
                continue;
            };
            if !private_reads.contains(&res) {
                continue;
            }
            protected.values.insert(res);
            match &op.kind {
                OpKind::Deref(v)
                | OpKind::Discriminant(v)
                | OpKind::Field { base: v, .. }
                | OpKind::Unary { v, .. }
                | OpKind::Copy(v)
                | OpKind::Move(v)
                | OpKind::Cast { v, .. }
                | OpKind::BorrowView {
                    root: Root::Value(v),
                    ..
                } if total_uses[*v] == 1 => {
                    private_reads.insert(*v);
                }
                OpKind::Call { args, .. } => {
                    for &arg in args {
                        if total_uses[arg] == 1 {
                            private_reads.insert(arg);
                        }
                    }
                }
                OpKind::NativeVec(nv) => {
                    nv.action.for_each_use(|arg| {
                        if total_uses[arg] == 1 {
                            private_reads.insert(arg);
                        }
                    });
                }
                OpKind::SoaVec(soa) => {
                    soa.action.for_each_use(|arg| {
                        if total_uses[arg] == 1 {
                            private_reads.insert(arg);
                        }
                    });
                }
                OpKind::SliceView { ptr, len } => {
                    if total_uses[*ptr] == 1 {
                        private_reads.insert(*ptr);
                    }
                    if total_uses[*len] == 1 {
                        private_reads.insert(*len);
                    }
                }
                _ => {}
            }
        }
    }
    protected
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::JsName;
    use crate::jir::repr::{FuncBuilder, PreAbi, Proj, RAssertMessage, Root, VerifiedFunc};
    use crate::jir::semantic::{
        AbiSignature, Body, BodySemantic, DefinitionId, FnBody, HostPayload, InlineHint, ItemId,
        Signature, UnaryOp,
    };
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, FloatWidth,
        IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
        StructBoundaryKind, StructMeta, TypeDescriptor, VariantDescriptor, VariantIdx,
        WireEnumRepr,
    };
    use crate::jsast;
    use crate::lower::js::verify_ast::{verify_decl, VerifyConfig};
    use crate::lower::{
        lower_func_final, lower_func_probe, ActiveAbi, FinalPhase, LowerInput, StrWireRepr,
        WholeProgramPlans, DEFAULT_WHOLE_PROGRAM_PLANS, EMPTY_CALL_RETARGETS,
    };
    use crate::opt::pipeline::{optimize_verified_with_facts_and_effects, OptStats};
    use crate::opts::{OptimizerConfig, Opts, Profile};
    use crate::plan::abi_flat::{
        rewrite_callee_with_dynamic_witness, rewrite_calls_with_dynamic_witness, AbiPlan,
        FlatParam, FlatParamKind, FlatResult, FlatResultKind, FlatSig, ParamAccess,
        ScalarRefAccess, SentinelOkPayload, SentinelResultShape,
    };
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_object::index_vec::IndexVec;

    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const I32: TypeId = TypeId(4);
    const F64: TypeId = TypeId(5);
    const STR: TypeId = TypeId(6);
    const STR_REF: TypeId = TypeId(7);
    const MUT_REF_U32: TypeId = TypeId(8);
    const REF_U32: TypeId = TypeId(9);
    const MUT_REF_F64: TypeId = TypeId(10);
    const POINT: TypeId = TypeId(11);
    const REF_POINT: TypeId = TypeId(12);
    const MUT_REF_POINT: TypeId = TypeId(16);
    const SLICE_U32: TypeId = TypeId(13);
    const REF_SLICE_U32: TypeId = TypeId(14);
    const SIGN: TypeId = TypeId(15);
    const U8: TypeId = TypeId(17);
    const RAW_U32: TypeId = TypeId(18);
    const RAW_I32: TypeId = TypeId(19);
    const ARR_U8_4: TypeId = TypeId(20);
    const POD_PAIR: TypeId = TypeId(21);
    const OPT_U32: TypeId = TypeId(22);
    const OPT_OPT_U32: TypeId = TypeId(23);
    const TAG_ENUM: TypeId = TypeId(24);
    const MUT_REF_TAG_ENUM: TypeId = TypeId(25);
    const INT_SIGN: TypeId = TypeId(26);
    const RES_U32_U32: TypeId = TypeId(27);
    const JS_STRING: TypeId = TypeId(28);
    const O: OriginId = OriginId(0);

    fn def(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 7,
            local_hash: n,
        }
    }

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: def(n),
            instantiation: n as u128,
        }
    }

    fn desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(
                size,
                std::num::NonZeroU64::new(size.clamp(1, 8)).expect("non-zero align"),
            ),
            js: JsFacts::plain(id),
        }
    }

    fn int_desc(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
        let size = u64::from(width.bits() / 8);
        let mut d = desc(id, TypeKind::Integer { signed, width }, size);
        d.js.shape = JsShape::Int(IntFacts { signed, width });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut d = desc(id, TypeKind::Reference { pointee, mutable }, 4);
        d.js.shape = JsShape::Pointer(form);
        d
    }

    fn test_interns(with_js_abort: bool) -> Interns {
        let mut interns = Interns::new();
        if with_js_abort {
            interns.intern_str("js_abort");
            interns.intern_str(WitnessPass::Bce.default_message());
            interns.intern_str(WitnessPass::Gvn.default_message());
            interns.intern_str(WitnessPass::Licm.default_message());
            interns.intern_str(WitnessPass::SliceForward.default_message());
            interns.intern_str(WitnessPass::AbiFlat.default_message());
            interns.intern_str(WitnessPass::EnumRepr.default_message());
            interns.intern_str(WitnessPass::PodFlat.default_message());
            interns.intern_str(WitnessPass::StaticFold.default_message());
            interns.intern_str(WitnessPass::JsString.default_message());
            interns.intern_str(WitnessPass::SliceSort.default_message());
            interns.intern_str(WitnessPass::ScalarCmp.default_message());
            interns.intern_str(WitnessPass::NativeRc.default_message());
            interns.intern_str(WitnessPass::NativeVec.default_message());
            interns.intern_str(WitnessPass::SoaVec.default_message());
        }
        let point_name = interns.intern_str("Point");
        let fx = interns.intern_str("x");
        let fy = interns.intern_str("y");
        let v_neg = interns.intern_str("Neg");
        let v_pos = interns.intern_str("Pos");

        interns.intern_type(desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(desc(BOOL, TypeKind::Bool, 1));
        interns.intern_type(int_desc(U32, false, IntWidth::W32));
        interns.intern_type(int_desc(I32, true, IntWidth::W32));
        interns.intern_type(desc(F64, TypeKind::Float(FloatWidth::F64), 8));

        let mut str_ty = desc(STR, TypeKind::Str, 0);
        str_ty.layout = LayoutFacts::unknown(false);
        str_ty.js.is_indirect = true;
        interns.intern_type(str_ty);
        interns.intern_type(ref_desc(STR_REF, STR, false, PointerForm::Str));
        interns.intern_type(ref_desc(MUT_REF_U32, U32, true, PointerForm::Slot));
        interns.intern_type(ref_desc(REF_U32, U32, false, PointerForm::Slot));
        interns.intern_type(ref_desc(MUT_REF_F64, F64, true, PointerForm::Slot));

        let mut point = desc(
            POINT,
            TypeKind::Adt {
                def: def(100),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: point_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            ty: U32,
                            offset: 0,
                            key: FieldKey::Name(fx),
                        },
                        FieldDescriptor {
                            ty: U32,
                            offset: 4,
                            key: FieldKey::Name(fy),
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
        );
        point.js.is_indirect = true;
        point.js.needs_clone = true;
        interns.intern_type(point);
        interns.intern_type(ref_desc(REF_POINT, POINT, false, PointerForm::Thin));
        interns.intern_type(ref_desc(MUT_REF_POINT, POINT, true, PointerForm::Thin));

        let mut slice = desc(SLICE_U32, TypeKind::Slice(U32), 0);
        slice.layout = LayoutFacts::unknown(false);
        slice.js.is_indirect = true;
        interns.intern_type(slice);
        interns.intern_type(ref_desc(
            REF_SLICE_U32,
            SLICE_U32,
            false,
            PointerForm::FatSlice,
        ));

        let mut sign = desc(
            SIGN,
            TypeKind::Adt {
                def: def(101),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_neg,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_pos,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            4,
        );
        sign.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
        interns.intern_type(sign);

        let mut u8_d = int_desc(U8, false, IntWidth::W8);
        u8_d.js.byte_element = true;
        interns.intern_type(u8_d);

        let mut raw_u32 = desc(
            RAW_U32,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            4,
        );
        raw_u32.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_u32);

        let mut raw_i32 = desc(
            RAW_I32,
            TypeKind::RawPointer {
                pointee: I32,
                mutable: false,
            },
            4,
        );
        raw_i32.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_i32);

        let mut arr_u8_4 = desc(
            ARR_U8_4,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            4,
        );
        arr_u8_4.js.is_indirect = true;
        arr_u8_4.js.needs_clone = true;
        interns.intern_type(arr_u8_4);

        let pod_name = interns.intern_str("PodPair");
        let fa = interns.intern_str("a");
        let fb = interns.intern_str("b");
        let mut pod_pair = desc(
            POD_PAIR,
            TypeKind::Adt {
                def: def(102),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pod_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            ty: U8,
                            offset: 0,
                            key: FieldKey::Name(fa),
                        },
                        FieldDescriptor {
                            ty: ARR_U8_4,
                            offset: 1,
                            key: FieldKey::Name(fb),
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            5,
        );
        pod_pair.js.is_indirect = true;
        pod_pair.js.needs_clone = true;
        interns.intern_type(pod_pair);

        register_test_enum_and_js_string_types(&mut interns, v_neg, v_pos);
        interns
    }

    fn register_test_enum_and_js_string_types(interns: &mut Interns, v_neg: StrId, v_pos: StrId) {
        let v_none = interns.intern_str("None");
        let v_some = interns.intern_str("Some");
        let v_ok = interns.intern_str("Ok");
        let v_err = interns.intern_str("Err");

        let mut opt_u32 = desc(
            OPT_U32,
            TypeKind::Adt {
                def: def(103),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 0,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
        );
        opt_u32.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_u32);
        interns.types.set_specialized_enum_repr(
            OPT_U32,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mut opt_opt_u32 = desc(
            OPT_OPT_U32,
            TypeKind::Adt {
                def: def(104),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: OPT_U32,
                                offset: 0,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
        );
        opt_opt_u32.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_opt_u32);
        interns.types.set_specialized_enum_repr(
            OPT_OPT_U32,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        );
        interns.types.set_sentinel_none(Some("$sn".to_owned()));

        let mut tag_enum = desc(
            TAG_ENUM,
            TypeKind::Adt {
                def: def(105),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 0,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
        );
        tag_enum.js.is_indirect = true;
        tag_enum.js.needs_clone = true;
        tag_enum.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(tag_enum);
        interns
            .types
            .set_specialized_enum_repr(TAG_ENUM, SpecializedEnumRepr::IntTag { fieldless: false });
        interns.intern_type(ref_desc(
            MUT_REF_TAG_ENUM,
            TAG_ENUM,
            true,
            PointerForm::Thin,
        ));

        let mut int_sign = desc(
            INT_SIGN,
            TypeKind::Adt {
                def: def(106),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_neg,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_pos,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            4,
        );
        int_sign.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
        interns.intern_type(int_sign);
        interns
            .types
            .set_specialized_enum_repr(INT_SIGN, SpecializedEnumRepr::IntTag { fieldless: true });

        let mut res_u32 = desc(
            RES_U32_U32,
            TypeKind::Adt {
                def: def(107),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_ok,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 0,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_err,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 0,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
        );
        res_u32.js.is_indirect = true;
        res_u32.js.needs_clone = true;
        res_u32.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(res_u32);

        let js_str_name = interns.intern_str("JsString");
        let js_str_meta = StructMeta {
            boundary_kind: StructBoundaryKind::JsString,
            ..StructMeta::default()
        };
        interns.intern_type(desc(
            JS_STRING,
            TypeKind::Adt {
                def: def(108),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: js_str_name,
                    fields: IndexVec::new(),
                    meta: js_str_meta,
                },
            },
            4,
        ));
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn lower_and_verify_js<S: crate::jir::repr::FuncStage>(
        name: &str,
        func: &VerifiedFunc<S>,
        interns: &Interns,
        profile: Profile,
    ) -> String {
        lower_and_verify_js_with_plans(name, func, interns, profile, &DEFAULT_WHOLE_PROGRAM_PLANS)
    }

    fn lower_and_verify_js_with_plans<S: crate::jir::repr::FuncStage>(
        name: &str,
        func: &VerifiedFunc<S>,
        interns: &Interns,
        profile: Profile,
        plans: &WholeProgramPlans<'_>,
    ) -> String {
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(profile));
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns,
            table: &interns.types,
            opts: &opts,
            plans,
            call_retargets: EMPTY_CALL_RETARGETS,
            str_repr: StrWireRepr::default(),
            ascii: None,
        };
        let lowered = lower_func_probe(&input, func).expect("lower_func_probe must succeed");
        let cfg = VerifyConfig::default();
        if let Err(errs) = verify_decl(&lowered.decl, &cfg) {
            panic!(
                "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
                crate::lower::js::verify_ast::format_errors(&errs),
                jsast::stmt_to_string(&lowered.decl),
            );
        }
        jsast::stmt_to_string(&lowered.decl)
    }

    fn lower_and_verify_js_final(
        name: &str,
        func: &VerifiedFunc<crate::jir::repr::AbiRewritten>,
        interns: &Interns,
        profile: Profile,
        phase: FinalPhase<'_>,
        plans: &WholeProgramPlans<'_>,
    ) -> String {
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(profile));
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns,
            table: &interns.types,
            opts: &opts,
            plans,
            call_retargets: EMPTY_CALL_RETARGETS,
            str_repr: StrWireRepr::default(),
            ascii: None,
        };
        let lowered = lower_func_final(&input, func, phase).expect("lower_func_final must succeed");
        let cfg = VerifyConfig::default();
        if let Err(errs) = verify_decl(&lowered.decl, &cfg) {
            panic!(
                "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
                crate::lower::js::verify_ast::format_errors(&errs),
                jsast::stmt_to_string(&lowered.decl),
            );
        }
        jsast::stmt_to_string(&lowered.decl)
    }

    fn run_in_node(fn_js: &str, harness_js: &str) {
        let core_shim = include_str!("../../../runtime/shim/00_core.js");
        let interop_shim = include_str!("../../../runtime/shim/11_std_interop.js");
        let script = format!("{core_shim}\n{interop_shim}\n{fn_js}\n{harness_js}\n");
        let mut child = std::process::Command::new("node")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("node must spawn");
        std::io::Write::write_all(
            child.stdin.as_mut().expect("piped stdin"),
            script.as_bytes(),
        )
        .expect("write node script");
        let out = child.wait_with_output().expect("node must execute");
        assert!(
            out.status.success(),
            "node execution failed:\nstdout:\n{}\nstderr:\n{}\nJS:\n{fn_js}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    fn count_shadow_trap_blocks(func: &Func, interns: Option<&Interns>) -> usize {
        func.blocks
            .indices()
            .filter(|&bb| is_shadow_trap_block(func, bb, interns))
            .count()
    }

    fn build_bce_func() -> Func {
        let mut b = FuncBuilder::new(item(1), sig(vec![U32], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let seven = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let mask = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: seven,
                ty: U32,
            },
            U32,
            O,
        );
        let sixteen = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let in_bounds = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: mask,
                r: sixteen,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            e,
            OpKind::Assert {
                cond: in_bounds,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: sixteen,
                    index: mask,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(e, RTerm::Return(Some(mask)));
        b.finish()
    }

    #[test]
    fn disabled_by_default_produces_zero_shadow_checks() {
        let _off = ScopedDynamicWitness::disable();
        assert!(!enabled());

        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let verified = build_bce_func()
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let mut stats = OptStats::default();
        let out = optimize_verified_with_facts_and_effects(
            verified,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .expect("optimize ok");
        assert_eq!(stats.asserts_removed, 1);
        assert_eq!(stats.witnesses_failed, 0);
        assert_eq!(count_shadow_trap_blocks(&out, Some(&interns)), 0);
    }

    #[test]
    fn bce_shadow_witness_survives_full_pipeline_and_verifies_in_node() {
        let _on = ScopedDynamicWitness::enable();
        assert!(enabled());

        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let verified = build_bce_func()
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let mut stats = OptStats::default();
        let out = optimize_verified_with_facts_and_effects(
            verified,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .expect("optimize ok");
        assert_eq!(stats.asserts_removed, 1);
        assert_eq!(stats.witnesses_failed, 0);
        assert!(
            out.blocks.iter().all(|blk| !blk
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Assert { .. }))),
            "original Assert must be eliminated"
        );
        assert_eq!(
            count_shadow_trap_blocks(&out, Some(&interns)),
            1,
            "BCE shadow trap block must survive trailing DCE and sink_pure_ops"
        );

        for profile in [Profile::Dev, Profile::ReleaseSize, Profile::ReleaseSpeed] {
            let js = lower_and_verify_js("bce_ok", &out, &interns, profile);
            assert!(
                js.contains("dynamic witness [bce]"),
                "profile {profile:?} JS must contain BCE dynamic witness abort:\n{js}"
            );
            run_in_node(
                &js,
                r#"
                if (bce_ok(0) !== 0) throw new Error("expected 0");
                if (bce_ok(7) !== 7) throw new Error("expected 7");
                if (bce_ok(255) !== 7) throw new Error("expected 7");
                "#,
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds GVN shadow-witness fixture covering deref, cell, field, discriminant, and NaN"
    )]
    fn gvn_shadow_witness_covers_deref_cell_field_discriminant_and_float_nan() {
        let _on = ScopedDynamicWitness::enable();
        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        // 1. StoreThrough -> Deref (with subsequent overwriting StoreThrough testing DSE safety),
        //    Deref -> Deref, Field -> Field, and Discriminant -> Discriminant in the full pipeline.
        let mut b = FuncBuilder::new(
            item(2),
            sig(vec![MUT_REF_POINT, MUT_REF_U32, POINT, SIGN], U32),
        );
        let e = FuncBuilder::ENTRY;
        let pt_mut = b.param(MUT_REF_POINT, O);
        let ptr = b.param(MUT_REF_U32, O);
        let pt = b.param(POINT, O);
        let sign = b.param(SIGN, O);
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let fx_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(pt_mut),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        // Store 42, load through fx_ptr (store-to-load forwarded to 42!), then overwrite with 99:
        // DSE must NOT delete the store of 42 while the shadow check reads `*fx_ptr`!
        b.effect(e, OpKind::StoreThrough { ptr: fx_ptr, v: c1 }, O);
        let d_fwd = b.op(e, OpKind::Deref(fx_ptr), U32, O);
        b.effect(e, OpKind::StoreThrough { ptr: fx_ptr, v: c2 }, O);
        let d1 = b.op(e, OpKind::Deref(ptr), U32, O);
        let d2 = b.op(e, OpKind::Deref(ptr), U32, O);
        let f1 = b.op(
            e,
            OpKind::Field {
                base: pt,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let f2 = b.op(
            e,
            OpKind::Field {
                base: pt,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let disc1 = b.op(e, OpKind::Discriminant(sign), U32, O);
        let disc2 = b.op(e, OpKind::Discriminant(sign), U32, O);
        let s1 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: d_fwd,
                r: d1,
                ty: U32,
            },
            U32,
            O,
        );
        let s2 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: d2,
                ty: U32,
            },
            U32,
            O,
        );
        let s3 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s2,
                r: f1,
                ty: U32,
            },
            U32,
            O,
        );
        let s4 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s3,
                r: f2,
                ty: U32,
            },
            U32,
            O,
        );
        let s5 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s4,
                r: disc1,
                ty: U32,
            },
            U32,
            O,
        );
        let s6 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s5,
                r: disc2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(s6)));
        let func = b
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let mut stats = OptStats::default();
        let out = optimize_verified_with_facts_and_effects(
            func,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .expect("optimize ok");
        assert_eq!(stats.witnesses_failed, 0);
        assert_eq!(
            count_shadow_trap_blocks(&out, Some(&interns)),
            4,
            "expected 4 GVN shadow trap blocks (store-to-load, deref, field, discriminant)"
        );
        let js = lower_and_verify_js("gvn_ok", &out, &interns, Profile::ReleaseSpeed);
        assert!(js.contains("dynamic witness [gvn]"), "JS:\n{js}");
        run_in_node(
            &js,
            r#"
            const mutPt = { x: 0, y: 1 };
            const slot = { $b: [7], $o: 0 };
            const got = gvn_ok(mutPt, slot, { x: 10, y: 20 }, "Pos");
            // 42 + 7 + 7 + 10 + 10 + 1 + 1 = 78
            if (got !== 78) throw new Error("expected 78, got " + got);
            if (mutPt.x !== 99) throw new Error("expected final store 99");
            "#,
        );

        // 1b. Direct CellLoad -> CellLoad forwarding shadow witness.
        let mut bc = FuncBuilder::new(item(14), sig(vec![U32], U32));
        let ec = FuncBuilder::ENTRY;
        let x = bc.param(U32, O);
        let cell = bc.cell(U32, false, O);
        bc.effect(ec, OpKind::CellAlloc(cell), O);
        bc.effect(ec, OpKind::CellStore { cell, v: x }, O);
        let cl1 = bc.op(ec, OpKind::CellLoad(cell), U32, O);
        let cl2 = bc.op(ec, OpKind::CellLoad(cell), U32, O);
        let csum = bc.op(
            ec,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cl1,
                r: cl2,
                ty: U32,
            },
            U32,
            O,
        );
        bc.terminate(ec, RTerm::Return(Some(csum)));
        let mut cfunc = bc.finish();
        let mut w = Vec::new();
        assert!(crate::opt::gvn::run_with_dynamic_witness(
            &mut cfunc,
            &interns.types,
            Some(&interns),
            None,
            &mut w,
            true,
        ));
        let c_ver = cfunc
            .into_verified::<PreAbi>(&interns.types)
            .expect("CellLoad shadow check verifies");
        assert_eq!(count_shadow_trap_blocks(&c_ver, Some(&interns)), 1);
        let c_js = lower_and_verify_js("gvn_cell_ok", &c_ver, &interns, Profile::ReleaseSpeed);
        assert!(c_js.contains("dynamic witness [gvn]"), "JS:\n{c_js}");
        run_in_node(
            &c_js,
            r#"if (gvn_cell_ok(13) !== 26) throw new Error("expected 26");"#,
        );

        // 2. Float (f64) Deref forwarding must treat NaN == NaN cleanly (no false abort).
        let mut bf = FuncBuilder::new(item(3), sig(vec![MUT_REF_F64], F64));
        let ef = FuncBuilder::ENTRY;
        let fptr = bf.param(MUT_REF_F64, O);
        let fa = bf.op(ef, OpKind::Deref(fptr), F64, O);
        let fb = bf.op(ef, OpKind::Deref(fptr), F64, O);
        let fsum = bf.op(
            ef,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: fa,
                r: fb,
                ty: F64,
            },
            F64,
            O,
        );
        bf.terminate(ef, RTerm::Return(Some(fsum)));
        let f_func = bf
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let mut f_stats = OptStats::default();
        let f_out = optimize_verified_with_facts_and_effects(
            f_func,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut f_stats,
        )
        .expect("optimize ok");
        assert_eq!(count_shadow_trap_blocks(&f_out, Some(&interns)), 1);
        let f_js = lower_and_verify_js("gvn_f64_ok", &f_out, &interns, Profile::ReleaseSpeed);
        run_in_node(
            &f_js,
            r#"
            if (gvn_f64_ok({ $b: [1.5], $o: 0 }) !== 3.0) throw new Error("1.5+1.5");
            if (!Number.isNaN(gvn_f64_ok({ $b: [NaN], $o: 0 }))) throw new Error("NaN must not false-abort");
            if (gvn_f64_ok({ $b: [-0.0], $o: 0 }) !== 0.0) throw new Error("-0.0");
            "#,
        );
    }

    #[test]
    fn licm_shadow_witness_covers_deref_field_ptr_metadata_and_survives_gvn_and_range() {
        let _on = ScopedDynamicWitness::enable();
        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        // Loop over `i = 0..n` reading `(*pt_ref).x` via single-use BorrowView + Deref,
        // `pt_val.y` via Field, and `slice.len()` via PtrMetadata — all 3 hoist to preheader and
        // their shadow checks MUST survive subsequent GVN, DCE, Range, and sink_pure_ops!
        let mut b = FuncBuilder::new(
            item(4),
            sig(vec![REF_POINT, POINT, REF_SLICE_U32, U32], U32),
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let pt_ref = b.param(REF_POINT, O);
        let pt_val = b.param(POINT, O);
        let slice = b.param(REF_SLICE_U32, O);
        let n = b.param(U32, O);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );

        let i = b.block_param(header, U32, O);
        let acc = b.block_param(header, U32, O);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );

        let x_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(pt_ref),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let x_val = b.op(body, OpKind::Deref(x_ref), U32, O);
        let y_val = b.op(
            body,
            OpKind::Field {
                base: pt_val,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let slen = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U32,
            },
            U32,
            O,
        );
        let t1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: x_val,
                ty: U32,
            },
            U32,
            O,
        );
        let t2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: t1,
                r: y_val,
                ty: U32,
            },
            U32,
            O,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: t2,
                r: slen,
                ty: U32,
            },
            U32,
            O,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let func = b
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let mut stats = OptStats::default();
        let out = optimize_verified_with_facts_and_effects(
            func,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .expect("optimize ok");
        assert_eq!(stats.witnesses_failed, 0);
        // All 3 LICM hoisted reads (`Deref`, `Field`, `PtrMetadata`) must keep their shadow checks
        // alive across GVN, Range, and DCE!
        assert_eq!(
            count_shadow_trap_blocks(&out, Some(&interns)),
            3,
            "all 3 LICM shadow checks (Deref, Field, PtrMetadata) must survive GVN, Range, and DCE"
        );
        let js = lower_and_verify_js("licm_ok", &out, &interns, Profile::ReleaseSpeed);
        assert!(js.contains("dynamic witness [licm]"), "JS:\n{js}");
        run_in_node(
            &js,
            r#"
            const res = licm_ok({ x: 3, y: 4 }, { x: 1, y: 5 }, { $b: [1, 2], $o: 0, $l: 2 }, 4);
            // 4 * (3 + 5 + 2) = 40
            if (res !== 40) throw new Error("expected 40, got " + res);
            if (licm_ok({ x: 3, y: 4 }, { x: 1, y: 5 }, { $b: [], $o: 0, $l: 0 }, 0) !== 0) {
                throw new Error("expected 0 for 0 iterations");
            }
            "#,
        );
    }

    #[test]
    fn negative_forged_bce_violation_aborts_uncatchably_in_node() {
        let interns = test_interns(true);
        let mut b = FuncBuilder::new(item(10), sig(vec![U32, U32], U32));
        let e = FuncBuilder::ENTRY;
        let idx = b.param(U32, O);
        let len = b.param(U32, O);
        let in_bounds = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(idx)));
        let mut func = b.finish();
        // Simulate a forged BCE proof that deleted a bounds check at `(e, 1)` even though `idx`
        // can exceed `len` at runtime.
        assert!(materialize_bce_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            &[BceShadowSite {
                block: e,
                insert_at: 1,
                cond: in_bounds,
                index: idx,
                length: len,
                origin: O,
            }],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let js = lower_and_verify_js("forged_bce", &verified, &interns, Profile::ReleaseSpeed);
        run_in_node(
            &js,
            r#"
            if (forged_bce(2, 5) !== 2) throw new Error("in-bounds must succeed");
            for (const bad of [[5, 5], [9, 5]]) {
                let caught = null;
                try {
                    __rt.js_catch_unwind((args) => forged_bce(args[0], args[1]), bad);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("forged BCE violation was swallowed or did not throw!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [bce]")) {
                    throw new Error("missing [bce] diagnostic: " + caught.message);
                }
            }
            "#,
        );
    }

    #[test]
    fn negative_forged_gvn_violation_aborts_uncatchably_in_node() {
        let interns = test_interns(true);
        let mut b = FuncBuilder::new(item(11), sig(vec![MUT_REF_U32], U32));
        let e = FuncBuilder::ENTRY;
        let ptr = b.param(MUT_REF_U32, O);
        let prev = b.op(e, OpKind::Deref(ptr), U32, O);
        let ninety_nine = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        // Intervening mutation to `*ptr` that a buggy GVN missed!
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr,
                v: ninety_nine,
            },
            O,
        );
        let actual = b.op(e, OpKind::Deref(ptr), U32, O);
        // Downstream uses the forged forwarded value `prev`.
        b.terminate(e, RTerm::Return(Some(prev)));
        let mut func = b.finish();
        assert!(materialize_gvn_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            vec![GvnShadowSite {
                pass: WitnessPass::Gvn,
                block: e,
                anchor_val: actual,
                actual: ActualSource::Existing(actual),
                expected: prev,
                ty: U32,
                origin: O,
            }],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let js = lower_and_verify_js("forged_gvn", &verified, &interns, Profile::ReleaseSpeed);
        run_in_node(
            &js,
            r#"
            // Matching initial value (99 -> 99) does not trip.
            if (forged_gvn({ $b: [99], $o: 0 }) !== 99) throw new Error("matching value must pass");
            // Mutated value (10 -> 99) must immediately abort uncaught through js_catch_unwind!
            let caught = null;
            try {
                __rt.js_catch_unwind((s) => forged_gvn(s), { $b: [10], $o: 0 });
            } catch (e) {
                caught = e;
            }
            if (!caught) throw new Error("forged GVN violation was swallowed or did not throw!");
            if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
            if (!String(caught.message).includes("dynamic witness [gvn]")) {
                throw new Error("missing [gvn] diagnostic: " + caught.message);
            }
            "#,
        );
    }

    #[test]
    fn negative_forged_licm_violation_aborts_uncatchably_in_node() {
        let interns = test_interns(true);
        let mut b = FuncBuilder::new(item(12), sig(vec![MUT_REF_U32, U32], U32));
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let ptr = b.param(MUT_REF_U32, O);
        let n = b.param(U32, O);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let mutated = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 777,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        // Buggy LICM hoisted `hoisted = *ptr` into preheader even though the loop writes `*ptr`.
        let hoisted = b.op(entry, OpKind::Deref(ptr), U32, O);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );

        let i = b.block_param(header, U32, O);
        let acc = b.block_param(header, U32, O);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );

        // Mutation inside loop body before the original in-loop read site!
        b.effect(body, OpKind::StoreThrough { ptr, v: mutated }, O);
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: hoisted,
                ty: U32,
            },
            U32,
            O,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        assert!(materialize_licm_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            vec![LicmShadowSite {
                pass: WitnessPass::Licm,
                block: body,
                insert_at: 1,
                seq: 0,
                hoisted_val: hoisted,
                helpers: Vec::new(),
                read_kind: OpKind::Deref(ptr),
                ty: U32,
                mode: LicmCheckMode::Scalar,
                origin: O,
            }],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let js = lower_and_verify_js("forged_licm", &verified, &interns, Profile::ReleaseSpeed);
        run_in_node(
            &js,
            r#"
            // 0 iterations never enters loop body -> succeeds.
            if (forged_licm({ $b: [10], $o: 0 }, 0) !== 0) throw new Error("0-iter must pass");
            // Entering loop mutates 10 -> 777 -> shadow check must abort uncaught!
            let caught = null;
            try {
                __rt.js_catch_unwind((s) => forged_licm(s, 2), { $b: [10], $o: 0 });
            } catch (e) {
                caught = e;
            }
            if (!caught) throw new Error("forged LICM violation was swallowed or did not throw!");
            if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
            if (!String(caught.message).includes("dynamic witness [licm]")) {
                throw new Error("missing [licm] diagnostic: " + caught.message);
            }
            "#,
        );
    }

    #[test]
    fn fallback_without_js_abort_intern_still_aborts_uncatchably_in_node() {
        let interns = test_interns(false);
        assert!(interns.str_id("js_abort").is_none());

        let mut b = FuncBuilder::new(item(13), sig(vec![U32, U32], U32));
        let e = FuncBuilder::ENTRY;
        let idx = b.param(U32, O);
        let len = b.param(U32, O);
        let in_bounds = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(idx)));
        let mut func = b.finish();
        assert!(materialize_bce_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            &[BceShadowSite {
                block: e,
                insert_at: 1,
                cond: in_bounds,
                index: idx,
                length: len,
                origin: O,
            }],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let js = lower_and_verify_js("fallback_bce", &verified, &interns, Profile::ReleaseSpeed);
        run_in_node(
            &js,
            r#"
            if (fallback_bce(1, 4) !== 1) throw new Error("in-bounds must pass");
            let caught = null;
            try {
                __rt.js_catch_unwind((args) => fallback_bce(args[0], args[1]), [4, 4]);
            } catch (e) {
                caught = e;
            }
            if (!caught) throw new Error("fallback BCE trap did not throw!");
            if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
            "#,
        );
    }

    #[test]
    fn slice_forward_shadow_witness_survives_full_pipeline_and_verifies_in_node() {
        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let build_fn = || {
            let mut b = FuncBuilder::new(item(20), sig(vec![RAW_U32, U32, U32], U32));
            let e = FuncBuilder::ENTRY;
            let ptr = b.param(RAW_U32, O);
            let len = b.param(U32, O);
            let idx = b.param(U32, O);
            let view = b.op(e, OpKind::SliceView { ptr, len }, REF_SLICE_U32, O);
            let elem_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(view),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let val = b.op(e, OpKind::Deref(elem_ref), U32, O);
            b.terminate(e, RTerm::Return(Some(val)));
            b.finish()
        };

        // Disabled mode must emit zero shadow trap blocks.
        {
            let _off = ScopedDynamicWitness::disable();
            let verified = build_fn()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            assert_eq!(count_shadow_trap_blocks(&out, Some(&interns)), 0);
        }

        // Enabled mode emits a live `[slice_forward]` shadow check surviving full Phase C.
        {
            let _on = ScopedDynamicWitness::enable();
            let verified = build_fn()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            assert_eq!(stats.witnesses_failed, 0);
            assert!(
                count_shadow_trap_blocks(&out, Some(&interns)) >= 1,
                "slice_forward shadow trap must survive DCE, LICM, GVN, Range, and sink_pure"
            );
            let js = lower_and_verify_js("sf_ok", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [slice_forward]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                __rt.slice_from_parts = (p, l) => ({ $b: p.$b, $o: p.$o, $l: l });
                const buf = [10, 20, 30, 40];
                if (sf_ok({ $b: buf, $o: 0 }, 4, 2) !== 30) throw new Error("expected 30");
                if (sf_ok({ $b: buf, $o: 1 }, 3, 2) !== 40) throw new Error("expected 40");
                "#,
            );
        }
    }

    #[test]
    fn negative_forged_slice_forward_violation_aborts_uncatchably_in_node() {
        let interns = test_interns(true);
        // Simulate a forged slice_forward pass that forwarded `BorrowView(view, [Deref, Index(idx)])`
        // to `Offset(wrong_ptr, idx)` instead of `view`'s own pointer, OR allowed OOB/len mismatch!
        let mut b = FuncBuilder::new(item(21), sig(vec![REF_SLICE_U32, RAW_U32, U32, U32], U32));
        let e = FuncBuilder::ENTRY;
        let view = b.param(REF_SLICE_U32, O);
        let wrong_ptr = b.param(RAW_U32, O);
        let claimed_len = b.param(U32, O);
        let idx = b.param(U32, O);
        let off = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: wrong_ptr,
                r: idx,
                ty: RAW_U32,
            },
            RAW_U32,
            O,
        );
        let fwd_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(off),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let read = b.op(e, OpKind::Deref(fwd_ref), U32, O);
        b.terminate(e, RTerm::Return(Some(read)));
        let mut func = b.finish();
        assert!(materialize_slice_forward_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            &[SliceForwardShadowSite {
                block: e,
                split_idx: 2,
                orig_view: view,
                expected_len: claimed_len,
                index: idx,
                forwarded_ref: Some(fwd_ref),
                origin: O,
            }],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let js = lower_and_verify_js("forged_sf", &verified, &interns, Profile::ReleaseSpeed);
        run_in_node(
            &js,
            r#"
            const a = [10, 20, 30];
            const b = [10, 99, 30];
            // Matching slice, ptr, len, in-bounds index -> passes.
            if (forged_sf({ $b: a, $o: 0, $l: 3 }, { $b: a, $o: 0 }, 3, 1) !== 20) {
                throw new Error("valid case must pass");
            }
            const badCases = [
                // 1. Forwarded pointer points to different value (99 vs 20)
                [{ $b: a, $o: 0, $l: 3 }, { $b: b, $o: 0 }, 3, 1],
                // 2. Claimed length mismatch (3 vs 2)
                [{ $b: a, $o: 0, $l: 3 }, { $b: a, $o: 0 }, 2, 1],
                // 3. Out-of-bounds index (3 >= 3)
                [{ $b: a, $o: 0, $l: 3 }, { $b: a, $o: 0 }, 3, 3],
            ];
            for (const args of badCases) {
                let caught = null;
                try {
                    __rt.js_catch_unwind((x) => forged_sf(x[0], x[1], x[2], x[3]), args);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("forged slice_forward violation did not throw!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [slice_forward]")) {
                    throw new Error("missing [slice_forward] diagnostic: " + caught.message);
                }
            }
            "#,
        );
    }

    #[test]
    fn abi_flat_shadow_witness_positive_and_negative_in_node() {
        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        // 1. `&mut Point` with `written_mask = 0b01` (only `x` written, `y` claimed unwritten)
        //    + `&mut u32` (`ScalarRefAccess::MutReadOnly`).
        let flat_sig = FlatSig {
            params: vec![
                Some(FlatParam {
                    ty: POINT,
                    kind: FlatParamKind::Aggregate {
                        field_tys: vec![U32, U32],
                        passed: vec![0, 1],
                        access: ParamAccess::MutRef { written_mask: 0b01 },
                    },
                }),
                Some(FlatParam {
                    ty: U32,
                    kind: FlatParamKind::ScalarRef {
                        access: ScalarRefAccess::MutReadOnly,
                    },
                }),
            ],
            result: None,
            spill: 0,
            returns_out_field: true,
        };

        // 1a. Positive callee: writes ONLY `pt.x = *r`, leaves `pt.y` and `*r` unmodified.
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(22), sig(vec![MUT_REF_POINT, MUT_REF_U32], UNIT));
            let e = FuncBuilder::ENTRY;
            let pt_mut = b.param(MUT_REF_POINT, O);
            let r_mut = b.param(MUT_REF_U32, O);
            let r_val = b.op(e, OpKind::Deref(r_mut), U32, O);
            let pt_x = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(pt_mut),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: pt_x,
                    v: r_val,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            let mut func = b.finish();
            rewrite_callee_with_dynamic_witness(
                &mut func,
                &flat_sig,
                Some(&interns.types),
                Some(&interns),
                true,
            );
            let verified = func
                .into_verified::<PreAbi>(&interns.types)
                .expect("abi_flat rewritten callee verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            assert_eq!(stats.witnesses_failed, 0);
            assert!(
                count_shadow_trap_blocks(&out, Some(&interns)) >= 2,
                "both unwritten Point.y and MutReadOnly ScalarRef shadow checks must survive"
            );
            let js = lower_and_verify_js("abi_flat_ok", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [abi_flat]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (abi_flat_ok(1, 2, 77) !== 77) throw new Error("expected out x=77");
                "#,
            );
        }

        // 1b. Negative fault injection: buggy callee mutates `pt.y` even though `written_mask = 0b01`!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(23), sig(vec![MUT_REF_POINT, MUT_REF_U32], UNIT));
            let e = FuncBuilder::ENTRY;
            let pt_mut = b.param(MUT_REF_POINT, O);
            let _r_mut = b.param(MUT_REF_U32, O);
            let c999 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 999,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let pt_y = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(pt_mut),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: pt_y, v: c999 }, O);
            b.terminate(e, RTerm::Return(None));
            let mut func = b.finish();
            rewrite_callee_with_dynamic_witness(
                &mut func,
                &flat_sig,
                Some(&interns.types),
                Some(&interns),
                true,
            );
            let verified = func
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let js = lower_and_verify_js(
                "abi_flat_bad_mask",
                &verified,
                &interns,
                Profile::ReleaseSpeed,
            );
            run_in_node(
                &js,
                r#"
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => abi_flat_bad_mask(1, 2, 7), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("unwritten-field mutation was not caught!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [abi_flat]")) {
                    throw new Error("missing [abi_flat] diagnostic: " + caught.message);
                }
                "#,
            );
        }

        // 1c. Negative fault injection: buggy callee mutates `ScalarRefAccess::MutReadOnly`!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(24), sig(vec![MUT_REF_POINT, MUT_REF_U32], UNIT));
            let e = FuncBuilder::ENTRY;
            let _pt_mut = b.param(MUT_REF_POINT, O);
            let r_mut = b.param(MUT_REF_U32, O);
            let c888 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 888,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: r_mut,
                    v: c888,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            let mut func = b.finish();
            rewrite_callee_with_dynamic_witness(
                &mut func,
                &flat_sig,
                Some(&interns.types),
                Some(&interns),
                true,
            );
            let verified = func
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let js = lower_and_verify_js(
                "abi_flat_bad_scalar",
                &verified,
                &interns,
                Profile::ReleaseSpeed,
            );
            run_in_node(
                &js,
                r#"
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => abi_flat_bad_scalar(1, 2, 7), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("MutReadOnly scalar mutation was not caught!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [abi_flat]")) {
                    throw new Error("missing [abi_flat] diagnostic: " + caught.message);
                }
                "#,
            );
        }
    }

    #[test]
    fn abi_flat_mut_enum_and_sentinel_shadow_witness_in_node() {
        let interns = test_interns(true);
        // 2. MutEnum flat-ABI switch default trap (corrupted tag 99 aborts uncatchably!).
        {
            let _on = ScopedDynamicWitness::enable();
            let mut_enum_sig = FlatSig {
                params: vec![Some(FlatParam {
                    ty: TAG_ENUM,
                    kind: FlatParamKind::MutEnum {
                        field_tys: vec![U32, U32],
                        passed: vec![0, 1],
                        written: false,
                    },
                })],
                result: None,
                spill: 0,
                returns_out_field: false,
            };
            let mut b = FuncBuilder::new(item(25), sig(vec![MUT_REF_TAG_ENUM], U32));
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_REF_TAG_ENUM, O);
            let cur = b.op(e, OpKind::Deref(p), TAG_ENUM, O);
            let d = b.op(e, OpKind::Discriminant(cur), U32, O);
            b.terminate(e, RTerm::Return(Some(d)));
            let mut func = b.finish();
            rewrite_callee_with_dynamic_witness(
                &mut func,
                &mut_enum_sig,
                Some(&interns.types),
                Some(&interns),
                true,
            );
            let verified = func
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let js =
                lower_and_verify_js("abi_mut_enum", &verified, &interns, Profile::ReleaseSpeed);
            run_in_node(
                &js,
                r#"
                if (abi_mut_enum(0, 0) !== 0) throw new Error("variant 0 must pass");
                if (abi_mut_enum(1, 42) !== 1) throw new Error("variant 1 must pass");
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => abi_mut_enum(99, 0), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("corrupted MutEnum tag 99 did not trap!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [abi_flat]")) {
                    throw new Error("missing [abi_flat] diagnostic: " + caught.message);
                }
                "#,
            );
        }

        // 3. SentinelResult Ok-payload collision check in lower/js/emit/sentinel.rs!
        {
            let _on = ScopedDynamicWitness::enable();
            let sentinel_shape = SentinelResultShape {
                ty: RES_U32_U32,
                ok_variant: 0,
                err_variant: 1,
                ok_payload: SentinelOkPayload::Single { field: 0, ty: U32 },
                err_field: Some((0, U32)),
            };
            let target_sig = FlatSig {
                params: vec![None],
                result: Some(FlatResult {
                    ty: RES_U32_U32,
                    kind: FlatResultKind::Sentinel(sentinel_shape),
                }),
                spill: 1,
                returns_out_field: false,
            };
            let abi_plan = AbiPlan::for_target_test(
                item(26),
                JsName::new("abi_sentinel_ok".to_owned()),
                target_sig.clone(),
            )
            .with_sentinel_err_test(JsName::new("$se".to_owned()));
            let mut b = FuncBuilder::new(item(26), sig(vec![U32], RES_U32_U32));
            let e = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let ok_agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: RES_U32_U32,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                RES_U32_U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(ok_agg)));
            let mut func = b.finish();
            rewrite_calls_with_dynamic_witness(
                &mut func,
                &abi_plan,
                Some(&interns.types),
                Some(&interns),
                true,
            );
            let verified = func
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies")
                .into_abi_rewritten_unchanged();
            let js = lower_and_verify_js_final(
                "abi_sentinel_ok",
                &verified,
                &interns,
                Profile::ReleaseSpeed,
                FinalPhase {
                    abi: Some(ActiveAbi::new(&abi_plan).with_target(Some(&target_sig))),
                    bigints: None,
                },
                &DEFAULT_WHOLE_PROGRAM_PLANS,
            );
            assert!(js.contains("dynamic witness [abi_flat]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                const $se = {};
                if (abi_sentinel_ok(42) !== 42) throw new Error("normal Ok(42) must pass");
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => abi_sentinel_ok($se), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("Sentinel Ok === $se collision did not trap!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [abi_flat]")) {
                    throw new Error("missing [abi_flat] diagnostic: " + caught.message);
                }
                "#,
            );
        }
    }

    #[test]
    fn enum_repr_shadow_witness_covers_null_niche_sentinel_niche_and_int_tag_in_node() {
        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        // 1. NullNiche Option<u32>: construction Some(x) + downcast extraction.
        let build_null_niche = || {
            let mut b = FuncBuilder::new(item(30), sig(vec![U32, OPT_U32], U32));
            let e = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let opt_in = b.param(OPT_U32, O);
            let made = b.op(
                e,
                OpKind::Aggregate {
                    ty: OPT_U32,
                    variant: 1,
                    active_field: None,
                    fields: vec![x],
                },
                OPT_U32,
                O,
            );
            let a = b.op(
                e,
                OpKind::Field {
                    base: made,
                    variant: Some(1),
                    field: 0,
                },
                U32,
                O,
            );
            let b_val = b.op(
                e,
                OpKind::Field {
                    base: opt_in,
                    variant: Some(1),
                    field: 0,
                },
                U32,
                O,
            );
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: b_val,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            b.finish()
        };
        {
            let _on = ScopedDynamicWitness::enable();
            let verified = build_null_niche()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            assert_eq!(stats.witnesses_failed, 0);
            assert!(count_shadow_trap_blocks(&out, Some(&interns)) >= 1);
            let js = lower_and_verify_js("enum_null_niche", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [enum_repr]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (enum_null_niche(3, 4) !== 7) throw new Error("expected 7");
                // Fault injection: passing null for NullNiche Option::Some downcast MUST abort!
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => enum_null_niche(3, null), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("NullNiche downcast on null did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                    throw new Error("missing [enum_repr] diagnostic: " + caught.message);
                }
                // Also test NullNiche construction directly when `made` is not scalarized by PEA:
                "#,
            );
        }

        // 1b. Direct NullNiche Some(x) construction returning OPT_U32: payload === null MUST abort!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(31), sig(vec![U32], OPT_U32));
            let e = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let made = b.op(
                e,
                OpKind::Aggregate {
                    ty: OPT_U32,
                    variant: 1,
                    active_field: None,
                    fields: vec![x],
                },
                OPT_U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(made)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            let js = lower_and_verify_js("make_null_niche", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [enum_repr]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (make_null_niche(0) !== 0) throw new Error("Some(0) must pass");
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => make_null_niche(null), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("NullNiche Some(null) collision did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                    throw new Error("missing [enum_repr] diagnostic: " + caught.message);
                }
                "#,
            );
        }

        // 2. SentinelNiche Option<Option<u32>>: Some(None) (null) & Some(Some(7)) pass, Some($sn) aborts!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(32), sig(vec![OPT_U32], OPT_OPT_U32));
            let e = FuncBuilder::ENTRY;
            let inner = b.param(OPT_U32, O);
            let outer = b.op(
                e,
                OpKind::Aggregate {
                    ty: OPT_OPT_U32,
                    variant: 1,
                    active_field: None,
                    fields: vec![inner],
                },
                OPT_OPT_U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(outer)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            let js =
                lower_and_verify_js("make_sentinel_niche", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [enum_repr]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                const $sn = {};
                if (make_sentinel_niche(null) !== null) throw new Error("Some(None) must pass");
                if (make_sentinel_niche(7) !== 7) throw new Error("Some(Some(7)) must pass");
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => make_sentinel_niche($sn), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("SentinelNiche Some($sn) collision did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                    throw new Error("missing [enum_repr] diagnostic: " + caught.message);
                }
                "#,
            );
        }
    }

    #[test]
    fn enum_repr_int_tag_shadow_witness_in_node() {
        let interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        // 3. IntTag (fieldless + payload): valid 0/1 tags pass, baseline string tag "Pos" / out-of-range 99 abort!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(33), sig(vec![INT_SIGN, TAG_ENUM], U32));
            let e = FuncBuilder::ENTRY;
            let s = b.param(INT_SIGN, O);
            let te = b.param(TAG_ENUM, O);
            let d = b.op(e, OpKind::Discriminant(s), U32, O);
            let f = b.op(
                e,
                OpKind::Field {
                    base: te,
                    variant: Some(1),
                    field: 0,
                },
                U32,
                O,
            );
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: d,
                    r: f,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            let js = lower_and_verify_js("enum_int_tag", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [enum_repr]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (enum_int_tag(1, { TAG: 1, 0: 10 }) !== 11) throw new Error("expected 11");
                if (enum_int_tag(0, { TAG: 1, 0: 10 }) !== 10) throw new Error("expected 10");
                const badCases = [
                    ["Pos", { TAG: 1, 0: 10 }],
                    [99, { TAG: 1, 0: 10 }],
                    [0, { TAG: 0 }],
                    [0, { TAG: "Some", 0: 10 }],
                ];
                for (const args of badCases) {
                    let caught = null;
                    try {
                        __rt.js_catch_unwind((x) => enum_int_tag(x[0], x[1]), args);
                    } catch (e) {
                        caught = e;
                    }
                    if (!caught) throw new Error("IntTag violation did not abort for " + JSON.stringify(args));
                    if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                    if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                        throw new Error("missing [enum_repr] diagnostic: " + caught.message);
                    }
                }
                "#,
            );
        }
    }

    #[test]
    fn pod_flat_shadow_witness_positive_and_negative_in_node() {
        let interns = test_interns(true);
        let mut layouts = BTreeMap::new();
        layouts.insert(
            POD_PAIR,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 5,
                depth: 2,
                fields: vec![
                    PodFlatFieldKind::ByteLeaf { offset: 0 },
                    PodFlatFieldKind::SubBytes {
                        offset: 1,
                        len: 4,
                        ty: ARR_U8_4,
                    },
                ],
                nested_pod_flat: Vec::new(),
            },
        );
        let pod_plan = PodFlatPlan::from_layouts(layouts);

        // Function 1: reads `p.a` (ByteLeaf) and `p.b[idx]` (FlatSub dynamic index) from `PodPair`.
        let mut b = FuncBuilder::new(item(40), sig(vec![POD_PAIR, U32], U8));
        let e = FuncBuilder::ENTRY;
        let p = b.param(POD_PAIR, O);
        let idx = b.param(U32, O);
        let a = b.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U8,
            O,
        );
        let elem_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![
                    Proj::Field {
                        field: 1,
                        ty: ARR_U8_4,
                    },
                    Proj::Index(idx),
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let b_elem = b.op(e, OpKind::Deref(elem_ref), U8, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: b_elem,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        // Fix `elem_ref` type to a reference to U8 for strict SSA verification.
        let mut func = b.finish();
        let mut interns_u8 = interns;
        const REF_U8: TypeId = TypeId(40);
        interns_u8.intern_type(ref_desc(REF_U8, U8, false, PointerForm::Slot));
        func.values[elem_ref].ty = REF_U8;
        let verified = func
            .into_verified::<PreAbi>(&interns_u8.types)
            .expect("verifies");

        // Function 2: constructs `PodPair { a, b }` via Aggregate SubBytes.
        let mut b2 = FuncBuilder::new(item(41), sig(vec![U8, ARR_U8_4], POD_PAIR));
        let e2 = FuncBuilder::ENTRY;
        let a2 = b2.param(U8, O);
        let arr2 = b2.param(ARR_U8_4, O);
        let built = b2.op(
            e2,
            OpKind::Aggregate {
                ty: POD_PAIR,
                variant: 0,
                active_field: None,
                fields: vec![a2, arr2],
            },
            POD_PAIR,
            O,
        );
        b2.terminate(e2, RTerm::Return(Some(built)));
        let verified2 = b2
            .finish()
            .into_verified::<PreAbi>(&interns_u8.types)
            .expect("verifies");

        let pod_plans = WholeProgramPlans {
            pod_flat: Some(&pod_plan),
            ..WholeProgramPlans::default()
        };

        // Disabled mode emits zero pod_flat witness checks.
        {
            let _off = ScopedDynamicWitness::disable();
            let js_off = lower_and_verify_js_with_plans(
                "pod_read_off",
                &verified,
                &interns_u8,
                Profile::ReleaseSpeed,
                &pod_plans,
            );
            assert!(
                !js_off.contains("dynamic witness [pod_flat]"),
                "JS:\n{js_off}"
            );
        }

        // Enabled mode passes on valid Uint8Array(5) + valid index, and traps on bad length/object/index!
        {
            let _on = ScopedDynamicWitness::enable();
            let js1 = lower_and_verify_js_with_plans(
                "pod_read",
                &verified,
                &interns_u8,
                Profile::ReleaseSpeed,
                &pod_plans,
            );
            let js2 = lower_and_verify_js_with_plans(
                "pod_make",
                &verified2,
                &interns_u8,
                Profile::ReleaseSpeed,
                &pod_plans,
            );
            assert!(js1.contains("dynamic witness [pod_flat]"), "JS1:\n{js1}");
            assert!(js2.contains("dynamic witness [pod_flat]"), "JS2:\n{js2}");
            run_in_node(
                &format!("{js1}\n{js2}"),
                r#"
                const ok = pod_make(5, new Uint8Array([10, 20, 30, 40]));
                if (!(ok instanceof Uint8Array) || ok.length !== 5) throw new Error("expected Uint8Array(5)");
                if (pod_read(ok, 2) !== 35) throw new Error("expected 5 + 30 = 35");
                const badReads = [
                    // 1. Unflattened plain object (missing .length === 5)
                    [{ a: 5, b: [10, 20, 30, 40] }, 0],
                    // 2. Truncated TypedArray (length 3 !== 5)
                    [new Uint8Array([5, 10, 20]), 0],
                    // 3. Out-of-bounds dynamic index into SubBytes (4 >= 4)
                    [ok, 4],
                    // 4. Negative index (-1 < 0)
                    [ok, -1],
                ];
                for (const args of badReads) {
                    let caught = null;
                    try {
                        __rt.js_catch_unwind((x) => pod_read(x[0], x[1]), args);
                    } catch (e) {
                        caught = e;
                    }
                    if (!caught) throw new Error("PodFlat read violation did not abort!");
                    if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                    if (!String(caught.message).includes("dynamic witness [pod_flat]")) {
                        throw new Error("missing [pod_flat] diagnostic: " + caught.message);
                    }
                }
                // Bad SubBytes length passed to pod_make
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => pod_make(1, new Uint8Array([1, 2])), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught || !__rt.is_abort(caught) || !String(caught.message).includes("dynamic witness [pod_flat]")) {
                    throw new Error("PodFlat aggregate bad SubBytes length did not abort: " + caught);
                }
                "#,
            );
        }
    }

    #[test]
    fn static_fold_shadow_witness_positive_and_negative_in_node() {
        let interns = test_interns(true);
        // Simulate Milestone B `dead_static_once` folding `*static_ptr` to `Const(42)`!
        let mut b = FuncBuilder::new(item(50), sig(vec![MUT_REF_U32], U32));
        let e = FuncBuilder::ENTRY;
        let static_ptr = b.param(MUT_REF_U32, O);
        let folded = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(folded)));
        let mut func = b.finish();
        assert!(materialize_static_fold_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            vec![StaticFoldShadowSite {
                block: e,
                anchor_val: folded,
                live_read_kind: OpKind::Deref(static_ptr),
                expected: folded,
                ty: U32,
                origin: O,
            }],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("verifies");
        let js = lower_and_verify_js(
            "static_fold_check",
            &verified,
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(js.contains("dynamic witness [static_fold]"), "JS:\n{js}");
        run_in_node(
            &js,
            r#"
            if (static_fold_check({ $b: [42], $o: 0 }) !== 42) throw new Error("unchanged static must pass");
            let caught = null;
            try {
                __rt.js_catch_unwind((s) => static_fold_check(s), { $b: [99], $o: 0 });
            } catch (e) {
                caught = e;
            }
            if (!caught) throw new Error("mutated static violation did not abort!");
            if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
            if (!String(caught.message).includes("dynamic witness [static_fold]")) {
                throw new Error("missing [static_fold] diagnostic: " + caught.message);
            }
            "#,
        );
    }

    #[test]
    fn js_string_gvn_and_licm_shadow_witness_positive_and_negative_in_node() {
        let mut interns = test_interns(true);
        let len_desc = mires_marker_abi::descriptor::Descriptor {
            op: mires_marker_abi::descriptor::JsOp::Get {
                root: mires_marker_abi::descriptor::MemberRoot::Argument,
                return_kind: mires_marker_abi::descriptor::ReturnKind::Plain,
            },
            name: "length".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let len_body = len_desc
            .strip_prefix(crate::descriptor::PREFIX)
            .expect("descriptor prefix");
        let len_bytes = interns.intern_bytes(len_body.as_bytes());
        let len_link = interns.intern_str("__js_str_len");
        let extern_len = |s: ValueId| OpKind::Call {
            callee: RCallee::Direct {
                item: item(900),
                link_name: len_link,
            },
            args: vec![s],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(len_bytes)),
        };

        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        // 1. GVN deduplication of two `JsString::len` calls emits `[js_string]` shadow check!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(60), sig(vec![JS_STRING], U32));
            let e = FuncBuilder::ENTRY;
            let s = b.param(JS_STRING, O);
            let l1 = b.op(e, extern_len(s), U32, O);
            let l2 = b.op(e, extern_len(s), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: l1,
                    r: l2,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            assert_eq!(stats.witnesses_failed, 0);
            assert_eq!(count_shadow_trap_blocks(&out, Some(&interns)), 1);
            let js = lower_and_verify_js("js_str_gvn", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [js_string]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (js_str_gvn("hello") !== 10) throw new Error("expected 10");
                // Fault injection: non-JsString mutable getter object whose `.length` changes!
                let n = 3;
                const evil = { get length() { return ++n; } };
                let caught = null;
                try {
                    __rt.js_catch_unwind((x) => js_str_gvn(x), evil);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("mutable JsString GVN violation did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [js_string]")) {
                    throw new Error("missing [js_string] diagnostic: " + caught.message);
                }
                "#,
            );
        }

        // 2. LICM hoisting of `JsString::len` out of a loop emits `[js_string]` shadow check!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(61), sig(vec![JS_STRING, U32], U32));
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let s = b.param(JS_STRING, O);
            let n = b.param(U32, O);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let one = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
            );
            let i = b.block_param(header, U32, O);
            let acc = b.block_param(header, U32, O);
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(body),
                    }],
                    default: BlockTarget::bare(exit),
                },
            );
            let slen = b.op(body, extern_len(s), U32, O);
            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: slen,
                    ty: U32,
                },
                U32,
                O,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            assert_eq!(stats.witnesses_failed, 0);
            assert_eq!(count_shadow_trap_blocks(&out, Some(&interns)), 1);
            let js = lower_and_verify_js("js_str_licm", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [js_string]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (js_str_licm("abc", 4) !== 12) throw new Error("expected 12");
                let k = 1;
                const evil = { get length() { return ++k; } };
                let caught = null;
                try {
                    __rt.js_catch_unwind((x) => js_str_licm(x, 2), evil);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("mutable JsString LICM violation did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [js_string]")) {
                    throw new Error("missing [js_string] diagnostic: " + caught.message);
                }
                "#,
            );
        }
    }

    #[test]
    fn slice_sort_and_scalar_cmp_shadow_witness_positive_and_negative_in_node() {
        // 1. Milestone A monomorphized direct & indirect `slice_sort` shadow checks!
        {
            let _off = ScopedDynamicWitness::disable();
            let off_stmts =
                crate::lower::js::function::build_monomorphized_direct_slice_sort("cmp_dir", &[]);
            let off_decl = jsast::function("sort_off", vec!["_v".to_owned()], off_stmts);
            let off_js = jsast::stmt_to_string(&off_decl);
            assert!(
                !off_js.contains("dynamic witness [slice_sort]"),
                "disabled mode must emit zero slice_sort shadow checks"
            );
        }
        {
            let _on = ScopedDynamicWitness::enable();
            let dir_stmts =
                crate::lower::js::function::build_monomorphized_direct_slice_sort("cmp_dir", &[]);
            let dir_decl = jsast::function("sort_dir", vec!["_v".to_owned()], dir_stmts);
            verify_decl(&dir_decl, &VerifyConfig::default()).expect("direct sort AST verifies");
            let ind_stmts =
                crate::lower::js::function::build_monomorphized_indirect_slice_sort("cmp_ind", &[]);
            let ind_decl = jsast::function("sort_ind", vec!["_v".to_owned()], ind_stmts);
            verify_decl(&ind_decl, &VerifyConfig::default()).expect("indirect sort AST verifies");
            let js = format!(
                "{}\n{}",
                jsast::stmt_to_string(&dir_decl),
                jsast::stmt_to_string(&ind_decl),
            );
            assert!(js.contains("dynamic witness [slice_sort]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                __rt.sync_boxes = () => {};
                const cmp_dir = (a, b) => a.$b[a.$o] < b.$b[b.$o];
                const cmp_ind = (a, b) => a.k < b.k;
                const d = { $b: [4, 1, 3, 2], $o: 0, $l: 4 };
                sort_dir(d);
                if (d.$b.join(",") !== "1,2,3,4") throw new Error("direct sort wrong: " + d.$b);
                const ind = { $b: [{ k: 3 }, { k: 1 }, { k: 2 }], $o: 0, $l: 3 };
                sort_ind(ind);
                if (ind.$b.map((x) => x.k).join(",") !== "1,2,3") throw new Error("indirect sort wrong");
                // Fault injection: OOB slice length ($o + $l > $b.length) MUST abort!
                for (const fn of [sort_dir, sort_ind]) {
                    let caught = null;
                    try {
                        __rt.js_catch_unwind(() => fn({ $b: [{ k: 2 }, { k: 1 }], $o: 0, $l: 5 }), null);
                    } catch (e) {
                        caught = e;
                    }
                    if (!caught) throw new Error("OOB slice_sort did not abort!");
                    if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                    if (!String(caught.message).includes("dynamic witness [slice_sort]")) {
                        throw new Error("missing [slice_sort] diagnostic: " + caught.message);
                    }
                }
                "#,
            );
        }

        // 2. Milestone A scalar `compare_bytes == 0 / != 0` alignment & buffer bounds shadow checks!
        {
            let mut interns = test_interns(true);
            const RAW_U8: TypeId = TypeId(41);
            let mut raw_u8 = desc(
                RAW_U8,
                TypeKind::RawPointer {
                    pointee: U8,
                    mutable: false,
                },
                4,
            );
            raw_u8.js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.intern_type(raw_u8);
            let cmp_name = interns.intern_str("compare_bytes");
            let mut b = FuncBuilder::new(item(70), sig(vec![RAW_I32, RAW_I32, U32], BOOL));
            let e = FuncBuilder::ENTRY;
            let pa = b.param(RAW_I32, O);
            let pb = b.param(RAW_I32, O);
            let elem_count = b.param(U32, O);
            let pa_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: crate::jir::semantic::CastKind::PtrToPtr,
                    v: pa,
                    from: RAW_I32,
                    to: RAW_U8,
                },
                RAW_U8,
                O,
            );
            let pb_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: crate::jir::semantic::CastKind::PtrToPtr,
                    v: pb,
                    from: RAW_I32,
                    to: RAW_U8,
                },
                RAW_U8,
                O,
            );
            let four = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let byte_len = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: elem_count,
                    r: four,
                    ty: U32,
                },
                U32,
                O,
            );
            let cmp = b.op(
                e,
                OpKind::Intrinsic {
                    name: cmp_name,
                    args: vec![pa_u8, pb_u8, byte_len],
                    types: Vec::new(),
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                I32,
                O,
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            let eq = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: cmp,
                    r: zero,
                    ty: I32,
                },
                BOOL,
                O,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");

            let heap_unreg = crate::analysis::heap::HeapPlan::default()
                .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let plans = WholeProgramPlans {
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap_unreg,
                ..WholeProgramPlans::default()
            };
            {
                let _off = ScopedDynamicWitness::disable();
                let js_off = lower_and_verify_js_with_plans(
                    "cmp_eq_off",
                    &verified,
                    &interns,
                    Profile::ReleaseSpeed,
                    &plans,
                );
                assert!(!js_off.contains("__rt.compare_bytes"), "JS:\n{js_off}");
                assert!(
                    !js_off.contains("dynamic witness [scalar_cmp]"),
                    "disabled mode must emit zero scalar_cmp checks:\n{js_off}"
                );
            }
            {
                let _on = ScopedDynamicWitness::enable();
                let js = lower_and_verify_js_with_plans(
                    "cmp_eq_on",
                    &verified,
                    &interns,
                    Profile::ReleaseSpeed,
                    &plans,
                );
                assert!(!js.contains("__rt.compare_bytes"), "JS:\n{js}");
                assert!(
                    js.contains("scalar compare_bytes byte count not aligned to element size"),
                    "alignment guard must be emitted for ShiftedValue:\n{js}"
                );
                assert!(
                    js.contains("scalar compare_bytes buffer bounds violated"),
                    "buffer bounds guard must be emitted:\n{js}"
                );
                run_in_node(
                    &js,
                    r#"
                    const a = { $b: [10, 20], $o: 0 };
                    const b = { $b: [10, 20], $o: 0 };
                    const c = { $b: [10, 99], $o: 0 };
                    if (cmp_eq_on(a, b, 2) !== true) throw new Error("expected true");
                    if (cmp_eq_on(a, c, 2) !== false) throw new Error("expected false");
                    if (cmp_eq_on(a, c, 0) !== true) throw new Error("0 elems must be equal");
                    // Fault injection: buffer overrun (3 elems > length 2) MUST abort uncatchably!
                    let caught = null;
                    try {
                        __rt.js_catch_unwind(() => cmp_eq_on(a, c, 3), null);
                    } catch (e) {
                        caught = e;
                    }
                    if (!caught) throw new Error("scalar_cmp overrun did not abort!");
                    if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                    if (!String(caught.message).includes("dynamic witness [scalar_cmp]")) {
                        throw new Error("missing [scalar_cmp] diagnostic: " + caught.message);
                    }
                    "#,
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Node.js shadow-witness fault injection for both ZeroNicheU32 and TaggedInt invariants"
    )]
    fn enum_repr_zero_niche_u32_and_tagged_int_shadow_witness_in_node() {
        use mires_object::jir::types::{
            FieldIdx, Niche, TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant,
        };

        let mut interns = test_interns(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let v_none = interns.intern_str("None");
        let v_some = interns.intern_str("Some");
        let v_a = interns.intern_str("UnitA");
        let v_b = interns.intern_str("SigB");
        let v_c = interns.intern_str("CmpC");

        const OPT_NZ: TypeId = TypeId(60);
        const TAG_INT3: TypeId = TypeId(61);

        // 1. ZeroNicheU32 Option<NonZeroU32>-like enum.
        let mut opt_nz = desc(
            OPT_NZ,
            TypeKind::Adt {
                def: def(160),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 0,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Niche(Niche {
                        untagged_variant: VariantIdx(1),
                        niche_field: vec![FieldIdx(0)],
                        niche_start: 0,
                        valid_range: (0, u128::from(u32::MAX)),
                    }),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            4,
        );
        opt_nz.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_nz);
        interns.types.set_specialized_enum_repr(
            OPT_NZ,
            SpecializedEnumRepr::ZeroNicheU32 {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        );

        // 2. 3-variant TaggedInt enum (stride = 4, mask = 3; valid tags 0, 1, 2; tag 3 unused).
        let mut tag_int3 = desc(
            TAG_INT3,
            TypeKind::Adt {
                def: def(161),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_a,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_b,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 4,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: v_c,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                ty: U32,
                                offset: 4,
                                key: FieldKey::Index(0),
                            }]),
                            logical_discr: 2,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
        );
        tag_int3.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(tag_int3);
        let ti3 = TaggedIntRepr::try_new(&[
            TaggedIntVariant::unit(),
            TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
            TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        ])
        .unwrap();
        interns
            .types
            .set_specialized_enum_repr(TAG_INT3, SpecializedEnumRepr::TaggedInt(ti3));

        // 1a. ZeroNicheU32 construction Some(x): valid non-zero passes, 0 collides with None -> aborts!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(80), sig(vec![U32], OPT_NZ));
            let e = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let made = b.op(
                e,
                OpKind::Aggregate {
                    ty: OPT_NZ,
                    variant: 1,
                    active_field: None,
                    fields: vec![x],
                },
                OPT_NZ,
                O,
            );
            b.terminate(e, RTerm::Return(Some(made)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            let js = lower_and_verify_js("make_zero_niche", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [enum_repr]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (make_zero_niche(1) !== 1) throw new Error("Some(1) must pass");
                if (make_zero_niche(4294967295) !== 4294967295) throw new Error("Some(u32::MAX) must pass");
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => make_zero_niche(0), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("ZeroNicheU32 Some(0) collision did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                    throw new Error("missing [enum_repr] diagnostic: " + caught.message);
                }
                "#,
            );
        }

        // 1b. ZeroNicheU32 downcast Some(x): passing 0 (None) MUST abort!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b = FuncBuilder::new(item(81), sig(vec![OPT_NZ], U32));
            let e = FuncBuilder::ENTRY;
            let v = b.param(OPT_NZ, O);
            let pay = b.op(
                e,
                OpKind::Field {
                    base: v,
                    variant: Some(1),
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(pay)));
            let verified = b
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats = OptStats::default();
            let out = optimize_verified_with_facts_and_effects(
                verified,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats,
            )
            .expect("optimize ok");
            let js =
                lower_and_verify_js("unwrap_zero_niche", &out, &interns, Profile::ReleaseSpeed);
            assert!(js.contains("dynamic witness [enum_repr]"), "JS:\n{js}");
            run_in_node(
                &js,
                r#"
                if (unwrap_zero_niche(42) !== 42) throw new Error("expected 42");
                if (unwrap_zero_niche(2147483648) !== 2147483648) throw new Error("expected 2^31");
                let caught = null;
                try {
                    __rt.js_catch_unwind(() => unwrap_zero_niche(0), null);
                } catch (e) {
                    caught = e;
                }
                if (!caught) throw new Error("ZeroNicheU32 downcast on 0 did not abort!");
                if (!__rt.is_abort(caught)) throw new Error("expected uncatchable abort: " + caught);
                if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                    throw new Error("missing [enum_repr] diagnostic: " + caught.message);
                }
                "#,
            );
        }

        // 2. TaggedInt downcast + Discriminant valid-tag check:
        //    - Downcast to variant 2 passes for `x * 4 + 2`, aborts for variant 1 (`x * 4 + 1`)!
        //    - Discriminant passes for tags 0, 1, 2, aborts for unused tag 3 (`4 * 4 + 3`)!
        {
            let _on = ScopedDynamicWitness::enable();
            let mut b1 = FuncBuilder::new(item(82), sig(vec![TAG_INT3], U32));
            let e1 = FuncBuilder::ENTRY;
            let p1 = b1.param(TAG_INT3, O);
            let f1 = b1.op(
                e1,
                OpKind::Field {
                    base: p1,
                    variant: Some(2),
                    field: 0,
                },
                U32,
                O,
            );
            b1.terminate(e1, RTerm::Return(Some(f1)));
            let v1 = b1
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats1 = OptStats::default();
            let out1 = optimize_verified_with_facts_and_effects(
                v1,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats1,
            )
            .expect("optimize ok");
            let js1 = lower_and_verify_js("unwrap_ti_c", &out1, &interns, Profile::ReleaseSpeed);
            assert!(js1.contains("dynamic witness [enum_repr]"), "JS:\n{js1}");

            let mut b2 = FuncBuilder::new(item(83), sig(vec![TAG_INT3], U32));
            let e2 = FuncBuilder::ENTRY;
            let p2 = b2.param(TAG_INT3, O);
            let d2 = b2.op(e2, OpKind::Discriminant(p2), U32, O);
            b2.terminate(e2, RTerm::Return(Some(d2)));
            let v2 = b2
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("verifies");
            let mut stats2 = OptStats::default();
            let out2 = optimize_verified_with_facts_and_effects(
                v2,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut stats2,
            )
            .expect("optimize ok");
            let js2 = lower_and_verify_js("discr_ti", &out2, &interns, Profile::ReleaseSpeed);
            assert!(js2.contains("dynamic witness [enum_repr]"), "JS:\n{js2}");

            let combined = format!("{js1}\n{js2}");
            run_in_node(
                &combined,
                r#"
                if (unwrap_ti_c(42 * 4 + 2) !== 42) throw new Error("expected 42");
                if (unwrap_ti_c(0x80000000 * 4 + 2) !== 0x80000000) throw new Error("expected 2^31");
                if (discr_ti(0) !== 0 || discr_ti(42 * 4 + 1) !== 1 || discr_ti(0xFFFFFFFF * 4 + 2) !== 2) {
                    throw new Error("valid TaggedInt discriminants failed");
                }
                for (const [label, fn] of [
                    ["wrong variant downcast", () => unwrap_ti_c(42 * 4 + 1)],
                    ["unused tag 3 in discr", () => discr_ti(42 * 4 + 3)],
                ]) {
                    let caught = null;
                    try {
                        __rt.js_catch_unwind(fn, null);
                    } catch (e) {
                        caught = e;
                    }
                    if (!caught) throw new Error(label + " did not abort!");
                    if (!__rt.is_abort(caught)) throw new Error(label + " expected uncatchable abort");
                    if (!String(caught.message).includes("dynamic witness [enum_repr]")) {
                        throw new Error(label + " missing [enum_repr] diagnostic: " + caught.message);
                    }
                }
                "#,
            );
        }
    }

    #[test]
    fn wave1c_witness_pass_tags_and_js_shadow_statements() {
        let cases = [
            (
                WitnessPass::NativeRc,
                12u128,
                "dynamic witness [native_rc]",
                "rc_clone pre-increment count invariant violated",
            ),
            (
                WitnessPass::NativeVec,
                13u128,
                "dynamic witness [native_vec]",
                "push post-invariant violated",
            ),
            (
                WitnessPass::SoaVec,
                14u128,
                "dynamic witness [soa_vec]",
                "SoA Vec push post-invariant violated",
            ),
        ];
        for (pass, prefix, expected_short, detail) in cases {
            assert_eq!(pass.short_message(), expected_short);
            assert!(
                pass.default_message().contains(expected_short),
                "default_message must include short label: {}",
                pass.default_message()
            );
            assert_eq!(pass.numeric_code(42, 4), prefix * 1_000_000 + 42);
            assert_eq!(pass.numeric_code(42, 2), prefix * 1_000 + 42);
            assert_eq!(pass.numeric_code(42, 1), prefix);

            let cond = jsast::binary(jsast::BinOp::Ge, jsast::id("x"), jsast::num(1));
            let stmt = js_shadow_abort_stmt(pass, detail, cond.clone());
            let decl = jsast::function("check_stmt", vec!["x".to_owned()], vec![stmt]);
            verify_decl(&decl, &VerifyConfig::default()).expect("shadow stmt AST verifies");
            let stmt_js = jsast::stmt_to_string(&decl);
            let expected_msg = format!("mires {expected_short}: {detail}");
            assert!(stmt_js.contains(&expected_msg), "JS:\n{stmt_js}");
            assert!(stmt_js.contains("__rt.js_abort"), "JS:\n{stmt_js}");

            let expr = js_shadow_abort_expr(pass, detail, cond);
            let expr_decl =
                jsast::function("check_expr", vec!["x".to_owned()], vec![jsast::ret(expr)]);
            verify_decl(&expr_decl, &VerifyConfig::default()).expect("shadow expr AST verifies");
            let expr_js = jsast::stmt_to_string(&expr_decl);
            assert!(expr_js.contains(&expected_msg), "JS:\n{expr_js}");
            assert!(expr_js.contains("__rt.js_abort"), "JS:\n{expr_js}");
        }
    }

    #[test]
    fn wave1c_multi_hop_licm_chain_and_block_param_gvn_checks_verify() {
        let interns = test_interns(true);

        // 1. Multi-hop LICM chain: `BorrowView -> Deref -> Field` + `SlicePtrMetadata`.
        let mut b = FuncBuilder::new(item(90), sig(vec![MUT_REF_POINT, REF_SLICE_U32], U32));
        let e = FuncBuilder::ENTRY;
        let pt_ref = b.param(MUT_REF_POINT, O);
        let sl = b.param(REF_SLICE_U32, O);
        let bv = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(pt_ref),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_POINT,
            O,
        );
        let derefed = b.op(e, OpKind::Deref(bv), POINT, O);
        let hoisted_x = b.op(
            e,
            OpKind::Field {
                base: derefed,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let hoisted_sl = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE_U32,
            O,
        );
        let body = b.block();
        b.terminate(e, RTerm::Goto(BlockTarget::bare(body)));
        b.terminate(body, RTerm::Return(Some(hoisted_x)));
        let mut func = b.finish();
        assert!(materialize_licm_checks(
            &mut func,
            &interns.types,
            Some(&interns),
            vec![
                LicmShadowSite {
                    pass: WitnessPass::Licm,
                    block: body,
                    insert_at: 0,
                    seq: 0,
                    hoisted_val: hoisted_x,
                    helpers: vec![
                        ClonedHelper {
                            orig_val: bv,
                            kind: OpKind::BorrowView {
                                root: Root::Value(pt_ref),
                                path: vec![Proj::Deref],
                                mutable: false,
                            },
                            ty: REF_POINT,
                            origin: O,
                        },
                        ClonedHelper {
                            orig_val: derefed,
                            kind: OpKind::Deref(bv),
                            ty: POINT,
                            origin: O,
                        },
                    ],
                    read_kind: OpKind::Field {
                        base: derefed,
                        variant: None,
                        field: 0,
                    },
                    ty: U32,
                    mode: LicmCheckMode::Scalar,
                    origin: O,
                },
                LicmShadowSite {
                    pass: WitnessPass::Licm,
                    block: body,
                    insert_at: 0,
                    seq: 1,
                    hoisted_val: hoisted_sl,
                    helpers: Vec::new(),
                    read_kind: OpKind::BorrowView {
                        root: Root::Value(sl),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ty: REF_SLICE_U32,
                    mode: LicmCheckMode::SlicePtrMetadata { len_ty: U32 },
                    origin: O,
                },
            ],
        ));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("multi-hop LICM + slice metadata shadow checks must verify");
        let js = lower_and_verify_js("licm_multi_hop", &verified, &interns, Profile::ReleaseSpeed);
        assert!(js.contains("dynamic witness [licm]"), "JS:\n{js}");

        // 2. GVN block-param anchor (`split_idx == 0`, as in `diamond_loads`).
        let mut gb = FuncBuilder::new(item(91), sig(vec![U32, U32], U32));
        let ge = FuncBuilder::ENTRY;
        let expected = gb.param(U32, O);
        let incoming = gb.param(U32, O);
        let join = gb.block();
        let join_param = gb.block_param(join, U32, O);
        gb.terminate(ge, RTerm::Goto(BlockTarget::new(join, vec![incoming])));
        gb.terminate(join, RTerm::Return(Some(expected)));
        let mut gfunc = gb.finish();
        assert!(materialize_gvn_checks(
            &mut gfunc,
            &interns.types,
            Some(&interns),
            vec![GvnShadowSite {
                pass: WitnessPass::Gvn,
                block: join,
                anchor_val: join_param,
                actual: ActualSource::Existing(join_param),
                expected,
                ty: U32,
                origin: O,
            }],
        ));
        let gverified = gfunc
            .into_verified::<PreAbi>(&interns.types)
            .expect("block-param GVN shadow check must verify");
        let gjs = lower_and_verify_js(
            "gvn_diamond_param",
            &gverified,
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(gjs.contains("dynamic witness [gvn]"), "JS:\n{gjs}");
    }
}
