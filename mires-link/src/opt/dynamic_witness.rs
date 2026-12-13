//! Opt-in dynamic shadow witness verification (`MIRES_DYNAMIC_WITNESS=1`).
//!
//! When enabled, optimizer passes (`opt::range` BCE, `opt::gvn` load forwarding, and `opt::licm`
//! hoisted reads) materialize their proof claims as cold runtime checks branching on a boolean
//! `RTerm::Switch` into an uncatchable trap block (`__rt.js_abort(...)` + `RTerm::Unreachable`,
//! or direct `RTerm::Unreachable` when `"js_abort"` is absent from the CGU's immutable `Interns`).
//! Both forms throw an `__rt.abort_error` that `js_catch_unwind` cannot swallow.
//!
//! Strictly inert when `MIRES_DYNAMIC_WITNESS` is unset or falsy.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use mires_object::index_vec::IndexVec;

use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, Carrier, Func, Op, OpKind, RBlock, RBlockId, RCallee, RTerm, SwitchCase, ValueDef,
    ValueId,
};
use crate::jir::semantic::{BinaryOp, CallSemantic, ConstTree, TypeId};
use crate::jir::types::{IntWidth, TypeKind, TypeTable};
use crate::jir::OriginId;

fn parse_env_flag(value: &std::ffi::OsStr) -> bool {
    let s = value.to_string_lossy();
    let trimmed = s.trim();
    !(trimmed.is_empty()
        || trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("no"))
}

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
    *ENABLED.get_or_init(|| {
        std::env::var_os("MIRES_DYNAMIC_WITNESS").is_some_and(|v| parse_env_flag(&v))
    })
}

/// Which optimizer pass emitted a dynamic shadow witness check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WitnessPass {
    Bce,
    Gvn,
    Licm,
}

impl WitnessPass {
    pub const fn short_message(self) -> &'static str {
        match self {
            Self::Bce => "dynamic witness [bce]",
            Self::Gvn => "dynamic witness [gvn]",
            Self::Licm => "dynamic witness [licm]",
        }
    }

    pub const fn default_message(self) -> &'static str {
        match self {
            Self::Bce => "dynamic witness [bce]: bounds-check elision violated",
            Self::Gvn => "dynamic witness [gvn]: forwarded load mismatch",
            Self::Licm => "dynamic witness [licm]: hoisted read mutated",
        }
    }

    /// Deterministic diagnostic tag passed to `__rt.js_abort` when no string message is interned:
    /// `1_000_000+` for BCE, `2_000_000+` for GVN, `3_000_000+` for LICM (or scaled for narrower
    /// integer types).
    pub const fn numeric_code(self, site_id: u32, bytes: u8) -> u128 {
        let prefix: u128 = match self {
            Self::Bce => 1,
            Self::Gvn => 2,
            Self::Licm => 3,
        };
        match bytes {
            4.. => prefix * 1_000_000 + (site_id as u128 % 1_000_000),
            2 => prefix * 1_000 + (site_id as u128 % 1_000),
            _ => prefix,
        }
    }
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

/// Source of the live ("actual") scalar value checked against an optimizer-forwarded value.
#[derive(Clone, Debug)]
pub enum ActualSource {
    /// Existing SSA value already defined in the block (e.g. a kept GVN load).
    Existing(ValueId),
    /// Emit a fresh read (plus optional helper op) right before the shadow comparison.
    EmitRead(Box<EmitReadSpec>),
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
    pub block: RBlockId,
    /// Anchor value identifying the exact op in `block.plain_ops` even after dead-store sweeping.
    pub anchor_val: ValueId,
    pub actual: ActualSource,
    pub expected: ValueId,
    pub ty: TypeId,
    pub origin: OriginId,
}

/// A LICM hoisted-read site scheduled for post-loop shadow check materialization.
#[derive(Clone, Debug)]
pub struct LicmShadowSite {
    pub block: RBlockId,
    pub insert_at: usize,
    pub seq: usize,
    pub hoisted_val: ValueId,
    pub helper: Option<ClonedHelper>,
    pub read_kind: OpKind,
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
fn find_tag_int_ty(table: &TypeTable) -> Option<(TypeId, u8)> {
    let mut best: Option<(u8, TypeId)> = None;
    for d in table.iter() {
        if d.js.transparent.is_none()
            && d.js.peeled == d.id
            && !table.crosses_transparent_union(d.id)
        {
            if let TypeKind::Integer { width, .. } = d.kind {
                let bytes = match width {
                    IntWidth::W32 => 4,
                    IntWidth::W16 => 2,
                    IntWidth::W8 => 1,
                    IntWidth::W64 | IntWidth::W128 => continue,
                };
                if best.is_none_or(|(b, _)| bytes > b) {
                    best = Some((bytes, d.id));
                    if bytes == 4 {
                        break;
                    }
                }
            }
        }
    }
    best.map(|(bytes, id)| (id, bytes))
}

enum TrapArg {
    Str { str_id: StrId, ty: TypeId },
    Int { bits: u128, bytes: u8, ty: TypeId },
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
    let (int_ty, bytes) = find_tag_int_ty(table)?;
    Some((
        js_abort_id,
        TrapArg::Int {
            bits: pass.numeric_code(site_id, bytes),
            bytes,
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

fn build_trap_block(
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
            TrapArg::Int { bits, bytes, ty } => (ConstTree::Scalar { bits, bytes }, ty),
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
    if exp_def.ty != ty || exp_def.carrier != Carrier::Baseline {
        return None;
    }

    let origin = site.origin;
    let mut setup_ops = Vec::with_capacity(6);
    let actual = match actual_source {
        ActualSource::Existing(val) => {
            let val_def = func.values.get(val).copied()?;
            if val_def.ty != ty || val_def.carrier != Carrier::Baseline {
                return None;
            }
            val
        }
        ActualSource::EmitRead(spec) => {
            let EmitReadSpec {
                helper,
                mut read_kind,
            } = *spec;
            if let Some(h) = helper {
                let helper_val = alloc_value(func, h.ty, h.origin);
                setup_ops.push(Op {
                    result: Some(helper_val),
                    kind: h.kind,
                    origin: h.origin,
                });
                read_kind.visit_values_mut(|v| {
                    if *v == h.orig_val {
                        *v = helper_val;
                    }
                });
            }
            let live_val = alloc_value(func, ty, origin);
            setup_ops.push(Op {
                result: Some(live_val),
                kind: read_kind,
                origin,
            });
            live_val
        }
    };

    let cond = if !is_float_ty(table, ty) {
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
    };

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
    // Resolve current op positions via `anchor_val` (immune to dead-store compaction) and group per
    // block in descending index order so splitting never invalidates earlier indices.
    let mut resolved: Vec<(RBlockId, usize, usize, GvnShadowSite)> =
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
                pass: WitnessPass::Gvn,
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
        if emit_scalar_eq_shadow_check(
            func,
            table,
            interns,
            ShadowCheckSite {
                block: site.block,
                split_idx: site.insert_at,
                pass: WitnessPass::Licm,
                detail: None,
                site_id: site.seq as u32,
                origin: site.origin,
            },
            ActualSource::EmitRead(Box::new(EmitReadSpec {
                helper: site.helper,
                read_kind: site.read_kind,
            })),
            site.hoisted_val,
            site.ty,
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
/// subsequent `opt::gvn` and `opt::range` passes never deduplicate or fold away shadow checks.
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
        if cases.len() == 1
            && cases[0].value == 1
            && cases[0].target.args.is_empty()
            && default.args.is_empty()
            && is_shadow_trap_block(func, default.block, interns)
        {
            protected.blocks.insert(bb);
            protected.values.insert(*scrut);
            candidate_blocks.push((bb, *scrut));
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

        let mut leaf_lhs_candidates: Vec<ValueId> = Vec::new();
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
                    op: BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt,
                    l,
                    r,
                    ..
                } => {
                    *shadow_use_counts.entry(*l).or_insert(0) += 1;
                    *shadow_use_counts.entry(*r).or_insert(0) += 1;
                    leaf_lhs_candidates.push(*l);
                }
                _ => {}
            }
        }

        // Protect the shadow re-read `actual` (and any single-use helper feeding it) when ALL uses
        // in the entire function live inside this block's shadow check tree.
        let mut private_reads: BTreeSet<ValueId> = BTreeSet::new();
        for cand in leaf_lhs_candidates {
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
            if let OpKind::Deref(ptr) = op.kind {
                if total_uses[ptr] == 1 {
                    private_reads.insert(ptr);
                }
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
        AbiSignature, Body, BodySemantic, DefinitionId, FnBody, InlineHint, ItemId, Signature,
        UnaryOp,
    };
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AdtKind, AdtMeta, EnumTagLayout, FieldDescriptor, FieldKey, FloatWidth, IntFacts, JsFacts,
        LayoutFacts, PointerForm, TypeDescriptor, VariantDescriptor, WireEnumRepr,
    };
    use crate::jsast;
    use crate::lower::js::verify_ast::{verify_decl, VerifyConfig};
    use crate::lower::{lower_func, LowerInput, LoweringPhase, NestedClone, StrWireRepr};
    use crate::opt::pipeline::{optimize_verified_with_facts_and_effects, OptStats};
    use crate::opts::{OptimizerConfig, Opts, Profile};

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
            js: JsFacts {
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
            },
        }
    }

    fn int_desc(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
        let size = u64::from(width.bits() / 8);
        let mut d = desc(id, TypeKind::Integer { signed, width }, size);
        d.js.int = Some(IntFacts { signed, width });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut d = desc(id, TypeKind::Reference { pointee, mutable }, 4);
        d.js.pointer_form = Some(form);
        d
    }

    fn test_interns(with_js_abort: bool) -> Interns {
        let mut interns = Interns::new();
        if with_js_abort {
            interns.intern_str("js_abort");
            interns.intern_str(WitnessPass::Bce.default_message());
            interns.intern_str(WitnessPass::Gvn.default_message());
            interns.intern_str(WitnessPass::Licm.default_message());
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
                kind: AdtKind::Struct {
                    name: point_name,
                    fields: vec![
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
                    ],
                },
                meta: AdtMeta::default(),
            },
            8,
        );
        point.js.is_indirect = true;
        point.js.needs_clone = true;
        point.js.fields = vec![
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
        ];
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
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v_neg,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_pos,
                            fields: Vec::new(),
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            4,
        );
        sign.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: true });
        interns.intern_type(sign);
        interns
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

    fn lower_and_verify_js(
        name: &str,
        func: &VerifiedFunc<PreAbi>,
        interns: &Interns,
        profile: Profile,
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
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(profile),
            ..Opts::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: None,
            nested_clone: NestedClone::default(),
            str_repr: StrWireRepr::default(),
            track_panic_unwind: false,
        };
        let lowered = lower_func(&input, func).expect("lower_func must succeed");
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
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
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
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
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
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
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
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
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
    fn gvn_shadow_witness_covers_deref_cell_field_discriminant_and_float_nan() {
        let _on = ScopedDynamicWitness::enable();
        let interns = test_interns(true);
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };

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
            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 }),
            U32,
            O,
        );
        let c2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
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
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };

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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let mutated = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 777,
                bytes: 4,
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
                block: body,
                insert_at: 1,
                seq: 0,
                hoisted_val: hoisted,
                helper: None,
                read_kind: OpKind::Deref(ptr),
                ty: U32,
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
}
