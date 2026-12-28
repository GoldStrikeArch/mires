//! Single-threaded atomic `Ordering` canonicalization and identical-arm `RTerm::Switch` collapse.
//!
//! 1. **Atomic ordering canonicalization:** On single-threaded JS, every valid memory ordering
//!    suffix (`_relaxed`, `_acquire`, `_release`, `_acqrel`, `_seqcst`, and paired suffixes on
//!    `cxchg`/`cxchgweak`) lowers to identical JS semantics. Rewriting atomic intrinsic names to
//!    one canonical `StrId` already present in `Interns` exposes identical switch arms across
//!    `core::sync::atomic::atomic_{load,store,xchg,xadd,xsub,...,compare_exchange*}`.
//! 2. **Identical switch-arm merge & redundant-case collapse:** Deduplicates alpha-equivalent,
//!    single-block `Switch` targets across the function, prunes switch cases matching `default`,
//!    collapses empty switches to `Goto`, and rebalances exhaustive enum switches so the majority
//!    target becomes `default`. Iterated across rounds (bottom-up), a 5×3 nested `Ordering`
//!    switch collapses to 1 fast arm plus the cold invalid-ordering panic check(s), enabling
//!    inlining directly into `Arc`/`Weak`/`RwLock`/`Mutex` call sites.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlock, RBlockId, RCallee,
    RTerm, Root, SwitchCase, ThrowingOpMut, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DirectItemRef, DropGlue, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, EnumRepr, IntWidth, SpecializedEnumRepr, TypeKind, WireEnumRepr};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::super::witness::IntBytes;
use super::const_fold::uninhabited;
use super::{CfgCache, CfgMutation};

const ATOMIC_ORDERINGS: [&str; 5] = ["seqcst", "acquire", "release", "acqrel", "relaxed"];
const MAX_NORM_BLOCK_OPS: usize = 16;

/// Returns the canonical atomic operation base name (`"load"`, `"store"`, `"cxchg"`,
/// `"cxchgweak"`, `"xadd"`, `"fence"`, ...) when `name` is a single-threaded-equivalent atomic
/// intrinsic with 0..=2 valid memory-ordering suffixes.
pub(super) fn atomic_intrinsic_base(name: &str) -> Option<&str> {
    let mut rest = name.strip_prefix("atomic_")?;
    let mut stripped_count = 0u8;
    while stripped_count < 2 {
        let Some(next) = ATOMIC_ORDERINGS
            .iter()
            .find_map(|ord| rest.strip_suffix(ord).and_then(|r| r.strip_suffix('_')))
        else {
            break;
        };
        rest = next;
        stripped_count += 1;
    }
    match rest {
        "cxchg" | "cxchgweak" => Some(rest),
        "load" | "store" | "xchg" | "xadd" | "xsub" | "and" | "nand" | "or" | "xor" | "max"
        | "min" | "umax" | "umin" | "fence" | "singlethreadfence"
            if stripped_count <= 1 =>
        {
            Some(rest)
        }
        _ => None,
    }
}

/// Fast O(ops) pre-filter for pre-inline atomic switch collapse: returns `true` iff `func`
/// contains at least one `RTerm::Switch` and at least one atomic intrinsic.
pub(crate) fn func_has_switch_and_atomic_intrinsic(func: &Func, interns: &Interns) -> bool {
    let mut has_switch = false;
    let mut has_atomic = false;
    for block in &func.blocks {
        if matches!(block.term, RTerm::Switch { .. }) {
            has_switch = true;
        }
        if !has_atomic {
            for op in block.all_ops() {
                if let OpKind::Intrinsic { name, .. } = &op.kind {
                    if interns.str(*name).and_then(atomic_intrinsic_base).is_some() {
                        has_atomic = true;
                        break;
                    }
                }
            }
        }
        if has_switch && has_atomic {
            return true;
        }
    }
    false
}

/// Canonicalizes atomic intrinsic `StrId`s in `func` that differ only in single-threaded-equivalent
/// memory-ordering suffixes to one canonical `StrId` already present in `interns`.
pub(super) fn canonicalize_atomic_intrinsics(func: &mut FuncMut<'_>, interns: &Interns) -> bool {
    let mut observed: BTreeMap<&str, StrId> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::Intrinsic { name, .. } = &op.kind else {
                continue;
            };
            let Some(base) = interns.str(*name).and_then(atomic_intrinsic_base) else {
                continue;
            };
            observed
                .entry(base)
                .and_modify(|cur| {
                    if name.0 < cur.0 {
                        *cur = *name;
                    }
                })
                .or_insert(*name);
        }
    }
    if observed.is_empty() {
        return false;
    }

    let mut canonical_id: BTreeMap<&str, StrId> = BTreeMap::new();
    for (base, min_id) in observed {
        let preferred = match base {
            "cxchg" | "cxchgweak" => interns
                .str_id(&format!("atomic_{base}_relaxed_relaxed"))
                .or_else(|| interns.str_id(&format!("atomic_{base}"))),
            "fence" | "singlethreadfence" => interns
                .str_id(&format!("atomic_{base}_relaxed"))
                .or_else(|| interns.str_id(&format!("atomic_{base}_acquire")))
                .or_else(|| interns.str_id(&format!("atomic_{base}"))),
            _ => interns
                .str_id(&format!("atomic_{base}_relaxed"))
                .or_else(|| interns.str_id(&format!("atomic_{base}"))),
        };
        canonical_id.insert(base, preferred.unwrap_or(min_id));
    }

    let has_diff = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let OpKind::Intrinsic { name, .. } = &op.kind else {
                return false;
            };
            interns
                .str(*name)
                .and_then(atomic_intrinsic_base)
                .and_then(|base| canonical_id.get(base))
                .is_some_and(|&canon| *name != canon)
        })
    });
    if !has_diff {
        return false;
    }

    for block in func.blocks_mut() {
        for mut op in block.all_ops_mut() {
            if let Some(ThrowingOpMut::Intrinsic { name, .. }) = op.as_throwing_mut() {
                if let Some(base) = interns.str(*name).and_then(atomic_intrinsic_base) {
                    if let Some(&canon) = canonical_id.get(base) {
                        if *name != canon {
                            *name = canon;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Runs identical switch-arm deduplication, empty-forwarder bypass, redundant-case pruning, and
/// exhaustive majority-enum switch rebalancing on `func`.
pub(super) fn collapse_identical_switches(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &mut CfgCache,
) -> CfgMutation {
    let mut changed = false;
    let bypassed = bypass_switch_empty_forwarders(func, interns, cfg);
    if bypassed {
        let _ = cfg.record(CfgMutation::CfgChanged);
        changed = true;
    }
    let merged = merge_identical_switch_arms(func, interns, cfg);
    if merged {
        let _ = cfg.record(CfgMutation::CfgChanged);
        changed = true;
    }
    let pruned = prune_redundant_switch_cases(func);
    if pruned {
        let _ = cfg.record(CfgMutation::CfgChanged);
        changed = true;
    }
    let rebalanced = rebalance_majority_enum_switches(func, table);
    if rebalanced {
        let _ = cfg.record(CfgMutation::CfgChanged);
        changed = true;
    }
    for _ in 0..4 {
        if !normalize_null_niche_nested_eq_switches(func, table) {
            break;
        }
        let _ = cfg.record(CfgMutation::CfgChanged);
        changed = true;
    }
    CfgMutation::cfg_if(changed)
}

fn collect_protected_invoke_blocks(func: &Func) -> (BTreeSet<RBlockId>, BTreeSet<RBlockId>) {
    let mut normals = BTreeSet::new();
    let mut unwinds = BTreeSet::new();
    for block in &func.blocks {
        if let RTerm::Invoke { normal, unwind, .. } = &block.term {
            normals.insert(normal.block);
            unwinds.insert(unwind.block);
        }
    }
    (normals, unwinds)
}

fn bypass_switch_empty_forwarders(
    func: &mut FuncMut<'_>,
    interns: Option<&Interns>,
    cfg: &mut CfgCache,
) -> bool {
    let (invoke_normals, invoke_unwinds) = collect_protected_invoke_blocks(func);
    let rpo: Vec<RBlockId> = cfg.get(func).doms.rpo.clone();
    let mut changed = false;

    let resolve = |func: &Func, orig: &BlockTarget| -> Option<BlockTarget> {
        if !orig.args.is_empty() {
            return None;
        }
        let mut cur = orig.block;
        let mut hops = 0u8;
        let mut last_target: Option<BlockTarget> = None;
        while hops < 8 {
            if cur == RBlockId(0) || invoke_normals.contains(&cur) || invoke_unwinds.contains(&cur)
            {
                break;
            }
            let b = &func.blocks[cur];
            if !b.params.is_empty() || !b.plain_ops.is_empty() {
                break;
            }
            let RTerm::Goto(next) = &b.term else {
                break;
            };
            if next.block == cur
                || invoke_normals.contains(&next.block)
                || invoke_unwinds.contains(&next.block)
            {
                break;
            }
            if next.args.is_empty() {
                cur = next.block;
                last_target = Some(next.clone());
                hops += 1;
            } else {
                last_target = Some(next.clone());
                break;
            }
        }
        last_target.filter(|t| t != orig)
    };

    for bid in rpo {
        let mut case_rewrites: Vec<(usize, BlockTarget)> = Vec::new();
        let mut default_rewrite: Option<BlockTarget> = None;
        if let RTerm::Switch { cases, default, .. } = &func.blocks[bid].term {
            // Only bypass empty forwarders on multi-arm switches (`cases.len() >= 2`), 2-arm
            // atomic switches, or dead 1-case diamonds whose both arms resolve to the exact same
            // target (e.g. after `fold_two_arm_const_params` empties both constant-producing arms);
            // general 1-case branch forwarding belongs to `cfg_simplify`.
            let eligible = cases.len() >= 2
                || (cases.len() == 1 && {
                    let c_res = resolve(func, &cases[0].target);
                    let d_res = resolve(func, default);
                    let dead_diamond = (c_res.is_some() || d_res.is_some())
                        && c_res.as_ref().unwrap_or(&cases[0].target)
                            == d_res.as_ref().unwrap_or(default);
                    dead_diamond
                        || block_has_atomic_intrinsic(func, cases[0].target.block, interns)
                        || block_has_atomic_intrinsic(func, default.block, interns)
                        || c_res.is_some_and(|t| block_has_atomic_intrinsic(func, t.block, interns))
                        || d_res.is_some_and(|t| block_has_atomic_intrinsic(func, t.block, interns))
                });
            if !eligible {
                continue;
            }
            for (ci, case) in cases.iter().enumerate() {
                if let Some(next) = resolve(func, &case.target) {
                    case_rewrites.push((ci, next));
                }
            }
            if let Some(next) = resolve(func, default) {
                default_rewrite = Some(next);
            }
        } else {
            continue;
        }
        if !case_rewrites.is_empty() || default_rewrite.is_some() {
            if let RTerm::Switch { cases, default, .. } = func.term_mut(bid) {
                for (ci, next) in case_rewrites {
                    cases[ci].target = next;
                }
                if let Some(next) = default_rewrite {
                    *default = next;
                }
            }
            changed = true;
        }
    }
    changed
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum NormVal {
    Local(u16),
    Ext(ValueId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NormRoot {
    Value(NormVal),
    Cell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NormProj {
    Deref,
    Field {
        field: u32,
        ty: TypeId,
    },
    Downcast {
        variant: u32,
    },
    Index(NormVal),
    ConstantIndex {
        offset: u64,
        min_length: u64,
        from_end: bool,
    },
    Subslice {
        from: u64,
        to: u64,
        from_end: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NormCallee {
    Direct {
        item: crate::jir::semantic::ItemId,
        link_name: StrId,
    },
    Indirect {
        function: NormVal,
        signature: TypeId,
    },
    Virtual {
        receiver: TypeId,
        slot: u32,
    },
    Foreign {
        definition: crate::jir::semantic::DefinitionId,
        symbol: StrId,
    },
    Runtime {
        member: StrId,
        sysroot: bool,
    },
    Nop,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum NormIntrinsicName {
    AtomicBase(&'static str),
    Str(StrId),
}

fn static_atomic_base(name: &str) -> Option<&'static str> {
    match atomic_intrinsic_base(name)? {
        "load" => Some("load"),
        "store" => Some("store"),
        "xchg" => Some("xchg"),
        "cxchg" => Some("cxchg"),
        "cxchgweak" => Some("cxchgweak"),
        "xadd" => Some("xadd"),
        "xsub" => Some("xsub"),
        "and" => Some("and"),
        "nand" => Some("nand"),
        "or" => Some("or"),
        "xor" => Some("xor"),
        "max" => Some("max"),
        "min" => Some("min"),
        "umax" => Some("umax"),
        "umin" => Some("umin"),
        "fence" => Some("fence"),
        "singlethreadfence" => Some("singlethreadfence"),
        _ => None,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum NormOpKind {
    Const(ConstTree),
    Copy(NormVal),
    Move(NormVal),
    Binary {
        op: BinaryOp,
        l: NormVal,
        r: NormVal,
        ty: TypeId,
    },
    Unary {
        op: UnaryOp,
        v: NormVal,
        ty: TypeId,
    },
    Cast {
        kind: CastKind,
        v: NormVal,
        from: TypeId,
        to: TypeId,
    },
    Aggregate {
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: Vec<NormVal>,
    },
    Repeat {
        v: NormVal,
        len: u64,
    },
    Field {
        base: NormVal,
        variant: Option<u32>,
        field: u32,
    },
    SetField {
        base: NormVal,
        variant: Option<u32>,
        field: u32,
        v: NormVal,
    },
    Discriminant(NormVal),
    SetDiscriminant {
        base: NormVal,
        variant: u32,
    },
    CellLoad(CellId),
    CellStore {
        cell: CellId,
        v: NormVal,
    },
    BorrowView {
        root: NormRoot,
        path: Vec<NormProj>,
        mutable: bool,
    },
    RawView {
        root: NormRoot,
        path: Vec<NormProj>,
        mutable: bool,
    },
    SliceView {
        ptr: NormVal,
        len: NormVal,
    },
    Deref(NormVal),
    StoreThrough {
        ptr: NormVal,
        v: NormVal,
    },
    Call {
        callee: NormCallee,
        args: Vec<NormVal>,
        track_caller: CallerLocation,
        semantic: CallSemantic,
    },
    Intrinsic {
        name: NormIntrinsicName,
        types: Vec<TypeId>,
        args: Vec<NormVal>,
        fallback: Option<DirectItemRef>,
        track_caller: CallerLocation,
    },
    Drop {
        root: NormRoot,
        path: Vec<NormProj>,
        glue: DropGlue,
    },
    VtableEq {
        fat: NormVal,
        vtable: StrId,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NormOp {
    result: Option<(TypeId, Carrier)>,
    kind: NormOpKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NormTarget {
    block: RBlockId,
    args: Vec<NormVal>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum NormTerm {
    Return(Option<NormVal>),
    Goto(NormTarget),
    Switch {
        scrut: NormVal,
        scrut_ty: TypeId,
        cases: Vec<(u128, NormTarget)>,
        default: NormTarget,
    },
    Unreachable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct BlockBucket {
    op_count: u8,
    term_tag: u8,
    primary: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NormBlock {
    ops: Vec<NormOp>,
    term: NormTerm,
}

impl NormBlock {
    fn from_block(
        func: &Func,
        bid: RBlockId,
        interns: Option<&Interns>,
    ) -> Option<(BlockBucket, Self)> {
        let block = &func.blocks[bid];
        if !block.params.is_empty() || block.plain_ops.len() > MAX_NORM_BLOCK_OPS {
            return None;
        }
        let mut local_map: Vec<(ValueId, u16)> = Vec::new();
        let mut ops = Vec::with_capacity(block.plain_ops.len());
        for op in &block.plain_ops {
            let kind = normalize_op_kind(&op.kind, &local_map, interns)?;
            let result = if let Some(res) = op.result {
                let def = func.values[res];
                let idx = u16::try_from(local_map.len()).ok()?;
                local_map.push((res, idx));
                Some((def.ty, def.carrier))
            } else {
                None
            };
            ops.push(NormOp { result, kind });
        }

        let (term_tag, primary, term) = normalize_term(&block.term, bid, &local_map)?;
        let bucket = BlockBucket {
            op_count: ops.len() as u8,
            term_tag,
            primary,
        };
        Some((bucket, Self { ops, term }))
    }
}

fn norm_val(local_map: &[(ValueId, u16)], v: ValueId) -> NormVal {
    for &(lv, idx) in local_map {
        if lv == v {
            return NormVal::Local(idx);
        }
    }
    NormVal::Ext(v)
}

fn norm_root(local_map: &[(ValueId, u16)], root: Root) -> NormRoot {
    match root {
        Root::Value(v) => NormRoot::Value(norm_val(local_map, v)),
        Root::Cell(c) => NormRoot::Cell(c),
    }
}

fn norm_path(local_map: &[(ValueId, u16)], path: &[Proj]) -> Vec<NormProj> {
    path.iter()
        .map(|p| match *p {
            Proj::Deref => NormProj::Deref,
            Proj::Field { field, ty } => NormProj::Field { field, ty },
            Proj::Downcast { variant } => NormProj::Downcast { variant },
            Proj::Index(v) => NormProj::Index(norm_val(local_map, v)),
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => NormProj::ConstantIndex {
                offset,
                min_length,
                from_end,
            },
            Proj::Subslice { from, to, from_end } => NormProj::Subslice { from, to, from_end },
        })
        .collect()
}

fn normalize_op_kind(
    kind: &OpKind,
    local_map: &[(ValueId, u16)],
    interns: Option<&Interns>,
) -> Option<NormOpKind> {
    let norm = match kind {
        OpKind::Const(c) => NormOpKind::Const(c.clone()),
        OpKind::Copy(v) => NormOpKind::Copy(norm_val(local_map, *v)),
        OpKind::Move(v) => NormOpKind::Move(norm_val(local_map, *v)),
        OpKind::Binary { op, l, r, ty } => NormOpKind::Binary {
            op: *op,
            l: norm_val(local_map, *l),
            r: norm_val(local_map, *r),
            ty: *ty,
        },
        OpKind::Unary { op, v, ty } => NormOpKind::Unary {
            op: *op,
            v: norm_val(local_map, *v),
            ty: *ty,
        },
        OpKind::Cast { kind, v, from, to } => NormOpKind::Cast {
            kind: *kind,
            v: norm_val(local_map, *v),
            from: *from,
            to: *to,
        },
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => NormOpKind::Aggregate {
            ty: *ty,
            variant: *variant,
            active_field: *active_field,
            fields: fields.iter().map(|&v| norm_val(local_map, v)).collect(),
        },
        OpKind::Repeat { v, count } => NormOpKind::Repeat {
            v: norm_val(local_map, *v),
            len: *count,
        },
        OpKind::Field {
            base,
            variant,
            field,
        } => NormOpKind::Field {
            base: norm_val(local_map, *base),
            variant: *variant,
            field: *field,
        },
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => NormOpKind::SetField {
            base: norm_val(local_map, *base),
            variant: *variant,
            field: *field,
            v: norm_val(local_map, *v),
        },
        OpKind::Discriminant(v) => NormOpKind::Discriminant(norm_val(local_map, *v)),
        OpKind::SetDiscriminant { base, variant } => NormOpKind::SetDiscriminant {
            base: norm_val(local_map, *base),
            variant: *variant,
        },
        OpKind::CellLoad(c) => NormOpKind::CellLoad(*c),
        OpKind::CellStore { cell, v } => NormOpKind::CellStore {
            cell: *cell,
            v: norm_val(local_map, *v),
        },
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => NormOpKind::BorrowView {
            root: norm_root(local_map, *root),
            path: norm_path(local_map, path),
            mutable: *mutable,
        },
        OpKind::RawView {
            root,
            path,
            mutable,
        } => NormOpKind::RawView {
            root: norm_root(local_map, *root),
            path: norm_path(local_map, path),
            mutable: *mutable,
        },
        OpKind::SliceView { ptr, len } => NormOpKind::SliceView {
            ptr: norm_val(local_map, *ptr),
            len: norm_val(local_map, *len),
        },
        OpKind::Deref(v) => NormOpKind::Deref(norm_val(local_map, *v)),
        OpKind::StoreThrough { ptr, v } => NormOpKind::StoreThrough {
            ptr: norm_val(local_map, *ptr),
            v: norm_val(local_map, *v),
        },
        OpKind::Call {
            callee,
            args,
            track_caller,
            semantic,
        } => {
            if semantic.is_host() {
                return None;
            }
            let n_callee = match *callee {
                RCallee::Direct { item, link_name } => NormCallee::Direct { item, link_name },
                RCallee::Indirect {
                    function,
                    signature,
                } => NormCallee::Indirect {
                    function: norm_val(local_map, function),
                    signature,
                },
                RCallee::Virtual { receiver, slot } => NormCallee::Virtual { receiver, slot },
                RCallee::Foreign { definition, symbol } => {
                    NormCallee::Foreign { definition, symbol }
                }
                RCallee::Runtime { member, sysroot } => NormCallee::Runtime { member, sysroot },
                RCallee::Nop => NormCallee::Nop,
            };
            NormOpKind::Call {
                callee: n_callee,
                args: args.iter().map(|&v| norm_val(local_map, v)).collect(),
                track_caller: *track_caller,
                semantic: semantic.clone(),
            }
        }
        OpKind::Intrinsic {
            name,
            types,
            args,
            fallback,
            track_caller,
        } => {
            let norm_name = interns
                .and_then(|i| i.str(*name))
                .and_then(static_atomic_base)
                .map_or(NormIntrinsicName::Str(*name), NormIntrinsicName::AtomicBase);
            NormOpKind::Intrinsic {
                name: norm_name,
                types: types.clone(),
                args: args.iter().map(|&v| norm_val(local_map, v)).collect(),
                fallback: *fallback,
                track_caller: *track_caller,
            }
        }
        OpKind::Drop { root, path, glue } => NormOpKind::Drop {
            root: norm_root(local_map, *root),
            path: norm_path(local_map, path),
            glue: *glue,
        },
        OpKind::VtableEq { fat, vtable } => NormOpKind::VtableEq {
            fat: norm_val(local_map, *fat),
            vtable: *vtable,
        },
        OpKind::CellAlloc(_)
        | OpKind::Assert { .. }
        | OpKind::Host { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_) => return None,
    };
    Some(norm)
}

fn normalize_term(
    term: &RTerm,
    bid: RBlockId,
    local_map: &[(ValueId, u16)],
) -> Option<(u8, u32, NormTerm)> {
    let norm_target = |t: &BlockTarget| NormTarget {
        block: t.block,
        args: t.args.iter().map(|&v| norm_val(local_map, v)).collect(),
    };
    match term {
        RTerm::Return(v) => {
            let nv = v.map(|id| norm_val(local_map, id));
            Some((0, u32::from(nv.is_some()), NormTerm::Return(nv)))
        }
        RTerm::Goto(t) => {
            if t.block == bid {
                return None;
            }
            Some((1, t.block.0, NormTerm::Goto(norm_target(t))))
        }
        RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } => {
            if default.block == bid || cases.iter().any(|c| c.target.block == bid) {
                return None;
            }
            let mut norm_cases: Vec<(u128, NormTarget)> = cases
                .iter()
                .map(|c| (c.value, norm_target(&c.target)))
                .collect();
            norm_cases.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.block.cmp(&b.1.block)));
            Some((
                2,
                default.block.0,
                NormTerm::Switch {
                    scrut: norm_val(local_map, *scrut),
                    scrut_ty: *scrut_ty,
                    cases: norm_cases,
                    default: norm_target(default),
                },
            ))
        }
        RTerm::Unreachable => Some((3, 0, NormTerm::Unreachable)),
        RTerm::Invoke { .. } | RTerm::Throw(_) => None,
    }
}

fn block_has_atomic_intrinsic(func: &Func, bid: RBlockId, interns: Option<&Interns>) -> bool {
    let Some(interns) = interns else {
        return false;
    };
    func.blocks[bid].plain_ops.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::Intrinsic { name, .. }
                if interns.str(*name).and_then(atomic_intrinsic_base).is_some()
        )
    })
}

fn merge_identical_switch_arms(
    func: &mut FuncMut<'_>,
    interns: Option<&Interns>,
    cfg: &mut CfgCache,
) -> bool {
    let rpo: Vec<RBlockId> = cfg.get(func).doms.rpo.clone();
    let mut eligible_switches: Vec<RBlockId> = Vec::new();
    let mut switch_targets: BTreeSet<RBlockId> = BTreeSet::new();
    for &bid in &rpo {
        if let RTerm::Switch { cases, default, .. } = &func.blocks[bid].term {
            // Merge targets of multi-arm switches (`cases.len() >= 2`, e.g. `Ordering` / `match`
            // switches) unconditionally, and also 2-arm switches whose arms perform atomic ops.
            let eligible = cases.len() >= 2
                || (cases.len() == 1
                    && (block_has_atomic_intrinsic(func, cases[0].target.block, interns)
                        || block_has_atomic_intrinsic(func, default.block, interns)));
            if !eligible {
                continue;
            }
            eligible_switches.push(bid);
            for c in cases {
                if c.target.args.is_empty() {
                    switch_targets.insert(c.target.block);
                }
            }
            if default.args.is_empty() {
                switch_targets.insert(default.block);
            }
        }
    }
    if switch_targets.len() < 2 {
        return false;
    }

    let (invoke_normals, invoke_unwinds) = collect_protected_invoke_blocks(func);

    // Match `Func::verify`'s `check_exception_flow` lattice so normal blocks and unwind cleanup
    // blocks are never merged into the same target.
    let pending_exc: IndexVec<RBlockId, bool> = if invoke_unwinds.is_empty() {
        IndexVec::from_elem(false, func.blocks.len())
    } else {
        let mut pending: IndexVec<RBlockId, bool> = IndexVec::from_elem(true, func.blocks.len());
        pending[RBlockId(0)] = false;
        loop {
            let mut progressed = false;
            for &id in &rpo {
                let block = &func.blocks[id];
                block.term.for_each_succ(|target| {
                    let caught = matches!(&block.term, RTerm::Invoke { unwind, .. }
                        if unwind.block == target);
                    let incoming = pending[id] || caught;
                    let state = &mut pending[target];
                    if *state && !incoming {
                        *state = false;
                        progressed = true;
                    }
                });
            }
            if !progressed {
                break;
            }
        }
        pending
    };

    // Track blocks whose locally-defined values are referenced by another block (cannot drop
    // such a block without breaking dominance of external uses).
    let mut def_block: IndexVec<ValueId, RBlockId> =
        IndexVec::from_elem(RBlockId(u32::MAX), func.values.len());
    for (bid, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_block[p] = bid;
        }
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_block[res] = bid;
            }
        }
    }
    let mut block_escapes: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, func.blocks.len());
    for (bid, block) in func.blocks.iter_enumerated() {
        block.for_each_use(|v| {
            let db = def_block[v];
            if db != RBlockId(u32::MAX) && db != bid {
                block_escapes[db] = true;
            }
        });
    }

    let mut buckets: BTreeMap<(BlockBucket, bool), Vec<(NormBlock, RBlockId)>> = BTreeMap::new();
    let mut remap: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();

    for &bid in &rpo {
        if bid == RBlockId(0)
            || !switch_targets.contains(&bid)
            || invoke_normals.contains(&bid)
            || invoke_unwinds.contains(&bid)
            || block_escapes[bid]
        {
            continue;
        }
        let Some((bucket, norm)) = NormBlock::from_block(func, bid, interns) else {
            continue;
        };
        let entries = buckets.entry((bucket, pending_exc[bid])).or_default();
        if let Some((_, canon)) = entries.iter().find(|(existing, _)| *existing == norm) {
            remap.insert(bid, *canon);
        } else {
            entries.push((norm, bid));
        }
    }
    if remap.is_empty() {
        return false;
    }

    let mut changed = false;
    for bid in eligible_switches {
        let needs_edit = match &func.blocks[bid].term {
            RTerm::Switch { cases, default, .. } => {
                cases.iter().any(|c| {
                    c.target.args.is_empty()
                        && remap
                            .get(&c.target.block)
                            .is_some_and(|&canon| c.target.block != canon)
                }) || (default.args.is_empty()
                    && remap
                        .get(&default.block)
                        .is_some_and(|&canon| default.block != canon))
            }
            _ => false,
        };
        if !needs_edit {
            continue;
        }
        if let RTerm::Switch { cases, default, .. } = func.term_mut(bid) {
            for case in cases {
                if case.target.args.is_empty() {
                    if let Some(&canon) = remap.get(&case.target.block) {
                        if case.target.block != canon {
                            case.target.block = canon;
                            changed = true;
                        }
                    }
                }
            }
            if default.args.is_empty() {
                if let Some(&canon) = remap.get(&default.block) {
                    if default.block != canon {
                        default.block = canon;
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}

/// Removes `Switch` cases whose target matches `default`, turning 0-case switches into `Goto`.
pub(super) fn prune_redundant_switch_cases(func: &mut FuncMut<'_>) -> bool {
    let mut changed = false;
    for bid in func.blocks.indices() {
        let needs_edit = match &func.blocks[bid].term {
            RTerm::Switch { cases, default, .. } => {
                cases.is_empty() || cases.iter().any(|c| c.target == *default)
            }
            _ => false,
        };
        if !needs_edit {
            continue;
        }
        let collapse_to = match func.term_mut(bid) {
            RTerm::Switch { cases, default, .. } => {
                cases.retain(|c| c.target != *default);
                cases.is_empty().then(|| default.clone())
            }
            _ => None,
        };
        if let Some(target) = collapse_to {
            *func.term_mut(bid) = RTerm::Goto(target);
        }
        changed = true;
    }
    changed
}

/// Rebalances exhaustive enum `Switch`es whose `default` covers fewer inhabited variants than a
/// repeated explicit `case` target (e.g. `cases: [0 => op, 2 => op, 4 => op], default => panic`
/// becomes `cases: [1 => panic, 3 => panic], default => op`).
fn rebalance_majority_enum_switches(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let mut discr_base: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut copy_src: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, func.values.len());
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Discriminant(base) => discr_base[res] = Some(*base),
                OpKind::Copy(src) | OpKind::Move(src) => copy_src[res] = Some(*src),
                _ => {}
            }
        }
    }
    let resolve_discr_base = |mut v: ValueId| -> Option<ValueId> {
        for _ in 0..8 {
            if let Some(base) = discr_base[v] {
                return Some(base);
            }
            if let Some(src) = copy_src[v] {
                v = src;
            } else {
                break;
            }
        }
        None
    };

    let mut changed = false;
    for block_id in func.blocks.indices() {
        let rewrite = {
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[block_id].term
            else {
                continue;
            };
            if cases.len() < 2 {
                continue;
            }
            let Some(base) = resolve_discr_base(*scrut) else {
                continue;
            };
            let base_ty = func.values[base].ty;
            if table.transparent_field(base_ty).is_some() {
                continue;
            }
            let peeled = table.peeled(base_ty);
            let Some(repr) = table.enum_repr(peeled) else {
                continue;
            };
            if matches!(repr, EnumRepr::Wire(WireEnumRepr::State)) {
                continue;
            }
            let Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) = table.get(peeled).map(|d| &d.kind)
            else {
                continue;
            };
            let width = table
                .int_info(*scrut_ty)
                .and_then(|(_, bits)| IntBytes::from_bits(bits))
                .unwrap_or(IntBytes::B16);
            let mut inhabited_discrs: BTreeSet<u128> = BTreeSet::new();
            for variant in variants {
                if !variant.fields.iter().any(|f| uninhabited(table, f.ty)) {
                    inhabited_discrs.insert(mask(variant.logical_discr as u128, width.as_u8()));
                }
            }
            if inhabited_discrs.len() < 2 {
                continue;
            }
            let mut case_discrs: BTreeSet<u128> = BTreeSet::new();
            let mut all_valid = true;
            for c in cases {
                let v = mask(c.value, width.as_u8());
                if !inhabited_discrs.contains(&v) || !case_discrs.insert(v) {
                    all_valid = false;
                    break;
                }
            }
            if !all_valid {
                continue;
            }
            let missing_discrs: Vec<u128> =
                inhabited_discrs.difference(&case_discrs).copied().collect();
            if missing_discrs.is_empty() {
                continue;
            }

            // Pick the target appearing most frequently across `cases`.
            let mut counts: Vec<(BlockTarget, usize)> = Vec::new();
            for c in cases {
                if let Some((_, cnt)) = counts.iter_mut().find(|(t, _)| *t == c.target) {
                    *cnt += 1;
                } else {
                    counts.push((c.target.clone(), 1));
                }
            }
            let Some((best_target, best_count)) = counts
                .into_iter()
                .max_by_key(|(t, cnt)| (*cnt, std::cmp::Reverse(t.block)))
            else {
                continue;
            };
            if best_count <= missing_discrs.len() {
                continue;
            }
            let mut new_cases: Vec<SwitchCase> = cases
                .iter()
                .filter(|c| c.target != best_target)
                .cloned()
                .collect();
            for d in missing_discrs {
                new_cases.push(SwitchCase {
                    value: d,
                    target: default.clone(),
                });
            }
            new_cases.sort_by_key(|c| c.value);
            Some((new_cases, best_target))
        };
        if let Some((new_cases, new_default)) = rewrite {
            if let RTerm::Switch { cases, default, .. } = func.term_mut(block_id) {
                *cases = new_cases;
                *default = new_default;
                changed = true;
            }
        }
    }
    changed
}

/// Normalizes nested `Switch(Discriminant(a)) -> Switch(Discriminant(b))` equality diamonds on
/// 2-variant `NullNiche` enums (e.g. `Option<Key>::eq` / `Option<u32>::eq`) into the canonical
/// `same = Discriminant(a) == Discriminant(b); Switch(same) { 0 -> false_exit, default ->
/// Switch(Discriminant(a)) { None -> true_exit, Some -> inner_eq } }` form.
///
/// The rewrite is a pure algebraic CFG equivalence (zero speculation, zero witnesses needed) and
/// exposes `Discriminant(a) == Discriminant(b)` directly to JS lowering's `NullNiche` `===`
/// fusion (`lower/js/emit/ops.rs`), collapsing `Option<Key>::eq` to a single `a === b` check on
/// the common mismatch path.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed matcher and pure CFG rewrite for nested NullNiche discriminant equality"
)]
fn normalize_null_niche_nested_eq_switches(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let n_blocks = func.blocks.len();
    if n_blocks < 4 {
        return false;
    }

    let mut bool_ty: Option<TypeId> = None;
    for def in &func.values {
        if matches!(
            table.get(table.peeled(def.ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        ) {
            bool_ty = Some(def.ty);
            break;
        }
    }
    let Some(bool_ty) = bool_ty else {
        return false;
    };

    let mut total_in_edges: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n_blocks);
    let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut discr_of: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut copy_of: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut const_scalar: IndexVec<ValueId, Option<u128>> =
        IndexVec::from_elem(None, func.values.len());
    let mut def_plain: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());

    for (bi, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_block[p] = Some(bi);
        }
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                def_block[res] = Some(bi);
                def_plain[res] = Some((bi, oi));
                match op.kind {
                    OpKind::Discriminant(base) => discr_of[res] = Some(base),
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: crate::jir::semantic::CastKind::Subtype,
                        v: src,
                        ..
                    } => copy_of[res] = Some(src),
                    OpKind::Const(ConstTree::Scalar { bits, .. }) => const_scalar[res] = Some(bits),
                    _ => {}
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if let Some(res) = inv.result {
                def_block[res] = Some(bi);
            }
        }
        block.term.for_each_target(|t| {
            total_in_edges[t.block] = total_in_edges[t.block].saturating_add(1);
        });
    }

    let peel_copy = |mut v: ValueId| -> ValueId {
        for _ in 0..6 {
            if let Some(src) = copy_of[v] {
                v = src;
            } else {
                break;
            }
        }
        v
    };

    let resolve_discr = |v: ValueId| -> Option<ValueId> { discr_of[peel_copy(v)] };

    let is_null_niche_candidate = |ty: TypeId| -> Option<(u128, u128)> {
        let peeled = table.peeled(ty);
        let desc = table.get(peeled)?;
        if desc.js.is_indirect || desc.js.crosses_transparent_union {
            return None;
        }
        let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        })) = table.enum_repr(peeled)
        else {
            return None;
        };
        let variants = table.variants(peeled);
        if variants.len() != 2 {
            return None;
        }
        let nv = variants.get(none_variant.as_usize())?;
        let sv = variants.get(some_variant.as_usize())?;
        if !nv.fields.iter().all(|f| table.is_zst(f.ty)) {
            return None;
        }
        let mut payload_ty: Option<TypeId> = None;
        for f in &sv.fields {
            if table.is_zst(f.ty) {
                continue;
            }
            if payload_ty.is_some() {
                return None;
            }
            payload_ty = Some(f.ty);
        }
        let pty = table.peeled(payload_ty?);
        let pdesc = table.get(pty)?;
        if pdesc.js.is_indirect || pdesc.js.crosses_transparent_union {
            return None;
        }
        // Only normalize when the inner payload is a `TypeofUnion` or non-float primitive/enum
        // candidate for `NullNiche` `===` fusion.
        let eligible_payload = table
            .enum_repr(pty)
            .and_then(|r| r.typeof_union())
            .is_some()
            || matches!(
                pdesc.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Reference { mutable: false, .. }
                    | TypeKind::Adt { .. }
            );
        eligible_payload.then_some((nv.logical_discr as u128, sv.logical_discr as u128))
    };

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum LoadSpec {
        Preloaded(ValueId),
        Field {
            base: ValueId,
            field: u32,
            ty: TypeId,
        },
        Deref {
            ptr: ValueId,
            ty: TypeId,
        },
        DerefField {
            ptr: ValueId,
            deref_ty: TypeId,
            field: u32,
            ty: TypeId,
        },
        BorrowViewFieldDeref {
            ptr: ValueId,
            bv_ty: TypeId,
            field: u32,
            ty: TypeId,
        },
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum TrueExit {
        ReturnTrue,
        GotoJoinTrue(RBlockId),
        GotoBlock(RBlockId),
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum FalseExit {
        ReturnFalse,
        GotoJoinFalse(RBlockId),
        GotoBlock(RBlockId),
    }

    let follow_empty_goto = |func: &Func, mut bb: RBlockId| -> RBlockId {
        for _ in 0..4 {
            let blk = &func.blocks[bb];
            if !blk.params.is_empty()
                || !blk.plain_ops.iter().all(|op| {
                    matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                })
            {
                break;
            }
            if let RTerm::Goto(t) = &blk.term {
                if t.args.is_empty() && t.block != bb {
                    bb = t.block;
                    continue;
                }
            }
            break;
        }
        bb
    };

    // Checks if `join_bb` is a 1-param pure `Switch(param)` block whose `false` (`0`) arm goes
    // directly to `false_bb` (with empty args).
    let join_false_branch = |func: &Func, join_bb: RBlockId| -> Option<RBlockId> {
        let jb = &func.blocks[join_bb];
        if jb.params.len() != 1
            || !jb.plain_ops.iter().all(|op| {
                matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
            })
        {
            return None;
        }
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &jb.term
        else {
            return None;
        };
        if *scrut != jb.params[0] || cases.len() != 1 {
            return None;
        }
        let false_arm = match cases[0].value {
            0 => &cases[0].target,
            1 => default,
            _ => return None,
        };
        false_arm
            .args
            .is_empty()
            .then(|| follow_empty_goto(func, false_arm.block))
    };

    let classify_const_bool_block = |func: &Func, target: &BlockTarget| -> Option<bool> {
        if target.args.len() == 1 {
            return const_scalar[peel_copy(target.args[0])].map(|b| b != 0);
        }
        if !target.args.is_empty() {
            return None;
        }
        let blk = &func.blocks[target.block];
        if !blk.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
        }) {
            return None;
        }
        match &blk.term {
            RTerm::Return(Some(v)) => const_scalar[peel_copy(*v)].map(|b| b != 0),
            RTerm::Goto(t) if t.args.len() == 1 => {
                const_scalar[peel_copy(t.args[0])].map(|b| b != 0)
            }
            _ => None,
        }
    };

    let load_spec_in_block = |func: &Func, bb: RBlockId, v: ValueId| -> Option<LoadSpec> {
        use crate::jir::repr::{Proj, Root};
        let p = peel_copy(v);
        if def_block[p] != Some(bb) {
            return Some(LoadSpec::Preloaded(p));
        }
        let (db, oi) = def_plain[p]?;
        if db != bb {
            return Some(LoadSpec::Preloaded(p));
        }
        let p_ty = func.values[p].ty;
        match &func.blocks[bb].plain_ops[oi].kind {
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let base_p = peel_copy(*base);
                if def_block[base_p] != Some(bb) {
                    return Some(LoadSpec::Field {
                        base: base_p,
                        field: *field,
                        ty: p_ty,
                    });
                }
                if let Some((dbb, doi)) = def_plain[base_p] {
                    if dbb == bb {
                        if let OpKind::Deref(ptr) = func.blocks[bb].plain_ops[doi].kind {
                            let ptr_p = peel_copy(ptr);
                            if def_block[ptr_p] != Some(bb)
                                && func.values[ptr_p].carrier == Carrier::Baseline
                                && func.values[base_p].carrier == Carrier::Baseline
                            {
                                return Some(LoadSpec::DerefField {
                                    ptr: ptr_p,
                                    deref_ty: func.values[base_p].ty,
                                    field: *field,
                                    ty: p_ty,
                                });
                            }
                        }
                    }
                }
                None
            }
            OpKind::Deref(ptr) => {
                let ptr_p = peel_copy(*ptr);
                if def_block[ptr_p] != Some(bb) && func.values[ptr_p].carrier == Carrier::Baseline {
                    return Some(LoadSpec::Deref {
                        ptr: ptr_p,
                        ty: p_ty,
                    });
                }
                if let Some((dbb, doi)) = def_plain[ptr_p] {
                    if dbb == bb {
                        if let OpKind::BorrowView {
                            root: Root::Value(root_ptr),
                            path,
                            mutable: false,
                        } = &func.blocks[bb].plain_ops[doi].kind
                        {
                            if let [Proj::Deref, Proj::Field { field, ty }] = path.as_slice() {
                                let root_p = peel_copy(*root_ptr);
                                if def_block[root_p] != Some(bb)
                                    && *ty == p_ty
                                    && func.values[root_p].carrier == Carrier::Baseline
                                    && func.values[ptr_p].carrier == Carrier::Baseline
                                {
                                    return Some(LoadSpec::BorrowViewFieldDeref {
                                        ptr: root_p,
                                        bv_ty: func.values[ptr_p].ty,
                                        field: *field,
                                        ty: p_ty,
                                    });
                                }
                            }
                        }
                    }
                }
                None
            }
            _ => None,
        }
    };

    struct NormalizePlan {
        bb_a: RBlockId,
        none_bb: RBlockId,
        some_bb: RBlockId,
        inner_some_bb: RBlockId,
        d_a: ValueId,
        scrut_ty: TypeId,
        none_discr: u128,
        load: LoadSpec,
        old_some_b_vals: Vec<ValueId>,
        true_exit: TrueExit,
        false_exit: FalseExit,
        origin: crate::jir::origin::OriginId,
    }

    let mut plan: Option<NormalizePlan> = None;

    for bb_idx in 0..n_blocks {
        let bb_a = RBlockId(bb_idx as u32);
        let blk_a = &func.blocks[bb_a];
        let RTerm::Switch {
            scrut: d_a,
            scrut_ty,
            cases,
            default,
        } = &blk_a.term
        else {
            continue;
        };
        if cases.len() != 1 || !cases[0].target.args.is_empty() || !default.args.is_empty() {
            continue;
        }
        let Some(a_val) = resolve_discr(*d_a) else {
            continue;
        };
        if func.values[a_val].carrier != Carrier::Baseline {
            continue;
        }
        let a_ty = func.values[a_val].ty;
        let Some((none_discr, some_discr)) = is_null_niche_candidate(a_ty) else {
            continue;
        };
        let Some((_, bits)) = table.int_info(*scrut_ty) else {
            continue;
        };
        let width_bytes = (bits / 8) as u8;
        let c0_val = mask(cases[0].value, width_bytes);
        let none_masked = mask(none_discr, width_bytes);
        let some_masked = mask(some_discr, width_bytes);
        let (none_bb, some_bb) = if c0_val == none_masked {
            (cases[0].target.block, default.block)
        } else if c0_val == some_masked {
            (default.block, cases[0].target.block)
        } else {
            continue;
        };
        if none_bb == some_bb
            || none_bb == bb_a
            || some_bb == bb_a
            || none_bb == RBlockId(0)
            || some_bb == RBlockId(0)
            || total_in_edges[none_bb] != 1
            || total_in_edges[some_bb] != 1
        {
            continue;
        }
        let nb = &func.blocks[none_bb];
        let sb = &func.blocks[some_bb];
        if !nb.params.is_empty()
            || !sb.params.is_empty()
            || nb.invoke_op().is_some()
            || sb.invoke_op().is_some()
        {
            continue;
        }
        let nb_pure = nb.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Field { variant: None, .. }
                    | OpKind::Deref(_)
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::Cast {
                        kind: crate::jir::semantic::CastKind::Subtype,
                        ..
                    }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Const(_)
                    | OpKind::Discriminant(_)
                    | OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
        });
        let sb_pure = sb.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Field { variant: None, .. }
                    | OpKind::Deref(_)
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::Cast {
                        kind: crate::jir::semantic::CastKind::Subtype,
                        ..
                    }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Discriminant(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
        });
        if !nb_pure || !sb_pure {
            continue;
        }

        // Parse `some_bb`: must switch on `Discriminant(b1)` into `none` -> false_exit and
        // `some` -> `inner_some_bb`.
        let RTerm::Switch {
            scrut: d_b1,
            scrut_ty: sb_scrut_ty,
            cases: s_cases,
            default: s_def,
        } = &sb.term
        else {
            continue;
        };
        if *sb_scrut_ty != *scrut_ty
            || s_cases.len() != 1
            || !s_cases[0].target.args.is_empty()
            || !s_def.args.is_empty()
        {
            continue;
        }
        let Some(b1_val) = resolve_discr(*d_b1) else {
            continue;
        };
        if table.peeled(func.values[b1_val].ty) != table.peeled(a_ty) {
            continue;
        }
        let Some(sb_load) = load_spec_in_block(func, some_bb, b1_val) else {
            continue;
        };
        let sc0 = mask(s_cases[0].value, width_bytes);
        let (sb_false_target, inner_some_bb) = if sc0 == none_masked {
            (&s_cases[0].target, s_def.block)
        } else if sc0 == some_masked {
            (s_def, s_cases[0].target.block)
        } else {
            continue;
        };
        if inner_some_bb == bb_a
            || inner_some_bb == none_bb
            || inner_some_bb == some_bb
            || inner_some_bb == RBlockId(0)
        {
            continue;
        }

        // Parse `none_bb`: must test `Discriminant(b0)` == `none_discr` on the same `LoadSpec`.
        let (nb_b0, true_exit, nb_false_exit): (ValueId, TrueExit, FalseExit) = match &nb.term {
            RTerm::Return(Some(ret_v)) => {
                let rv = peel_copy(*ret_v);
                let Some((db, oi)) = def_plain[rv] else {
                    continue;
                };
                if db != none_bb {
                    continue;
                }
                let OpKind::Binary { op: bin, l, r, .. } = nb.plain_ops[oi].kind else {
                    continue;
                };
                let matched_b0 = match bin {
                    BinaryOp::Eq => {
                        if const_scalar[peel_copy(r)].map(|c| mask(c, width_bytes))
                            == Some(none_masked)
                        {
                            resolve_discr(l)
                        } else if const_scalar[peel_copy(l)].map(|c| mask(c, width_bytes))
                            == Some(none_masked)
                        {
                            resolve_discr(r)
                        } else {
                            None
                        }
                    }
                    BinaryOp::Ne => {
                        if const_scalar[peel_copy(r)].map(|c| mask(c, width_bytes))
                            == Some(some_masked)
                        {
                            resolve_discr(l)
                        } else if const_scalar[peel_copy(l)].map(|c| mask(c, width_bytes))
                            == Some(some_masked)
                        {
                            resolve_discr(r)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let Some(b0) = matched_b0 else {
                    continue;
                };
                (b0, TrueExit::ReturnTrue, FalseExit::ReturnFalse)
            }
            RTerm::Goto(gt) if gt.args.len() == 1 => {
                let gv = peel_copy(gt.args[0]);
                let Some((db, oi)) = def_plain[gv] else {
                    continue;
                };
                if db != none_bb {
                    continue;
                }
                let OpKind::Binary { op: bin, l, r, .. } = nb.plain_ops[oi].kind else {
                    continue;
                };
                let matched_b0 = match bin {
                    BinaryOp::Eq => {
                        if const_scalar[peel_copy(r)].map(|c| mask(c, width_bytes))
                            == Some(none_masked)
                        {
                            resolve_discr(l)
                        } else if const_scalar[peel_copy(l)].map(|c| mask(c, width_bytes))
                            == Some(none_masked)
                        {
                            resolve_discr(r)
                        } else {
                            None
                        }
                    }
                    BinaryOp::Ne => {
                        if const_scalar[peel_copy(r)].map(|c| mask(c, width_bytes))
                            == Some(some_masked)
                        {
                            resolve_discr(l)
                        } else if const_scalar[peel_copy(l)].map(|c| mask(c, width_bytes))
                            == Some(some_masked)
                        {
                            resolve_discr(r)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let Some(b0) = matched_b0 else {
                    continue;
                };
                let f_exit = if let Some(fbb) = join_false_branch(func, gt.block) {
                    FalseExit::GotoBlock(fbb)
                } else {
                    FalseExit::GotoJoinFalse(gt.block)
                };
                (b0, TrueExit::GotoJoinTrue(gt.block), f_exit)
            }
            RTerm::Switch {
                scrut: d_b0,
                scrut_ty: nb_scrut_ty,
                cases: n_cases,
                default: n_def,
            } if *nb_scrut_ty == *scrut_ty && n_cases.len() == 1 => {
                let Some(b0) = resolve_discr(*d_b0) else {
                    continue;
                };
                let nc0 = mask(n_cases[0].value, width_bytes);
                let (nt, ft) = if nc0 == none_masked {
                    (&n_cases[0].target, n_def)
                } else if nc0 == some_masked {
                    (n_def, &n_cases[0].target)
                } else {
                    continue;
                };
                if !nt.args.is_empty() || !ft.args.is_empty() {
                    continue;
                }
                let nt_block = follow_empty_goto(func, nt.block);
                let ft_block = follow_empty_goto(func, ft.block);
                let te = match classify_const_bool_block(func, nt) {
                    Some(true) => match &func.blocks[nt.block].term {
                        RTerm::Return(_) => TrueExit::ReturnTrue,
                        RTerm::Goto(gt) if gt.args.len() == 1 => TrueExit::GotoJoinTrue(gt.block),
                        _ => TrueExit::GotoBlock(nt_block),
                    },
                    None => TrueExit::GotoBlock(nt_block),
                    Some(false) => continue,
                };
                let fe = match classify_const_bool_block(func, ft) {
                    Some(false) => match &func.blocks[ft.block].term {
                        RTerm::Return(_) => FalseExit::ReturnFalse,
                        RTerm::Goto(gt) if gt.args.len() == 1 => {
                            if let Some(fbb) = join_false_branch(func, gt.block) {
                                FalseExit::GotoBlock(fbb)
                            } else {
                                FalseExit::GotoJoinFalse(gt.block)
                            }
                        }
                        _ => FalseExit::GotoBlock(ft_block),
                    },
                    None => FalseExit::GotoBlock(ft_block),
                    Some(true) => continue,
                };
                (b0, te, fe)
            }
            _ => continue,
        };

        let Some(nb_load) = load_spec_in_block(func, none_bb, nb_b0) else {
            continue;
        };
        if nb_load != sb_load {
            continue;
        }

        // Verify `some_bb`'s none-arm false exit agrees with `none_bb`'s false outcome.
        let sb_false_ok = match nb_false_exit {
            FalseExit::ReturnFalse => {
                classify_const_bool_block(func, sb_false_target) == Some(false)
                    && matches!(
                        func.blocks[sb_false_target.block].term,
                        RTerm::Return(Some(_))
                    )
            }
            FalseExit::GotoJoinFalse(join_bb) => {
                classify_const_bool_block(func, sb_false_target) == Some(false)
                    && matches!(
                        &func.blocks[sb_false_target.block].term,
                        RTerm::Goto(gt) if gt.block == join_bb && gt.args.len() == 1
                    )
            }
            FalseExit::GotoBlock(fbb) => {
                let resolved = follow_empty_goto(func, sb_false_target.block);
                resolved == fbb
                    || (classify_const_bool_block(func, sb_false_target) == Some(false)
                        && matches!(
                            &func.blocks[sb_false_target.block].term,
                            RTerm::Goto(gt)
                                if gt.args.len() == 1 && join_false_branch(func, gt.block) == Some(fbb)
                        ))
            }
        };
        if !sb_false_ok {
            continue;
        }

        // Collect values defined in `some_bb` that represent the hoisted load `b1` (plus pure
        // `Copy`/`Move` aliases of it inside `some_bb`), and fail closed if ANY other value
        // defined in `none_bb` or `some_bb` is used outside its defining block.
        let mut old_some_b_vals: Vec<ValueId> = Vec::new();
        if !matches!(sb_load, LoadSpec::Preloaded(_)) {
            let b1_root = peel_copy(b1_val);
            old_some_b_vals.push(b1_root);
            for op in &sb.plain_ops {
                if let Some(res) = op.result {
                    if res != b1_root && peel_copy(res) == b1_root {
                        old_some_b_vals.push(res);
                    }
                }
            }
        }
        let mut leak = false;
        for (bi, blk) in func.blocks.iter_enumerated() {
            if bi == none_bb || bi == some_bb {
                continue;
            }
            blk.for_each_use(|u| {
                if def_block[u] == Some(none_bb)
                    || (def_block[u] == Some(some_bb) && !old_some_b_vals.contains(&u))
                {
                    leak = true;
                }
            });
            if leak {
                break;
            }
        }
        if leak {
            continue;
        }

        plan = Some(NormalizePlan {
            bb_a,
            none_bb,
            some_bb,
            inner_some_bb,
            d_a: *d_a,
            scrut_ty: *scrut_ty,
            none_discr,
            load: sb_load,
            old_some_b_vals,
            true_exit,
            false_exit: nb_false_exit,
            origin: func.values[a_val].origin,
        });
        break;
    }

    let Some(p) = plan else {
        return false;
    };

    let raw = func.raw_mut();
    let b_val = match p.load {
        LoadSpec::Preloaded(v) => v,
        LoadSpec::Field { base, field, ty } => {
            let hoisted = raw.push_value(ty, Carrier::Baseline, p.origin);
            raw.blocks[p.bb_a].plain_ops.push(Op {
                result: Some(hoisted),
                origin: p.origin,
                kind: OpKind::Field {
                    base,
                    variant: None,
                    field,
                },
            });
            hoisted
        }
        LoadSpec::Deref { ptr, ty } => {
            let hoisted = raw.push_value(ty, Carrier::Baseline, p.origin);
            raw.blocks[p.bb_a].plain_ops.push(Op {
                result: Some(hoisted),
                origin: p.origin,
                kind: OpKind::Deref(ptr),
            });
            hoisted
        }
        LoadSpec::DerefField {
            ptr,
            deref_ty,
            field,
            ty,
        } => {
            let deref_val = raw.push_value(deref_ty, Carrier::Baseline, p.origin);
            raw.blocks[p.bb_a].plain_ops.push(Op {
                result: Some(deref_val),
                origin: p.origin,
                kind: OpKind::Deref(ptr),
            });
            let hoisted = raw.push_value(ty, Carrier::Baseline, p.origin);
            raw.blocks[p.bb_a].plain_ops.push(Op {
                result: Some(hoisted),
                origin: p.origin,
                kind: OpKind::Field {
                    base: deref_val,
                    variant: None,
                    field,
                },
            });
            hoisted
        }
        LoadSpec::BorrowViewFieldDeref {
            ptr,
            bv_ty,
            field,
            ty,
        } => {
            use crate::jir::repr::{Proj, Root};
            let bv_val = raw.push_value(bv_ty, Carrier::Baseline, p.origin);
            raw.blocks[p.bb_a].plain_ops.push(Op {
                result: Some(bv_val),
                origin: p.origin,
                kind: OpKind::BorrowView {
                    root: Root::Value(ptr),
                    path: vec![Proj::Deref, Proj::Field { field, ty }],
                    mutable: false,
                },
            });
            let hoisted = raw.push_value(ty, Carrier::Baseline, p.origin);
            raw.blocks[p.bb_a].plain_ops.push(Op {
                result: Some(hoisted),
                origin: p.origin,
                kind: OpKind::Deref(bv_val),
            });
            hoisted
        }
    };
    if !p.old_some_b_vals.is_empty() {
        for (bi, blk) in raw.blocks.iter_mut().enumerate() {
            let bb = RBlockId(bi as u32);
            if bb == p.none_bb || bb == p.some_bb {
                continue;
            }
            blk.visit_values_mut(|v| {
                if p.old_some_b_vals.contains(v) {
                    *v = b_val;
                }
            });
        }
    }

    let d_b = raw.push_value(p.scrut_ty, Carrier::Baseline, p.origin);
    raw.blocks[p.bb_a].plain_ops.push(Op {
        result: Some(d_b),
        origin: p.origin,
        kind: OpKind::Discriminant(b_val),
    });
    let same_discr = raw.push_value(bool_ty, Carrier::Baseline, p.origin);
    raw.blocks[p.bb_a].plain_ops.push(Op {
        result: Some(same_discr),
        origin: p.origin,
        kind: OpKind::Binary {
            op: BinaryOp::Eq,
            l: p.d_a,
            r: d_b,
            ty: p.scrut_ty,
        },
    });

    // Build `bb_true` yielding `true` along `p.true_exit`.
    let bb_true = match p.true_exit {
        TrueExit::ReturnTrue => {
            let c_true = raw.push_value(bool_ty, Carrier::Baseline, p.origin);
            raw.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: vec![Op {
                    result: Some(c_true),
                    origin: p.origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                }],
                term: RTerm::Return(Some(c_true)),
            })
        }
        TrueExit::GotoJoinTrue(join_bb) => {
            let c_true = raw.push_value(bool_ty, Carrier::Baseline, p.origin);
            raw.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: vec![Op {
                    result: Some(c_true),
                    origin: p.origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                }],
                term: RTerm::Goto(BlockTarget::new(join_bb, vec![c_true])),
            })
        }
        TrueExit::GotoBlock(target_bb) => target_bb,
    };

    // Build `bb_false` yielding `false` along `p.false_exit`.
    let bb_false = match p.false_exit {
        FalseExit::ReturnFalse => {
            let c_false = raw.push_value(bool_ty, Carrier::Baseline, p.origin);
            raw.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: vec![Op {
                    result: Some(c_false),
                    origin: p.origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                }],
                term: RTerm::Return(Some(c_false)),
            })
        }
        FalseExit::GotoJoinFalse(join_bb) => {
            let c_false = raw.push_value(bool_ty, Carrier::Baseline, p.origin);
            raw.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: vec![Op {
                    result: Some(c_false),
                    origin: p.origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                }],
                term: RTerm::Goto(BlockTarget::new(join_bb, vec![c_false])),
            })
        }
        FalseExit::GotoBlock(target_bb) => target_bb,
    };

    // Build `bb_match`: `Switch(d_a) { none_discr -> bb_true, default -> inner_some_bb }`.
    let bb_match = raw.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Switch {
            scrut: p.d_a,
            scrut_ty: p.scrut_ty,
            cases: vec![SwitchCase::bare(p.none_discr, bb_true)],
            default: BlockTarget::bare(p.inner_some_bb),
        },
    });

    raw.blocks[p.bb_a].term = RTerm::Switch {
        scrut: same_discr,
        scrut_ty: bool_ty,
        cases: vec![SwitchCase::bare(0, bb_false)],
        default: BlockTarget::bare(bb_match),
    };
    true
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use mires_object::jir::types::{
        EnumMeta, EnumTagLayout, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, TypeDescriptor, VariantDescriptor, WireEnumRepr,
    };

    use super::*;
    use crate::jir::repr::{FuncBuilder, PreAbi};

    const U8: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const PTR_U32: TypeId = TypeId(3);
    const ORDERING: TypeId = TypeId(4);
    const CXCHG_RES: TypeId = TypeId(5);
    const O: OriginId = OriginId(0);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn atomic_test_interns() -> Interns {
        let mut interns = Interns::default();
        let align1 = NonZeroU64::new(1).unwrap();
        let align4 = NonZeroU64::new(4).unwrap();
        let names = ["Relaxed", "Release", "Acquire", "AcqRel", "SeqCst"];
        let variants: IndexVec<_, VariantDescriptor> = names
            .iter()
            .enumerate()
            .map(|(i, n)| VariantDescriptor {
                name: interns.intern_str(n),
                fields: IndexVec::new(),
                logical_discr: i as i128,
            })
            .collect();

        let mut u8_js = base_js(U8);
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        interns.types.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, align1),
            js: u8_js,
        });
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        let mut ptr_js = base_js(PTR_U32);
        ptr_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: PTR_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_js,
        });
        let mut ord_js = base_js(ORDERING);
        ord_js.shape = JsShape::Enum(WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
        interns.types.insert(TypeDescriptor {
            id: ORDERING,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, align1),
            js: ord_js,
        });
        let mut res_js = base_js(CXCHG_RES);
        res_js.is_indirect = true;
        res_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: CXCHG_RES,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U8]),
            layout: LayoutFacts::sized(8, align4),
            js: res_js,
        });
        interns
    }

    fn mk_item(hash: u64) -> crate::jir::semantic::ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    #[test]
    fn collapses_5x3_atomic_compare_exchange_weak_and_preserves_invalid_ordering_panics() {
        let mut interns = atomic_test_interns();
        let s_panic_rel = interns.intern_str("core$panicking$panic_release_failure_ordering");
        let s_panic_acqrel = interns.intern_str("core$panicking$panic_acqrel_failure_ordering");

        let succ_ords = [
            (0u128, "relaxed"),
            (1u128, "release"),
            (2u128, "acquire"),
            (3u128, "acqrel"),
            (4u128, "seqcst"),
        ];
        let fail_valid_ords = [(0u128, "relaxed"), (2u128, "acquire"), (4u128, "seqcst")];

        let mut b = FuncBuilder::new(
            mk_item(700),
            Signature {
                abi: AbiSignature {
                    parameters: 5,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![PTR_U32, U32, U32, ORDERING, ORDERING],
                result: CXCHG_RES,
            },
        );
        let dst = b.param(PTR_U32, O);
        let old = b.param(U32, O);
        let new_val = b.param(U32, O);
        let success = b.param(ORDERING, O);
        let failure = b.param(ORDERING, O);

        let bb_merge = b.block();
        let merge_res = b.block_param(bb_merge, CXCHG_RES, O);
        b.terminate(bb_merge, RTerm::Return(Some(merge_res)));

        let bb_unreach = b.block();
        b.terminate(bb_unreach, RTerm::Unreachable);

        let mut outer_cases = Vec::new();
        for &(s_discr, s_name) in &succ_ords {
            let bb_inner = b.block();
            outer_cases.push(SwitchCase::bare(s_discr, bb_inner));
            let d_fail = b.op(bb_inner, OpKind::Discriminant(failure), U8, O);

            let mut inner_cases = Vec::new();
            for &(f_discr, f_name) in &fail_valid_ords {
                let bb_arm = b.block();
                let intr_name = interns.intern_str(&format!("atomic_cxchgweak_{s_name}_{f_name}"));
                let res = b.op(
                    bb_arm,
                    OpKind::Intrinsic {
                        name: intr_name,
                        types: vec![U32],
                        args: vec![dst, old, new_val],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    CXCHG_RES,
                    O,
                );
                b.terminate(bb_arm, RTerm::Goto(BlockTarget::new(bb_merge, vec![res])));
                inner_cases.push(SwitchCase::bare(f_discr, bb_arm));
            }
            // Per-outer-arm duplicated invalid-ordering panic blocks (must deduplicate to 1 each,
            // while preserving BOTH invalid ordering checks!).
            let bb_p_rel = b.block();
            b.effect(
                bb_p_rel,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(701),
                        link_name: s_panic_rel,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(bb_p_rel, RTerm::Unreachable);
            inner_cases.push(SwitchCase::bare(1, bb_p_rel));

            let bb_p_acqrel = b.block();
            b.effect(
                bb_p_acqrel,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(702),
                        link_name: s_panic_acqrel,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(bb_p_acqrel, RTerm::Unreachable);
            inner_cases.push(SwitchCase::bare(3, bb_p_acqrel));

            b.terminate(
                bb_inner,
                RTerm::Switch {
                    scrut: d_fail,
                    scrut_ty: U8,
                    cases: inner_cases,
                    default: BlockTarget::bare(bb_unreach),
                },
            );
        }

        let d_succ = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(success), U8, O);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: d_succ,
                scrut_ty: U8,
                cases: outer_cases,
                default: BlockTarget::bare(bb_unreach),
            },
        );
        let mut func = b.finish();
        func.verify(&interns.types)
            .expect("initial 5x3 cxchg verifies");
        assert!(func.blocks.len() > 25);

        let mut witnesses = Vec::new();
        assert!(super::super::pre_inline_collapse_atomic_switches(
            &mut func,
            &interns.types,
            &interns,
            &mut witnesses,
        ));
        let _verified = func
            .clone()
            .into_verified::<PreAbi>(&interns.types)
            .expect("collapsed 5x3 cxchg verifies");
        crate::opt::witness::check_closed(&witnesses, &interns.types)
            .expect("all DCE witnesses pass verification");

        // All 15 atomic arms must collapse to ONE single `atomic_cxchgweak_relaxed_relaxed` op!
        let atomic_ops: Vec<&str> = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter_map(|op| match &op.kind {
                OpKind::Intrinsic { name, .. } => interns.str(*name),
                _ => None,
            })
            .collect();
        assert_eq!(atomic_ops, vec!["atomic_cxchgweak_relaxed_relaxed"]);

        // Only ONE Switch should survive (for `failure` invalid-ordering checks: Release=1, AcqRel=3).
        let switches: Vec<&[SwitchCase]> = func
            .blocks
            .iter()
            .filter_map(|blk| match &blk.term {
                RTerm::Switch { cases, .. } => Some(cases.as_slice()),
                _ => None,
            })
            .collect();
        assert_eq!(
            switches.len(),
            1,
            "outer 5-way success switch must vanish leaving only 1 failure switch"
        );
        let case_vals: BTreeSet<u128> = switches[0].iter().map(|c| c.value).collect();
        assert_eq!(
            case_vals,
            BTreeSet::from([1, 3]),
            "only invalid failure orderings (Release=1, AcqRel=3) remain as explicit switch cases"
        );

        // Both invalid-ordering panic calls MUST be preserved!
        let panic_calls: BTreeSet<&str> = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => interns.str(*link_name),
                _ => None,
            })
            .collect();
        assert_eq!(
            panic_calls,
            BTreeSet::from([
                "core$panicking$panic_release_failure_ordering",
                "core$panicking$panic_acqrel_failure_ordering",
            ])
        );
    }

    #[test]
    fn collapses_5_way_atomic_xadd_to_zero_switches_and_rebalances_atomic_load() {
        let mut interns = atomic_test_interns();
        let s_panic_load = interns.intern_str("core$panicking$panic_invalid_load_ordering");

        // 1. 5-way `atomic_xadd` (all 5 orderings valid) -> 0 switches, 1 `atomic_xadd_relaxed`.
        let mut b_xadd = FuncBuilder::new(
            mk_item(710),
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![PTR_U32, U32, ORDERING],
                result: U32,
            },
        );
        let dst = b_xadd.param(PTR_U32, O);
        let val = b_xadd.param(U32, O);
        let ord = b_xadd.param(ORDERING, O);
        let d = b_xadd.op(FuncBuilder::ENTRY, OpKind::Discriminant(ord), U8, O);
        let bb_unreach = b_xadd.block();
        b_xadd.terminate(bb_unreach, RTerm::Unreachable);
        let mut cases = Vec::new();
        for (discr, suffix) in [
            (0u128, "relaxed"),
            (1, "release"),
            (2, "acquire"),
            (3, "acqrel"),
            (4, "seqcst"),
        ] {
            let arm = b_xadd.block();
            let s = interns.intern_str(&format!("atomic_xadd_{suffix}"));
            let res = b_xadd.op(
                arm,
                OpKind::Intrinsic {
                    name: s,
                    types: vec![U32],
                    args: vec![dst, val],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                U32,
                O,
            );
            b_xadd.terminate(arm, RTerm::Return(Some(res)));
            cases.push(SwitchCase::bare(discr, arm));
        }
        b_xadd.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: d,
                scrut_ty: U8,
                cases,
                default: BlockTarget::bare(bb_unreach),
            },
        );
        let mut f_xadd = b_xadd.finish();
        let mut w_xadd = Vec::new();
        assert!(super::super::pre_inline_collapse_atomic_switches(
            &mut f_xadd,
            &interns.types,
            &interns,
            &mut w_xadd,
        ));
        let _v_xadd = f_xadd
            .clone()
            .into_verified::<PreAbi>(&interns.types)
            .expect("collapsed xadd verifies");
        crate::opt::witness::check_closed(&w_xadd, &interns.types).expect("xadd witnesses pass");
        assert!(
            !f_xadd
                .blocks
                .iter()
                .any(|blk| matches!(blk.term, RTerm::Switch { .. })),
            "all-valid 5-way atomic_xadd must collapse to zero switches"
        );

        // 2. `atomic_load` with 3 valid arms (`0, 2, 4`) + `default => panic` (covering `1, 3`)
        //    rebalances to 2 panic cases (`1, 3`) and `default => single atomic_load_relaxed`.
        let mut b_load = FuncBuilder::new(
            mk_item(711),
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![PTR_U32, ORDERING],
                result: U32,
            },
        );
        let src = b_load.param(PTR_U32, O);
        let load_ord = b_load.param(ORDERING, O);
        let ld = b_load.op(FuncBuilder::ENTRY, OpKind::Discriminant(load_ord), U8, O);
        let bb_panic = b_load.block();
        b_load.effect(
            bb_panic,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(712),
                    link_name: s_panic_load,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b_load.terminate(bb_panic, RTerm::Unreachable);
        let mut load_cases = Vec::new();
        for (discr, suffix) in [(0u128, "relaxed"), (2, "acquire"), (4, "seqcst")] {
            let arm = b_load.block();
            let s = interns.intern_str(&format!("atomic_load_{suffix}"));
            let res = b_load.op(
                arm,
                OpKind::Intrinsic {
                    name: s,
                    types: vec![U32],
                    args: vec![src],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                U32,
                O,
            );
            b_load.terminate(arm, RTerm::Return(Some(res)));
            load_cases.push(SwitchCase::bare(discr, arm));
        }
        b_load.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: ld,
                scrut_ty: U8,
                cases: load_cases,
                default: BlockTarget::bare(bb_panic),
            },
        );
        let mut f_load = b_load.finish();
        let mut w_load = Vec::new();
        assert!(super::super::pre_inline_collapse_atomic_switches(
            &mut f_load,
            &interns.types,
            &interns,
            &mut w_load,
        ));
        let _v_load = f_load
            .clone()
            .into_verified::<PreAbi>(&interns.types)
            .expect("collapsed atomic_load verifies");
        crate::opt::witness::check_closed(&w_load, &interns.types)
            .expect("atomic_load witnesses pass");
        let load_intrinsics: Vec<&str> = f_load
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter_map(|op| match &op.kind {
                OpKind::Intrinsic { name, .. } => interns.str(*name),
                _ => None,
            })
            .collect();
        assert_eq!(load_intrinsics, vec!["atomic_load_relaxed"]);
        match &f_load.blocks[FuncBuilder::ENTRY].term {
            RTerm::Switch { cases, .. } => {
                let vals: Vec<u128> = cases.iter().map(|c| c.value).collect();
                assert_eq!(vals, vec![1, 3]);
            }
            other => panic!("expected rebalanced 2-case invalid-ordering Switch, got {other:?}"),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests NullNiche nested-Switch eq normalization with preloaded, duplicated-field, and fail-closed controls"
    )]
    fn wave6_null_niche_nested_eq_switch_normalization_and_fail_closed() {
        use mires_object::jir::semantic::BinaryOp;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, JsShape, NominalAbi,
            PinnedBoundary, SpecializedEnumRepr, StructMeta, TypeDescriptor, VariantDescriptor,
            VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_node = interns.intern_str("VNode");
        let s_key = interns.intern_str("key");
        let s_effect = interns.intern_str("side_effect");

        let t_bool = TypeId(1);
        let t_u8 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_opt_nn = TypeId(4);
        let t_opt_tag = TypeId(5);
        let t_vnode = TypeId(6);

        let a4 = NonZeroU64::new(4).unwrap();
        let def = |h| DefinitionId {
            crate_id: 2,
            local_hash: h,
        };

        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, a4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        let mk_opt = |id: TypeId, h: u64| TypeDescriptor {
            id,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: def(h),
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_u32,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, a4),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        };
        interns.types.insert(mk_opt(t_opt_nn, 10));
        interns.types.set_specialized_enum_repr(
            t_opt_nn,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.types.insert(mk_opt(t_opt_tag, 11));
        interns.types.insert(TypeDescriptor {
            id: t_vnode,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: def(12),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_key),
                        ty: t_opt_nn,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, a4),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                ..JsFacts::plain(t_vnode)
            },
        });

        // 1. Positive: nested `Switch(Discr(a)) -> Switch(Discr(vnode.key))` with duplicated
        //    `Field(vnode, 0)` in BOTH `none_bb` and `some_bb` normalizes to
        //    `Switch(Discr(a) == Discr(b)) -> Switch(Discr(a))` and agrees in interpreter!
        {
            let mut b = FuncBuilder::new(
                mk_item(720),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_opt_nn, t_vnode],
                    result: t_bool,
                },
            );
            let e = FuncBuilder::ENTRY;
            let bb_none = b.block();
            let bb_some = b.block();
            let bb_both_some = b.block();
            let bb_true = b.block();
            let bb_false = b.block();
            let a = b.param(t_opt_nn, O);
            let node = b.param(t_vnode, O);
            let da = b.op(e, OpKind::Discriminant(a), t_u8, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: da,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, bb_none)],
                    default: BlockTarget::bare(bb_some),
                },
            );
            let b0 = b.op(
                bb_none,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                t_opt_nn,
                O,
            );
            let db0 = b.op(bb_none, OpKind::Discriminant(b0), t_u8, O);
            b.terminate(
                bb_none,
                RTerm::Switch {
                    scrut: db0,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, bb_true)],
                    default: BlockTarget::bare(bb_false),
                },
            );
            let b1 = b.op(
                bb_some,
                OpKind::Field {
                    base: node,
                    variant: None,
                    field: 0,
                },
                t_opt_nn,
                O,
            );
            let db1 = b.op(bb_some, OpKind::Discriminant(b1), t_u8, O);
            b.terminate(
                bb_some,
                RTerm::Switch {
                    scrut: db1,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, bb_false)],
                    default: BlockTarget::bare(bb_both_some),
                },
            );
            let va = b.op(
                bb_both_some,
                OpKind::Field {
                    base: a,
                    variant: Some(1),
                    field: 0,
                },
                t_u32,
                O,
            );
            let vb = b.op(
                bb_both_some,
                OpKind::Field {
                    base: b1,
                    variant: Some(1),
                    field: 0,
                },
                t_u32,
                O,
            );
            let eq = b.op(
                bb_both_some,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: va,
                    r: vb,
                    ty: t_u32,
                },
                t_bool,
                O,
            );
            b.terminate(bb_both_some, RTerm::Return(Some(eq)));
            let c_true = b.op(
                bb_true,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                O,
            );
            b.terminate(bb_true, RTerm::Return(Some(c_true)));
            let c_false = b.op(
                bb_false,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                O,
            );
            b.terminate(bb_false, RTerm::Return(Some(c_false)));

            let before = b.finish();
            before.verify(&interns.types).expect("pre verify nested eq");
            let mut after = before.clone();
            let mut cfg = super::super::CfgCache::new();
            let changed = FuncMut::track(&mut after, |fm| {
                collapse_identical_switches(fm, &interns.types, Some(&interns), &mut cfg)
            })
            .0
            .changed();
            assert!(changed, "nested NullNiche Option eq switch must normalize");
            after.verify(&interns.types).expect("post verify nested eq");
            assert!(
                after.blocks[e].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        ..
                    }
                )),
                "entry must now compare `Discr(a) == Discr(b)` directly"
            );

            // Verify exact semantic equivalence in interpreter across all 4 (None/Some) combinations.
            let mk_none = || mires_interp::Value::Aggregate {
                ty: t_opt_nn,
                variant: 0,
                fields: Vec::new(),
            };
            let mk_some = |n: u32| mires_interp::Value::Aggregate {
                ty: t_opt_nn,
                variant: 1,
                fields: vec![mires_interp::Value::from_int(
                    u128::from(n),
                    mires_interp::IntWidth::W32,
                    false,
                )],
            };
            let mk_node = |opt: mires_interp::Value| mires_interp::Value::Aggregate {
                ty: t_vnode,
                variant: 0,
                fields: vec![opt],
            };
            for (va_val, vb_val) in [
                (mk_none(), mk_none()),
                (mk_none(), mk_some(7)),
                (mk_some(7), mk_none()),
                (mk_some(7), mk_some(7)),
                (mk_some(7), mk_some(8)),
            ] {
                let v = crate::lower::ssa::check::compare_funcs(
                    &before,
                    &after,
                    &interns.types,
                    &interns,
                    &BTreeMap::new(),
                    &[(va_val, None), (mk_node(vb_val), None)],
                    200,
                );
                assert!(
                    matches!(v, crate::lower::ssa::check::Verdict::Agree),
                    "normalized nested eq switch diverged: {v:?}"
                );
            }
        }

        // 2. Negative (fail-closed): side-effecting call in `bb_some` OR non-NullNiche enum
        //    MUST refuse normalization!
        for (label, enum_ty, add_effect) in [
            ("non-NullNiche enum", t_opt_tag, false),
            ("side-effecting some arm", t_opt_nn, true),
        ] {
            let mut b = FuncBuilder::new(
                mk_item(721),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![enum_ty, enum_ty],
                    result: t_bool,
                },
            );
            let e = FuncBuilder::ENTRY;
            let bb_none = b.block();
            let bb_some = b.block();
            let bb_both = b.block();
            let bb_true = b.block();
            let bb_false = b.block();
            let a = b.param(enum_ty, O);
            let b_p = b.param(enum_ty, O);
            let da = b.op(e, OpKind::Discriminant(a), t_u8, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: da,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, bb_none)],
                    default: BlockTarget::bare(bb_some),
                },
            );
            let db0 = b.op(bb_none, OpKind::Discriminant(b_p), t_u8, O);
            b.terminate(
                bb_none,
                RTerm::Switch {
                    scrut: db0,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, bb_true)],
                    default: BlockTarget::bare(bb_false),
                },
            );
            if add_effect {
                b.effect(
                    bb_some,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(722),
                            link_name: s_effect,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
            let db1 = b.op(bb_some, OpKind::Discriminant(b_p), t_u8, O);
            b.terminate(
                bb_some,
                RTerm::Switch {
                    scrut: db1,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, bb_false)],
                    default: BlockTarget::bare(bb_both),
                },
            );
            let c_true = b.op(
                bb_true,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                O,
            );
            b.terminate(bb_true, RTerm::Return(Some(c_true)));
            let c_false = b.op(
                bb_false,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                O,
            );
            b.terminate(bb_false, RTerm::Return(Some(c_false)));
            let c_both = b.op(
                bb_both,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                O,
            );
            b.terminate(bb_both, RTerm::Return(Some(c_both)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify neg nested");
            let mut cfg = super::super::CfgCache::new();
            let changed = FuncMut::track(&mut func, |fm| {
                collapse_identical_switches(fm, &interns.types, Some(&interns), &mut cfg)
            })
            .0
            .changed();
            assert!(
                !changed,
                "SOUNDNESS: {label} must refuse NullNiche nested-Switch normalization"
            );
        }
    }
}
