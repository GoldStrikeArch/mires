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
    BlockTarget, Carrier, CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, SwitchCase,
    ThrowingOpMut, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DirectItemRef, DropGlue, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, EnumRepr, TypeKind};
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
pub(super) fn canonicalize_atomic_intrinsics(func: &mut Func, interns: &Interns) -> bool {
    let mut observed: BTreeMap<&str, StrId> = BTreeMap::new();
    let mut needs_rewrite = false;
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

    for block in &mut func.blocks {
        for mut op in block.all_ops_mut() {
            if let Some(ThrowingOpMut::Intrinsic { name, .. }) = op.as_throwing_mut() {
                if let Some(base) = interns.str(*name).and_then(atomic_intrinsic_base) {
                    if let Some(&canon) = canonical_id.get(base) {
                        if *name != canon {
                            *name = canon;
                            needs_rewrite = true;
                        }
                    }
                }
            }
        }
    }
    needs_rewrite
}

/// Runs identical switch-arm deduplication, empty-forwarder bypass, redundant-case pruning, and
/// exhaustive majority-enum switch rebalancing on `func`.
pub(super) fn collapse_identical_switches(
    func: &mut Func,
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
    func: &mut Func,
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
            // Only bypass empty forwarders on multi-arm switches (`cases.len() >= 2`) or 2-arm
            // atomic switches; general 1-case branch folding belongs to `cfg_simplify`.
            let eligible = cases.len() >= 2
                || (cases.len() == 1
                    && (block_has_atomic_intrinsic(func, cases[0].target.block, interns)
                        || block_has_atomic_intrinsic(func, default.block, interns)
                        || resolve(func, &cases[0].target)
                            .is_some_and(|t| block_has_atomic_intrinsic(func, t.block, interns))
                        || resolve(func, default)
                            .is_some_and(|t| block_has_atomic_intrinsic(func, t.block, interns))));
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
            if let RTerm::Switch { cases, default, .. } = &mut func.blocks[bid].term {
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
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive OpKind/RTerm alpha-normalization for identical-arm switch collapse"
    )]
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
        let norm_v = |local_map: &[(ValueId, u16)], v: ValueId| -> NormVal {
            for &(lv, idx) in local_map {
                if lv == v {
                    return NormVal::Local(idx);
                }
            }
            NormVal::Ext(v)
        };
        let norm_root = |local_map: &[(ValueId, u16)], root: Root| -> NormRoot {
            match root {
                Root::Value(v) => NormRoot::Value(norm_v(local_map, v)),
                Root::Cell(c) => NormRoot::Cell(c),
            }
        };
        let norm_path = |local_map: &[(ValueId, u16)], path: &[Proj]| -> Vec<NormProj> {
            path.iter()
                .map(|p| match *p {
                    Proj::Deref => NormProj::Deref,
                    Proj::Field { field, ty } => NormProj::Field { field, ty },
                    Proj::Downcast { variant } => NormProj::Downcast { variant },
                    Proj::Index(v) => NormProj::Index(norm_v(local_map, v)),
                    Proj::ConstantIndex {
                        offset,
                        min_length,
                        from_end,
                    } => NormProj::ConstantIndex {
                        offset,
                        min_length,
                        from_end,
                    },
                    Proj::Subslice { from, to, from_end } => {
                        NormProj::Subslice { from, to, from_end }
                    }
                })
                .collect()
        };

        let mut ops = Vec::with_capacity(block.plain_ops.len());
        for op in &block.plain_ops {
            let kind = match &op.kind {
                OpKind::Const(c) => NormOpKind::Const(c.clone()),
                OpKind::Copy(v) => NormOpKind::Copy(norm_v(&local_map, *v)),
                OpKind::Move(v) => NormOpKind::Move(norm_v(&local_map, *v)),
                OpKind::Binary { op, l, r, ty } => NormOpKind::Binary {
                    op: *op,
                    l: norm_v(&local_map, *l),
                    r: norm_v(&local_map, *r),
                    ty: *ty,
                },
                OpKind::Unary { op, v, ty } => NormOpKind::Unary {
                    op: *op,
                    v: norm_v(&local_map, *v),
                    ty: *ty,
                },
                OpKind::Cast { kind, v, from, to } => NormOpKind::Cast {
                    kind: *kind,
                    v: norm_v(&local_map, *v),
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
                    fields: fields.iter().map(|&v| norm_v(&local_map, v)).collect(),
                },
                OpKind::Repeat { v, count } => NormOpKind::Repeat {
                    v: norm_v(&local_map, *v),
                    len: *count,
                },
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => NormOpKind::Field {
                    base: norm_v(&local_map, *base),
                    variant: *variant,
                    field: *field,
                },
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                } => NormOpKind::SetField {
                    base: norm_v(&local_map, *base),
                    variant: *variant,
                    field: *field,
                    v: norm_v(&local_map, *v),
                },
                OpKind::Discriminant(v) => NormOpKind::Discriminant(norm_v(&local_map, *v)),
                OpKind::SetDiscriminant { base, variant } => NormOpKind::SetDiscriminant {
                    base: norm_v(&local_map, *base),
                    variant: *variant,
                },
                OpKind::CellLoad(c) => NormOpKind::CellLoad(*c),
                OpKind::CellStore { cell, v } => NormOpKind::CellStore {
                    cell: *cell,
                    v: norm_v(&local_map, *v),
                },
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => NormOpKind::BorrowView {
                    root: norm_root(&local_map, *root),
                    path: norm_path(&local_map, path),
                    mutable: *mutable,
                },
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => NormOpKind::RawView {
                    root: norm_root(&local_map, *root),
                    path: norm_path(&local_map, path),
                    mutable: *mutable,
                },
                OpKind::SliceView { ptr, len } => NormOpKind::SliceView {
                    ptr: norm_v(&local_map, *ptr),
                    len: norm_v(&local_map, *len),
                },
                OpKind::Deref(v) => NormOpKind::Deref(norm_v(&local_map, *v)),
                OpKind::StoreThrough { ptr, v } => NormOpKind::StoreThrough {
                    ptr: norm_v(&local_map, *ptr),
                    v: norm_v(&local_map, *v),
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
                        RCallee::Direct { item, link_name } => {
                            NormCallee::Direct { item, link_name }
                        }
                        RCallee::Indirect {
                            function,
                            signature,
                        } => NormCallee::Indirect {
                            function: norm_v(&local_map, function),
                            signature,
                        },
                        RCallee::Virtual { receiver, slot } => {
                            NormCallee::Virtual { receiver, slot }
                        }
                        RCallee::Foreign { definition, symbol } => {
                            NormCallee::Foreign { definition, symbol }
                        }
                        RCallee::Runtime { member, sysroot } => {
                            NormCallee::Runtime { member, sysroot }
                        }
                        RCallee::Nop => NormCallee::Nop,
                    };
                    NormOpKind::Call {
                        callee: n_callee,
                        args: args.iter().map(|&v| norm_v(&local_map, v)).collect(),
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
                        args: args.iter().map(|&v| norm_v(&local_map, v)).collect(),
                        fallback: *fallback,
                        track_caller: *track_caller,
                    }
                }
                OpKind::Drop { root, path, glue } => NormOpKind::Drop {
                    root: norm_root(&local_map, *root),
                    path: norm_path(&local_map, path),
                    glue: *glue,
                },
                OpKind::VtableEq { fat, vtable } => NormOpKind::VtableEq {
                    fat: norm_v(&local_map, *fat),
                    vtable: *vtable,
                },
                OpKind::CellAlloc(_)
                | OpKind::Assert { .. }
                | OpKind::Host { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_) => return None,
            };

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

        let norm_target = |t: &BlockTarget| NormTarget {
            block: t.block,
            args: t.args.iter().map(|&v| norm_v(&local_map, v)).collect(),
        };
        let (term_tag, primary, term) = match &block.term {
            RTerm::Return(v) => {
                let nv = v.map(|id| norm_v(&local_map, id));
                (0, u32::from(nv.is_some()), NormTerm::Return(nv))
            }
            RTerm::Goto(t) => {
                if t.block == bid {
                    return None;
                }
                (1, t.block.0, NormTerm::Goto(norm_target(t)))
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
                (
                    2,
                    default.block.0,
                    NormTerm::Switch {
                        scrut: norm_v(&local_map, *scrut),
                        scrut_ty: *scrut_ty,
                        cases: norm_cases,
                        default: norm_target(default),
                    },
                )
            }
            RTerm::Unreachable => (3, 0, NormTerm::Unreachable),
            RTerm::Invoke { .. } | RTerm::Throw(_) => return None,
        };

        let bucket = BlockBucket {
            op_count: ops.len() as u8,
            term_tag,
            primary,
        };
        Some((bucket, Self { ops, term }))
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
    func: &mut Func,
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
    let pending_exc = if invoke_unwinds.is_empty() {
        vec![false; func.blocks.len()]
    } else {
        let mut pending = vec![true; func.blocks.len()];
        pending[0] = false;
        loop {
            let mut progressed = false;
            for &id in &rpo {
                let block = &func.blocks[id];
                block.term.for_each_succ(|target| {
                    let caught = matches!(&block.term, RTerm::Invoke { unwind, .. }
                        if unwind.block == target);
                    let incoming = pending[id.0 as usize] || caught;
                    let state = &mut pending[target.0 as usize];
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
        let entries = buckets
            .entry((bucket, pending_exc[bid.0 as usize]))
            .or_default();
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
        if let RTerm::Switch { cases, default, .. } = &mut func.blocks[bid].term {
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
pub(super) fn prune_redundant_switch_cases(func: &mut Func) -> bool {
    let mut changed = false;
    for block in &mut func.blocks {
        let collapse_to = match &mut block.term {
            RTerm::Switch { cases, default, .. } => {
                let before = cases.len();
                cases.retain(|c| c.target != *default);
                if cases.len() != before {
                    changed = true;
                }
                cases.is_empty().then(|| default.clone())
            }
            _ => None,
        };
        if let Some(target) = collapse_to {
            block.term = RTerm::Goto(target);
            changed = true;
        }
    }
    changed
}

/// Rebalances exhaustive enum `Switch`es whose `default` covers fewer inhabited variants than a
/// repeated explicit `case` target (e.g. `cases: [0 => op, 2 => op, 4 => op], default => panic`
/// becomes `cases: [1 => panic, 3 => panic], default => op`).
fn rebalance_majority_enum_switches(func: &mut Func, table: &TypeTable) -> bool {
    let mut discr_base: Vec<Option<ValueId>> = vec![None; func.values.len()];
    let mut copy_src: Vec<Option<ValueId>> = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Discriminant(base) => discr_base[res.0 as usize] = Some(*base),
                OpKind::Copy(src) | OpKind::Move(src) => copy_src[res.0 as usize] = Some(*src),
                _ => {}
            }
        }
    }
    let resolve_discr_base = |mut v: ValueId| -> Option<ValueId> {
        for _ in 0..8 {
            if let Some(base) = discr_base[v.0 as usize] {
                return Some(base);
            }
            if let Some(src) = copy_src[v.0 as usize] {
                v = src;
            } else {
                break;
            }
        }
        None
    };

    let mut changed = false;
    for bid in 0..func.blocks.len() {
        let block_id = RBlockId(bid as u32);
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
            if matches!(repr, EnumRepr::State) {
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
            if let RTerm::Switch { cases, default, .. } = &mut func.blocks[block_id].term {
                *cases = new_cases;
                *default = new_default;
                changed = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use mires_object::jir::types::{
        AdtMeta, EnumTagLayout, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, VariantDescriptor, WireEnumRepr,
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
        JsFacts {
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
        }
    }

    fn atomic_test_interns() -> Interns {
        let mut interns = Interns::default();
        let align1 = NonZeroU64::new(1).unwrap();
        let align4 = NonZeroU64::new(4).unwrap();
        let names = ["Relaxed", "Release", "Acquire", "AcqRel", "SeqCst"];
        let variants: Vec<VariantDescriptor> = names
            .iter()
            .enumerate()
            .map(|(i, n)| VariantDescriptor {
                name: interns.intern_str(n),
                fields: Vec::new(),
                logical_discr: i as i128,
            })
            .collect();

        let mut u8_js = base_js(U8);
        u8_js.int = Some(IntFacts {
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
        u32_js.int = Some(IntFacts {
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
        ptr_js.pointer_form = Some(PointerForm::Slot);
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
        ord_js.enum_repr = Some(WireEnumRepr::Number {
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
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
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
        let verified = func
            .clone()
            .into_verified::<PreAbi>(&interns.types)
            .expect("collapsed 5x3 cxchg verifies");
        crate::opt::witness::check_all(&witnesses, &verified, &interns.types)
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
        let v_xadd = f_xadd
            .clone()
            .into_verified::<PreAbi>(&interns.types)
            .expect("collapsed xadd verifies");
        crate::opt::witness::check_all(&w_xadd, &v_xadd, &interns.types)
            .expect("xadd witnesses pass");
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
        let v_load = f_load
            .clone()
            .into_verified::<PreAbi>(&interns.types)
            .expect("collapsed atomic_load verifies");
        crate::opt::witness::check_all(&w_load, &v_load, &interns.types)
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
}
