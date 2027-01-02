//! Analytical JIR-R cost model for Phase O inlining and Phase B2 physical ABI screening.
//!
//! Computes O(|blocks| + |ops|) compact minified-JS byte estimates, live symbol reference sets,
//! fast zero-String-allocation allocation counts, and direct/loop call sets directly over JIR-R
//! [`Func`]s without running CFG structurization or JS AST lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::alloc_sites;
use crate::analysis::byte_views::intrinsic_never_uses_fallback;
use crate::item::JsName;
use crate::jir::interns::StrId;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, TypeId, UnaryOp,
};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldIdx, FieldKey, IntRepr, IntWidth, NominalAbi,
    PinnedBoundary, PointerForm, SpecializedEnumRepr, TypeKind, TypeTable, VariantIdx,
    WireEnumRepr,
};
use crate::jir::Interns;
use crate::lower::fuse::{op_purity, Purity};
use crate::opts::Opts;

/// Compact analytical lowering estimate for Phase B2 ABI screening (`LocalAbiScreener`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct AbiIrEstimate {
    pub(crate) bytes: u64,
    pub(crate) alloc: (u64, u64, u64),
    pub(crate) direct_calls: BTreeSet<JsName>,
    pub(crate) loop_calls: BTreeSet<JsName>,
}

/// Fast O(|blocks| + |ops|) analytical minified-JS byte & live-reference estimate directly over
/// a JIR-R [`Func`].
pub(crate) fn estimate_inline_cost(
    func: &Func,
    interns: &Interns,
    renames: &BTreeMap<String, String>,
    opts: &Opts,
) -> (u64, BTreeSet<JsName>) {
    if func.blocks.is_empty() {
        return (15, BTreeSet::new());
    }
    let reach = ConstReachability::analyze(func, &interns.types);
    let escape = LocalEscapeSummary::analyze(func, &interns.types, &reach.reachable);
    let uses = ValueUseSummary::analyze(func, &interns.types, &reach, Some(&escape.eliminated));
    let cx = EstimateCx {
        func,
        interns,
        renames,
        opts,
        reach: &reach,
        uses: &uses,
        eliminated: Some(&escape.eliminated),
    };
    let mut refs = BTreeSet::new();
    let bytes = cx.estimate(&mut Some(&mut refs), &mut None);
    (bytes, refs)
}

/// Estimates compact JS bytes, allocation counts `(total, in_loop, weighted_term)`, and
/// direct/loop call sets directly over a verified JIR-R [`Func`] (`PreAbi` or `AbiRewritten`).
pub(crate) fn estimate_abi_cost(
    func: &Func,
    interns: &Interns,
    opts: &Opts,
    weight_alloc: u64,
) -> AbiIrEstimate {
    if func.blocks.is_empty() {
        return AbiIrEstimate::default();
    }
    let reach = ConstReachability::analyze(func, &interns.types);
    let escape = LocalEscapeSummary::analyze(func, &interns.types, &reach.reachable);
    let uses = ValueUseSummary::analyze(func, &interns.types, &reach, Some(&escape.eliminated));
    let empty_renames = BTreeMap::new();
    let cx = EstimateCx {
        func,
        interns,
        renames: &empty_renames,
        opts,
        reach: &reach,
        uses: &uses,
        eliminated: Some(&escape.eliminated),
    };
    let mut call_sites: Vec<(RBlockId, StrId)> = Vec::new();
    let bytes = cx.estimate(&mut None, &mut Some(&mut call_sites));

    let (mut total, mut in_loop, mut weighted) =
        alloc_sites::count_fast(func, &interns.types, weight_alloc);
    let mut direct_calls = BTreeSet::new();
    let mut loop_calls = BTreeSet::new();

    let need_depths =
        !call_sites.is_empty() || (!escape.eliminated_sites.is_empty() && in_loop > 0);
    if need_depths {
        let depths = alloc_sites::loop_depths_of(func);
        for &block_id in &escape.eliminated_sites {
            let depth = depths.get(block_id).copied().unwrap_or(0);
            total = total.saturating_sub(1);
            if depth > 0 {
                in_loop = in_loop.saturating_sub(1);
            }
            weighted = weighted.saturating_sub(
                weight_alloc.saturating_mul(alloc_sites::weighted_alloc_units(depth)),
            );
        }
        for (block_id, str_id) in call_sites {
            let Some(name_str) = interns.str(str_id) else {
                continue;
            };
            let in_cycle = depths.get(block_id).copied().unwrap_or(0) > 0;
            if !direct_calls.contains(name_str) {
                direct_calls.insert(JsName::new(name_str.to_owned()));
            }
            if in_cycle && !loop_calls.contains(name_str) {
                loop_calls.insert(JsName::new(name_str.to_owned()));
            }
        }
    } else if !escape.eliminated_sites.is_empty() {
        // `in_loop == 0` guarantees every eliminated reachable site sits at loop depth 0.
        let eliminated = escape.eliminated_sites.len() as u64;
        total = total.saturating_sub(eliminated);
        weighted = weighted.saturating_sub(weight_alloc.saturating_mul(eliminated));
    }

    AbiIrEstimate {
        bytes,
        alloc: (total, in_loop, weighted),
        direct_calls,
        loop_calls,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConstVal {
    Unvisited,
    Known(u128),
    Overdefined,
}

impl ConstVal {
    fn meet(self, incoming: Self) -> Self {
        match (self, incoming) {
            (Self::Unvisited, other) | (other, Self::Unvisited) => other,
            (Self::Known(a), Self::Known(b)) if a == b => Self::Known(a),
            _ => Self::Overdefined,
        }
    }

    fn known(self) -> Option<u128> {
        match self {
            Self::Known(v) => Some(v),
            Self::Unvisited | Self::Overdefined => None,
        }
    }
}

/// Fast O(|blocks| + |ops|) forward constant-branch reachability, satisfied-assert summary, and
/// reachable-predecessor counts (mirroring `dce`/const-prop folding of monomorphized `const N`,
/// `size_of::<T>()`, and `align_of::<T>()` guards).
struct ConstReachability {
    reachable: Vec<bool>,
    consts: Vec<ConstVal>,
    pred_count: Vec<u32>,
    single_pred: Vec<Option<RBlockId>>,
}

impl ConstReachability {
    fn analyze(func: &Func, table: &TypeTable) -> Self {
        let nb = func.blocks.len();
        let nv = func.values.len();
        let mut reachable = vec![false; nb];
        let mut consts = vec![ConstVal::Unvisited; nv];
        let mut pred_count = vec![0u32; nb];
        let mut single_pred = vec![None; nb];
        if nb == 0 {
            return Self {
                reachable,
                consts,
                pred_count,
                single_pred,
            };
        }

        // Entry parameters are runtime-varying inputs.
        for &p in &func.blocks[RBlockId(0)].params {
            if let Some(slot) = consts.get_mut(p.0 as usize) {
                *slot = ConstVal::Overdefined;
            }
        }

        let mut work = Vec::with_capacity(nb.min(64));
        let mut in_work = vec![false; nb];
        let mut visits = vec![0u8; nb];
        reachable[0] = true;
        in_work[0] = true;
        work.push(RBlockId(0));

        let push_edge = |target_block: RBlockId,
                         args: &[ValueId],
                         consts: &mut [ConstVal],
                         reachable: &mut [bool],
                         in_work: &mut [bool],
                         visits: &[u8],
                         work: &mut Vec<RBlockId>| {
            let tidx = target_block.0 as usize;
            if tidx >= nb {
                return;
            }
            let mut param_changed = false;
            if let Some(tb) = func.blocks.get(target_block) {
                for (&param, &arg) in tb.params.iter().zip(args.iter()) {
                    let incoming = consts
                        .get(arg.0 as usize)
                        .copied()
                        .unwrap_or(ConstVal::Overdefined);
                    let incoming = if incoming == ConstVal::Unvisited {
                        ConstVal::Overdefined
                    } else {
                        incoming
                    };
                    if let Some(slot) = consts.get_mut(param.0 as usize) {
                        let merged = slot.meet(incoming);
                        if merged != *slot {
                            *slot = merged;
                            param_changed = true;
                        }
                    }
                }
            }
            if !reachable[tidx] || (param_changed && visits[tidx] < 3) {
                reachable[tidx] = true;
                if !in_work[tidx] {
                    in_work[tidx] = true;
                    work.push(target_block);
                }
            }
        };

        while let Some(block_id) = work.pop() {
            let bidx = block_id.0 as usize;
            in_work[bidx] = false;
            visits[bidx] = visits[bidx].saturating_add(1);
            let block = &func.blocks[block_id];
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                let ridx = res.0 as usize;
                if ridx >= nv {
                    continue;
                }
                let next = eval_const_op(&op.kind, res, func, table, &consts);
                let merged = consts[ridx].meet(next);
                consts[ridx] = merged;
            }
            match &block.term {
                RTerm::Goto(target) => {
                    push_edge(
                        target.block,
                        &target.args,
                        &mut consts,
                        &mut reachable,
                        &mut in_work,
                        &visits,
                        &mut work,
                    );
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if let Some(val) = consts
                        .get(scrut.0 as usize)
                        .copied()
                        .and_then(ConstVal::known)
                    {
                        let taken = cases
                            .iter()
                            .find(|c| c.value == val)
                            .map_or(default, |c| &c.target);
                        push_edge(
                            taken.block,
                            &taken.args,
                            &mut consts,
                            &mut reachable,
                            &mut in_work,
                            &visits,
                            &mut work,
                        );
                    } else {
                        for c in cases {
                            push_edge(
                                c.target.block,
                                &c.target.args,
                                &mut consts,
                                &mut reachable,
                                &mut in_work,
                                &visits,
                                &mut work,
                            );
                        }
                        push_edge(
                            default.block,
                            &default.args,
                            &mut consts,
                            &mut reachable,
                            &mut in_work,
                            &visits,
                            &mut work,
                        );
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    push_edge(
                        normal.block,
                        &normal.args,
                        &mut consts,
                        &mut reachable,
                        &mut in_work,
                        &visits,
                        &mut work,
                    );
                    push_edge(
                        unwind.block,
                        &unwind.args,
                        &mut consts,
                        &mut reachable,
                        &mut in_work,
                        &visits,
                        &mut work,
                    );
                }
                RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
            }
        }

        // Compute reachable predecessor counts over the folded CFG.
        let mut record_edge = |from: RBlockId, to: RBlockId| {
            let tidx = to.0 as usize;
            if tidx < nb && reachable[tidx] {
                pred_count[tidx] = pred_count[tidx].saturating_add(1);
                if pred_count[tidx] == 1 {
                    single_pred[tidx] = Some(from);
                } else {
                    single_pred[tidx] = None;
                }
            }
        };
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable[block_id.0 as usize] {
                continue;
            }
            match &block.term {
                RTerm::Goto(target) => record_edge(block_id, target.block),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if let Some(val) = consts
                        .get(scrut.0 as usize)
                        .copied()
                        .and_then(ConstVal::known)
                    {
                        let taken = cases
                            .iter()
                            .find(|c| c.value == val)
                            .map_or(default, |c| &c.target);
                        record_edge(block_id, taken.block);
                    } else {
                        for c in cases {
                            record_edge(block_id, c.target.block);
                        }
                        record_edge(block_id, default.block);
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    record_edge(block_id, normal.block);
                    record_edge(block_id, unwind.block);
                }
                RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
            }
        }

        Self {
            reachable,
            consts,
            pred_count,
            single_pred,
        }
    }

    #[inline]
    fn is_reachable(&self, block: RBlockId) -> bool {
        self.reachable
            .get(block.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn known(&self, v: ValueId) -> Option<u128> {
        self.consts
            .get(v.0 as usize)
            .copied()
            .and_then(ConstVal::known)
    }

    #[inline]
    fn is_satisfied_assert(&self, op: &Op) -> bool {
        matches!(
            &op.kind,
            OpKind::Assert { cond, expected, .. }
                if self.known(*cond).is_some_and(|val| (val != 0) == *expected)
        )
    }

    /// True iff `def_block` reaches `use_block` through a linear chain of single-predecessor
    /// non-branching `Goto`s (which the structurizer merges into a single JS basic block).
    #[inline]
    fn in_same_linear_chain(&self, def_block: RBlockId, use_block: RBlockId) -> bool {
        if def_block == use_block {
            return true;
        }
        let mut cur = use_block;
        for _ in 0..16 {
            let Some(pred) = self.single_pred.get(cur.0 as usize).copied().flatten() else {
                return false;
            };
            if pred == def_block {
                return true;
            }
            if pred == cur {
                return false;
            }
            cur = pred;
        }
        false
    }
}

fn int_width_and_signed(table: &TypeTable, ty: TypeId) -> Option<(u32, bool)> {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Bool) => Some((1, false)),
        Some(TypeKind::Char) => Some((32, false)),
        Some(TypeKind::Integer { signed, width }) => {
            let bits = match width {
                IntWidth::W8 => 8,
                IntWidth::W16 => 16,
                IntWidth::W32 => 32,
                IntWidth::W64 => 64,
                IntWidth::W128 => 128,
            };
            Some((bits, *signed))
        }
        _ => None,
    }
}

#[inline]
fn mask_bits(val: u128, bits: u32) -> u128 {
    if bits >= 128 {
        val
    } else {
        val & ((1u128 << bits) - 1)
    }
}

#[inline]
fn sign_extend(val: u128, bits: u32) -> i128 {
    let shift = 128u32.saturating_sub(bits);
    ((val << shift) as i128) >> shift
}

fn eval_const_op(
    kind: &OpKind,
    res: ValueId,
    func: &Func,
    table: &TypeTable,
    consts: &[ConstVal],
) -> ConstVal {
    let get = |v: ValueId| consts.get(v.0 as usize).copied().and_then(ConstVal::known);
    match kind {
        OpKind::Const(ConstTree::Scalar { bits, .. }) => {
            let val = func
                .values
                .get(res)
                .and_then(|d| int_width_and_signed(table, d.ty))
                .map_or(*bits, |(w, _)| mask_bits(*bits, w));
            ConstVal::Known(val)
        }
        OpKind::Move(src) | OpKind::Copy(src) => {
            get(*src).map_or(ConstVal::Overdefined, ConstVal::Known)
        }
        OpKind::Cast {
            kind: CastKind::Subtype | CastKind::IntToInt,
            v,
            from,
            to,
        } => {
            let Some(raw) = get(*v) else {
                return ConstVal::Overdefined;
            };
            let Some((from_w, from_signed)) = int_width_and_signed(table, *from) else {
                return ConstVal::Overdefined;
            };
            let Some((to_w, _)) = int_width_and_signed(table, *to) else {
                return ConstVal::Overdefined;
            };
            let extended = if from_signed {
                sign_extend(mask_bits(raw, from_w), from_w) as u128
            } else {
                mask_bits(raw, from_w)
            };
            ConstVal::Known(mask_bits(extended, to_w))
        }
        OpKind::Unary { op, v, ty } => {
            let Some(raw) = get(*v) else {
                return ConstVal::Overdefined;
            };
            let Some((w, _)) = int_width_and_signed(table, *ty) else {
                return ConstVal::Overdefined;
            };
            let val = mask_bits(raw, w);
            match op {
                UnaryOp::Not => ConstVal::Known(mask_bits(!val, w)),
                UnaryOp::Neg => ConstVal::Known(mask_bits(val.wrapping_neg(), w)),
                UnaryOp::PtrMetadata => ConstVal::Overdefined,
            }
        }
        OpKind::Binary { op, l, r, ty } => {
            let (Some(lv), Some(rv)) = (get(*l), get(*r)) else {
                return ConstVal::Overdefined;
            };
            let Some((w, signed)) = int_width_and_signed(table, *ty) else {
                return ConstVal::Overdefined;
            };
            let lu = mask_bits(lv, w);
            let ru = mask_bits(rv, w);
            let out = match op {
                BinaryOp::Eq => u128::from(lu == ru),
                BinaryOp::Ne => u128::from(lu != ru),
                BinaryOp::Lt => u128::from(if signed {
                    sign_extend(lu, w) < sign_extend(ru, w)
                } else {
                    lu < ru
                }),
                BinaryOp::Le => u128::from(if signed {
                    sign_extend(lu, w) <= sign_extend(ru, w)
                } else {
                    lu <= ru
                }),
                BinaryOp::Gt => u128::from(if signed {
                    sign_extend(lu, w) > sign_extend(ru, w)
                } else {
                    lu > ru
                }),
                BinaryOp::Ge => u128::from(if signed {
                    sign_extend(lu, w) >= sign_extend(ru, w)
                } else {
                    lu >= ru
                }),
                BinaryOp::Add | BinaryOp::AddUnchecked => mask_bits(lu.wrapping_add(ru), w),
                BinaryOp::Sub | BinaryOp::SubUnchecked => mask_bits(lu.wrapping_sub(ru), w),
                BinaryOp::Mul | BinaryOp::MulUnchecked => mask_bits(lu.wrapping_mul(ru), w),
                BinaryOp::BitAnd => mask_bits(lu & ru, w),
                BinaryOp::BitOr => mask_bits(lu | ru, w),
                BinaryOp::BitXor => mask_bits(lu ^ ru, w),
                BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                    mask_bits(lu.wrapping_shl((ru as u32) & (w - 1)), w)
                }
                BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                    let sh = (ru as u32) & (w - 1);
                    if signed {
                        mask_bits((sign_extend(lu, w).wrapping_shr(sh)) as u128, w)
                    } else {
                        mask_bits(lu.wrapping_shr(sh), w)
                    }
                }
                BinaryOp::Div => {
                    if ru == 0 {
                        return ConstVal::Overdefined;
                    }
                    if signed {
                        let ls = sign_extend(lu, w);
                        let rs = sign_extend(ru, w);
                        if rs == -1 && ls == (i128::MIN >> (128 - w)) {
                            return ConstVal::Overdefined;
                        }
                        mask_bits((ls / rs) as u128, w)
                    } else {
                        mask_bits(lu / ru, w)
                    }
                }
                BinaryOp::Rem => {
                    if ru == 0 {
                        return ConstVal::Overdefined;
                    }
                    if signed {
                        let ls = sign_extend(lu, w);
                        let rs = sign_extend(ru, w);
                        if rs == -1 && ls == (i128::MIN >> (128 - w)) {
                            return ConstVal::Overdefined;
                        }
                        mask_bits((ls % rs) as u128, w)
                    } else {
                        mask_bits(lu % ru, w)
                    }
                }
                BinaryOp::Offset
                | BinaryOp::Cmp
                | BinaryOp::AddWithOverflow
                | BinaryOp::SubWithOverflow
                | BinaryOp::MulWithOverflow => return ConstVal::Overdefined,
            };
            ConstVal::Known(out)
        }
        _ => ConstVal::Overdefined,
    }
}

/// Dense O(|values| + |ops|) use-count and same-block/linear-chain fusion summary over reachable
/// blocks.
struct ValueUseSummary {
    use_count: Vec<u16>,
    cross_block_use: Vec<bool>,
    single_use_index: Vec<u32>,
}

impl ValueUseSummary {
    fn analyze(
        func: &Func,
        table: &TypeTable,
        reach: &ConstReachability,
        eliminated: Option<&[bool]>,
    ) -> Self {
        let n = func.values.len();
        let mut def_block = vec![u32::MAX; n];
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reach.is_reachable(block_id) {
                continue;
            }
            for &param in &block.params {
                if let Some(slot) = def_block.get_mut(param.0 as usize) {
                    *slot = block_id.0;
                }
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = def_block.get_mut(res.0 as usize) {
                        *slot = block_id.0;
                    }
                }
            }
        }

        let mut use_count = vec![0u16; n];
        let mut cross_block_use = vec![false; n];
        let mut single_use_index = vec![u32::MAX; n];

        let mut record_use = |v: ValueId, block_id: RBlockId, use_idx: u32| {
            let idx = v.0 as usize;
            if idx >= n {
                return;
            }
            use_count[idx] = use_count[idx].saturating_add(1);
            let dblk = def_block[idx];
            if dblk != block_id.0
                && (dblk == u32::MAX || !reach.in_same_linear_chain(RBlockId(dblk), block_id))
            {
                cross_block_use[idx] = true;
            }
            if use_count[idx] == 1 {
                single_use_index[idx] = use_idx;
            }
        };

        let is_elim = |v: ValueId| -> bool {
            eliminated
                .and_then(|bits| bits.get(v.0 as usize).copied())
                .unwrap_or(false)
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reach.is_reachable(block_id) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                if reach.is_satisfied_assert(op) {
                    continue;
                }
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = op.result {
                    if is_elim(res) {
                        continue;
                    }
                    let call_like = matches!(
                        op.kind,
                        OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                    );
                    if !call_like && func.values.get(res).is_some_and(|d| table.is_zst(d.ty)) {
                        continue;
                    }
                    // Pure ops folded to a scalar constant by `const_prop` do not consume their
                    // operands at runtime (letting dead `const N` / `size_of::<T>()` guard inputs
                    // drop to `use_count == 0`).
                    if op_purity(&op.kind) != Purity::Effect
                        && !matches!(op.kind, OpKind::Const(_))
                        && reach.known(res).is_some()
                    {
                        continue;
                    }
                }
                let pos = op_idx as u32;
                op.kind.for_each_use(|v| record_use(v, block_id, pos));
            }
            let term_pos = block.op_count() as u32;
            match &block.term {
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } if reach.known(*scrut).is_some() => {
                    let val = reach.known(*scrut).expect("checked Some");
                    let taken = cases
                        .iter()
                        .find(|c| c.value == val)
                        .map_or(default, |c| &c.target);
                    for &arg in &taken.args {
                        record_use(arg, block_id, term_pos);
                    }
                }
                _ => {
                    block
                        .term
                        .for_each_use(|v| record_use(v, block_id, term_pos));
                }
            }
        }

        Self {
            use_count,
            cross_block_use,
            single_use_index,
        }
    }

    #[inline]
    fn uses(&self, v: ValueId) -> u16 {
        self.use_count.get(v.0 as usize).copied().unwrap_or(0)
    }

    /// Whether `value` defined by `op` at `op_idx` in `block` fuses inline into its single use
    /// without a local `let` binding or assignment (`lower/fuse.rs`).
    #[inline]
    fn is_fused(&self, op: &Op, op_idx: usize, plain_len: usize, value: ValueId) -> bool {
        let idx = value.0 as usize;
        if self.use_count.get(idx).copied().unwrap_or(0) != 1 {
            return false;
        }
        if self.cross_block_use.get(idx).copied().unwrap_or(true) {
            return false;
        }
        if op_idx >= plain_len {
            // Protected `RTerm::Invoke` results are consumed in the `normal` successor block.
            return false;
        }
        match op_purity(&op.kind) {
            Purity::Const | Purity::Read => true,
            // An effectful op whose sole use is the immediately following op or terminator has
            // zero intervening ops and fuses directly (e.g., `return helper(a,b)`).
            Purity::Effect => {
                self.single_use_index.get(idx).copied().unwrap_or(u32::MAX) == (op_idx as u32 + 1)
            }
        }
    }
}

/// Linear-time local non-escape summary for `estimate_abi_cost`.
///
/// `abi_flat::rewrite` rebuilds flat aggregate and closure parameters at callee entry, unpacks
/// flat returns through `Field` + `SpillWrite`, rebuilds flat call results after `SpillRead`, and
/// wraps `ScalarRef` parameters in local `CellAlloc` + `BorrowView` boxes; partial escape analysis
/// removes those non-escaping allocations before JS lowering. Tracking non-escaping aggregates,
/// closures, field-projection chains, and views directly lets `estimate_abi_cost` report accurate
/// `PreAbi` vs `AbiRewritten` allocation and byte deltas both before and after probe optimization.
struct LocalEscapeSummary {
    eliminated: Vec<bool>,
    eliminated_sites: Vec<RBlockId>,
}

struct AggSite {
    res: ValueId,
    variant: u32,
    fields: Vec<ValueId>,
    scalarizable: bool,
    from_spill: bool,
}

#[derive(Clone, Copy)]
struct FieldStep {
    variant: Option<u32>,
    field: u32,
}

#[derive(Clone)]
enum ValueLink {
    /// Whole-value alias (`Move`, non-cloning `Copy`, empty-path `BorrowView`/`RawView`,
    /// same-form `[Proj::Deref]` reborrow, or indirect `Deref`).
    Direct(ValueId),
    /// Address of a field inside `base` (`BorrowView(Value(base), path)` ending in `Field`).
    FieldBorrow {
        base: ValueId,
        steps: Vec<FieldStep>,
    },
    /// Value read from a field of `base` (`OpKind::Field`, or `OpKind::Deref` of a `FieldBorrow`).
    FieldRead {
        base: ValueId,
        steps: Vec<FieldStep>,
    },
    /// Same-form reborrow of a pointer field (`BorrowView(Value(base), path)` ending in
    /// `Field, Deref`).
    FieldReborrow {
        base: ValueId,
        steps: Vec<FieldStep>,
    },
}

fn is_pea_scalarizable_aggregate(table: &TypeTable, ty: TypeId, variant: u32) -> bool {
    if crate::opt::candidates::scalar_shape(table, ty).is_some()
        || crate::opt::candidates::variant_shape_allow_drop(table, ty, variant).is_some()
    {
        return true;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    let layout = desc.layout;
    if !layout.is_sized()
        || layout.is_zst()
        || desc.abi() == NominalAbi::C
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate().is_special_repr()
        || desc.js.unsized_tail().is_some()
    {
        return false;
    }
    // Transparent 1-non-ZST-field closures/structs lower directly to their single non-ZST field
    // without allocating, and PEA scalarizes them to expose captured closures and cell borrows.
    if desc.js.transparent.is_some() {
        return !desc.js.crosses_transparent_union
            && desc.boundary_kind() == BoundaryKind::None
            && matches!(
                desc.kind,
                TypeKind::Closure { .. }
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
            );
    }
    // Mirror `partial_escape::pea_variant_shape_allow_drop` / `pea_enum_shape` for internal
    // `Option`/`Result` enums and 0-field variants of PEA-eligible enums.
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if !matches!(
        desc.boundary_kind(),
        BoundaryKind::None | BoundaryKind::Option | BoundaryKind::Result
    ) {
        return false;
    }
    let repr_ok = match table.enum_repr(ty) {
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
            | EnumRepr::Specialized(
                SpecializedEnumRepr::IntTag { fieldless: false }
                | SpecializedEnumRepr::NullNiche { .. }
                | SpecializedEnumRepr::SentinelNiche { .. }
                | SpecializedEnumRepr::ZeroNicheU32 { .. },
            ),
        ) => true,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. })) => {
            desc.boundary_kind() == BoundaryKind::Result
        }
        _ => false,
    };
    repr_ok
        && variants.get(VariantIdx(variant)).is_some()
        && variants.iter().all(|v| v.fields.len() <= 12)
}

#[inline]
fn same_ptr_form(func: &Func, table: &TypeTable, a: ValueId, b: ValueId) -> bool {
    let a_form = func.values.get(a).and_then(|d| table.pointer_form(d.ty));
    let b_form = func.values.get(b).and_then(|d| table.pointer_form(d.ty));
    a_form.is_some() && a_form == b_form
}

/// Parses a non-empty `BorrowView` projection path composed solely of `Deref`/`Downcast`/`Field`
/// (with at least one `Field`, no dangling `Downcast`, and at most one trailing `Deref` after the
/// final `Field`). Returns `(steps, ends_with_deref)` or `None` to fail closed.
fn parse_borrow_field_path(path: &[Proj]) -> Option<(Vec<FieldStep>, bool)> {
    let mut steps = Vec::new();
    let mut pending_variant: Option<u32> = None;
    let mut trailing_derefs: u8 = 0;
    for proj in path {
        match proj {
            Proj::Deref => {
                if pending_variant.is_some() {
                    return None;
                }
                if !steps.is_empty() {
                    trailing_derefs = trailing_derefs.saturating_add(1);
                    if trailing_derefs > 1 {
                        return None;
                    }
                }
            }
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                trailing_derefs = 0;
                pending_variant = Some(*variant);
            }
            Proj::Field { field, .. } => {
                trailing_derefs = 0;
                steps.push(FieldStep {
                    variant: pending_variant.take(),
                    field: *field,
                });
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                return None;
            }
        }
    }
    if pending_variant.is_some() || steps.is_empty() {
        return None;
    }
    Some((steps, trailing_derefs == 1))
}

fn follow_direct(links: &[Option<ValueLink>], mut cur: ValueId) -> Option<ValueId> {
    for _ in 0..32 {
        match links.get(cur.0 as usize).and_then(Option::as_ref) {
            Some(ValueLink::Direct(next)) if *next != cur => cur = *next,
            Some(ValueLink::Direct(_)) => return None,
            _ => return Some(cur),
        }
    }
    None
}

/// Walks `start` through `Direct` and chained `FieldBorrow` links.
/// Returns `None` on cycle/depth overflow (fail closed), `Some(None)` if no `FieldBorrow` is
/// reached, or `Some(Some((root_base, combined_steps)))` when one or more `FieldBorrow`s compose.
fn collect_field_borrow_chain(
    links: &[Option<ValueLink>],
    start: ValueId,
) -> Option<Option<(ValueId, Vec<FieldStep>)>> {
    let mut cur = start;
    let mut chunks_rev: Vec<&[FieldStep]> = Vec::new();
    for _ in 0..16 {
        let root = follow_direct(links, cur)?;
        if let Some(ValueLink::FieldBorrow { base, steps }) =
            links.get(root.0 as usize).and_then(Option::as_ref)
        {
            chunks_rev.push(steps.as_slice());
            cur = *base;
        } else {
            if chunks_rev.is_empty() {
                return Some(None);
            }
            let mut combined = Vec::new();
            for chunk in chunks_rev.into_iter().rev() {
                combined.extend_from_slice(chunk);
            }
            return Some(Some((root, combined)));
        }
    }
    None
}

fn follow_whole_value_borrow(
    links: &[Option<ValueLink>],
    whole_value_borrow: &[Option<ValueId>],
    mut cur: ValueId,
) -> Option<ValueId> {
    for _ in 0..32 {
        if let Some(target) = whole_value_borrow.get(cur.0 as usize).copied().flatten() {
            return Some(target);
        }
        match links.get(cur.0 as usize).and_then(Option::as_ref) {
            Some(ValueLink::Direct(next)) if *next != cur => cur = *next,
            _ => return None,
        }
    }
    None
}

struct EscapeWorkState {
    n: usize,
    escaped: Vec<bool>,
    has_decomposing_use: Vec<bool>,
    links: Vec<Option<ValueLink>>,
    resolved_alias: Vec<Option<ValueId>>,
    agg_sites: Vec<AggSite>,
    agg_index: Vec<Option<u32>>,
    escape_work: Vec<ValueId>,
    decomp_work: Vec<ValueId>,
}

struct ScanScratch {
    is_spill_read: Vec<bool>,
    whole_value_borrow: Vec<Option<ValueId>>,
    derefs: Vec<(ValueId, ValueId)>,
}

impl EscapeWorkState {
    fn new(n: usize) -> Self {
        Self {
            n,
            escaped: vec![false; n],
            has_decomposing_use: vec![false; n],
            links: vec![None; n],
            resolved_alias: vec![None; n],
            agg_sites: Vec::new(),
            agg_index: vec![None; n],
            escape_work: Vec::new(),
            decomp_work: Vec::new(),
        }
    }

    fn scan_reachable_ops(
        &mut self,
        func: &Func,
        table: &TypeTable,
        reachable: &[bool],
    ) -> ScanScratch {
        let mut scratch = ScanScratch {
            is_spill_read: vec![false; self.n],
            whole_value_borrow: vec![None; self.n],
            derefs: Vec::new(),
        };
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable.get(block_id.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for op in block.all_ops() {
                self.record_op(func, table, op, &mut scratch);
            }
            block.term.for_each_use(|u| {
                self.mark_escaped(u);
            });
        }
        scratch
    }

    fn record_op(&mut self, func: &Func, table: &TypeTable, op: &Op, scratch: &mut ScanScratch) {
        match &op.kind {
            OpKind::SpillRead(_) => {
                if let Some(res) = op.result {
                    if let Some(slot) = scratch.is_spill_read.get_mut(res.0 as usize) {
                        *slot = true;
                    }
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => {
                if let Some(res) = op.result {
                    let ridx = res.0 as usize;
                    if ridx < self.n {
                        let scalarizable = is_pea_scalarizable_aggregate(table, *ty, *variant);
                        let aidx = self.agg_sites.len() as u32;
                        self.agg_sites.push(AggSite {
                            res,
                            variant: *variant,
                            fields: fields.clone(),
                            scalarizable,
                            from_spill: false,
                        });
                        self.agg_index[ridx] = Some(aidx);
                        if !scalarizable {
                            for &f in fields {
                                self.mark_escaped(f);
                            }
                        }
                        return;
                    }
                }
                for &f in fields {
                    self.mark_escaped(f);
                }
            }
            OpKind::Move(src) => {
                if let Some(res) = op.result {
                    if let Some(slot) = self.links.get_mut(res.0 as usize) {
                        *slot = Some(ValueLink::Direct(*src));
                    }
                } else {
                    self.mark_escaped(*src);
                }
            }
            OpKind::Copy(src) => {
                let non_cloning = func
                    .values
                    .get(*src)
                    .is_some_and(|def| !table.needs_clone(def.ty));
                if non_cloning {
                    if let Some(res) = op.result {
                        if let Some(slot) = self.links.get_mut(res.0 as usize) {
                            *slot = Some(ValueLink::Direct(*src));
                        }
                        return;
                    }
                }
                self.mark_escaped(*src);
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                self.mark_decomp(*base);
                if let Some(res) = op.result {
                    if let Some(slot) = self.links.get_mut(res.0 as usize) {
                        *slot = Some(ValueLink::FieldRead {
                            base: *base,
                            steps: vec![FieldStep {
                                variant: *variant,
                                field: *field,
                            }],
                        });
                    }
                }
            }
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } => {
                self.mark_decomp(*base);
            }
            OpKind::SetField { base, v, .. } => {
                self.mark_decomp(*base);
                self.mark_escaped(*v);
            }
            OpKind::Deref(ptr) => {
                self.mark_decomp(*ptr);
                if let Some(res) = op.result {
                    scratch.derefs.push((res, *ptr));
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                self.mark_decomp(*ptr);
                self.mark_escaped(*v);
            }
            OpKind::BorrowView { root, path, .. } => {
                if let Root::Value(src) = root {
                    if let Some(res) = op.result {
                        let ridx = res.0 as usize;
                        if path.is_empty() {
                            if let Some(slot) = self.links.get_mut(ridx) {
                                *slot = Some(ValueLink::Direct(*src));
                            }
                            if let Some(slot) = scratch.whole_value_borrow.get_mut(ridx) {
                                *slot = Some(*src);
                            }
                        } else if matches!(path.as_slice(), [Proj::Deref])
                            && same_ptr_form(func, table, *src, res)
                        {
                            if let Some(slot) = self.links.get_mut(ridx) {
                                *slot = Some(ValueLink::Direct(*src));
                            }
                        } else if let Some((steps, ends_with_deref)) = parse_borrow_field_path(path)
                        {
                            if ends_with_deref {
                                self.mark_decomp(*src);
                            }
                            if let Some(slot) = self.links.get_mut(ridx) {
                                *slot = Some(if ends_with_deref {
                                    ValueLink::FieldReborrow { base: *src, steps }
                                } else {
                                    ValueLink::FieldBorrow { base: *src, steps }
                                });
                            }
                        } else {
                            self.mark_escaped(*src);
                        }
                    } else {
                        self.mark_escaped(*src);
                    }
                }
                for proj in path {
                    if let Proj::Index(idx) = proj {
                        self.mark_escaped(*idx);
                    }
                }
            }
            OpKind::RawView { root, path, .. } => {
                if let Root::Value(src) = root {
                    if path.is_empty() {
                        if let Some(res) = op.result {
                            if let Some(slot) = self.links.get_mut(res.0 as usize) {
                                *slot = Some(ValueLink::Direct(*src));
                            }
                        } else {
                            self.mark_escaped(*src);
                        }
                    } else {
                        self.mark_escaped(*src);
                    }
                }
                for proj in path {
                    if let Proj::Index(idx) = proj {
                        self.mark_escaped(*idx);
                    }
                }
            }
            OpKind::Drop {
                root, path, glue, ..
            } => {
                if !matches!(glue, DropGlue::None) {
                    if let Root::Value(src) = root {
                        self.mark_escaped(*src);
                    }
                    for proj in path {
                        if let Proj::Index(idx) = proj {
                            self.mark_escaped(*idx);
                        }
                    }
                }
            }
            other => {
                other.for_each_use(|u| {
                    self.mark_escaped(u);
                });
            }
        }
    }

    fn resolve_derefs_and_seed_links(
        &mut self,
        func: &Func,
        table: &TypeTable,
        scratch: ScanScratch,
    ) -> Vec<ValueId> {
        for (res, ptr) in scratch.derefs {
            let ridx = res.0 as usize;
            if ridx >= self.n {
                continue;
            }
            match collect_field_borrow_chain(&self.links, ptr) {
                None => {
                    self.mark_escaped(ptr);
                    self.mark_escaped(res);
                }
                Some(Some((base, steps))) => {
                    self.links[ridx] = Some(ValueLink::FieldRead { base, steps });
                }
                Some(None) => {
                    let res_indirect = func
                        .values
                        .get(res)
                        .is_some_and(|def| table.is_indirect(def.ty));
                    if res_indirect {
                        self.links[ridx] = Some(ValueLink::Direct(ptr));
                    } else if let Some(target) =
                        follow_whole_value_borrow(&self.links, &scratch.whole_value_borrow, ptr)
                    {
                        let carries_ref_or_agg = self
                            .agg_index
                            .get(target.0 as usize)
                            .copied()
                            .flatten()
                            .is_some()
                            || func
                                .values
                                .get(res)
                                .is_some_and(|def| table.pointer_form(def.ty).is_some());
                        if carries_ref_or_agg {
                            self.links[ridx] = Some(ValueLink::Direct(target));
                        }
                    }
                }
            }
        }

        let mut field_link_vals: Vec<ValueId> = Vec::new();
        for vidx in 0..self.n {
            if let Some(ValueLink::FieldReborrow { base, .. }) = self.links[vidx].as_ref() {
                let base = *base;
                match collect_field_borrow_chain(&self.links, base) {
                    None => {
                        self.mark_escaped(ValueId(vidx as u32));
                        self.mark_escaped(base);
                        continue;
                    }
                    Some(Some((root_base, mut combined))) => {
                        if let Some(ValueLink::FieldReborrow { steps, .. }) =
                            self.links[vidx].as_ref()
                        {
                            combined.extend_from_slice(steps);
                        }
                        self.links[vidx] = Some(ValueLink::FieldReborrow {
                            base: root_base,
                            steps: combined,
                        });
                    }
                    Some(None) => {}
                }
            }
            match self.links[vidx].as_ref() {
                Some(ValueLink::Direct(src)) => {
                    self.resolved_alias[vidx] = Some(*src);
                }
                Some(ValueLink::FieldRead { .. } | ValueLink::FieldReborrow { .. }) => {
                    field_link_vals.push(ValueId(vidx as u32));
                }
                Some(ValueLink::FieldBorrow { .. }) | None => {}
            }
        }

        for agg in &mut self.agg_sites {
            agg.from_spill = agg.fields.iter().any(|f| {
                scratch
                    .is_spill_read
                    .get(f.0 as usize)
                    .copied()
                    .unwrap_or(false)
            });
        }

        field_link_vals
    }

    #[inline]
    fn mark_escaped(&mut self, v: ValueId) -> bool {
        let idx = v.0 as usize;
        if idx < self.n && !self.escaped[idx] {
            self.escaped[idx] = true;
            self.escape_work.push(v);
            return true;
        }
        false
    }

    #[inline]
    fn mark_decomp(&mut self, v: ValueId) -> bool {
        let idx = v.0 as usize;
        if idx < self.n && !self.has_decomposing_use[idx] {
            self.has_decomposing_use[idx] = true;
            self.decomp_work.push(v);
            return true;
        }
        false
    }

    fn follow_resolved(&self, mut cur: ValueId) -> Option<ValueId> {
        for _ in 0..32 {
            let Some(next) = self.resolved_alias.get(cur.0 as usize).copied().flatten() else {
                return Some(cur);
            };
            if next == cur {
                return None;
            }
            cur = next;
        }
        None
    }

    fn drain_worklists(&mut self) -> bool {
        let mut any = false;
        while let Some(v) = self.escape_work.pop() {
            let vidx = v.0 as usize;
            if let Some(next) = self.resolved_alias.get(vidx).copied().flatten() {
                any |= self.mark_escaped(next);
            } else if let Some(ValueLink::FieldBorrow { base, .. }) =
                self.links.get(vidx).and_then(Option::as_ref)
            {
                let base = *base;
                any |= self.mark_escaped(base);
            }
            if let Some(aidx) = self.agg_index.get(vidx).copied().flatten() {
                let field_len = self.agg_sites[aidx as usize].fields.len();
                for fi in 0..field_len {
                    let f = self.agg_sites[aidx as usize].fields[fi];
                    any |= self.mark_escaped(f);
                }
            }
        }
        while let Some(v) = self.decomp_work.pop() {
            let vidx = v.0 as usize;
            if let Some(next) = self.resolved_alias.get(vidx).copied().flatten() {
                any |= self.mark_decomp(next);
            } else if let Some(ValueLink::FieldBorrow { base, .. }) =
                self.links.get(vidx).and_then(Option::as_ref)
            {
                let base = *base;
                any |= self.mark_decomp(base);
            }
        }
        any
    }

    fn resolve_field_links(
        &mut self,
        func: &Func,
        table: &TypeTable,
        field_link_vals: &[ValueId],
    ) -> bool {
        let mut changed = false;
        let mut traversed = Vec::new();
        for &v in field_link_vals {
            let vidx = v.0 as usize;
            if self.resolved_alias[vidx].is_some() {
                continue;
            }
            let (base, is_reborrow, step_len) = match self.links[vidx].as_ref() {
                Some(ValueLink::FieldRead { base, steps }) => (*base, false, steps.len()),
                Some(ValueLink::FieldReborrow { base, steps }) => (*base, true, steps.len()),
                _ => continue,
            };
            let Some(mut cur) = self.follow_resolved(base) else {
                changed |= self.mark_escaped(base);
                continue;
            };
            traversed.clear();
            let mut resolved_leaf = true;
            for si in 0..step_len {
                let step = match self.links[vidx].as_ref() {
                    Some(
                        ValueLink::FieldRead { steps, .. } | ValueLink::FieldReborrow { steps, .. },
                    ) => steps[si],
                    _ => {
                        resolved_leaf = false;
                        break;
                    }
                };
                let Some(root) = self.follow_resolved(cur) else {
                    changed |= self.mark_escaped(cur);
                    resolved_leaf = false;
                    break;
                };
                cur = root;
                let cidx = cur.0 as usize;
                if let Some(aidx) = self.agg_index.get(cidx).copied().flatten() {
                    let agg = &self.agg_sites[aidx as usize];
                    let agg_res = agg.res;
                    let bad_access = step.variant.is_some_and(|var| var != agg.variant)
                        || (step.field as usize) >= agg.fields.len();
                    if bad_access {
                        changed |= self.mark_escaped(agg_res);
                        resolved_leaf = false;
                        break;
                    }
                    if !agg.scalarizable || self.escaped[agg_res.0 as usize] {
                        resolved_leaf = false;
                        break;
                    }
                    traversed.push(agg_res);
                    cur = agg.fields[step.field as usize];
                } else {
                    if matches!(
                        self.links.get(cidx).and_then(Option::as_ref),
                        Some(ValueLink::FieldBorrow { .. })
                    ) {
                        changed |= self.mark_escaped(cur);
                    }
                    resolved_leaf = false;
                    break;
                }
            }
            if !resolved_leaf {
                continue;
            }
            if is_reborrow && !same_ptr_form(func, table, cur, v) {
                changed |= self.mark_escaped(cur);
                changed |= self.mark_escaped(base);
                continue;
            }
            self.resolved_alias[vidx] = Some(cur);
            changed = true;
            for &agg_res in &traversed {
                changed |= self.mark_decomp(agg_res);
            }
            if self.escaped[vidx] {
                changed |= self.mark_escaped(cur);
            }
            if self.has_decomposing_use[vidx] {
                changed |= self.mark_decomp(cur);
            }
        }
        changed
    }

    fn prune_non_eliminable_aggregates(&mut self) {
        loop {
            let mut pruned = false;
            for idx in 0..self.agg_sites.len() {
                let (eliminable, field_len) = {
                    let agg = &self.agg_sites[idx];
                    let ridx = agg.res.0 as usize;
                    (
                        agg.scalarizable
                            && !self.escaped[ridx]
                            && (self.has_decomposing_use[ridx] || agg.from_spill),
                        agg.fields.len(),
                    )
                };
                if !eliminable {
                    for fi in 0..field_len {
                        let f = self.agg_sites[idx].fields[fi];
                        pruned |= self.mark_escaped(f);
                    }
                }
            }
            pruned |= self.drain_worklists();
            if !pruned {
                break;
            }
        }
    }
}

impl LocalEscapeSummary {
    fn analyze(func: &Func, table: &TypeTable, reachable: &[bool]) -> Self {
        let n = func.values.len();
        let mut state = EscapeWorkState::new(n);
        let scratch = state.scan_reachable_ops(func, table, reachable);
        let field_link_vals = state.resolve_derefs_and_seed_links(func, table, scratch);

        // Phase 1: propagate escape, decomposing-use, and field-projection chains to fixed point.
        let mut converged = false;
        for _ in 0..32 {
            let mut progress = state.drain_worklists();
            progress |= state.resolve_field_links(func, table, &field_link_vals);
            if !progress {
                converged = true;
                break;
            }
        }
        if !converged {
            for idx in 0..state.agg_sites.len() {
                let res = state.agg_sites[idx].res;
                state.mark_escaped(res);
            }
            state.drain_worklists();
        }

        // Phase 2: any aggregate that still cannot be scalarized (escaped, non-scalarizable, or
        // neither decomposed nor rebuilt from a spill) escapes all of its field operands.
        state.prune_non_eliminable_aggregates();

        let mut eliminated = vec![false; n];
        let mut eliminated_sites = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !reachable.get(block_id.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                let ridx = res.0 as usize;
                if ridx >= n || state.escaped[ridx] {
                    continue;
                }
                let candidate = match &op.kind {
                    OpKind::Aggregate { .. } => state
                        .agg_index
                        .get(ridx)
                        .copied()
                        .flatten()
                        .is_some_and(|aidx| {
                            let agg = &state.agg_sites[aidx as usize];
                            agg.scalarizable && (state.has_decomposing_use[ridx] || agg.from_spill)
                        }),
                    OpKind::BorrowView { .. } | OpKind::RawView { .. } => {
                        state.has_decomposing_use[ridx]
                    }
                    _ => false,
                };
                if candidate {
                    eliminated[ridx] = true;
                    if alloc_sites::classify(func, op, table).is_some() {
                        eliminated_sites.push(block_id);
                    }
                }
            }
        }

        Self {
            eliminated,
            eliminated_sites,
        }
    }
}

struct EstimateCx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    renames: &'a BTreeMap<String, String>,
    opts: &'a Opts,
    reach: &'a ConstReachability,
    uses: &'a ValueUseSummary,
    eliminated: Option<&'a [bool]>,
}

impl EstimateCx<'_> {
    #[inline]
    fn table(&self) -> &TypeTable {
        &self.interns.types
    }

    #[inline]
    fn is_eliminated(&self, v: ValueId) -> bool {
        self.eliminated
            .and_then(|bits| bits.get(v.0 as usize).copied())
            .unwrap_or(false)
    }

    #[inline]
    fn renamed_len(&self, name: StrId) -> u64 {
        let Some(raw) = self.interns.str(name) else {
            return 4;
        };
        self.renames.get(raw).map_or(raw.len(), String::len) as u64
    }

    #[inline]
    fn record_ref(refs: &mut Option<&mut BTreeSet<JsName>>, name: Option<&str>) {
        if let (Some(set), Some(s)) = (refs.as_deref_mut(), name) {
            if !s.is_empty() && !set.contains(s) {
                set.insert(JsName::new(s.to_owned()));
            }
        }
    }

    fn estimate(
        &self,
        refs: &mut Option<&mut BTreeSet<JsName>>,
        call_sites: &mut Option<&mut Vec<(RBlockId, StrId)>>,
    ) -> u64 {
        let table = self.table();
        let param_count =
            self.func.params().len() as u64 + u64::from(self.func.sig.abi.caller_location);
        // Function shell: `function $a(b,c){}` -> 15 + 2 * params.
        let mut bytes: u64 = 15 + 2 * param_count;
        let mut named_locals: u64 = 0;
        let mut needs_rt = false;
        let mut reachable_count: usize = 0;
        let mut used_cells = vec![false; self.func.cells.len()];

        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if !self.reach.is_reachable(block_id) {
                continue;
            }
            reachable_count += 1;
            if block_id != RBlockId(0) {
                for &param in &block.params {
                    let is_zst = self
                        .func
                        .values
                        .get(param)
                        .is_some_and(|def| table.is_zst(def.ty));
                    if !is_zst {
                        named_locals += 1;
                        bytes += 2;
                    }
                }
            }

            let plain_len = block.plain_ops.len();
            for (op_idx, op) in block.all_ops().enumerate() {
                if self.reach.is_satisfied_assert(op) {
                    continue;
                }
                if let OpKind::CellAlloc(cell) = op.kind {
                    if let Some(slot) = used_cells.get_mut(cell.0 as usize) {
                        *slot = true;
                    }
                }

                // Always collect live references and call sites even for ops discounted to 0 B.
                self.collect_op_refs(block_id, op, refs, call_sites, &mut needs_rt);

                if let Some(res) = op.result {
                    if self.is_eliminated(res) {
                        continue;
                    }
                    let res_ty = self.func.values.get(res).map(|def| def.ty);
                    let call_like = matches!(
                        op.kind,
                        OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                    );
                    if !call_like && res_ty.is_some_and(|ty| table.is_zst(ty)) {
                        continue;
                    }
                    let use_cnt = self.uses.uses(res);
                    if use_cnt == 0 && op_purity(&op.kind) != Purity::Effect {
                        continue;
                    }
                    let op_bytes = if op_purity(&op.kind) != Purity::Effect
                        && !matches!(op.kind, OpKind::Const(_))
                    {
                        if let Some(val) = self.reach.known(res) {
                            decimal_digits_u128(val).min(10)
                        } else {
                            self.op_bytes(op, res_ty)
                        }
                    } else {
                        self.op_bytes(op, res_ty)
                    };
                    bytes += op_bytes;
                    if use_cnt == 0 {
                        if op_bytes > 0 {
                            bytes += 1; // statement `;`
                        }
                    } else if op_bytes > 0 && !self.uses.is_fused(op, op_idx, plain_len, res) {
                        // Materialized local: `a,` in `let` + `a=...;`.
                        named_locals += 1;
                        bytes += 5;
                    }
                } else {
                    let op_bytes = self.op_bytes(op, None);
                    bytes += op_bytes;
                }
            }

            bytes += self.term_bytes(block_id, &block.term, reachable_count, &mut needs_rt);
        }

        // Cell prelude declarations (`let a=[],b;`).
        for (cell_id, used) in used_cells.into_iter().enumerate() {
            if !used {
                continue;
            }
            if let Some(cell) = self
                .func
                .cells
                .get(crate::jir::repr::CellId(cell_id as u32))
            {
                if !table.is_zst(cell.ty) {
                    named_locals += 1;
                    bytes += if cell.boxed { 5 } else { 2 };
                }
            }
        }
        if named_locals > 0 {
            bytes += 4; // `let ` ... `;`
        }
        if needs_rt {
            Self::record_ref(refs, Some("__rt"));
        }
        // Calibrate raw IR op sum to compact lowered JS bytes (accounting for structurizer
        // control-flow blocks, bounds/checked-op guards, and property/clone expressions).
        bytes.saturating_mul(3) / 2
    }

    fn collect_op_refs(
        &self,
        block_id: RBlockId,
        op: &Op,
        refs: &mut Option<&mut BTreeSet<JsName>>,
        call_sites: &mut Option<&mut Vec<(RBlockId, StrId)>>,
        needs_rt: &mut bool,
    ) {
        let table = self.table();
        match &op.kind {
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        Self::record_ref(refs, self.interns.str(*link_name));
                        if let Some(sites) = call_sites.as_deref_mut() {
                            sites.push((block_id, *link_name));
                        }
                    }
                    RCallee::Foreign { symbol, .. } => {
                        Self::record_ref(refs, self.interns.str(*symbol));
                        if let Some(sites) = call_sites.as_deref_mut() {
                            sites.push((block_id, *symbol));
                        }
                    }
                    RCallee::Runtime { .. } => {
                        *needs_rt = true;
                    }
                    RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => {}
                }
                match semantic {
                    CallSemantic::Host(payload) => {
                        *needs_rt = true;
                        for (_, helper) in payload.helpers() {
                            Self::record_ref(refs, self.interns.str(helper.link_name));
                        }
                        for &arg in args {
                            if let Some(def) = self.func.values.get(arg) {
                                self.collect_callable_type_ref(def.ty, refs);
                            }
                        }
                    }
                    CallSemantic::Standard(_)
                    | CallSemantic::GlobalAllocator
                    | CallSemantic::RawParts => {
                        *needs_rt = true;
                    }
                    CallSemantic::Ordinary => {}
                }
            }
            OpKind::Drop { glue, .. } => {
                if let DropGlue::Direct(target) = glue {
                    Self::record_ref(refs, self.interns.str(target.link_name));
                    if let Some(sites) = call_sites.as_deref_mut() {
                        sites.push((block_id, target.link_name));
                    }
                }
            }
            OpKind::Intrinsic {
                name,
                fallback,
                args,
                ..
            } => {
                *needs_rt = true;
                let intr_name = self.interns.str(*name);
                if intr_name == Some("const_eval_select") {
                    if let Some(&rt_arg) = args.get(2) {
                        if let Some(def) = self.func.values.get(rt_arg) {
                            self.collect_callable_type_ref(def.ty, refs);
                        }
                    }
                }
                if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                    if let Some(fb) = fallback {
                        Self::record_ref(refs, self.interns.str(fb.link_name));
                        if let Some(sites) = call_sites.as_deref_mut() {
                            sites.push((block_id, fb.link_name));
                        }
                    }
                }
            }
            OpKind::Host { payload, .. } => {
                *needs_rt = true;
                for (_, helper) in payload.helpers() {
                    Self::record_ref(refs, self.interns.str(helper.link_name));
                }
            }
            OpKind::Const(tree) => {
                self.collect_const_refs(tree, refs, needs_rt);
            }
            OpKind::VtableEq { vtable, .. } => {
                Self::record_ref(refs, self.interns.str(*vtable));
            }
            OpKind::Cast { kind, from, .. } => {
                if *kind == CastKind::PointerCoercion {
                    self.collect_callable_type_ref(*from, refs);
                }
                if matches!(
                    kind,
                    CastKind::FloatToInt
                        | CastKind::PointerExposeProvenance
                        | CastKind::PointerWithExposedProvenance
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::PointerCoercion
                ) {
                    *needs_rt = true;
                }
            }
            OpKind::Assert { .. } => {
                *needs_rt = true;
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                if let (Root::Value(src), [Proj::Deref]) = (root, path.as_slice()) {
                    let src_form = self
                        .func
                        .values
                        .get(*src)
                        .and_then(|d| table.pointer_form(d.ty));
                    let dst_form = op
                        .result
                        .and_then(|r| self.func.values.get(r))
                        .and_then(|d| table.pointer_form(d.ty));
                    if src_form.is_some() && src_form == dst_form {
                        return;
                    }
                }
                if let Some(res) = op.result {
                    if let Some(def) = self.func.values.get(res) {
                        if matches!(
                            table.pointer_form(def.ty),
                            Some(
                                PointerForm::Slot
                                    | PointerForm::FatSlice
                                    | PointerForm::FatDyn
                                    | PointerForm::FatTail
                            )
                        ) {
                            *needs_rt = true;
                        }
                    }
                }
            }
            OpKind::SliceView { .. } => {
                if let Some(res) = op.result {
                    if let Some(def) = self.func.values.get(res) {
                        if matches!(
                            table.pointer_form(def.ty),
                            Some(
                                PointerForm::Slot
                                    | PointerForm::FatSlice
                                    | PointerForm::FatDyn
                                    | PointerForm::FatTail
                            )
                        ) {
                            *needs_rt = true;
                        }
                    }
                }
            }
            OpKind::Binary { op: bin, ty, .. } => {
                if matches!(
                    bin,
                    BinaryOp::Offset
                        | BinaryOp::AddWithOverflow
                        | BinaryOp::SubWithOverflow
                        | BinaryOp::MulWithOverflow
                ) || table.int_repr(*ty) == IntRepr::BigInt
                {
                    *needs_rt = true;
                }
            }
            OpKind::Unary { ty, .. } => {
                if table.int_repr(*ty) == IntRepr::BigInt {
                    *needs_rt = true;
                }
            }
            OpKind::Copy(v) => {
                if let Some(def) = self.func.values.get(*v) {
                    if !matches!(
                        def.carrier,
                        Carrier::FmtKernel
                            | Carrier::NativeMap
                            | Carrier::NativeRc
                            | Carrier::NativeVec
                            | Carrier::SoaVec
                    ) && table.needs_clone(def.ty)
                    {
                        *needs_rt = true;
                    }
                }
            }
            OpKind::Repeat { count, .. } => {
                if *count > 16 {
                    *needs_rt = true;
                }
            }
            OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_) => {}
            OpKind::NativeRc(rc) => {
                if rc.meta.needs_raw_map() || rc.may_abort() || rc.effects().calls_unknown() {
                    *needs_rt = true;
                }
            }
            OpKind::NativeVec(nv) => {
                if nv.effects().may_panic_or_abort()
                    || nv.effects().calls_unknown()
                    || matches!(
                        nv.meta.storage,
                        mires_jir_ssa::repr::NativeVecStorage::JsArray { tracked: true, .. }
                    )
                {
                    *needs_rt = true;
                }
            }
            OpKind::SoaVec(soa) => {
                if soa.effects().may_panic_or_abort() || soa.effects().calls_unknown() {
                    *needs_rt = true;
                }
            }
        }
    }

    fn collect_callable_type_ref(&self, ty: TypeId, refs: &mut Option<&mut BTreeSet<JsName>>) {
        let table = self.table();
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::FnDef {
                instance: Some(inst),
                ..
            }) => {
                Self::record_ref(refs, self.interns.str(inst.link_name));
            }
            Some(TypeKind::Closure {
                fn_pointer_shim: Some(shim),
                ..
            }) => {
                Self::record_ref(refs, self.interns.str(shim.link_name));
            }
            _ => {}
        }
    }

    fn collect_const_refs(
        &self,
        root: &ConstTree,
        refs: &mut Option<&mut BTreeSet<JsName>>,
        needs_rt: &mut bool,
    ) {
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            match node {
                ConstTree::Global { target, .. } => {
                    if let Some(link_name) = target.link_name() {
                        Self::record_ref(refs, self.interns.str(link_name));
                    }
                }
                ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                    Self::record_ref(refs, self.interns.str(target.link_name));
                }
                ConstTree::Dyn { data, vtable, .. } => {
                    Self::record_ref(refs, self.interns.str(*vtable));
                    stack.push(data.as_ref());
                }
                ConstTree::Reference(inner) => {
                    stack.push(inner.as_ref());
                }
                ConstTree::Aggregate(items)
                | ConstTree::Variant { fields: items, .. }
                | ConstTree::Slice(items)
                | ConstTree::ConstSlot {
                    elements: items, ..
                } => {
                    for item in items.iter().rev() {
                        stack.push(item);
                    }
                }
                ConstTree::SliceAddress { .. } => {
                    *needs_rt = true;
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Address(_) => {}
            }
        }
    }

    fn op_bytes(&self, op: &Op, res_ty: Option<TypeId>) -> u64 {
        let table = self.table();
        match &op.kind {
            OpKind::Const(tree) => self.const_bytes(tree, res_ty),
            OpKind::Move(_) => 0,
            OpKind::Copy(v) => match self.func.values.get(*v) {
                Some(def)
                    if !matches!(
                        def.carrier,
                        Carrier::FmtKernel
                            | Carrier::NativeMap
                            | Carrier::NativeRc
                            | Carrier::NativeVec
                            | Carrier::SoaVec
                    ) && table.needs_clone(def.ty) =>
                {
                    12
                }
                _ => 0,
            },
            OpKind::Aggregate { ty, fields, .. } => {
                if op.result.is_some_and(|v| {
                    self.func.values.get(v).is_some_and(|def| {
                        matches!(
                            def.carrier,
                            Carrier::FmtKernel
                                | Carrier::NativeMap
                                | Carrier::NativeRc
                                | Carrier::NativeVec
                                | Carrier::SoaVec
                        )
                    })
                }) {
                    return 0;
                }
                if table.is_zst(*ty) || table.transparent_field(*ty).is_some() {
                    return 0;
                }
                if table.is_primitive_enum(*ty) {
                    return 2;
                }
                if table.enum_repr(*ty).is_some_and(|repr| {
                    repr.is_null_or_sentinel_niche() || repr.tagged_int().is_some()
                }) {
                    return 4;
                }
                let n = fields.len() as u64;
                match table.get(*ty).map(|d| &d.kind) {
                    Some(
                        TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. },
                    ) => 2 + 3 * n,
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                        ..
                    }) => 4 + 5 * n,
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                    | Some(TypeKind::Coroutine(_)) => 8 + 5 * n,
                    Some(TypeKind::RawPointer { .. }) => 14,
                    _ => 4 + 4 * n,
                }
            }
            OpKind::Repeat { count, .. } => {
                if *count == 0 {
                    2
                } else {
                    16
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                if self.is_eliminated(*base) {
                    return 0;
                }
                self.field_access_bytes(*base, *variant, *field)
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                if self.func.values.get(*v).is_some_and(|d| table.is_zst(d.ty)) {
                    return 0;
                }
                if self.is_eliminated(*base) {
                    return 4;
                }
                self.field_access_bytes(*base, *variant, *field) + 4
            }
            OpKind::Discriminant(base) => {
                let base_ty = self.func.values.get(*base).map(|d| d.ty);
                match base_ty.and_then(|ty| table.enum_repr(ty)) {
                    Some(
                        EnumRepr::Wire(WireEnumRepr::Number { .. })
                        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
                    ) => 0,
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::ZeroNicheU32 { .. }
                        | SpecializedEnumRepr::TaggedInt(_),
                    )) => 4,
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::NullNiche { .. }
                        | SpecializedEnumRepr::SentinelNiche { .. }
                        | SpecializedEnumRepr::ErrBox { .. }
                        | SpecializedEnumRepr::TypeofUnion(_),
                    )) => 10,
                    _ => 5,
                }
            }
            OpKind::SetDiscriminant { base, .. } => {
                if self.is_eliminated(*base) {
                    4
                } else {
                    9
                }
            }
            OpKind::CellAlloc(cell) => match self.func.cells.get(*cell) {
                Some(def) if !def.boxed && table.is_indirect(def.ty) => 4,
                _ => 0,
            },
            OpKind::CellLoad(cell) => match self.func.cells.get(*cell) {
                Some(def) if table.is_zst(def.ty) => 0,
                Some(def) if def.boxed => 4,
                _ => 1,
            },
            OpKind::CellStore { cell, .. } => match self.func.cells.get(*cell) {
                Some(def) if table.is_zst(def.ty) => 0,
                Some(def) if def.boxed => 7,
                _ => 4,
            },
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                // Reborrowing an existing pointer via `[Proj::Deref]` with matching JS pointer
                // form (`&*r`, `&raw const *r`) lowers to the source value directly (0 B).
                if let (Root::Value(src), [Proj::Deref]) = (root, path.as_slice()) {
                    let src_form = self
                        .func
                        .values
                        .get(*src)
                        .and_then(|d| table.pointer_form(d.ty));
                    let dst_form = res_ty.and_then(|ty| table.pointer_form(ty));
                    if src_form.is_some() && src_form == dst_form {
                        return 0;
                    }
                    if src_form == Some(PointerForm::FatSlice)
                        && dst_form == Some(PointerForm::Slot)
                    {
                        return 4;
                    }
                }
                let path_bytes = 3 * path.len() as u64;
                match res_ty.and_then(|ty| table.pointer_form(ty)) {
                    Some(PointerForm::Thin | PointerForm::Str) => 2 + path_bytes,
                    Some(
                        PointerForm::Slot
                        | PointerForm::FatSlice
                        | PointerForm::FatDyn
                        | PointerForm::FatTail,
                    ) => 14 + path_bytes,
                    None => 8 + path_bytes,
                }
            }
            OpKind::SliceView { .. } => match res_ty.and_then(|ty| table.pointer_form(ty)) {
                Some(PointerForm::Thin | PointerForm::Str) => 4,
                _ => 14,
            },
            OpKind::Deref(ptr) => {
                if self.is_eliminated(*ptr) {
                    return 0;
                }
                let ptr_ty = self.func.values.get(*ptr).map(|d| d.ty);
                match ptr_ty.and_then(|ty| table.pointer_form(ty)) {
                    Some(PointerForm::Thin | PointerForm::Str) => 0,
                    Some(PointerForm::Slot | PointerForm::FatSlice) => 8,
                    Some(PointerForm::FatDyn | PointerForm::FatTail) => 5,
                    None => 6,
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if self.func.values.get(*v).is_some_and(|d| table.is_zst(d.ty)) {
                    return 0;
                }
                if self.is_eliminated(*ptr) {
                    return 4;
                }
                let ptr_ty = self.func.values.get(*ptr).map(|d| d.ty);
                match ptr_ty.and_then(|ty| table.pointer_form(ty)) {
                    Some(PointerForm::Thin) => 5,
                    Some(PointerForm::Slot | PointerForm::FatSlice) => 11,
                    _ => 10,
                }
            }
            OpKind::Binary { op: bin, ty, .. } => self.binary_bytes(*bin, *ty),
            OpKind::Unary { op: un, ty, .. } => self.unary_bytes(*un, *ty),
            OpKind::VtableEq { vtable, .. } => self.renamed_len(*vtable) + 10,
            OpKind::Cast { kind, from, to, .. } => self.cast_bytes(*kind, *from, *to),
            OpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => self.call_bytes(callee, args.len(), *track_caller, semantic),
            OpKind::Intrinsic { args, .. } => 14 + 2 * args.len() as u64,
            OpKind::Host { args, .. } => 16 + 2 * args.len() as u64,
            OpKind::Drop { glue, path, .. } => match glue {
                DropGlue::None => 0,
                DropGlue::Direct(target) => {
                    self.renamed_len(target.link_name) + 6 + 3 * path.len() as u64
                }
                DropGlue::Dynamic => 24 + 3 * path.len() as u64,
            },
            OpKind::Assert { track_caller, .. } => {
                20 + if matches!(track_caller, CallerLocation::Site(_)) {
                    16
                } else {
                    0
                }
            }
            OpKind::SpillRead(_) => 3,
            OpKind::SpillWrite { .. } => 6,
            OpKind::NativeMap(op) => match &op.action {
                mires_jir_ssa::repr::NativeMapAction::New
                | mires_jir_ssa::repr::NativeMapAction::WithCapacity { .. } => 10,
                mires_jir_ssa::repr::NativeMapAction::Len { .. }
                | mires_jir_ssa::repr::NativeMapAction::IsEmpty { .. }
                | mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. } => 6,
                mires_jir_ssa::repr::NativeMapAction::Has { .. }
                | mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                | mires_jir_ssa::repr::NativeMapAction::SlotReadRef { .. }
                | mires_jir_ssa::repr::NativeMapAction::SlotWriteVal { .. }
                | mires_jir_ssa::repr::NativeMapAction::Clear { .. }
                | mires_jir_ssa::repr::NativeMapAction::Reserve { .. } => 14,
                mires_jir_ssa::repr::NativeMapAction::Insert { .. }
                | mires_jir_ssa::repr::NativeMapAction::SetInsert { .. }
                | mires_jir_ssa::repr::NativeMapAction::Remove { .. } => 24,
            },
            OpKind::NativeRc(op) => Self::native_rc_op_bytes(op),
            OpKind::NativeVec(op) => Self::native_vec_op_bytes(op),
            OpKind::SoaVec(op) => Self::soa_vec_op_bytes(op),
        }
    }

    fn soa_vec_op_bytes(op: &mires_jir_ssa::repr::SoaVecOp) -> u64 {
        use mires_jir_ssa::repr::SoaVecAction as A;
        match &op.action {
            A::New
            | A::Capacity { .. }
            | A::AsPtr { .. }
            | A::AsMutPtr { .. }
            | A::AsSlice { .. }
            | A::AsMutSlice { .. }
            | A::SliceGetUnchecked { .. } => 8,
            A::WithCapacity { .. }
            | A::FromElemZeroed { .. }
            | A::TryReserve { .. }
            | A::TryReserveExact { .. }
            | A::ShrinkTo { .. }
            | A::TryShrinkTo { .. }
            | A::Pop { .. }
            | A::Reserve { .. }
            | A::ReserveExact { .. }
            | A::GrowOne { .. }
            | A::Push { .. }
            | A::PushMut { .. }
            | A::Clear { .. }
            | A::Truncate { .. } => 16,
            A::FromArray { .. }
            | A::IntoBoxedSlice { .. }
            | A::SwapRemove { .. }
            | A::Resize { .. }
            | A::SliceReverse { .. }
            | A::SliceRevSwap { .. }
            | A::TypedSwapNonoverlapping { .. }
            | A::PtrCopy { .. } => 28,
        }
    }

    fn native_vec_op_bytes(op: &mires_jir_ssa::repr::NativeVecOp) -> u64 {
        use mires_jir_ssa::repr::NativeVecAction as A;
        match &op.action {
            A::New
            | A::Len { .. }
            | A::IsEmpty { .. }
            | A::Capacity { .. }
            | A::AsPtr { .. }
            | A::AsMutPtr { .. }
            | A::AsSlice { .. }
            | A::AsMutSlice { .. } => 8,
            A::WithCapacity { .. }
            | A::FromElemZeroed { .. }
            | A::FromRawParts { .. }
            | A::TryReserve { .. }
            | A::TryReserveExact { .. }
            | A::ShrinkTo { .. }
            | A::TryShrinkTo { .. }
            | A::ShrinkToFit { .. }
            | A::Pop { .. }
            | A::Reserve { .. }
            | A::ReserveExact { .. }
            | A::GrowOne { .. }
            | A::Push { .. }
            | A::PushMut { .. }
            | A::Clear { .. }
            | A::Truncate { .. } => 16,
            A::FromArray { .. }
            | A::Clone { .. }
            | A::FromElem { .. }
            | A::SliceToVec { .. }
            | A::SplitOff { .. }
            | A::IntoBoxedSlice { .. }
            | A::Remove { .. }
            | A::SwapRemove { .. }
            | A::Append { .. }
            | A::ExtendFromSlice { .. }
            | A::Insert { .. }
            | A::Resize { .. } => 28,
        }
    }

    fn native_rc_op_bytes(op: &mires_jir_ssa::repr::NativeRcOp) -> u64 {
        use mires_jir_ssa::repr::NativeRcAction as A;
        match &op.action {
            A::Deref { .. }
            | A::GetMutUnchecked { .. }
            | A::StrongCount { .. }
            | A::WeakCount { .. }
            | A::IsUnique { .. }
            | A::PtrEq { .. }
            | A::WeakStrongCount { .. }
            | A::WeakWeakCount { .. }
            | A::WeakPtrEq { .. }
            | A::DowncastUnchecked { .. } => 8,
            A::New { .. }
            | A::NewCyclicAlloc
            | A::WeakNew
            | A::Clone { .. }
            | A::Downgrade { .. }
            | A::WeakClone { .. }
            | A::WeakDrop { .. }
            | A::AsPtr { .. }
            | A::IntoRaw { .. }
            | A::WeakAsPtr { .. }
            | A::WeakIntoRaw { .. } => 14,
            A::FromVec { .. }
            | A::FromSliceCopy { .. }
            | A::FromStr { .. }
            | A::FromString { .. }
            | A::NewCyclicInit { .. }
            | A::Drop { .. }
            | A::DetachWeak { .. }
            | A::TryTake { .. }
            | A::WeakUpgrade { .. }
            | A::FromRaw { .. }
            | A::IncStrong { .. }
            | A::DecStrong { .. }
            | A::WeakFromRaw { .. } => 28,
        }
    }

    fn field_access_bytes(&self, base: ValueId, variant: Option<u32>, field: u32) -> u64 {
        let table = self.table();
        let Some(base_ty) = self.func.values.get(base).map(|d| d.ty) else {
            return 4;
        };
        match table
            .field(base_ty, variant.map(VariantIdx), FieldIdx(field))
            .map(|desc| desc.key)
        {
            Some(FieldKey::Transparent) => 0,
            Some(FieldKey::Index(_)) => 4,
            Some(FieldKey::Name(name_id)) => {
                1 + self.interns.str(name_id).map_or(3, str::len) as u64
            }
            None => 4,
        }
    }

    fn binary_bytes(&self, op: BinaryOp, ty: TypeId) -> u64 {
        let table = self.table();
        let is_bigint = table.int_repr(ty) == IntRepr::BigInt;
        match op {
            BinaryOp::Offset => 14,
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                if is_bigint {
                    18
                } else {
                    14
                }
            }
            BinaryOp::Cmp => 12,
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                if is_bigint {
                    6
                } else {
                    5
                }
            }
            BinaryOp::Mul => {
                if is_bigint {
                    16
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ) {
                    4
                } else {
                    12
                }
            }
            BinaryOp::Div | BinaryOp::Rem => {
                if is_bigint {
                    16
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ) {
                    4
                } else {
                    9
                }
            }
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::MulUnchecked
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked => {
                if is_bigint {
                    16
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ) {
                    4
                } else {
                    6
                }
            }
        }
    }

    fn unary_bytes(&self, op: UnaryOp, ty: TypeId) -> u64 {
        let table = self.table();
        match op {
            UnaryOp::PtrMetadata => 5,
            UnaryOp::Not | UnaryOp::Neg => {
                if table.int_repr(ty) == IntRepr::BigInt {
                    12
                } else if matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                ) {
                    2
                } else {
                    5
                }
            }
        }
    }

    fn cast_bytes(&self, kind: CastKind, from: TypeId, to: TypeId) -> u64 {
        let table = self.table();
        match kind {
            CastKind::Subtype => 0,
            CastKind::IntToInt | CastKind::FloatToFloat | CastKind::IntToFloat => {
                if table.int_repr(from) == IntRepr::BigInt || table.int_repr(to) == IntRepr::BigInt
                {
                    12
                } else {
                    4
                }
            }
            CastKind::FloatToInt => 12,
            CastKind::PointerCoercion => match table.get(table.peeled(from)).map(|d| &d.kind) {
                Some(TypeKind::FnDef {
                    instance: Some(inst),
                    ..
                }) => self.renamed_len(inst.link_name),
                Some(TypeKind::Closure {
                    fn_pointer_shim: Some(shim),
                    ..
                }) => 12 + self.renamed_len(shim.link_name),
                _ => 14,
            },
            CastKind::DynUpcast { slot } => {
                if slot.is_some() {
                    14
                } else {
                    0
                }
            }
            CastKind::PtrToPtr
            | CastKind::FnPtrToPtr
            | CastKind::PointerExposeProvenance
            | CastKind::PointerWithExposedProvenance
            | CastKind::Transmute => 10,
        }
    }

    fn call_bytes(
        &self,
        callee: &RCallee,
        arg_count: usize,
        track_caller: CallerLocation,
        semantic: &CallSemantic,
    ) -> u64 {
        let arg_bytes = 2 * arg_count as u64;
        let tc_bytes = match track_caller {
            CallerLocation::Site(_) => 16,
            CallerLocation::Forward => 2,
            CallerLocation::None | CallerLocation::NotTracked => 0,
        };
        match semantic {
            CallSemantic::Standard(_) => 8 + arg_bytes,
            CallSemantic::Host(_) => 16 + arg_bytes,
            CallSemantic::Ordinary | CallSemantic::GlobalAllocator | CallSemantic::RawParts => {
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        self.renamed_len(*link_name) + 3 + arg_bytes + tc_bytes
                    }
                    RCallee::Foreign { symbol, .. } => self.renamed_len(*symbol) + 3 + arg_bytes,
                    RCallee::Indirect { .. } => 6 + arg_bytes + tc_bytes,
                    RCallee::Virtual { .. } => 14 + arg_bytes + tc_bytes,
                    RCallee::Runtime { member, .. } => {
                        7 + self.interns.str(*member).map_or(6, str::len) as u64 + arg_bytes
                    }
                    RCallee::Nop => 0,
                }
            }
        }
    }

    fn const_bytes(&self, root: &ConstTree, root_ty: Option<TypeId>) -> u64 {
        let table = self.table();
        let es2018 = !self.opts.ecma_target().supports_bigint_literals();
        let mut total: u64 = 0;
        let mut stack: Vec<(&ConstTree, Option<TypeId>)> = vec![(root, root_ty)];

        while let Some((node, ty)) = stack.pop() {
            match node {
                ConstTree::Unit => {
                    if !ty.is_some_and(|t| table.is_zst(t)) {
                        total += 6;
                    }
                }
                ConstTree::Scalar { bits, width } => {
                    let is_bigint =
                        ty.map_or(width.bytes() >= 8, |t| table.int_repr(t) == IntRepr::BigInt);
                    if is_bigint {
                        let digits = decimal_digits_u128(*bits);
                        total += digits + if es2018 { 10 } else { 2 };
                    } else if ty.is_some_and(|t| {
                        matches!(
                            table.get(table.peeled(t)).map(|d| &d.kind),
                            Some(TypeKind::Bool)
                        )
                    }) {
                        total += 2;
                    } else {
                        total += decimal_digits_u128(*bits).min(10);
                    }
                }
                ConstTree::Str(id) => {
                    let len = self.interns.str(*id).map_or(0, str::len) as u64;
                    if len >= 32 {
                        // Long string literals are hoisted (`constant.rs::HOIST_STRING_BYTES`).
                        total += if self.renames.is_empty() { 20 } else { 4 };
                    } else {
                        total += len + 2;
                    }
                }
                ConstTree::Global { target, offset } => {
                    let name_len = target.link_name().map_or(4, |name| self.renamed_len(name));
                    total += name_len + if *offset != 0 { 12 } else { 0 };
                }
                ConstTree::StaticField { target, path } => {
                    total += self.renamed_len(target.link_name) + 4 * path.len() as u64;
                }
                ConstTree::StaticSlice { target, path, .. } => {
                    total += self.renamed_len(target.link_name) + 4 * path.len() as u64 + 18;
                }
                ConstTree::Address(addr) => {
                    total += decimal_digits_u128(u128::from(*addr));
                }
                ConstTree::SliceAddress { .. } => {
                    total += 20;
                }
                ConstTree::Dyn { data, vtable, .. } => {
                    total += 14 + self.renamed_len(*vtable);
                    stack.push((data.as_ref(), None));
                }
                ConstTree::Reference(inner) => {
                    total += 4;
                    stack.push((inner.as_ref(), None));
                }
                ConstTree::Aggregate(items) => {
                    if items.len() >= 16
                        && items.iter().all(|el| is_pure_hoistable_const_tree(el, 5))
                    {
                        total += 22;
                    } else {
                        total += 2 + 3 * items.len() as u64;
                        for item in items.iter().rev() {
                            stack.push((item, None));
                        }
                    }
                }
                ConstTree::Variant { fields, .. } => {
                    total += 8 + 3 * fields.len() as u64;
                    for item in fields.iter().rev() {
                        stack.push((item, None));
                    }
                }
                ConstTree::Slice(items)
                | ConstTree::ConstSlot {
                    elements: items, ..
                } => {
                    if items.len() >= 16
                        && items.iter().all(|el| is_pure_hoistable_const_tree(el, 5))
                    {
                        total += 22;
                    } else {
                        total += 14 + 2 * items.len() as u64;
                        for item in items.iter().rev() {
                            stack.push((item, None));
                        }
                    }
                }
            }
        }
        total
    }

    fn term_bytes(
        &self,
        block_id: RBlockId,
        term: &RTerm,
        reachable_seen: usize,
        needs_rt: &mut bool,
    ) -> u64 {
        let table = self.table();
        match term {
            RTerm::Goto(target) => {
                let linear_fallthrough = target.block.0 == block_id.0 + 1
                    || self.reach.pred_count.get(target.block.0 as usize).copied() == Some(1);
                let jump = if linear_fallthrough { 0 } else { 4 };
                jump + 4 * target.args.len() as u64
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                if let Some(val) = self.reach.known(*scrut) {
                    let taken = cases
                        .iter()
                        .find(|c| c.value == val)
                        .map_or(default, |c| &c.target);
                    let linear_fallthrough = taken.block.0 == block_id.0 + 1
                        || self.reach.pred_count.get(taken.block.0 as usize).copied() == Some(1);
                    let jump = if linear_fallthrough { 0 } else { 4 };
                    return jump + 4 * taken.args.len() as u64;
                }
                let mut edge_args = default.args.len() as u64;
                for case in cases {
                    edge_args += case.target.args.len() as u64;
                }
                let branch = match cases.len() {
                    0 => 0,
                    1 => 12,
                    n => 10 + 10 * (n as u64 + 1),
                };
                branch + 4 * edge_args
            }
            RTerm::Return(val) => {
                let non_zst = val.is_some_and(|v| {
                    self.func
                        .values
                        .get(v)
                        .is_none_or(|def| !table.is_zst(def.ty))
                });
                if non_zst {
                    8
                } else if block_id.0 as usize + 1 == self.func.blocks.len() && reachable_seen == 1 {
                    0
                } else {
                    7
                }
            }
            RTerm::Unreachable | RTerm::Throw(_) => 8,
            RTerm::Invoke { normal, unwind, .. } => {
                *needs_rt = true;
                // Protected op bytes were already accounted for via `block.all_ops()`.
                18 + 4 * (normal.args.len() + unwind.args.len()) as u64
            }
        }
    }
}

/// Whether `tree` is a pure immutable constant eligible for container hoisting in
/// `constant.rs::maybe_hoist_const_container` or `hoist_consts::tables` (scalars, strings,
/// slices, references, static refs, and nested constant aggregates/variants up to `max_depth`).
fn is_pure_hoistable_const_tree(tree: &ConstTree, max_depth: u8) -> bool {
    let mut stack = vec![(tree, 0u8)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return false;
        }
        match node {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
            ConstTree::Reference(inner) => stack.push((inner.as_ref(), depth + 1)),
            ConstTree::Aggregate(items)
            | ConstTree::Variant { fields: items, .. }
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                if items.len() > 64 && depth > 0 {
                    // Nested large tables hoist recursively too.
                    for item in items.iter().take(4) {
                        stack.push((item, depth + 1));
                    }
                } else {
                    for item in items {
                        stack.push((item, depth + 1));
                    }
                }
            }
            ConstTree::Dyn { .. } => return false,
        }
    }
    true
}

#[inline]
fn decimal_digits_u128(mut n: u128) -> u64 {
    if n < 10 {
        return 1;
    }
    let mut digits = 0u64;
    while n > 0 {
        n /= 10;
        digits += 1;
    }
    digits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use crate::jir::semantic::{
        AbiSignature, DefinitionId, DirectItemRef, GlobalReference, InlineHint, ItemId, Signature,
    };
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor};

    const U32: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const UNIT: TypeId = TypeId(3);
    const FN_DEF: TypeId = TypeId(4);
    const FN_PTR: TypeId = TypeId(5);
    const SLOT_REF: TypeId = TypeId(6);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn item(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: 0,
        }
    }

    fn int_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(id)
            },
        }
    }

    fn test_interns() -> (Interns, StrId, StrId, StrId, StrId) {
        let mut interns = Interns::new();
        let long_callee = interns.intern_str("pkg$module$helper_fn$h0123456789abcdef");
        let global_stat = interns.intern_str("pkg$module$GLOBAL_TABLE$h0011223344556677");
        let reified_fn = interns.intern_str("pkg$module$callback$h8899aabbccddeeff");
        let loop_callee = interns.intern_str("pkg$module$hot_step$h1111222233334444");

        interns.types.insert(int_desc(U32));
        interns.types.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: mires_object::jir::types::JsShape::PositionalFields(
                    mires_object::index_vec::IndexVec::from(vec![
                        mires_object::jir::types::FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        },
                        mires_object::jir::types::FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                ),
                ..JsFacts::plain(PAIR)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        let sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![U32],
            output: U32,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(TypeDescriptor {
            id: FN_DEF,
            name: None,
            kind: TypeKind::FnDef {
                def: item(99).definition,
                sig: sig_id,
                instance: Some(DirectItemRef {
                    item: item(99),
                    link_name: reified_fn,
                }),
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(FN_DEF),
        });
        interns.types.insert(TypeDescriptor {
            id: FN_PTR,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_id },
            layout: LayoutFacts::unknown(true),
            js: JsFacts::plain(FN_PTR),
        });
        let mut slot_ref = int_desc(SLOT_REF);
        slot_ref.kind = TypeKind::Reference {
            pointee: U32,
            mutable: true,
        };
        slot_ref.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(slot_ref);

        (interns, long_callee, global_stat, reified_fn, loop_callee)
    }

    fn fn_builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            item(1),
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    fn inline_cost_is_monotonic_excludes_unreachable_and_discounts_fused_single_use() {
        let (interns, long_callee, _, _, _) = test_interns();
        let opts = Opts::default();
        let empty = BTreeMap::new();

        // 1. Minimal identity vs extra arithmetic ops (monotonicity).
        let mut b_small = fn_builder(vec![U32, U32], U32);
        let p0 = b_small.param(U32, NO_ORIGIN);
        let _p1 = b_small.param(U32, NO_ORIGIN);
        b_small.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let f_small = b_small.finish();

        let mut b_fused = fn_builder(vec![U32, U32], U32);
        let a = b_fused.param(U32, NO_ORIGIN);
        let b = b_fused.param(U32, NO_ORIGIN);
        let sum = b_fused.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let prod = b_fused.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: sum,
                r: b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b_fused.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod)));
        let f_fused = b_fused.finish();

        // 2. Multi-use local cannot fuse and pays local binding + assignment overhead.
        let mut b_multi = fn_builder(vec![U32, U32], U32);
        let a = b_multi.param(U32, NO_ORIGIN);
        let b = b_multi.param(U32, NO_ORIGIN);
        let sum = b_multi.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let prod = b_multi.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: sum,
                r: sum,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b_multi.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod)));
        let f_multi = b_multi.finish();

        // 3. Unreachable dead block with a call and ops must not change bytes or refs.
        let mut b_dead = fn_builder(vec![U32, U32], U32);
        let p0 = b_dead.param(U32, NO_ORIGIN);
        let _p1 = b_dead.param(U32, NO_ORIGIN);
        b_dead.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let dead = b_dead.block();
        let _dead_call = b_dead.op(
            dead,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: long_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b_dead.terminate(dead, RTerm::Unreachable);
        let f_dead = b_dead.finish();

        let (small_b, small_refs) = estimate_inline_cost(&f_small, &interns, &empty, &opts);
        let (fused_b, _) = estimate_inline_cost(&f_fused, &interns, &empty, &opts);
        let (multi_b, _) = estimate_inline_cost(&f_multi, &interns, &empty, &opts);
        let (dead_b, dead_refs) = estimate_inline_cost(&f_dead, &interns, &empty, &opts);

        assert!(
            fused_b > small_b,
            "more ops must increase bytes: {fused_b} vs {small_b}"
        );
        assert!(
            multi_b > fused_b,
            "materialized multi-use local must cost more than single-use fused expr: {multi_b} vs {fused_b}"
        );
        assert_eq!(dead_b, small_b, "unreachable block must not add bytes");
        assert_eq!(dead_refs, small_refs, "unreachable block must not add refs");
    }

    #[test]
    fn inline_cost_applies_renames_and_collects_direct_global_and_fndef_refs() {
        let (interns, long_callee, global_stat, reified_fn, _) = test_interns();
        let opts = Opts::default();

        let mut b = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b.param(U32, NO_ORIGIN);
        let call_res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: long_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let _global_const = b.op(
            e,
            OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Global {
                target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                    definition: item(3).definition,
                    link_name: global_stat,
                }),
                offset: 0,
            }])),
            PAIR,
            NO_ORIGIN,
        );
        let fn_zst = b.op(e, OpKind::Const(ConstTree::Unit), FN_DEF, NO_ORIGIN);
        let _fn_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: fn_zst,
                from: FN_DEF,
                to: FN_PTR,
            },
            FN_PTR,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(call_res)));
        let func = b.finish();

        let (raw_bytes, refs) = estimate_inline_cost(&func, &interns, &BTreeMap::new(), &opts);
        let renames = BTreeMap::from([(
            interns.str(long_callee).unwrap().to_owned(),
            "$a".to_owned(),
        )]);
        let (renamed_bytes, refs_renamed) = estimate_inline_cost(&func, &interns, &renames, &opts);

        assert!(
            renamed_bytes < raw_bytes,
            "short rename should shrink callee call estimate: {renamed_bytes} vs {raw_bytes}"
        );
        assert_eq!(refs, refs_renamed);
        assert!(refs.contains(interns.str(long_callee).unwrap()));
        assert!(refs.contains(interns.str(global_stat).unwrap()));
        assert!(refs.contains(interns.str(reified_fn).unwrap()));
        assert!(refs.contains("__rt"));
    }

    #[test]
    fn abi_cost_separates_loop_calls_and_tracks_in_loop_alloc_reduction() {
        let (interns, outside_callee, _, _, loop_callee) = test_interns();
        let opts = Opts::default();
        let weight = 24;

        // PreAbi: calls `outside_callee` before loop, then inside loop builds escaping `Pair`
        // and passes it to `loop_callee`.
        let mut pre = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = pre.block();
        let body = pre.block();
        let exit = pre.block();
        let p0 = pre.param(U32, NO_ORIGIN);
        let _out = pre.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(10),
                    link_name: outside_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        pre.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let pair_val = pre.op(
            body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![p0, p0],
            },
            PAIR,
            NO_ORIGIN,
        );
        let _loop_res = pre.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(11),
                    link_name: loop_callee,
                },
                args: vec![pair_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        pre.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(exit, RTerm::Return(Some(p0)));
        let pre_func = pre.finish();

        // AbiRewritten: caller extracts fields from `Pair` and passes flat args to `loop_callee`
        // (even before PEA deletes the now-non-escaping `Pair` aggregate!).
        let mut flat = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = flat.block();
        let body = flat.block();
        let exit = flat.block();
        let p0 = flat.param(U32, NO_ORIGIN);
        let _out = flat.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(10),
                    link_name: outside_callee,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        flat.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let pair_val = flat.op(
            body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![p0, p0],
            },
            PAIR,
            NO_ORIGIN,
        );
        let f0 = flat.op(
            body,
            OpKind::Field {
                base: pair_val,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let f1 = flat.op(
            body,
            OpKind::Field {
                base: pair_val,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        let _loop_res = flat.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(11),
                    link_name: loop_callee,
                },
                args: vec![f0, f1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        flat.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(exit, RTerm::Return(Some(p0)));
        let flat_func = flat.finish();

        let pre_est = estimate_abi_cost(&pre_func, &interns, &opts, weight);
        let flat_est = estimate_abi_cost(&flat_func, &interns, &opts, weight);

        assert_eq!(pre_est.alloc, (1, 1, 4 * weight));
        assert_eq!(flat_est.alloc, (0, 0, 0));
        assert!(pre_est
            .direct_calls
            .contains(interns.str(outside_callee).unwrap()));
        assert!(pre_est
            .direct_calls
            .contains(interns.str(loop_callee).unwrap()));
        assert!(!pre_est
            .loop_calls
            .contains(interns.str(outside_callee).unwrap()));
        assert!(pre_est
            .loop_calls
            .contains(interns.str(loop_callee).unwrap()));
        assert_eq!(pre_est.direct_calls, flat_est.direct_calls);
        assert_eq!(pre_est.loop_calls, flat_est.loop_calls);
    }

    #[test]
    fn abi_cost_recognizes_scalar_ref_box_elimination_and_invoke_calls() {
        let (interns, outside_callee, _, _, loop_callee) = test_interns();
        let opts = Opts::default();
        let weight = 24;

        // PreAbi: Slot BorrowView escapes into an `Invoke` call inside a loop.
        let mut pre = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = pre.block();
        let body = pre.block();
        let normal = pre.block();
        let unwind = pre.block();
        let exit = pre.block();
        let p0 = pre.param(U32, NO_ORIGIN);
        let cell = pre.cell(U32, true, NO_ORIGIN);
        pre.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
        pre.effect(e, OpKind::CellStore { cell, v: p0 }, NO_ORIGIN);
        pre.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let slot = pre.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let _inv = pre.invoke_op(
            body,
            crate::jir::repr::CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item(12),
                    link_name: loop_callee,
                },
                args: vec![slot],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        pre.terminate(normal, RTerm::Goto(BlockTarget::bare(header)));
        pre.terminate(unwind, RTerm::Throw(None));
        pre.terminate(exit, RTerm::Return(Some(p0)));
        let pre_func = pre.finish();

        // AbiRewritten: `slot` is only dereferenced and stored through around the flat call.
        let mut flat = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let header = flat.block();
        let body = flat.block();
        let exit = flat.block();
        let p0 = flat.param(U32, NO_ORIGIN);
        let cell = flat.cell(U32, true, NO_ORIGIN);
        flat.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
        flat.effect(e, OpKind::CellStore { cell, v: p0 }, NO_ORIGIN);
        flat.terminate(e, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(
            header,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let slot = flat.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let loaded = flat.op(body, OpKind::Deref(slot), U32, NO_ORIGIN);
        let updated = flat.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(12),
                    link_name: outside_callee,
                },
                args: vec![loaded],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        flat.effect(
            body,
            OpKind::StoreThrough {
                ptr: slot,
                v: updated,
            },
            NO_ORIGIN,
        );
        flat.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        flat.terminate(exit, RTerm::Return(Some(p0)));
        let flat_func = flat.finish();

        let pre_est = estimate_abi_cost(&pre_func, &interns, &opts, weight);
        let flat_est = estimate_abi_cost(&flat_func, &interns, &opts, weight);

        assert_eq!(pre_est.alloc, (1, 1, 4 * weight));
        assert!(pre_est
            .loop_calls
            .contains(interns.str(loop_callee).unwrap()));
        assert_eq!(flat_est.alloc, (0, 0, 0));
        assert!(flat_est
            .loop_calls
            .contains(interns.str(outside_callee).unwrap()));
    }

    #[test]
    fn abi_cost_eliminates_flat_return_spill_rebuilds_on_callee_and_caller() {
        let (interns, _, _, _, loop_callee) = test_interns();
        let opts = Opts::default();
        let weight = 24;
        let slot1 = crate::jir::repr::SpillSlot::new(1).unwrap();

        // PreAbi callee: constructs `Pair` and returns it (escapes -> 1 alloc).
        let mut pre_callee = fn_builder(vec![U32], PAIR);
        let e = FuncBuilder::ENTRY;
        let x = pre_callee.param(U32, NO_ORIGIN);
        let p = pre_callee.op(
            e,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, x],
            },
            PAIR,
            NO_ORIGIN,
        );
        pre_callee.terminate(e, RTerm::Return(Some(p)));
        let pre_callee_func = pre_callee.finish();

        // AbiRewritten callee: constructs `Pair`, unpacks fields to `Return` + `SpillWrite(1)`.
        let mut flat_callee = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let x = flat_callee.param(U32, NO_ORIGIN);
        let p = flat_callee.op(
            e,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, x],
            },
            PAIR,
            NO_ORIGIN,
        );
        let f0 = flat_callee.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let f1 = flat_callee.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        flat_callee.effect(
            e,
            OpKind::SpillWrite {
                index: slot1,
                v: f1,
            },
            NO_ORIGIN,
        );
        flat_callee.terminate(e, RTerm::Return(Some(f0)));
        let flat_callee_func = flat_callee.finish();

        // AbiRewritten caller: calls flat callee, reads `SpillRead(1)`, rebuilds `Pair`
        // (unused or field-only -> 0 allocs).
        let mut flat_caller = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let x = flat_caller.param(U32, NO_ORIGIN);
        let r0 = flat_caller.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(11),
                    link_name: loop_callee,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let r1 = flat_caller.op(e, OpKind::SpillRead(slot1), U32, NO_ORIGIN);
        let rebuilt = flat_caller.op(
            e,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![r0, r1],
            },
            PAIR,
            NO_ORIGIN,
        );
        let sum_a = flat_caller.op(
            e,
            OpKind::Field {
                base: rebuilt,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let sum_b = flat_caller.op(
            e,
            OpKind::Field {
                base: rebuilt,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        let sum = flat_caller.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum_a,
                r: sum_b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        flat_caller.terminate(e, RTerm::Return(Some(sum)));
        let flat_caller_func = flat_caller.finish();

        let pre_est = estimate_abi_cost(&pre_callee_func, &interns, &opts, weight);
        let flat_callee_est = estimate_abi_cost(&flat_callee_func, &interns, &opts, weight);
        let flat_caller_est = estimate_abi_cost(&flat_caller_func, &interns, &opts, weight);

        assert_eq!(pre_est.alloc, (1, 0, weight));
        assert_eq!(flat_callee_est.alloc, (0, 0, 0));
        assert_eq!(flat_caller_est.alloc, (0, 0, 0));
    }

    #[test]
    fn inline_cost_folds_const_branches_satisfied_asserts_deref_reborrows_and_hoisted_tables() {
        let (mut interns, long_callee, _, _, _) = test_interns();
        let bool_ty = TypeId(7);
        let mut bool_desc = int_desc(bool_ty);
        bool_desc.kind = TypeKind::Bool;
        bool_desc.js.shape = mires_object::jir::types::JsShape::Plain;
        interns.types.insert(bool_desc);
        let msg_str = interns.intern_str("entity_value");
        let opts = Opts::default();
        let empty = BTreeMap::new();

        // Baseline: simple identity returning `p0`.
        let mut b_base = fn_builder(vec![SLOT_REF], SLOT_REF);
        let p0 = b_base.param(SLOT_REF, NO_ORIGIN);
        b_base.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let f_base = b_base.finish();
        let (base_b, base_refs) = estimate_inline_cost(&f_base, &interns, &empty, &opts);

        // Const-folded `16 != 0` Switch + dead panic block calling `long_callee` + satisfied
        // `16 == 0` Assert + zero-cost `[Proj::Deref]` same-form reborrow.
        let mut b_const = fn_builder(vec![SLOT_REF], SLOT_REF);
        let e = FuncBuilder::ENTRY;
        let dead_panic = b_const.block();
        let live_bb = b_const.block();
        let p = b_const.param(SLOT_REF, NO_ORIGIN);
        let c16 = b_const.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let c0 = b_const.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let ne = b_const.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: c16,
                r: c0,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b_const.terminate(
            e,
            RTerm::Switch {
                scrut: ne,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(0, dead_panic)],
                default: BlockTarget::bare(live_bb),
            },
        );
        let _panic_call = b_const.op(
            dead_panic,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: long_callee,
                },
                args: vec![c16],
                track_caller: CallerLocation::Forward,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b_const.terminate(dead_panic, RTerm::Unreachable);
        let eq0 = b_const.op(
            live_bb,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: c16,
                r: c0,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b_const.effect(
            live_bb,
            OpKind::Assert {
                cond: eq0,
                expected: false,
                msg: crate::jir::repr::RAssertMessage::DivisionByZero(c16),
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let reborrow = b_const.op(
            live_bb,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref],
                mutable: true,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        b_const.terminate(live_bb, RTerm::Return(Some(reborrow)));
        let f_const = b_const.finish();
        let (const_b, const_refs) = estimate_inline_cost(&f_const, &interns, &empty, &opts);

        assert_eq!(
            const_b, base_b,
            "const-folded branch, satisfied assert, and identity [Deref] reborrow must match baseline"
        );
        assert_eq!(
            const_refs, base_refs,
            "dead const-folded branch must not leak callee refs or __rt"
        );

        // Large pure nested constant table (e.g. `ENTITIES: &[(&[u8], &str); N]`) must cap at
        // hoisted-reference cost rather than scaling linearly with element count.
        let mk_table_fn = |count: usize| -> Func {
            let mut b = fn_builder(vec![], PAIR);
            let entries: Vec<ConstTree> = (0..count)
                .map(|i| {
                    ConstTree::Aggregate(vec![
                        ConstTree::Slice(vec![ConstTree::Scalar {
                            bits: (i as u128) & 0xff,
                            width: IntWidth::W8,
                        }]),
                        ConstTree::Str(msg_str),
                    ])
                })
                .collect();
            let tbl = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Slice(entries)))),
                PAIR,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(tbl)));
            b.finish()
        };
        let (b_64, _) = estimate_inline_cost(&mk_table_fn(64), &interns, &empty, &opts);
        let (b_2048, _) = estimate_inline_cost(&mk_table_fn(2048), &interns, &empty, &opts);
        assert_eq!(
            b_64, b_2048,
            "hoistable pure nested constant tables must have O(1) hoisted inline cost"
        );
        assert!(b_2048 < 128, "hoisted table cost must stay tiny: {b_2048}");
    }

    const CLOSURE_TY: TypeId = TypeId(20);
    const REF_CLOSURE_TY: TypeId = TypeId(21);
    const OUTER_CLOSURE_TY: TypeId = TypeId(22);
    const CLOSURE2_TY: TypeId = TypeId(23);

    fn closure_test_interns() -> (Interns, StrId) {
        let (mut interns, opaque_callee, _, _, _) = test_interns();
        let mk_closure = |id: TypeId, hash: u64, upvars: Vec<TypeId>| -> TypeDescriptor {
            let fields: Vec<mires_object::jir::types::FieldDescriptor> = upvars
                .iter()
                .enumerate()
                .map(|(i, &ty)| mires_object::jir::types::FieldDescriptor {
                    key: FieldKey::Index(i as u32),
                    ty,
                    offset: (i * 4) as u64,
                })
                .collect();
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Closure {
                    def: item(hash).definition,
                    upvars,
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::unknown(true),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    shape: mires_object::jir::types::JsShape::PositionalFields(
                        mires_object::index_vec::IndexVec::from(fields),
                    ),
                    ..JsFacts::plain(id)
                },
            }
        };

        interns
            .types
            .insert(mk_closure(CLOSURE_TY, 200, vec![SLOT_REF]));
        let mut ref_closure_desc = int_desc(REF_CLOSURE_TY);
        ref_closure_desc.kind = TypeKind::Reference {
            pointee: CLOSURE_TY,
            mutable: true,
        };
        ref_closure_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(ref_closure_desc);
        interns
            .types
            .insert(mk_closure(OUTER_CLOSURE_TY, 201, vec![CLOSURE_TY]));
        interns
            .types
            .insert(mk_closure(CLOSURE2_TY, 202, vec![SLOT_REF, SLOT_REF]));
        (interns, opaque_callee)
    }

    #[test]
    fn abi_cost_eliminates_non_escaping_closure_and_captured_borrow_views() {
        let (interns, _) = closure_test_interns();
        let opts = Opts::default();
        let weight = 24;

        // 1. Non-escaping `Closure` aggregate holding a `BorrowView(Cell)` whose sole use is
        //    `Field(closure, 0) -> Deref`: BOTH the closure and the `BorrowView` are eliminated.
        let mut b_ok = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b_ok.param(U32, NO_ORIGIN);
        let c0 = b_ok.cell(U32, true, NO_ORIGIN);
        b_ok.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
        b_ok.effect(e, OpKind::CellStore { cell: c0, v: p0 }, NO_ORIGIN);
        let r0 = b_ok.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let cl = b_ok.op(
            e,
            OpKind::Aggregate {
                ty: CLOSURE_TY,
                variant: 0,
                active_field: None,
                fields: vec![r0],
            },
            CLOSURE_TY,
            NO_ORIGIN,
        );
        let f0 = b_ok.op(
            e,
            OpKind::Field {
                base: cl,
                variant: None,
                field: 0,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let v0 = b_ok.op(e, OpKind::Deref(f0), U32, NO_ORIGIN);
        b_ok.terminate(e, RTerm::Return(Some(v0)));
        let est_ok = estimate_abi_cost(&b_ok.finish(), &interns, &opts, weight);
        assert_eq!(
            est_ok.alloc,
            (0, 0, 0),
            "non-escaping closure + BorrowView(Cell) must report 0 net allocs"
        );

        // 2. Non-escaping `&mut Closure` rebuilt from `ClosureFlat` accessed via
        //    `BorrowView(ref_cl, [Deref, Field(0)]) -> Deref -> Deref`: 0 net allocs.
        let mut b_ref = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b_ref.param(U32, NO_ORIGIN);
        let c0 = b_ref.cell(U32, true, NO_ORIGIN);
        b_ref.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
        b_ref.effect(e, OpKind::CellStore { cell: c0, v: p0 }, NO_ORIGIN);
        let r0 = b_ref.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let cl = b_ref.op(
            e,
            OpKind::Aggregate {
                ty: CLOSURE_TY,
                variant: 0,
                active_field: None,
                fields: vec![r0],
            },
            CLOSURE_TY,
            NO_ORIGIN,
        );
        let ref_cl = b_ref.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(cl),
                path: Vec::new(),
                mutable: true,
            },
            REF_CLOSURE_TY,
            NO_ORIGIN,
        );
        let field_ptr = b_ref.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(ref_cl),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: SLOT_REF,
                    },
                ],
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let f0 = b_ref.op(e, OpKind::Deref(field_ptr), SLOT_REF, NO_ORIGIN);
        let v0 = b_ref.op(e, OpKind::Deref(f0), U32, NO_ORIGIN);
        b_ref.terminate(e, RTerm::Return(Some(v0)));
        let est_ref = estimate_abi_cost(&b_ref.finish(), &interns, &opts, weight);
        assert_eq!(
            est_ref.alloc,
            (0, 0, 0),
            "by-ref ClosureFlat accessed through [Deref, Field(0)] must report 0 net allocs"
        );

        // 3. Nested 2-level non-escaping `OuterClosure(InnerClosure(BorrowView(Cell)))`: 0 allocs.
        let mut b_nest = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b_nest.param(U32, NO_ORIGIN);
        let c0 = b_nest.cell(U32, true, NO_ORIGIN);
        b_nest.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
        b_nest.effect(e, OpKind::CellStore { cell: c0, v: p0 }, NO_ORIGIN);
        let r0 = b_nest.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let inner = b_nest.op(
            e,
            OpKind::Aggregate {
                ty: CLOSURE_TY,
                variant: 0,
                active_field: None,
                fields: vec![r0],
            },
            CLOSURE_TY,
            NO_ORIGIN,
        );
        let outer = b_nest.op(
            e,
            OpKind::Aggregate {
                ty: OUTER_CLOSURE_TY,
                variant: 0,
                active_field: None,
                fields: vec![inner],
            },
            OUTER_CLOSURE_TY,
            NO_ORIGIN,
        );
        let f_inner = b_nest.op(
            e,
            OpKind::Field {
                base: outer,
                variant: None,
                field: 0,
            },
            CLOSURE_TY,
            NO_ORIGIN,
        );
        let f_r0 = b_nest.op(
            e,
            OpKind::Field {
                base: f_inner,
                variant: None,
                field: 0,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let v0 = b_nest.op(e, OpKind::Deref(f_r0), U32, NO_ORIGIN);
        b_nest.terminate(e, RTerm::Return(Some(v0)));
        let est_nest = estimate_abi_cost(&b_nest.finish(), &interns, &opts, weight);
        assert_eq!(
            est_nest.alloc,
            (0, 0, 0),
            "nested non-escaping closures + BorrowView must report 0 net allocs"
        );
    }

    #[test]
    fn abi_cost_fails_closed_on_escaping_closure_or_extracted_borrow_view() {
        let (interns, opaque_callee) = closure_test_interns();
        let opts = Opts::default();
        let weight = 24;

        // 1. Escaping `Closure` (passed to opaque call) must fail closed: BOTH the closure
        //    `Aggregate` AND its `BorrowView` operand stay counted as escaped (2 allocs).
        let mut b_esc = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b_esc.param(U32, NO_ORIGIN);
        let c0 = b_esc.cell(U32, true, NO_ORIGIN);
        b_esc.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
        b_esc.effect(e, OpKind::CellStore { cell: c0, v: p0 }, NO_ORIGIN);
        let r0 = b_esc.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let cl = b_esc.op(
            e,
            OpKind::Aggregate {
                ty: CLOSURE_TY,
                variant: 0,
                active_field: None,
                fields: vec![r0],
            },
            CLOSURE_TY,
            NO_ORIGIN,
        );
        let f0 = b_esc.op(
            e,
            OpKind::Field {
                base: cl,
                variant: None,
                field: 0,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let _v0 = b_esc.op(e, OpKind::Deref(f0), U32, NO_ORIGIN);
        let res = b_esc.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(205),
                    link_name: opaque_callee,
                },
                args: vec![cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b_esc.terminate(e, RTerm::Return(Some(res)));
        let est_esc = estimate_abi_cost(&b_esc.finish(), &interns, &opts, weight);
        assert_eq!(
            est_esc.alloc,
            (2, 0, 2 * weight),
            "escaping closure must keep both Closure and BorrowView allocs counted"
        );

        // 2. Non-escaping 2-field closure where field 0 is only dereferenced while field 1
        //    escapes via `Field(cl, 1)` into a call: closure + field 0 eliminated, field 1 kept.
        let mut b_partial = fn_builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let p0 = b_partial.param(U32, NO_ORIGIN);
        let c0 = b_partial.cell(U32, true, NO_ORIGIN);
        let c1 = b_partial.cell(U32, true, NO_ORIGIN);
        b_partial.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
        b_partial.effect(e, OpKind::CellStore { cell: c0, v: p0 }, NO_ORIGIN);
        b_partial.effect(e, OpKind::CellAlloc(c1), NO_ORIGIN);
        b_partial.effect(e, OpKind::CellStore { cell: c1, v: p0 }, NO_ORIGIN);
        let r0 = b_partial.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let r1 = b_partial.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: Vec::new(),
                mutable: false,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let cl = b_partial.op(
            e,
            OpKind::Aggregate {
                ty: CLOSURE2_TY,
                variant: 0,
                active_field: None,
                fields: vec![r0, r1],
            },
            CLOSURE2_TY,
            NO_ORIGIN,
        );
        let f0 = b_partial.op(
            e,
            OpKind::Field {
                base: cl,
                variant: None,
                field: 0,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let v0 = b_partial.op(e, OpKind::Deref(f0), U32, NO_ORIGIN);
        let f1 = b_partial.op(
            e,
            OpKind::Field {
                base: cl,
                variant: None,
                field: 1,
            },
            SLOT_REF,
            NO_ORIGIN,
        );
        let call_r = b_partial.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(206),
                    link_name: opaque_callee,
                },
                args: vec![f1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let sum = b_partial.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v0,
                r: call_r,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b_partial.terminate(e, RTerm::Return(Some(sum)));
        let est_partial = estimate_abi_cost(&b_partial.finish(), &interns, &opts, weight);
        assert_eq!(
            est_partial.alloc,
            (1, 0, weight),
            "escaping extracted field must keep its BorrowView counted while non-escaping peer and closure eliminate"
        );
    }
}
