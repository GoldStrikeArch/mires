//! Structural verification for [`AnchoredWitness::SliceCursorLoop`] and
//! [`AnchoredWitness::LoopVersioned`].

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::repr::{
    BlockTarget, Carrier, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree};
use crate::jir::types::TypeKind;

use super::super::cfg::Cfg;
use super::anchored::{AnchoredWitness, WitnessCheckCx};
use super::WitnessFailure;

/// Structural verification for [`AnchoredWitness::SliceCursorLoop`].
pub(super) fn check_slice_cursor_loop(
    cx: &WitnessCheckCx<'_>,
    witness: &AnchoredWitness,
) -> Result<(), WitnessFailure> {
    let &AnchoredWitness::SliceCursorLoop {
        preheader,
        header,
        direct,
        body,
        exit,
        source,
        len,
        bound_len,
        cursor,
        body_cursor,
        next,
    } = witness
    else {
        unreachable!("called only for SliceCursorLoop");
    };
    let (func, table) = (cx.func, cx.table);
    let req = |ok: bool, msg| {
        ok.then_some(())
            .ok_or(WitnessFailure::SliceCursorInvalid(msg))
    };
    for blk in [preheader, header, direct, body, exit] {
        if func.blocks.get(blk).is_none() {
            return Err(WitnessFailure::MissingBlock(blk));
        }
    }
    if [source, len, bound_len, cursor, body_cursor, next]
        .iter()
        .any(|v| (v.0 as usize) >= func.values.len())
    {
        return Err(WitnessFailure::OperandsOutOfRange);
    }
    let doms = &cx.cfg().doms;
    req(
        doms.dominates(preheader, header) && doms.dominates(header, direct),
        "dominance violated",
    )?;
    let src_def = &func.values[source];
    let src_mut = match table.get(src_def.ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, mutable })
            if src_def.carrier == Carrier::Baseline
                && matches!(
                    table.get(*pointee).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem))
                        if table
                            .get(table.peeled(*elem))
                            .is_some_and(|d| d.layout.is_sized() && !d.layout.is_zst())
                ) =>
        {
            *mutable
        }
        _ => {
            return Err(WitnessFailure::SliceCursorInvalid(
                "source is not a non-ZST slice reference",
            ))
        }
    };
    let (h_blk, cursor_pos) =
        cx.def_use()
            .param_site(cursor)
            .ok_or(WitnessFailure::SliceCursorInvalid(
                "cursor is not a block parameter",
            ))?;
    req(
        h_blk == header && header.0 != 0,
        "cursor is not a non-entry header param",
    )?;
    let cursor_ty = func.values[cursor].ty;
    req(
        table.int_info(cursor_ty).is_some() && cx.unsigned_bits(len).is_some(),
        "non-integer cursor/len",
    )?;

    let incoming = Cfg::incoming_edges(func);
    let (mut saw_preheader, mut saw_backedge) = (false, false);
    for &(pred, args) in &incoming[header.0 as usize] {
        let &arg = args
            .get(cursor_pos)
            .ok_or(WitnessFailure::SliceCursorInvalid(
                "header edge missing cursor arg",
            ))?;
        if doms.dominates(header, pred) {
            saw_backedge = true;
            req(
                cx.peel(arg) == cx.peel(next),
                "backedge does not pass cursor next",
            )?;
        } else {
            req(pred == preheader, "header has non-preheader entry edge")?;
            saw_preheader = true;
            req(
                matches!(
                    cx.def_kind(cx.peel(arg)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                ),
                "preheader does not initialize cursor to 0",
            )?;
        }
    }
    req(
        saw_preheader && saw_backedge,
        "header lacks preheader or backedge",
    )?;

    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &func.blocks[header].term
    else {
        return Err(WitnessFailure::SliceCursorInvalid(
            "header does not terminate in Switch",
        ));
    };
    req(
        default.block == direct
            && default.args.as_slice() == [cursor]
            && cases.len() == 1
            && cases[0].value == 0
            && cases[0].target.block == exit
            && matches!(
                cx.def_kind(*scrut),
                Some(OpKind::Binary { op: BinaryOp::Lt, l, r, ty })
                    if *l == cursor && *r == bound_len && *ty == cursor_ty
            ),
        "header Switch does not match Lt(cursor, bound_len) cursor loop",
    )?;
    req(
        bound_len == len
            || matches!(
                cx.def_kind(bound_len),
                Some(OpKind::Cast { kind: CastKind::IntToInt, v, from, to })
                    if *v == len && matches!(table.int_info(*from), Some((false, _))) && *to == cursor_ty
            ),
        "bound_len is not len or IntToInt cast of len",
    )?;

    let direct_blk = &func.blocks[direct];
    req(
        direct_blk.params.as_slice() == [body_cursor]
            && matches!(&direct_blk.term, RTerm::Goto(target) if target.block == body),
        "direct block signature or target does not match cursor loop",
    )?;
    req(
        direct_blk.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::BorrowView { root: Root::Value(r), path, mutable }
                    if *mutable == src_mut
                        && cx.peel(*r) == cx.peel(source)
                        && matches!(path.as_slice(), [Proj::Deref, Proj::Index(i)] if *i == body_cursor)
            )
        }),
        "direct block does not borrow source[body_cursor]",
    )?;
    req(
        direct_blk.plain_ops.iter().any(|op| {
            op.result == Some(next)
                && matches!(
                    &op.kind,
                    OpKind::Binary { op: BinaryOp::Add | BinaryOp::AddUnchecked, l, r, ty }
                        if *l == body_cursor
                            && *ty == cursor_ty
                            && matches!(cx.def_kind(cx.peel(*r)), Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. })))
                )
        }),
        "direct block does not compute next = body_cursor + 1",
    )
}

struct LoopVersionSpec<'a> {
    guard_blocks: &'a [RBlockId],
    fast_entry: RBlockId,
    fast_header: RBlockId,
    slow_entry: RBlockId,
    slow_header: RBlockId,
    block_pairs: &'a [(RBlockId, RBlockId)],
}

struct VersionBijections {
    fast_to_slow_blk: BTreeMap<RBlockId, RBlockId>,
    slow_seen: BTreeSet<RBlockId>,
    fast_to_slow_val: BTreeMap<ValueId, ValueId>,
    slow_defined_vals: BTreeSet<ValueId>,
}

impl VersionBijections {
    fn map_val(&self, v: ValueId) -> Result<ValueId, WitnessFailure> {
        if let Some(&mapped) = self.fast_to_slow_val.get(&v) {
            Ok(mapped)
        } else if self.slow_defined_vals.contains(&v) {
            Err(WitnessFailure::LoopVersioned(
                "fast loop references value defined inside slow loop",
            ))
        } else {
            Ok(v)
        }
    }

    fn check_op_iso(&self, opf: &Op, ops: &Op) -> Result<(), WitnessFailure> {
        lv_req(
            opf.origin == ops.origin,
            "paired ops differ in diagnostic origin",
        )?;
        let mut remapped = opf.kind.clone();
        let mut err: Option<WitnessFailure> = None;
        remapped.visit_values_mut(|v| {
            if err.is_none() {
                match self.map_val(*v) {
                    Ok(m) => *v = m,
                    Err(e) => err = Some(e),
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        lv_req(remapped == ops.kind, "paired ops are not isomorphic")
    }

    fn check_target_iso(&self, tf: &BlockTarget, ts: &BlockTarget) -> Result<(), WitnessFailure> {
        let mapped_blk = self
            .fast_to_slow_blk
            .get(&tf.block)
            .copied()
            .unwrap_or(tf.block);
        lv_req(
            mapped_blk == ts.block && tf.args.len() == ts.args.len(),
            "paired terminator targets do not match",
        )?;
        if !self.fast_to_slow_blk.contains_key(&tf.block) {
            lv_req(
                !self.slow_seen.contains(&tf.block),
                "fast loop edge jumps directly into slow loop",
            )?;
        }
        for (&af, &as_) in tf.args.iter().zip(ts.args.iter()) {
            lv_req(
                self.map_val(af)? == as_,
                "paired terminator edge args do not match",
            )?;
        }
        Ok(())
    }
}

fn lv_req(ok: bool, msg: &'static str) -> Result<(), WitnessFailure> {
    ok.then_some(()).ok_or(WitnessFailure::LoopVersioned(msg))
}

/// Structural equivalence verification for [`AnchoredWitness::LoopVersioned`].
pub(super) fn check_loop_versioned(
    cx: &WitnessCheckCx<'_>,
    witness: &AnchoredWitness,
) -> Result<(), WitnessFailure> {
    let AnchoredWitness::LoopVersioned {
        guard_blocks,
        fast_entry,
        fast_header,
        slow_entry,
        slow_header,
        block_pairs,
    } = witness
    else {
        unreachable!("called only for LoopVersioned");
    };
    let spec = LoopVersionSpec {
        guard_blocks,
        fast_entry: *fast_entry,
        fast_header: *fast_header,
        slow_entry: *slow_entry,
        slow_header: *slow_header,
        block_pairs,
    };
    let func = cx.func;
    let guard_set = verify_versioned_guards(cx, &spec)?;
    verify_versioned_entries(func, &spec)?;
    let bijections = build_versioned_bijections(func, &spec, &guard_set)?;
    verify_versioned_isomorphism(func, &spec, &bijections)
}

fn verify_versioned_guards(
    cx: &WitnessCheckCx<'_>,
    spec: &LoopVersionSpec<'_>,
) -> Result<BTreeSet<RBlockId>, WitnessFailure> {
    let func = cx.func;
    lv_req(
        !spec.guard_blocks.is_empty() && spec.guard_blocks.len() <= 16,
        "guard_blocks must have 1..=16 blocks",
    )?;
    lv_req(
        !spec.block_pairs.is_empty(),
        "block_pairs must be non-empty",
    )?;
    lv_req(
        spec.fast_header != spec.slow_header
            && spec.fast_header != spec.slow_entry
            && spec.fast_header != spec.fast_entry
            && spec.slow_header != spec.slow_entry
            && spec.slow_header != spec.fast_entry
            && spec.fast_entry != spec.slow_entry,
        "fast_entry, fast_header, slow_entry, and slow_header must be distinct",
    )?;
    let has_blk = |b: RBlockId| (b.0 as usize) < func.blocks.len();
    lv_req(
        has_blk(spec.fast_entry)
            && has_blk(spec.fast_header)
            && has_blk(spec.slow_entry)
            && has_blk(spec.slow_header),
        "header or entry block out of range",
    )?;

    let mut guard_set: BTreeSet<RBlockId> = BTreeSet::new();
    for (i, &gb) in spec.guard_blocks.iter().enumerate() {
        lv_req(has_blk(gb), "guard block out of range")?;
        lv_req(guard_set.insert(gb), "duplicate guard block")?;
        let blk = &func.blocks[gb];
        lv_req(blk.params.is_empty(), "guard block must have no params")?;
        for op in &blk.plain_ops {
            let pure_guard_op = match &op.kind {
                OpKind::Const(ConstTree::Scalar { .. }) | OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Binary { op: bop, ty, .. } => {
                    matches!(
                        bop,
                        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                    ) && matches!(cx.table.int_info(*ty), Some((false, _)))
                }
                _ => false,
            };
            lv_req(pure_guard_op, "guard block contains non-pure operation")?;
        }
        let RTerm::Switch { cases, default, .. } = &blk.term else {
            return Err(WitnessFailure::LoopVersioned(
                "guard block terminator must be Switch",
            ));
        };
        lv_req(
            cases.len() == 1
                && cases[0].value == 0
                && cases[0].target.block == spec.slow_entry
                && cases[0].target.args.is_empty(),
            "guard false edge must jump directly to slow_entry with no args",
        )?;
        if i + 1 < spec.guard_blocks.len() {
            lv_req(
                default.block == spec.guard_blocks[i + 1] && default.args.is_empty(),
                "intermediate guard default edge must jump to next guard block",
            )?;
        } else {
            lv_req(
                default.block == spec.fast_entry && default.args.is_empty(),
                "final guard default edge must jump to fast_entry with no args",
            )?;
        }
    }
    Ok(guard_set)
}

fn verify_versioned_entries(func: &Func, spec: &LoopVersionSpec<'_>) -> Result<(), WitnessFailure> {
    let fast_entry_blk = &func.blocks[spec.fast_entry];
    lv_req(
        fast_entry_blk.params.is_empty() && fast_entry_blk.plain_ops.is_empty(),
        "fast_entry must be a pure empty trampoline",
    )?;
    let RTerm::Goto(fast_goto) = &fast_entry_blk.term else {
        return Err(WitnessFailure::LoopVersioned(
            "fast_entry terminator must be Goto(fast_header)",
        ));
    };
    lv_req(
        fast_goto.block == spec.fast_header,
        "fast_entry must enter fast_header",
    )?;

    let slow_entry_blk = &func.blocks[spec.slow_entry];
    lv_req(
        slow_entry_blk.params.is_empty() && slow_entry_blk.plain_ops.is_empty(),
        "slow_entry must be a pure empty trampoline",
    )?;
    let RTerm::Goto(slow_goto) = &slow_entry_blk.term else {
        return Err(WitnessFailure::LoopVersioned(
            "slow_entry terminator must be Goto(slow_header)",
        ));
    };
    lv_req(
        slow_goto.block == spec.slow_header && slow_goto.args == fast_goto.args,
        "slow_entry must enter slow_header with identical init args",
    )
}

fn build_versioned_bijections(
    func: &Func,
    spec: &LoopVersionSpec<'_>,
    guard_set: &BTreeSet<RBlockId>,
) -> Result<VersionBijections, WitnessFailure> {
    let has_blk = |b: RBlockId| (b.0 as usize) < func.blocks.len();
    let mut fast_to_slow_blk: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut slow_seen: BTreeSet<RBlockId> = BTreeSet::new();
    for &(bf, bs) in spec.block_pairs {
        lv_req(has_blk(bf) && has_blk(bs), "paired loop block out of range")?;
        lv_req(
            bf != bs
                && !guard_set.contains(&bf)
                && !guard_set.contains(&bs)
                && bf != spec.fast_entry
                && bs != spec.fast_entry
                && bf != spec.slow_entry
                && bs != spec.slow_entry,
            "paired blocks must be distinct from guards and entries",
        )?;
        lv_req(
            fast_to_slow_blk.insert(bf, bs).is_none(),
            "duplicate fast block in block_pairs",
        )?;
        lv_req(slow_seen.insert(bs), "duplicate slow block in block_pairs")?;
    }
    lv_req(
        fast_to_slow_blk.keys().all(|bf| !slow_seen.contains(bf)),
        "fast and slow loop block sets must be disjoint",
    )?;
    lv_req(
        fast_to_slow_blk.get(&spec.fast_header) == Some(&spec.slow_header),
        "block_pairs must pair fast_header with slow_header",
    )?;

    let mut fast_to_slow_val: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut slow_defined_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut record_val_pair = |vf: ValueId, vs: ValueId| -> Result<(), WitnessFailure> {
        if vf == vs {
            return Err(WitnessFailure::LoopVersioned(
                "cloned fast value must be distinct from slow value",
            ));
        }
        if func.values.get(vf) != func.values.get(vs) {
            return Err(WitnessFailure::LoopVersioned(
                "cloned value definition type/carrier mismatch",
            ));
        }
        if fast_to_slow_val.insert(vf, vs).is_some() || !slow_defined_vals.insert(vs) {
            return Err(WitnessFailure::LoopVersioned(
                "non-bijective value pairing in cloned loop",
            ));
        }
        Ok(())
    };

    for &(bf, bs) in spec.block_pairs {
        let blk_f = &func.blocks[bf];
        let blk_s = &func.blocks[bs];
        lv_req(
            blk_f.params.len() == blk_s.params.len(),
            "paired blocks differ in param count",
        )?;
        for (&pf, &ps) in blk_f.params.iter().zip(blk_s.params.iter()) {
            record_val_pair(pf, ps)?;
        }
        lv_req(
            blk_f.plain_ops.len() == blk_s.plain_ops.len(),
            "paired blocks differ in plain_ops count",
        )?;
        for (opf, ops) in blk_f.plain_ops.iter().zip(blk_s.plain_ops.iter()) {
            match (opf.result, ops.result) {
                (Some(vf), Some(vs)) => record_val_pair(vf, vs)?,
                (None, None) => {}
                _ => {
                    return Err(WitnessFailure::LoopVersioned(
                        "paired ops differ in result presence",
                    ));
                }
            }
        }
        match (blk_f.term.invoke_op(), blk_s.term.invoke_op()) {
            (Some(opf), Some(ops)) => match (opf.result(), ops.result()) {
                (Some(vf), Some(vs)) => record_val_pair(vf, vs)?,
                (None, None) => {}
                _ => {
                    return Err(WitnessFailure::LoopVersioned(
                        "paired invoke ops differ in result presence",
                    ));
                }
            },
            (None, None) => {}
            _ => {
                return Err(WitnessFailure::LoopVersioned(
                    "paired blocks differ in Invoke terminator",
                ));
            }
        }
    }

    Ok(VersionBijections {
        fast_to_slow_blk,
        slow_seen,
        fast_to_slow_val,
        slow_defined_vals,
    })
}

fn verify_versioned_isomorphism(
    func: &Func,
    spec: &LoopVersionSpec<'_>,
    bij: &VersionBijections,
) -> Result<(), WitnessFailure> {
    for &(bf, bs) in spec.block_pairs {
        let blk_f = &func.blocks[bf];
        let blk_s = &func.blocks[bs];
        for (opf, ops) in blk_f.plain_ops.iter().zip(blk_s.plain_ops.iter()) {
            bij.check_op_iso(opf, ops)?;
        }
        match (&blk_f.term, &blk_s.term) {
            (RTerm::Goto(tf), RTerm::Goto(ts)) => bij.check_target_iso(tf, ts)?,
            (
                RTerm::Switch {
                    scrut: sf,
                    scrut_ty: stf,
                    cases: cf,
                    default: df,
                },
                RTerm::Switch {
                    scrut: ss,
                    scrut_ty: sts,
                    cases: cs,
                    default: ds,
                },
            ) => {
                lv_req(
                    bij.map_val(*sf)? == *ss && stf == sts && cf.len() == cs.len(),
                    "paired Switch terminators do not match",
                )?;
                for (case_f, case_s) in cf.iter().zip(cs.iter()) {
                    lv_req(
                        case_f.value == case_s.value,
                        "paired Switch case values do not match",
                    )?;
                    bij.check_target_iso(&case_f.target, &case_s.target)?;
                }
                bij.check_target_iso(df, ds)?;
            }
            (
                RTerm::Invoke {
                    op: opf,
                    normal: nf,
                    unwind: uf,
                },
                RTerm::Invoke {
                    op: ops,
                    normal: ns,
                    unwind: us,
                },
            ) => {
                bij.check_op_iso(opf.as_ref(), ops.as_ref())?;
                bij.check_target_iso(nf, ns)?;
                bij.check_target_iso(uf, us)?;
            }
            (RTerm::Return(vf), RTerm::Return(vs)) | (RTerm::Throw(vf), RTerm::Throw(vs)) => {
                match (vf, vs) {
                    (Some(a), Some(b)) => {
                        lv_req(bij.map_val(*a)? == *b, "paired Return/Throw values differ")?
                    }
                    (None, None) => {}
                    _ => {
                        return Err(WitnessFailure::LoopVersioned(
                            "paired Return/Throw operand presence differs",
                        ));
                    }
                }
            }
            (RTerm::Unreachable, RTerm::Unreachable) => {}
            _ => {
                return Err(WitnessFailure::LoopVersioned(
                    "paired block terminators differ in kind",
                ));
            }
        }
    }
    Ok(())
}
