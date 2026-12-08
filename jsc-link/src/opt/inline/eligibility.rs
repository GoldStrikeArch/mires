//! Callee/site eligibility predicates, `#[track_caller]` forwarding, and host-boundary guards.

use std::collections::BTreeMap;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId, SourceFactId};
use crate::jir::repr::{
    Func, Op, OpKind, PassResult, PreAbi, RAssertMessage, RBlock, RBlockId, RCallee, RTerm,
    ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    CallSemantic, ConstTree, DropGlue, GlobalReference, HostPayload, TypeId,
};
use crate::jir::types::{AdtKind, IntWidth, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;

use super::super::cfg::collapse_forwarders;
use super::super::{candidates, observed_carriers, partial_escape};
use super::remap::{InternsView, Metadata};
use super::{InlineDecline, Site};

/// Counts direct non-host call sites per callee link name inside `func`.
pub(super) fn count_direct_sites<'a>(
    func: &Func,
    interns: &'a Interns,
) -> BTreeMap<&'a str, usize> {
    let mut counts: BTreeMap<&'a str, usize> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic,
                ..
            } = &op.kind
            {
                if !semantic.is_host() {
                    if let Some(name) = interns.str(*link_name) {
                        *counts.entry(name).or_default() += 1;
                    }
                }
            }
        }
    }
    counts
}

/// Whether `callee_func` directly invokes or drops any item retargeted by its caller.
pub(super) fn callee_retargets_collide(
    callee_func: &Func,
    caller_retargets: &crate::lower::CallRetargets,
) -> bool {
    callee_func.blocks.iter().any(|b| {
        b.all_ops().any(|op| match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } if !semantic.is_host() => caller_retargets.contains_key(item),
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } => caller_retargets.contains_key(&target.item),
            _ => false,
        })
    })
}

pub(super) fn has_param_carrier_mismatch(
    func: &Func,
    callee_func: &Func,
    args: &[ValueId],
) -> bool {
    use crate::jir::repr::Carrier;

    let callee_params = callee_func.params();
    if args.len() > callee_params.len() {
        return true;
    }
    for (&arg, &param) in args.iter().zip(callee_params.iter()) {
        if func.values[arg].carrier != callee_func.values[param].carrier {
            return true;
        }
    }
    for &extra_param in &callee_params[args.len()..] {
        if callee_func.values[extra_param].carrier != Carrier::Baseline {
            return true;
        }
    }
    false
}

/// Whether the callee body or call-site arguments/result cross an incompatible carrier boundary.
///
/// Splicing is allowed across matching committed representation carriers (`Baseline`, `HostString`,
/// `NativeBox`, `NativeMap`) while strictly refusing mismatched carrier edges.
pub(super) fn has_non_baseline_carrier(
    func: &Func,
    callee_func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
) -> bool {
    use crate::jir::repr::Carrier;

    let callee_params = callee_func.params();
    if args.len() > callee_params.len() {
        return true;
    }
    for (&arg, &param) in args.iter().zip(callee_params.iter()) {
        if func.values[arg].carrier != callee_func.values[param].carrier {
            return true;
        }
    }
    // Any implicit trailing parameter (e.g. `#[track_caller]` location) must remain baseline.
    for &extra_param in &callee_params[args.len()..] {
        if callee_func.values[extra_param].carrier != Carrier::Baseline {
            return true;
        }
    }
    if let Some(res) = result {
        let expected = func.values[res].carrier;
        for block in &callee_func.blocks {
            if let RTerm::Return(Some(ret_v)) = block.term {
                if callee_func.values[ret_v].carrier != expected {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a callee is the narrow iterator step whose inlining exposes scalar pointer state.
///
/// This recognizes `nth`-shaped methods structurally: `&mut` to a small struct with two live
/// fields, one integer step, and a two-variant single-payload result. It deliberately excludes
/// general iterator adapters and arbitrary ADTs; those belong to the physical ABI rather than the
/// compression-budget exception above.
pub(super) fn bounded_iterator_step(func: &Func, table: &TypeTable) -> bool {
    let self_param = match func.params() {
        [self_param] | [self_param, _] => *self_param,
        _ => return false,
    };
    let self_ty = func.values[self_param].ty;
    let Some(TypeKind::Reference {
        pointee,
        mutable: true,
    }) = table
        .get(table.peeled(self_ty))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = table
        .get(table.peeled(*pointee))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    if fields
        .iter()
        .filter(|field| !table.is_zst(field.ty))
        .count()
        != 2
    {
        return false;
    }
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    }) = table
        .get(table.peeled(func.sig.result))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    variants.len() == 2
        && variants.iter().all(|variant| {
            variant
                .fields
                .iter()
                .filter(|field| !table.is_zst(field.ty))
                .count()
                <= 1
        })
}

pub(super) const SENTINEL_ASSERT_ORIGIN: OriginId = OriginId(u32::MAX - 1);

/// Optional overflow checks are dropped at JIR encode time when `-Coverflow-checks=off`, so every
/// `OpKind::Assert` remaining in JIR is active and resolves its panic lang item from `summary.deps`.
pub(super) fn is_optional_assert(_kind: &OpKind) -> bool {
    false
}

/// Merges the panic lang-item dependency required by a callee `Assert` into the caller's
/// `ItemSummary::deps` when both sides have summaries and the lang item resolves unambiguously.
pub(super) fn try_import_assert_panic_dep(
    imported: &mut Metadata<'_>,
    provider: &Metadata<'_>,
    msg: &RAssertMessage,
) -> bool {
    let lang_fn = crate::lower::js::emit::panic_function(msg);
    let (Some(provider_summary), Some(caller_summary)) =
        (provider.summary.as_deref(), imported.summary.as_deref())
    else {
        return false;
    };
    let mut provider_matches = provider_summary
        .deps
        .iter()
        .filter(|dep| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn));
    let (Some(provider_dep), None) = (provider_matches.next(), provider_matches.next()) else {
        return false;
    };
    let caller_matches: Vec<&JsName> = caller_summary
        .deps
        .iter()
        .filter(|dep| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn))
        .collect();
    match caller_matches.as_slice() {
        [existing] => *existing == provider_dep,
        [] => {
            let dep = provider_dep.clone();
            let deps = &mut imported
                .summary
                .as_mut()
                .expect("checked Some")
                .to_mut()
                .deps;
            if !deps.contains(&dep) {
                deps.push(dep);
                deps.sort();
            }
            true
        }
        _ => false,
    }
}

pub(super) fn clean_candidate(
    mut candidate: Func,
    table: &TypeTable,
    sentinel_assert_origin: Option<OriginId>,
) -> Result<VerifiedFunc<PreAbi>, InlineDecline> {
    let has_sentinel_assert = |func: &Func| {
        sentinel_assert_origin.is_some_and(|sentinel| {
            func.blocks.iter().any(|block| {
                block
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::Assert { .. }) && op.origin == sentinel)
            })
        })
    };
    crate::profile::time("clean.collapse", || collapse_forwarders(&mut candidate));
    if !candidate.cells.is_empty() {
        crate::profile::time("clean.promote_cell", || {
            partial_escape::promote_cell_borrows(&mut candidate, table)
        });
    }
    let dce_opts = crate::opt::dce::Options::with_policy(true, true, None);
    let mut candidate_dce = candidate.clone();
    let verified_dce = if crate::profile::time("clean.dce", || {
        crate::opt::dce::run_with(&mut candidate_dce, table, &dce_opts, &mut Vec::new())
    }) {
        let carriers = observed_carriers(&candidate_dce);
        crate::profile::time("clean.verify", || {
            candidate_dce.into_verified_carriers::<PreAbi>(table, carriers)
        })
        .ok()
    } else {
        None
    };
    if let Some(verified) = verified_dce {
        if has_sentinel_assert(&verified) {
            return Err(InlineDecline::TrackCallerUnavailable);
        }
        if verified.cells.is_empty() {
            return Ok(verified);
        }
        let (verified, ()) = verified.try_pass(
            table,
            observed_carriers,
            |raw| {
                let unboxed =
                    crate::profile::time("clean.unbox", || partial_escape::unbox_cells(raw, table));
                if unboxed {
                    PassResult::Changed(())
                } else {
                    PassResult::Unchanged(())
                }
            },
            |_| InlineDecline::CleanupInvalid,
        )?;
        return Ok(verified);
    }
    if has_sentinel_assert(&candidate) {
        return Err(InlineDecline::TrackCallerUnavailable);
    }
    if !candidate.cells.is_empty() {
        crate::profile::time("clean.unbox", || {
            partial_escape::unbox_cells(&mut candidate, table)
        });
    }
    let carriers = observed_carriers(&candidate);
    crate::profile::time("clean.verify", || {
        candidate
            .into_verified_carriers::<PreAbi>(table, carriers)
            .map_err(|_| InlineDecline::CleanupInvalid)
    })
}

/// Whether a `StandardOperation` is lowered inline at the call site without emitting a JS call.
pub(super) fn is_inline_lowered_std_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    op.is_native_vec()
        || op.is_native_string()
        || op.is_fast_str_op()
        || op.is_str()
        || matches!(
            op,
            Std::StringAsStr | Std::VecAsSlice | Std::VecAsMutSlice | Std::VecLen | Std::VecIsEmpty
        )
}

/// Whether a `StandardOperation` is both lowered inline at the call site and provably non-throwing.
pub(super) fn is_pure_inline_lowered_std_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    op.is_fast_str_op()
        || matches!(
            op,
            Std::StringAsStr
                | Std::NativeStrAsStr
                | Std::NativeStrNew
                | Std::NativeStrFromStr
                | Std::NativeStrLen
                | Std::NativeStrCapacity
                | Std::NativeStrClear
                | Std::NativeVecNew
                | Std::NativeVecCapacity
                | Std::NativeVecAsPtr
                | Std::NativeVecAsMutPtr
                | Std::NativeVecAsSlice
                | Std::NativeVecAsMutSlice
                | Std::VecAsSlice
                | Std::VecAsMutSlice
                | Std::VecLen
                | Std::VecIsEmpty
                | Std::StrLen
                | Std::StrIsCharBoundary
                | Std::StrEq
                | Std::StrCmp
                | Std::StrPartialCmp
                | Std::StrIsAscii
                | Std::SliceIsAscii
        )
}

/// Whether `callee_func` is a leaf body (no non-cold JS calls outside inline-lowered std ops, and
/// no non-noop `Invoke` terminators).
pub(super) fn callee_is_inline_leaf(callee_func: &Func) -> bool {
    callee_func.blocks.iter().all(|b| {
        let cold_diverging = matches!(b.term, RTerm::Unreachable);
        let ops_leaf = cold_diverging
            || b.all_ops().all(|op| {
                !matches!(op.kind, OpKind::Call { .. })
                    || matches!(
                        op.kind,
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            ..
                        } if is_inline_lowered_std_op(std_op)
                    )
            });
        let term_leaf = match &b.term {
            RTerm::Invoke { unwind, .. } => is_noop_rethrow_block(callee_func, unwind.block),
            _ => true,
        };
        ops_leaf && term_leaf
    })
}

/// Whether `func` is a trivial single-block pure scalar/field wrapper (`<= 4` pure ops, no calls,
/// no invokes, no aggregates, no asserts) whose inlining reduces to inline JS operators or field reads.
pub(super) fn trivial_pure_leaf(func: &Func) -> bool {
    if func.blocks.len() != 1 || func.has_invoke() {
        return false;
    }
    let block = &func.blocks[RBlockId(0)];
    if block.plain_ops.len() > 4 || !matches!(block.term, RTerm::Return(_)) {
        return false;
    }
    block.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. })
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Deref(_)
                | OpKind::Field { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
    })
}

/// Returns the number of fields if `ty` is `&Location` (`file: &str | NonNull<str>, line: u32, col: u32, ZST...`).
pub(super) fn location_param_fields(table: &TypeTable, ty: TypeId) -> Option<usize> {
    let TypeKind::Reference { pointee, .. } = table.get(table.peeled(ty))?.kind else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &table.get(table.peeled(pointee))?.kind
    else {
        return None;
    };
    if fields.len() < 3 {
        return None;
    }
    let file_pointee = table.pointee(fields[0].ty)?;
    if !matches!(table.get(table.peeled(file_pointee))?.kind, TypeKind::Str) {
        return None;
    }
    for field in &fields[1..3] {
        if table.int_info(field.ty) != Some((false, 32)) {
            return None;
        }
    }
    for field in &fields[3..] {
        if !table.is_zst(field.ty) {
            return None;
        }
    }
    Some(fields.len())
}

pub(super) fn bind_caller_location_param(
    callee: &mut Func,
    site_fact: SourceFactId,
    interns: &Interns,
    origin: OriginId,
) -> Result<(), InlineDecline> {
    let Some(&last_param) = callee.params().last() else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let last_def = callee.values[last_param];
    let Some(field_count) = location_param_fields(&interns.types, last_def.ty) else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let Some(fact) = interns.source_fact(site_fact) else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let mut fields = Vec::with_capacity(field_count);
    fields.push(ConstTree::Str(fact.file));
    fields.push(ConstTree::Scalar {
        bits: u128::from(fact.line),
        bytes: 4,
    });
    fields.push(ConstTree::Scalar {
        bits: u128::from(fact.col + 1),
        bytes: 4,
    });
    fields.resize_with(field_count, || ConstTree::Unit);
    let tree = ConstTree::Reference(Box::new(ConstTree::Aggregate(fields)));
    let const_val = callee.push_value(last_def.ty, last_def.carrier, last_def.origin);
    for block in &mut callee.blocks {
        block.visit_values_mut(|v| {
            if *v == last_param {
                *v = const_val;
            }
        });
    }
    if let Some(entry) = callee.blocks.first_mut() {
        entry.plain_ops.insert(
            0,
            Op {
                result: Some(const_val),
                origin,
                kind: OpKind::Const(tree),
            },
        );
    }
    Ok(())
}

/// Which eligibility criterion admitted an inline site: the in-loop virtualizable shape may pay
/// for growth (which partial escape analysis recoups), while size-based criteria may not.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Criterion {
    SmallCallee,
    SoleCaller,
    LoopVirtualizable,
    InlineHint,
}

pub(super) fn is_noop_rethrow_block(callee: &Func, mut blk_id: RBlockId) -> bool {
    for _ in 0..4 {
        let Some(ub) = callee.blocks.get(blk_id) else {
            return false;
        };
        let ops_noop = ub.all_ops().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: crate::jir::semantic::DropGlue::None,
                    ..
                } | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::CellLoad(_)
                    | OpKind::Const(_)
                    | OpKind::Field { .. }
                    | OpKind::Cast { .. }
            )
        });
        if !ops_noop {
            return false;
        }
        match &ub.term {
            RTerm::Throw(None) => return true,
            RTerm::Goto(target) if target.block != blk_id => blk_id = target.block,
            _ => return false,
        }
    }
    false
}

/// True when every `Invoke`/`Throw` inside `callee` unwinds only through a no-op cleanup pad
/// (`DropGlue::None` + `Throw(None)`), so splicing can safely redirect unwind edges to the caller
/// (at an `Invoke` site) or strip them to `Goto(normal)` (at a non-`Invoke` site).
pub(super) fn callee_has_only_noop_invokes(callee: &Func) -> bool {
    callee
        .blocks
        .iter_enumerated()
        .all(|(block_id, b)| match &b.term {
            RTerm::Throw(Some(_)) => false,
            RTerm::Throw(None) => {
                block_id != RBlockId(0) && is_noop_rethrow_block(callee, block_id)
            }
            RTerm::Invoke { unwind, .. } => is_noop_rethrow_block(callee, unwind.block),
            _ => true,
        })
}

/// Whether `callee` can be safely spliced at an `RTerm::Invoke` call site: no `Assert`, `Zombie`,
/// value-throwing `Throw(Some(_))`, or non-trivial `Drop`/`Host` outside cold diverging blocks;
/// at most one non-cold `Call` (so splicing 1 `Invoke` yields at most 1 non-cold `Invoke`, e.g.
/// `Option::get_or_insert_with` / `Option::map` / `Option::and_then`), and any inner `Invoke`
/// unwinds only through a no-op cleanup pad (`DropGlue::None` + `Throw(None)`) that can redirect
/// straight to the caller's unwind edge.
pub(super) fn callee_invoke_safe<'a>(callee: &Func, interns: impl Into<InternsView<'a>>) -> bool {
    let interns = interns.into();
    if !callee_has_only_noop_invokes(callee) {
        return false;
    }
    let mut non_cold_calls = 0usize;
    for b in &callee.blocks {
        let cold_diverging = matches!(b.term, RTerm::Unreachable);
        for op in b.all_ops() {
            let ok = match &op.kind {
                OpKind::Assert { .. } | OpKind::Zombie(_) => false,
                OpKind::Drop {
                    glue: crate::jir::semantic::DropGlue::None,
                    ..
                } => true,
                OpKind::Drop { .. } | OpKind::Host { .. } => cold_diverging,
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if is_pure_inline_lowered_std_op(*std_op) => true,
                OpKind::Call { .. } => {
                    if cold_diverging {
                        true
                    } else {
                        non_cold_calls += 1;
                        non_cold_calls <= 1
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    cold_diverging
                        || matches!(
                            interns.str(*name).unwrap_or(""),
                            "compare_bytes"
                                | "three_way_compare"
                                | "copy_nonoverlapping"
                                | "copy"
                                | "write_bytes"
                                | "raw_eq"
                                | "ptr_metadata"
                                | "offset"
                                | "arith_offset"
                                | "slice_get_unchecked"
                                | "read_via_copy"
                                | "transmute"
                                | "transmute_unchecked"
                                | "cttz"
                                | "cttz_nonzero"
                                | "ctlz"
                                | "ctlz_nonzero"
                                | "ctpop"
                                | "bswap"
                                | "bitreverse"
                                | "rotate_left"
                                | "rotate_right"
                                | "likely"
                                | "unlikely"
                                | "select_unpredictable"
                                | "wrapping_add"
                                | "wrapping_sub"
                                | "wrapping_mul"
                                | "saturating_add"
                                | "saturating_sub"
                                | "add_with_overflow"
                                | "sub_with_overflow"
                                | "mul_with_overflow"
                                | "unchecked_add"
                                | "unchecked_sub"
                                | "unchecked_mul"
                                | "black_box"
                                | "size_of_val"
                                | "align_of_val"
                        )
                }
                _ => true,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

pub(super) fn directly_calls_self<'a>(
    func: &Func,
    interns: impl Into<InternsView<'a>>,
    self_name: &JsName,
) -> bool {
    let interns = interns.into();
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if interns.str(*link_name) == Some(self_name.as_str())
            )
        })
    })
}

/// Whether `callee`'s implicit trailing `Location` parameter has zero uses in its body.
pub(super) fn unused_caller_location(callee: &Func) -> bool {
    let Some(&last_param) = callee.params().last() else {
        return false;
    };
    !callee.blocks.iter().any(|block| {
        let mut used = false;
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if v == last_param {
                    used = true;
                }
            });
            if used {
                return true;
            }
        }
        block.term.for_each_use(|v| {
            if v == last_param {
                used = true;
            }
        });
        used
    })
}

/// Strips the dead trailing `Location` parameter from an imported `#[track_caller]` callee before splicing.
pub(super) fn strip_unused_last_param(callee: &mut Func) {
    let Some(removed) = callee.params_mut().pop() else {
        return;
    };
    callee.sig.abi.parameters = callee.sig.abi.parameters.saturating_sub(1);
    callee.sig.abi.caller_location = false;
    let mut values = std::mem::take(&mut callee.values).into_vec();
    values.remove(removed.0 as usize);
    callee.values = values.into();
    let remap_val = |v: ValueId| {
        if v.0 > removed.0 {
            ValueId(v.0 - 1)
        } else {
            v
        }
    };
    for block in &mut callee.blocks {
        for p in &mut block.params {
            *p = remap_val(*p);
        }
        for mut op in block.all_ops_mut() {
            if let Some(res) = op.result_mut() {
                *res = remap_val(*res);
            }
            op.visit_values_mut(|v| *v = remap_val(*v));
        }
        block.term.visit_values_mut(|v| *v = remap_val(*v));
    }
}

/// Whether `recv_ty` (`&mut Vec<T, Global>`) has a `Copy` primitive element whose `Vec::resize`
/// is intercepted directly by `call/native_vec.rs` (`grow-once + .fill()`).
pub(super) fn is_ta_vec_resize_receiver(interns: &Interns, recv_ty: TypeId) -> bool {
    let table = &interns.types;
    let Some(vec_ty) = table.pointee(recv_ty) else {
        return false;
    };
    let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(table, vec_ty) else {
        return false;
    };
    if crate::analysis::heap::native_vec_ta_kind(table, interns, elem_ty).is_some() {
        return true;
    }
    let Some(desc) = table.get(elem_ty) else {
        return false;
    };
    if desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.is_indirect
        || desc.js.needs_clone
    {
        return false;
    }
    let peeled = table.peeled(elem_ty);
    let Some(pdesc) = table.get(peeled) else {
        return false;
    };
    table.is_primitive_enum(peeled)
        || matches!(
            pdesc.kind,
            TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) | TypeKind::Integer { .. }
        )
}

pub(super) fn has_16_hex_hash_or_clone(s: &str) -> bool {
    if s.len() < 16 || !s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let tail = &s[16..];
    tail.is_empty()
        || tail == "$fstr"
        || tail
            .strip_prefix("$n")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn is_impl_method_tail(rest: &str, suffix: &str) -> bool {
    if let Some(hash) = rest.strip_prefix(suffix) {
        return has_16_hex_hash_or_clone(hash);
    }
    let Some((digits, hash)) = rest.split_once(suffix) else {
        return false;
    };
    let Some(digits) = digits.strip_suffix('_') else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && has_16_hex_hash_or_clone(hash)
}

pub(super) fn is_core_slice_reverse_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$slice$impl_") else {
        return false;
    };
    if let Some(hash) = rest.strip_prefix("reverse$h") {
        return has_16_hex_hash_or_clone(hash);
    }
    for sep in ["_reverse$h", "$reverse$h"] {
        if let Some((digits, hash)) = rest.split_once(sep) {
            if !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && has_16_hex_hash_or_clone(hash)
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn is_core_slice_revswap_link_name(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("core$slice$reverse$revswap$h") {
        return has_16_hex_hash_or_clone(rest);
    }
    let Some(rest) = name.strip_prefix("core$slice$impl_") else {
        return false;
    };
    is_impl_method_tail(rest, "reverse$revswap$h")
}

pub(super) fn is_core_ptr_swap_nonoverlapping_link_name(name: &str) -> bool {
    name.strip_prefix("core$ptr$swap_nonoverlapping$h")
        .is_some_and(has_16_hex_hash_or_clone)
}

pub(super) fn is_core_slice_cmp_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$slice$cmp$impl_") else {
        return false;
    };
    is_impl_method_tail(rest, "cmp$h") || is_impl_method_tail(rest, "compare$h")
}

pub(super) fn is_core_encode_utf8_const_link_name(name: &str) -> bool {
    for prefix in [
        "core$char$methods$encode_utf8_raw$h",
        "core$char$encode_utf8_raw$h",
        "core$char$methods$encode_utf8$h",
    ] {
        if name
            .strip_prefix(prefix)
            .is_some_and(has_16_hex_hash_or_clone)
        {
            return true;
        }
    }
    name.strip_prefix("core$char$methods$impl_")
        .is_some_and(|rest| is_impl_method_tail(rest, "encode_utf8$h"))
}

/// Whether `callee_func` is a non-`u8` primitive `slice::cmp` / `SliceOrd::compare` whose direct
/// lowering in `slice_ops.rs` beats inlining `core`'s generic `chaining_impl` closure wrapper.
pub(super) fn is_protected_primitive_slice_cmp(callee_func: &Func, table: &TypeTable) -> bool {
    let [a_ty, b_ty] = callee_func.sig.arguments.as_slice() else {
        return false;
    };
    let slice_elem = |ty: TypeId| -> Option<TypeId> {
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = &table.get(table.peeled(ty))?.kind
        else {
            return None;
        };
        match &table.get(table.peeled(*pointee))?.kind {
            TypeKind::Slice(elem) => Some(*elem),
            _ => None,
        }
    };
    let (Some(elem_a), Some(elem_b)) = (slice_elem(*a_ty), slice_elem(*b_ty)) else {
        return false;
    };
    // Never peel `elem_a`: a transparent newtype over a primitive integer may define custom `Ord`.
    if elem_a != elem_b {
        return false;
    }
    let Some(desc) = table.get(elem_a) else {
        return false;
    };
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.js.is_indirect
        && matches!(
            desc.kind,
            TypeKind::Char
                | TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                }
                | TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W16 | IntWidth::W32,
                }
        )
        && (!matches!(desc.kind, TypeKind::Integer { .. })
            || desc
                .js
                .int
                .is_some_and(|i| i.repr() == crate::jir::types::IntRepr::Number))
}

pub(super) fn find_value_def(func: &Func, hint_block: RBlockId, target: ValueId) -> Option<&Op> {
    if let Some(block) = func.blocks.get(hint_block) {
        if let Some(op) = block.all_ops().find(|op| op.result == Some(target)) {
            return Some(op);
        }
    }
    func.blocks
        .iter()
        .flat_map(RBlock::all_ops)
        .find(|op| op.result == Some(target))
}

pub(super) fn is_const_char_arg(func: &Func, hint_block: RBlockId, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let Some(op) = find_value_def(func, hint_block, v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    crate::jir::semantic::CastKind::Subtype | crate::jir::semantic::CastKind::IntToInt,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(src),
                path,
                ..
            } if path.is_empty() => v = *src,
            OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }) => {
                return u32::try_from(*bits).ok().and_then(char::from_u32).is_some();
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn is_str_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
            if matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Str)
            )
    )
}

pub(super) fn is_immut_byte_slice_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
        )
    )
}

pub(super) fn traces_to_str_ptr(
    func: &Func,
    table: &TypeTable,
    hint_block: RBlockId,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        if is_str_ptr_ty(table, func.values[v].ty) {
            return true;
        }
        let Some(op) = find_value_def(func, hint_block, v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    crate::jir::semantic::CastKind::Transmute
                    | crate::jir::semantic::CastKind::PointerCoercion
                    | crate::jir::semantic::CastKind::PtrToPtr
                    | crate::jir::semantic::CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(src),
                ..
            }
            | OpKind::RawView {
                root: crate::jir::repr::Root::Value(src),
                ..
            } => v = *src,
            OpKind::SliceView { ptr, .. } => v = *ptr,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Offset,
                l: src,
                ..
            } => v = *src,
            _ => return false,
        }
    }
    is_str_ptr_ty(table, func.values[v].ty)
}

pub(super) fn site_has_str_derived_byte_slice_arg(
    func: &Func,
    table: &TypeTable,
    site: &Site,
) -> bool {
    let Some(op) = func
        .blocks
        .get(site.block)
        .and_then(|block| block.op(site.op))
    else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    args.iter().any(|&arg| {
        is_immut_byte_slice_ref_ty(table, func.values[arg].ty)
            && traces_to_str_ptr(func, table, site.block, arg)
    })
}

/// Rewrites implicit `#[track_caller]` forwarding ops in `callee` to the call-site
/// `SourceFactId`.
pub(super) fn rewrite_forwarded_track_caller(
    callee: &mut Func,
    site_fact: SourceFactId,
    items: &ItemIndex,
    interns: &Interns,
) {
    for block in &mut callee.blocks {
        for mut op in block.all_ops_mut() {
            let Some(throwing) = op.as_throwing_mut() else {
                continue;
            };
            match throwing {
                ThrowingOpMut::Call {
                    track_caller: tc @ CallerLocation::Forward,
                    ..
                } => {
                    *tc = CallerLocation::Site(site_fact);
                }
                ThrowingOpMut::Call {
                    callee: RCallee::Direct { item, .. },
                    track_caller: tc @ CallerLocation::None,
                    ..
                } => {
                    if items.get(item).is_some_and(|entry| entry.caller_location) {
                        *tc = CallerLocation::Site(site_fact);
                    }
                }
                ThrowingOpMut::Intrinsic {
                    name,
                    track_caller: tc @ (CallerLocation::None | CallerLocation::Forward),
                    ..
                } if interns.str(*name) == Some("caller_location") => {
                    *tc = CallerLocation::Site(site_fact);
                }
                ThrowingOpMut::Assert {
                    track_caller: tc @ (CallerLocation::None | CallerLocation::Forward),
                    ..
                } => {
                    *tc = CallerLocation::Site(site_fact);
                }
                _ => {}
            }
        }
    }
}

pub(super) fn const_item_refs(tree: &ConstTree, interns: &Interns, target: &str) -> usize {
    match tree {
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => fields
            .iter()
            .map(|field| const_item_refs(field, interns, target))
            .sum(),
        ConstTree::Reference(inner) => const_item_refs(inner, interns, target),
        ConstTree::Dyn { data, vtable, .. } => {
            const_item_refs(data, interns, target)
                + usize::from(interns.str(*vtable) == Some(target))
        }
        ConstTree::Global {
            target: GlobalReference::Function(item),
            ..
        } => usize::from(interns.str(item.link_name) == Some(target)),
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            ..
        }
        | ConstTree::StaticField { target: stat, .. }
        | ConstTree::StaticSlice { target: stat, .. } => {
            usize::from(interns.str(stat.link_name) == Some(target))
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global {
            target: GlobalReference::Type(_),
            ..
        } => 0,
    }
}

pub(super) fn count_item_refs(func: &Func, interns: &Interns, target: &str) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .map(|op| match &op.kind {
            OpKind::Const(tree) => const_item_refs(tree, interns, target),
            OpKind::Drop {
                glue: DropGlue::Direct(d),
                ..
            } => usize::from(interns.str(d.link_name) == Some(target)),
            OpKind::Intrinsic {
                fallback: Some(d), ..
            } => usize::from(interns.str(d.link_name) == Some(target)),
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } => usize::from(interns.str(*link_name) == Some(target)),
            _ => 0,
        })
        .sum()
}

pub(super) fn is_host_boundary_op<'a>(
    kind: &OpKind,
    interns: impl Into<InternsView<'a>>,
    speed: bool,
) -> bool {
    let interns = interns.into();
    match kind {
        OpKind::Host { payload, .. }
        | OpKind::Call {
            semantic: CallSemantic::Host(payload),
            ..
        } => !independent_host(payload, interns, speed),
        _ => false,
    }
}

pub(super) fn callee_has_host_boundary<'a>(
    callee: &Func,
    interns: impl Into<InternsView<'a>>,
    speed: bool,
) -> bool {
    let interns = interns.into();
    callee
        .blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .any(|op| is_host_boundary_op(&op.kind, interns, speed))
}

/// Whether `func` unconditionally diverges (has zero `RTerm::Return` blocks).
pub(super) fn callee_always_diverges(func: &Func) -> bool {
    !func
        .blocks
        .iter()
        .any(|block| matches!(block.term, RTerm::Return(_)))
}

/// Marks blocks in `func` from which neither any `RTerm::Return` nor any loop block in `looping`
/// is reachable. Every execution path from such a block is finite, acyclic, and guaranteed to
/// terminate in `Unreachable` or `Throw` (cold panic/error-formatting paths).
pub(super) fn cold_diverging_blocks(
    func: &Func,
    looping: &rcgjs_object::index_vec::IndexVec<RBlockId, bool>,
) -> rcgjs_object::index_vec::IndexVec<RBlockId, bool> {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut reaches_live = vec![false; n];
    let mut work: Vec<usize> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        let i = block_id.0 as usize;
        if matches!(block.term, RTerm::Return(_)) || looping.get(block_id).copied().unwrap_or(false)
        {
            reaches_live[i] = true;
            work.push(i);
        }
        for succ in block.term.successors() {
            let s = succ.0 as usize;
            if s < n {
                preds[s].push(i);
            }
        }
    }
    while let Some(cur) = work.pop() {
        for &pred in &preds[cur] {
            if !reaches_live[pred] {
                reaches_live[pred] = true;
                work.push(pred);
            }
        }
    }
    rcgjs_object::index_vec::IndexVec::from(
        reaches_live
            .into_iter()
            .map(|live| !live)
            .collect::<Vec<_>>(),
    )
}

/// Whether `callee` invokes the raw allocator directly (`__rust_alloc`/`__rust_realloc`/
/// `__rust_dealloc`, `__rt.{alloc,alloc_zeroed,realloc,dealloc}`, or
/// `alloc::alloc::{alloc,alloc_zeroed,realloc,dealloc,Global::*}`).
pub(super) fn is_direct_alloc_call<'a>(
    callee: &RCallee,
    interns: impl Into<InternsView<'a>>,
) -> bool {
    let interns = interns.into();
    match callee {
        RCallee::Runtime { member, .. } => matches!(
            interns.str(*member).unwrap_or(""),
            "alloc" | "alloc_zeroed" | "realloc" | "dealloc"
        ),
        RCallee::Foreign { symbol, .. } => {
            let sym = interns.str(*symbol).unwrap_or("");
            (sym.contains("__rust_alloc") && !sym.contains("__rust_alloc_error_handler"))
                || sym.contains("__rust_realloc")
                || sym.contains("__rust_dealloc")
        }
        RCallee::Direct { link_name, .. } => {
            let name = interns.str(*link_name).unwrap_or("");
            (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
                || name.contains("__rust_realloc")
                || name.contains("__rust_dealloc")
                || name.starts_with("alloc$alloc$alloc$")
                || name.starts_with("alloc$alloc$alloc_zeroed$")
                || name.starts_with("alloc$alloc$realloc$")
                || name.starts_with("alloc$alloc$dealloc$")
                || (name.starts_with("alloc$alloc$")
                    && (name.contains("alloc_impl")
                        || name.contains("grow_impl")
                        || name.contains("_allocate$")
                        || name.contains("_grow$")))
        }
        _ => false,
    }
}

/// These dynamic markers have no item-owned template, helper bindings, or scheduling state.
pub(super) fn independent_host<'a>(
    payload: &HostPayload,
    interns: impl Into<InternsView<'a>>,
    speed: bool,
) -> bool {
    let interns = interns.into();
    match payload {
        HostPayload::Marker {
            section, helpers, ..
        } if helpers.is_empty() => {
            let Some(marker) = interns
                .str(*section)
                .and_then(|section| section.strip_prefix("rcgjs.host."))
            else {
                return false;
            };
            mires_jsast::host::HostOperation::from_marker(marker).is_some()
                || matches!(
                    marker,
                    "objlit"
                        | "arrlit"
                        | "slotget"
                        | "slotset"
                        | "propget"
                        | "propset"
                        | "rawtojs"
                        | "rawfromjs"
                )
                || (speed
                    && matches!(
                        marker,
                        "read"
                            | "add"
                            | "iserror"
                            | "throw"
                            | "badread"
                            | "base64url"
                            | "base64urlnative"
                            | "base64urlsupported"
                            | "boxval"
                            | "vecarr"
                    ))
        }
        HostPayload::Block(_) | HostPayload::Map { .. } if speed => true,
        HostPayload::Extern(bytes_id) if speed => interns
            .bytes(*bytes_id)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .and_then(|text| crate::descriptor::Descriptor::decode(text).ok())
            .is_some_and(|desc| desc.root() != crate::descriptor::Root::Module),
        _ => false,
    }
}

/// Whether a value of `ty` is something the escape analysis could scalarize at some variant —
/// the briefs' "virtualizable" (an `Option` return counts through its `Some`), or a reference
/// `&T`/`&mut T` to a scalar or virtualizable target.
pub(super) fn virtualizable(
    table: &crate::jir::TypeTable,
    ty: crate::jir::semantic::TypeId,
) -> bool {
    let mut cur = table.peeled(ty);
    let mut is_ref = false;
    for _ in 0..8 {
        if let Some(TypeKind::Reference { pointee, .. }) =
            table.get(cur).map(|descriptor| &descriptor.kind)
        {
            is_ref = true;
            cur = table.peeled(*pointee);
        } else {
            break;
        }
    }
    if candidates::variant_shape(table, cur, 0).is_some()
        || candidates::variant_shape(table, cur, 1).is_some()
    {
        return true;
    }
    if is_ref {
        if let Some(descriptor) = table.get(cur) {
            return descriptor.layout.is_sized()
                && !descriptor.layout.is_zst()
                && matches!(
                    descriptor.kind,
                    TypeKind::Integer { .. }
                        | TypeKind::Bool
                        | TypeKind::Float { .. }
                        | TypeKind::Char
                        | TypeKind::RawPointer { .. }
                );
        }
    }
    false
}
