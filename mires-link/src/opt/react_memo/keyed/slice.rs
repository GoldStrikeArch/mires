//! Shared keyed-site slicing helpers: small-integer key unstringification, fresh `ObjLit`
//! absorption, dep-leaf classification, guarded empty-container SESE loop sinking (B3),
//! external dep resolution, and constant-leaf `Switch` diamond peeling.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, ConstTree, DropGlue, StandardOperation, TypeId,
};
use mires_object::jir::types::{IntWidth, TypeKind, TypeTable};

use crate::analysis::heap::HeapPlan;
use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::cfg::Cfg;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::super::analysis::{
    eq_class_of_with_rcfree, is_react_element_ctor_call, ty_needs_effective_drop, EqClass,
    ProgramReactFacts,
};
use super::super::callbacks::static_str_of;
use super::super::common::{
    build_defs_and_uses, const_u32_val, is_direct_react_hook_call, is_jsx_element_creation_call,
    is_mut_ref_or_mut_ptr, single_non_zst_field, type_may_contain_host_handle, DefsAndUses,
};
use super::super::mutable_box::BoxReadCheckCtx;
use super::super::read_only::is_effectively_noop_drop_with_rcfree;
use super::callee_scopes::{check_region_pure_and_collect_inputs, RegionPurityInput};
use super::discover::peel_copy_move_wrappers;
use super::{
    ConstLeafKey, FuncMutInfo, KeyedDep, KeyedProgramEnv, PlannedDiamondArmTag, SunkGuardedRegion,
};

#[derive(Clone, Copy)]
pub(super) struct SliceFuncCtx<'a> {
    pub(super) func: &'a Func,
    pub(super) interns: &'a Interns,
    pub(super) items: &'a ItemIndex,
    pub(super) du: &'a DefsAndUses,
    pub(super) mut_info: &'a FuncMutInfo,
    pub(super) doms: &'a Dominators,
    pub(super) heap: &'a HeapPlan,
    pub(super) facts: &'a ProgramReactFacts,
}

pub(super) struct SliceWindowChecks<'a, F, G> {
    pub(super) is_in_window: &'a F,
    pub(super) is_noop_drop_loc: &'a G,
    pub(super) claimed: &'a BTreeSet<(RBlockId, usize)>,
    pub(super) key_protected: &'a BTreeSet<(RBlockId, usize)>,
}

fn is_plain_small_int_scalar(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    desc.js.transparent.is_none()
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.needs_drop()
        && !desc.js.needs_clone
        && !desc.js.is_indirect
        && desc.js.pointer_form().is_none()
        && matches!(
            desc.kind,
            TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                ..
            }
        )
}

fn is_static_empty_str(func: &Func, interns: &Interns, du: &DefsAndUses, mut v: ValueId) -> bool {
    let types = &interns.types;
    for _ in 0..8 {
        if static_str_of(func, interns, &du.defs, v).as_deref() == Some("") {
            return true;
        }
        let Some((bi, oi)) = du.defs[v] else {
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((fi, _)) = single_non_zst_field(types, func.values[v].ty) else {
                    return false;
                };
                let Some(&f) = fields.get(fi as usize) else {
                    return false;
                };
                v = f;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. }
                if args.len() == 1
                    && matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) =>
            {
                v = args[0];
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn try_absorb_fresh_objlit_with_propsets<F, G>(
    ctx: &SliceFuncCtx<'_>,
    checks: &SliceWindowChecks<'_, F, G>,
    v: ValueId,
    slice_set: &mut BTreeSet<(RBlockId, usize)>,
    worklist: &mut Vec<ValueId>,
) -> bool
where
    F: Fn(RBlockId, usize) -> bool,
    G: Fn(RBlockId, usize) -> bool,
{
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let mut_info = ctx.mut_info;
    let doms = ctx.doms;
    let is_in_window = checks.is_in_window;
    let is_noop_drop_loc = checks.is_noop_drop_loc;

    if du.term_uses[v] {
        return false;
    }
    let Some((def_bi, def_oi)) = du.defs[v] else {
        return false;
    };
    if !is_in_window(def_bi, def_oi)
        || checks.claimed.contains(&(def_bi, def_oi))
        || checks.key_protected.contains(&(def_bi, def_oi))
        || def_oi == func.blocks[def_bi].plain_ops.len()
    {
        return false;
    }
    let Some(def_op) = func.blocks[def_bi].op(def_oi) else {
        return false;
    };
    if call_host_intrinsic(def_op, interns) != Some(HostIntrinsic::ObjLit) {
        return false;
    }

    let mut mut_locs_set: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut prop_args: Vec<ValueId> = Vec::new();
    for &(mb, mo) in &mut_info.val_mut_locs[v] {
        if !doms.is_reachable(mb) || slice_set.contains(&(mb, mo)) {
            continue;
        }
        if !is_in_window(mb, mo)
            || checks.claimed.contains(&(mb, mo))
            || checks.key_protected.contains(&(mb, mo))
            || mo == func.blocks[mb].plain_ops.len()
        {
            return false;
        }
        let Some(mop) = func.blocks[mb].op(mo) else {
            return false;
        };
        if call_host_intrinsic(mop, interns) != Some(HostIntrinsic::PropSet) || mop.result.is_some()
        {
            return false;
        }
        let OpKind::Call { args, .. } = &mop.kind else {
            return false;
        };
        if args.len() != 3 || peel_copy_move_wrappers(func, interns, &du.defs, args[0]) != v {
            return false;
        }
        mut_locs_set.insert((mb, mo));
        prop_args.push(args[1]);
        prop_args.push(args[2]);
    }
    if mut_locs_set.is_empty() {
        return false;
    }

    let mut alias_locs: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for &(ub, uo) in &du.uses[v] {
        if !doms.is_reachable(ub)
            || slice_set.contains(&(ub, uo))
            || mut_locs_set.contains(&(ub, uo))
            || is_noop_drop_loc(ub, uo)
        {
            continue;
        }
        if !is_in_window(ub, uo)
            || checks.claimed.contains(&(ub, uo))
            || checks.key_protected.contains(&(ub, uo))
            || uo == func.blocks[ub].plain_ops.len()
        {
            return false;
        }
        let Some(uop) = func.blocks[ub].op(uo) else {
            return false;
        };
        if !matches!(uop.kind, OpKind::Copy(_) | OpKind::Move(_)) {
            return false;
        }
        let Some(ures) = uop.result else {
            return false;
        };
        if du.term_uses[ures]
            || !du.uses[ures].iter().all(|&(ab, ao)| {
                !doms.is_reachable(ab)
                    || slice_set.contains(&(ab, ao))
                    || mut_locs_set.contains(&(ab, ao))
                    || is_noop_drop_loc(ab, ao)
            })
        {
            return false;
        }
        alias_locs.insert((ub, uo));
    }

    slice_set.insert((def_bi, def_oi));
    for loc in mut_locs_set {
        slice_set.insert(loc);
    }
    for loc in alias_locs {
        slice_set.insert(loc);
    }
    def_op.kind.for_each_use(|u| worklist.push(u));
    worklist.extend(prop_args);
    true
}

/// Inspects a straight-line pure direct callee (such as `JsValue::add` or `JsString::from_host`)
/// to see if it performs `HostIntrinsic::Add(p0, p1)` or `IntToString(p0)` / `String(p0)` on its
/// params. Walks reachable `Goto` / `Invoke.normal` chains (ignoring dead unwind blocks) and up to
/// 3 thin wrapper hops.
fn callee_small_int_stringify_arg(
    env: &KeyedProgramEnv<'_>,
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    callee_name: &str,
    args: &[ValueId],
    depth: u8,
) -> Option<ValueId> {
    if depth >= 3 {
        return None;
    }
    let cname = JsName::new(callee_name.to_owned());
    let cfunc = env.funcs.get(&cname)?.as_ref().ok()?;
    let cinterns = env.table.get(&cname)?.jir.interns()?;
    let mut cur_bb = RBlockId(0);
    let mut visited_bbs: BTreeSet<RBlockId> = BTreeSet::new();
    let ret_v = loop {
        if !visited_bbs.insert(cur_bb) || visited_bbs.len() > 16 {
            return None;
        }
        match &cfunc.blocks[cur_bb].term {
            RTerm::Return(Some(rv)) => break *rv,
            RTerm::Goto(t) if t.args.is_empty() && cfunc.blocks[t.block].params.is_empty() => {
                cur_bb = t.block;
            }
            RTerm::Invoke { normal, .. }
                if normal.args.is_empty() && cfunc.blocks[normal.block].params.is_empty() =>
            {
                cur_bb = normal.block;
            }
            _ => return None,
        }
    };
    let cdu = build_defs_and_uses(cfunc);
    let params = &cfunc.blocks[RBlockId(0)].params;
    let param_idx_of = |mut v: ValueId| -> Option<usize> {
        for _ in 0..8 {
            if let Some(pos) = params.iter().position(|&p| p == v) {
                return Some(pos);
            }
            let (db, do_) = cdu.defs[v]?;
            let dop = cfunc.blocks[db].op(do_)?;
            match &dop.kind {
                OpKind::Copy(s) | OpKind::Move(s) => v = *s,
                OpKind::Aggregate { fields, .. } => {
                    let (fi, _) = single_non_zst_field(&cinterns.types, cfunc.values[v].ty)?;
                    v = *fields.get(fi as usize)?;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if single_non_zst_field(&cinterns.types, cfunc.values[*base].ty)
                    .map(|(f, _)| f)
                    == Some(*field) =>
                {
                    v = *base;
                }
                OpKind::Call { args: cargs, .. }
                    if cargs.len() == 1
                        && matches!(
                            call_host_intrinsic(dop, cinterns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) =>
                {
                    v = cargs[0];
                }
                _ => return None,
            }
        }
        None
    };

    let mut cur = ret_v;
    for _ in 0..8 {
        let (db, do_) = cdu.defs[cur]?;
        let dop = cfunc.blocks[db].op(do_)?;
        match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
            OpKind::Aggregate { fields, .. } => {
                let (fi, _) = single_non_zst_field(&cinterns.types, cfunc.values[cur].ty)?;
                cur = *fields.get(fi as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&cinterns.types, cfunc.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                cur = *base;
            }
            OpKind::Call {
                callee: inner_callee,
                args: cargs,
                semantic,
                ..
            } => {
                if let Some(intr) = call_host_intrinsic(dop, cinterns) {
                    match intr {
                        HostIntrinsic::Erase | HostIntrinsic::Read if cargs.len() == 1 => {
                            cur = cargs[0];
                        }
                        HostIntrinsic::Add if cargs.len() == 2 => {
                            if is_static_empty_str(cfunc, cinterns, &cdu, cargs[0]) {
                                let idx = param_idx_of(cargs[1])?;
                                return args.get(idx).copied();
                            }
                            if is_static_empty_str(cfunc, cinterns, &cdu, cargs[1]) {
                                let idx = param_idx_of(cargs[0])?;
                                return args.get(idx).copied();
                            }
                            let i0 = param_idx_of(cargs[0])?;
                            let i1 = param_idx_of(cargs[1])?;
                            let a0 = *args.get(i0)?;
                            let a1 = *args.get(i1)?;
                            if is_static_empty_str(func, interns, du, a0) {
                                return Some(a1);
                            }
                            if is_static_empty_str(func, interns, du, a1) {
                                return Some(a0);
                            }
                            return None;
                        }
                        _ => return None,
                    }
                } else if cargs.len() == 1
                    && (matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::IntToString)
                    ) || super::super::common::decode_extern_desc(dop, cinterns).is_some_and(
                        |d| {
                            matches!(
                                d.op,
                                JsOp::Call {
                                    root: BindingRoot::Global,
                                    ..
                                }
                            ) && d.name == "String"
                        },
                    ))
                {
                    let idx = param_idx_of(cargs[0])?;
                    return args.get(idx).copied();
                } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                    (semantic, inner_callee)
                {
                    let inner_name = cinterns.str(*link_name)?;
                    let inner_arg = callee_small_int_stringify_arg(
                        env,
                        cfunc,
                        cinterns,
                        &cdu,
                        inner_name,
                        cargs,
                        depth + 1,
                    )?;
                    let idx = param_idx_of(inner_arg)?;
                    return args.get(idx).copied();
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Traces `key_val` backward through pure stringification (`"" + raw_int` / `IntToString`) to
/// find an underlying small integer (`i8 | u8 | i16 | u16 | i32 | u32`) dominating `(bi, anchor_oi)`.
pub(super) fn find_unstringified_small_int_key(
    env: &KeyedProgramEnv<'_>,
    ctx: &SliceFuncCtx<'_>,
    is_in_slice_window: &impl Fn(RBlockId, usize) -> bool,
    claimed: &BTreeSet<(RBlockId, usize)>,
    anchor: (RBlockId, usize),
    key_val: ValueId,
) -> Option<ValueId> {
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let mut_info = ctx.mut_info;
    let doms = ctx.doms;
    let (bi, anchor_oi) = anchor;
    let types = &interns.types;
    let mut cur = key_val;
    let mut saw_stringify = false;
    for _ in 0..16 {
        if saw_stringify && is_plain_small_int_scalar(types, func.values[cur].ty) {
            let doms_ok = if let Some((db, do_)) = du.defs[cur] {
                doms.dominates(db, bi) && (db != bi || do_ < anchor_oi)
            } else if let Some(&(pb, _)) = mut_info.param_block.get(&cur) {
                doms.dominates(pb, bi)
            } else {
                false
            };
            if doms_ok && mut_info.val_mut_locs[cur].is_empty() {
                return Some(cur);
            }
            return None;
        }
        let (db, do_) = du.defs[cur]?;
        if !is_in_slice_window(db, do_)
            || claimed.contains(&(db, do_))
            || !mut_info.val_mut_locs[cur].is_empty()
        {
            return None;
        }
        let op = func.blocks[db].op(do_)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
            OpKind::Aggregate { fields, .. } => {
                let (fi, _) = single_non_zst_field(types, func.values[cur].ty)?;
                cur = *fields.get(fi as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                cur = *base;
            }
            OpKind::BorrowView {
                root: Root::Value(base),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(base),
                path,
                mutable: false,
            } if path.is_empty() => {
                cur = *base;
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if let Some(intr) = call_host_intrinsic(op, interns) {
                    match intr {
                        HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                            cur = args[0];
                        }
                        HostIntrinsic::Add if args.len() == 2 => {
                            if is_static_empty_str(func, interns, du, args[0]) {
                                saw_stringify = true;
                                cur = args[1];
                            } else if is_static_empty_str(func, interns, du, args[1]) {
                                saw_stringify = true;
                                cur = args[0];
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                } else if matches!(
                    semantic,
                    CallSemantic::Standard(StandardOperation::IntToString)
                ) && args.len() == 1
                {
                    saw_stringify = true;
                    cur = args[0];
                } else if matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr
                    )
                ) && args.len() == 1
                {
                    cur = args[0];
                } else if super::super::common::decode_extern_desc(op, interns).is_some_and(|d| {
                    matches!(
                        d.op,
                        JsOp::Call {
                            root: BindingRoot::Global,
                            ..
                        }
                    ) && d.name == "String"
                }) && args.len() == 1
                {
                    saw_stringify = true;
                    cur = args[0];
                } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                    (semantic, callee)
                {
                    let cname = interns.str(*link_name)?;
                    let next_arg =
                        callee_small_int_stringify_arg(env, func, interns, du, cname, args, 0)?;
                    saw_stringify = true;
                    cur = next_arg;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `def_op` is `HostIntrinsic::Erase(src)` (yielding `HandleStrictEq` `JsValue`)
/// where every reaching definition of `src` (through `Copy`/`Move`/block-param incoming edges) is
/// a compile-time static string (`ConstTree::Str` or `ConstTree::Reference(Str)`).
pub(super) fn is_static_str_erase(ctx: &SliceFuncCtx<'_>, def_op: &Op) -> bool {
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let mut_info = ctx.mut_info;

    if call_host_intrinsic(def_op, interns) != Some(HostIntrinsic::Erase) {
        return false;
    }
    let Some(res) = def_op.result else {
        return false;
    };
    if eq_class_of_with_rcfree(
        interns,
        ctx.heap,
        &ctx.facts.committed_rcfree,
        func.values[res].ty,
    ) != EqClass::HandleStrictEq
    {
        return false;
    }
    let OpKind::Call { args, .. } = &def_op.kind else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let mut work = vec![args[0]];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut saw_str = false;
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return false;
        }
        if let Some((bi, oi)) = du.defs[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Str(_)) => saw_str = true,
                OpKind::Const(ConstTree::Reference(inner))
                    if matches!(inner.as_ref(), ConstTree::Str(_)) =>
                {
                    saw_str = true;
                }
                OpKind::Copy(s) | OpKind::Move(s) => work.push(*s),
                OpKind::Call { args, .. }
                    if args.len() == 1
                        && matches!(
                            call_host_intrinsic(op, interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) =>
                {
                    work.push(args[0]);
                }
                _ => return false,
            }
        } else if let Some(&(pbi, ppos)) = mut_info.param_block.get(&v) {
            if pbi == RBlockId(0) {
                return false;
            }
            let Some(in_args) = mut_info.incoming.get(&(pbi, ppos)) else {
                return false;
            };
            if in_args.is_empty() {
                return false;
            }
            for &a in in_args {
                if a != v {
                    work.push(a);
                }
            }
        } else {
            return false;
        }
    }
    saw_str
}

/// Checks if `def_op` is a cheap comparison, slice-taking pure call, or comparable field/deref
/// leaf where backward slicing should stop to avoid widening dependencies.
pub(super) fn is_dep_leaf_projection(
    ctx: &SliceFuncCtx<'_>,
    is_in_slice_window: &impl Fn(RBlockId, usize) -> bool,
    v_ty: TypeId,
    def_op: &Op,
) -> bool {
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let mut_info = ctx.mut_info;
    let types = &interns.types;

    let is_cheap_predicate = matches!(
        def_op.kind,
        OpKind::Binary {
            op: BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge,
            ..
        }
    );
    if is_cheap_predicate {
        return true;
    }

    let eq_class = eq_class_of_with_rcfree(interns, ctx.heap, &ctx.facts.committed_rcfree, v_ty);
    // Only stop at a slice-taking helper call when its return type is value-comparable (never an
    // opaque JS handle/array/element or fresh `Rc` compared by reference identity, which would
    // allocate on every render and miss `===` on every cache lookup).
    let is_comparable_call_on_slice = eq_class.is_comparable()
        && !matches!(eq_class, EqClass::HandleStrictEq | EqClass::RcFreeStrictEq)
        && !type_may_contain_host_handle(types, v_ty, 6)
        && matches!(
            &def_op.kind,
            OpKind::Call {
                semantic: CallSemantic::Ordinary,
                args,
                ..
            } if args.iter().any(|&a| matches!(
                types.get(types.peeled(func.values[a].ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { pointee, .. })
                    if matches!(
                        types.get(types.peeled(*pointee)).map(|d| &d.kind),
                        Some(TypeKind::Slice(_))
                    )
            ))
        );
    if is_comparable_call_on_slice {
        return true;
    }

    let is_dep_leaf_ty = eq_class.is_comparable()
        || matches!(
            types.get(types.peeled(v_ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                if eq_class_of_with_rcfree(
                    interns,
                    ctx.heap,
                    &ctx.facts.committed_rcfree,
                    *pointee,
                )
                .is_comparable()
        );
    if !is_dep_leaf_ty {
        return false;
    }

    match &def_op.kind {
        OpKind::Deref(ptr) => {
            du.defs[*ptr].is_none_or(|(pb, po)| !is_in_slice_window(pb, po))
                || !matches!(
                    func.blocks[du.defs[*ptr].unwrap().0]
                        .op(du.defs[*ptr].unwrap().1)
                        .map(|o| &o.kind),
                    Some(OpKind::BorrowView {
                        root: Root::Cell(_),
                        ..
                    })
                )
        }
        OpKind::BorrowView {
            root: Root::Value(base),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(base),
            path,
            mutable: false,
        } if !path.is_empty() => {
            let base_is_local_agg = du.defs[*base]
                .filter(|&(bb, bo)| is_in_slice_window(bb, bo))
                .and_then(|(bb, bo)| func.blocks[bb].op(bo))
                .is_some_and(|bop| matches!(bop.kind, OpKind::Aggregate { .. }));
            !base_is_local_agg
        }
        OpKind::Field { base, .. } => {
            let base_is_local_decomposable = |mut cur: ValueId| -> bool {
                for _ in 0..16 {
                    let Some((bb, bo)) = du.defs[cur] else {
                        return false;
                    };
                    if !is_in_slice_window(bb, bo) {
                        return false;
                    }
                    let Some(bop) = func.blocks[bb].op(bo) else {
                        return false;
                    };
                    match &bop.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
                        OpKind::Field {
                            base: inner,
                            variant: None,
                            ..
                        } if single_non_zst_field(types, func.values[cur].ty).is_some() => {
                            cur = *inner;
                        }
                        OpKind::Aggregate { .. } => return true,
                        OpKind::Call { .. } => {
                            return op_is_keyed_absorbable(bop, ctx);
                        }
                        OpKind::CellLoad(cell)
                            if !mut_info.cell_mutated_in_place[*cell]
                                && mut_info.cell_stores[*cell].len() == 1
                                && is_in_slice_window(
                                    mut_info.cell_stores[*cell][0].0,
                                    mut_info.cell_stores[*cell][0].1,
                                ) =>
                        {
                            cur = mut_info.cell_stores[*cell][0].2;
                        }
                        _ => return false,
                    }
                }
                false
            };
            !base_is_local_decomposable(*base)
        }
        _ => false,
    }
}

fn is_empty_container_alloc(ctx: &SliceFuncCtx<'_>, op: &Op) -> bool {
    let func = ctx.func;
    let interns = ctx.interns;
    let types = &interns.types;
    let Some(res) = op.result else {
        return false;
    };
    let res_ty = func.values[res].ty;
    if ty_needs_effective_drop(types, ctx.heap, &ctx.facts.committed_rcfree, res_ty) {
        return false;
    }
    match &op.kind {
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ArrLit) && args.is_empty() {
                return true;
            }
            if let Some(desc) = super::super::common::decode_extern_desc(op, interns) {
                if matches!(
                    desc.op,
                    JsOp::New {
                        root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
                        ..
                    }
                ) && desc.name == "Array"
                    && args.is_empty()
                {
                    return true;
                }
            }
            match semantic {
                CallSemantic::Standard(
                    StandardOperation::VecNew | StandardOperation::NativeVecNew,
                ) => args.iter().all(|&a| types.is_zst(func.values[a].ty)),
                CallSemantic::Standard(
                    StandardOperation::VecWithCapacity | StandardOperation::NativeVecWithCapacity,
                ) => {
                    args.len() == 1 && const_u32_val(func, types, &ctx.du.defs, args[0]) == Some(0)
                }
                CallSemantic::Ordinary => {
                    if let RCallee::Direct { link_name, .. } = callee {
                        args.iter().all(|&a| types.is_zst(func.values[a].ty))
                            && interns
                                .str(*link_name)
                                .is_some_and(|c| ctx.facts.render_pure.contains(c))
                            && types.get(types.peeled(res_ty)).is_some_and(|d| {
                                d.candidate()
                                    == mires_object::jir::types::RepresentationCandidate::Vec
                            })
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        OpKind::NativeVec(nv) => match nv.action {
            mires_jir_ssa::repr::NativeVecAction::New => true,
            mires_jir_ssa::repr::NativeVecAction::WithCapacity { cap } => {
                const_u32_val(func, types, &ctx.du.defs, cap) == Some(0)
            }
            _ => false,
        },
        OpKind::SoaVec(soa) => match soa.action {
            mires_jir_ssa::repr::SoaVecAction::New => true,
            mires_jir_ssa::repr::SoaVecAction::WithCapacity { cap } => {
                const_u32_val(func, types, &ctx.du.defs, cap) == Some(0)
            }
            _ => false,
        },
        OpKind::Aggregate { fields, .. } => {
            types.get(types.peeled(res_ty)).is_some_and(|d| {
                d.candidate() == mires_object::jir::types::RepresentationCandidate::Vec
            }) && fields.iter().all(|&f| {
                types.is_zst(func.values[f].ty) || is_zero_cost_leaf_val(func, interns, ctx.du, f)
            })
        }
        _ => false,
    }
}

pub(super) struct SunkGuardedRegionInput<'a, F> {
    pub(super) env: KeyedProgramEnv<'a>,
    pub(super) ctx: SliceFuncCtx<'a>,
    pub(super) cfg: &'a Cfg,
    pub(super) can_reach_ret: &'a [bool],
    pub(super) loop_blocks: &'a BTreeSet<RBlockId>,
    pub(super) is_in_slice_window: &'a F,
    pub(super) claimed: &'a BTreeSet<(RBlockId, usize)>,
    pub(super) claimed_sunk_blocks: &'a BTreeSet<RBlockId>,
    pub(super) key_protected: &'a BTreeSet<(RBlockId, usize)>,
    pub(super) slice_set: &'a BTreeSet<(RBlockId, usize)>,
    pub(super) existing_sunk: &'a [SunkGuardedRegion],
    pub(super) anchor_bb: RBlockId,
    pub(super) container_val: ValueId,
}

/// Task B3: Attempts to recognize a guarded SESE region `(guard_entry, body_entry, merge_bb)`
/// populating a local empty container `v` (`Vec::new()` / `ArrLit([])` / `new Array()`) inside
/// `enclosing_loop`, sinking `alloc_op` + `body_blocks` into `miss_bb` behind a 1-bit `bool`
/// condition dep without leaking `guard_blocks`'s inputs (e.g. `expanded`).
pub(super) fn try_plan_sunk_guarded_region<F: Fn(RBlockId, usize) -> bool>(
    input: SunkGuardedRegionInput<'_, F>,
) -> Option<(SunkGuardedRegion, Vec<ValueId>, Vec<CellId>)> {
    SunkGuardedRegionPlanner { inp: input }.plan()
}

struct SunkGuardedRegionPlanner<'a, F> {
    inp: SunkGuardedRegionInput<'a, F>,
}

impl<'a, F: Fn(RBlockId, usize) -> bool> SunkGuardedRegionPlanner<'a, F> {
    fn is_noop_drop_loc(&self, ub: RBlockId, uo: usize) -> bool {
        let Some(op) = self.inp.ctx.func.blocks[ub].op(uo) else {
            return false;
        };
        matches!(
            &op.kind,
            OpKind::Drop { root, path, glue }
                if is_effectively_noop_drop_with_rcfree(
                    self.inp.ctx.func,
                    self.inp.ctx.interns,
                    self.inp.env.funcs,
                    Some(self.inp.ctx.heap),
                    &self.inp.ctx.facts.committed_rcfree,
                    *root,
                    path,
                    glue,
                )
        )
    }

    fn plan(self) -> Option<(SunkGuardedRegion, Vec<ValueId>, Vec<CellId>)> {
        let func = self.inp.ctx.func;
        let doms = &self.inp.cfg.doms;
        let v = self.inp.container_val;
        let (alloc_bb, alloc_oi) = self.inp.ctx.du.defs[v]?;
        if !(self.inp.is_in_slice_window)(alloc_bb, alloc_oi)
            || self.inp.claimed.contains(&(alloc_bb, alloc_oi))
            || self.inp.key_protected.contains(&(alloc_bb, alloc_oi))
            || self
                .inp
                .existing_sunk
                .iter()
                .any(|sr| sr.alloc_op == (alloc_bb, alloc_oi))
        {
            return None;
        }
        if alloc_oi == func.blocks[alloc_bb].plain_ops.len()
            && !matches!(
                &func.blocks[alloc_bb].term,
                RTerm::Invoke { normal, unwind, .. }
                    if normal.args.is_empty() && unwind.args.is_empty()
            )
        {
            return None;
        }
        let alloc_op = func.blocks[alloc_bb].op(alloc_oi)?;
        if !is_empty_container_alloc(&self.inp.ctx, alloc_op) {
            return None;
        }

        let mut_blocks = self.collect_mut_blocks(alloc_bb)?;

        // Compute LCA of `mut_blocks` in dominator tree and try candidate `body_entry` blocks
        // walking upward while strictly inside `loop_blocks` and NOT dominating `anchor_bb`.
        let mut lca = *mut_blocks.iter().next()?;
        for &b in mut_blocks.iter().skip(1) {
            lca = self.inp.cfg.dom_lca(lca, b)?;
        }

        let mut cand_body_opt = Some(lca);
        for _ in 0..16 {
            let Some(body_entry) = cand_body_opt else {
                break;
            };
            cand_body_opt = doms.idom[body_entry];
            if !self.inp.loop_blocks.contains(&body_entry)
                || doms.dominates(body_entry, self.inp.anchor_bb)
                || !func.blocks[body_entry].params.is_empty()
                || self.inp.claimed_sunk_blocks.contains(&body_entry)
            {
                continue;
            }

            let mut cand_merge_opt = Some(self.inp.anchor_bb);
            for _ in 0..16 {
                let Some(merge_bb) = cand_merge_opt else {
                    break;
                };
                cand_merge_opt = doms.idom[merge_bb];
                if !self.inp.loop_blocks.contains(&merge_bb) || merge_bb == alloc_bb {
                    break;
                }
                if let Some(found) = self.try_body_merge_pair(
                    (alloc_bb, alloc_oi),
                    &mut_blocks,
                    body_entry,
                    merge_bb,
                ) {
                    return Some(found);
                }
            }
        }
        None
    }

    fn collect_mut_blocks(&self, alloc_bb: RBlockId) -> Option<BTreeSet<RBlockId>> {
        let doms = &self.inp.cfg.doms;
        let mut mut_blocks = BTreeSet::new();
        for &(ub, uo) in &self.inp.ctx.du.uses[self.inp.container_val] {
            if !doms.is_reachable(ub)
                || self.inp.slice_set.contains(&(ub, uo))
                || self.is_noop_drop_loc(ub, uo)
            {
                continue;
            }
            if !self.inp.loop_blocks.contains(&ub)
                || doms.dominates(ub, self.inp.anchor_bb)
                || !doms.dominates(alloc_bb, ub)
            {
                return None;
            }
            mut_blocks.insert(ub);
        }
        (!mut_blocks.is_empty()).then_some(mut_blocks)
    }

    fn try_body_merge_pair(
        &self,
        alloc_op: (RBlockId, usize),
        mut_blocks: &BTreeSet<RBlockId>,
        body_entry: RBlockId,
        merge_bb: RBlockId,
    ) -> Option<(SunkGuardedRegion, Vec<ValueId>, Vec<CellId>)> {
        let func = self.inp.ctx.func;
        let doms = &self.inp.cfg.doms;
        let (alloc_bb, _) = alloc_op;
        if !func.blocks[merge_bb].params.is_empty()
            || self.inp.claimed_sunk_blocks.contains(&merge_bb)
            || self.inp.existing_sunk.iter().any(|sr| {
                sr.merge_bb == merge_bb
                    || sr.guard_blocks.contains(&merge_bb)
                    || sr.body_blocks.contains(&merge_bb)
            })
        {
            return None;
        }
        let guard_entry = doms.idom[merge_bb]?;
        if guard_entry == merge_bb
            || guard_entry == body_entry
            || !self.inp.loop_blocks.contains(&guard_entry)
            || !doms.dominates(alloc_bb, guard_entry)
            || !doms.dominates(guard_entry, body_entry)
        {
            return None;
        }

        let body_blocks = self.collect_body_blocks(body_entry, guard_entry, merge_bb)?;
        if !mut_blocks.is_subset(&body_blocks) || !self.verify_body_sese(body_entry, &body_blocks) {
            return None;
        }

        let guard_blocks =
            self.collect_guard_blocks(guard_entry, body_entry, merge_bb, &body_blocks)?;
        if !self.guard_is_dag(&guard_blocks) {
            return None;
        }
        if doms.preds[body_entry]
            .iter()
            .any(|&p| doms.is_reachable(p) && !guard_blocks.contains(&p))
        {
            return None;
        }
        if doms.preds[merge_bb].iter().any(|&p| {
            doms.is_reachable(p) && !guard_blocks.contains(&p) && !body_blocks.contains(&p)
        }) {
            return None;
        }
        if !self.verify_guard_ops(guard_entry, &guard_blocks)
            || !self.verify_body_no_live_out(&body_blocks)
        {
            return None;
        }

        // Verify `body_blocks` is strictly region-pure (allowing mutations of `v`) and collect
        // its external inputs (all of which MUST dominate `guard_entry`!).
        let empty_cold = BTreeSet::new();
        let empty_keep = BTreeSet::new();
        let (ext_vals, ext_cells) = check_region_pure_and_collect_inputs(RegionPurityInput {
            env: self.inp.env,
            ctx: self.inp.ctx,
            region_blocks: &body_blocks,
            cold_owned: &empty_cold,
            entry_bb: body_entry,
            entry_keep_ops: &empty_keep,
            extra_mutable_val: Some(self.inp.container_val),
            include_entry_params_as_external: false,
        })?;

        let all_ext_dom_guard = ext_vals.iter().all(|&u| {
            if let Some((db, _)) = self.inp.ctx.du.defs[u] {
                doms.dominates(db, guard_entry)
            } else if let Some(&(pb, _)) = self.inp.ctx.mut_info.param_block.get(&u) {
                doms.dominates(pb, guard_entry)
            } else {
                false
            }
        });
        if !all_ext_dom_guard {
            return None;
        }

        Some((
            SunkGuardedRegion {
                container_val: self.inp.container_val,
                alloc_op,
                guard_blocks,
                body_entry,
                body_blocks,
                merge_bb,
            },
            ext_vals,
            ext_cells,
        ))
    }

    fn collect_body_blocks(
        &self,
        body_entry: RBlockId,
        guard_entry: RBlockId,
        merge_bb: RBlockId,
    ) -> Option<BTreeSet<RBlockId>> {
        let func = self.inp.ctx.func;
        let doms = &self.inp.cfg.doms;
        let mut body_blocks = BTreeSet::from([body_entry]);
        let mut bwork = vec![body_entry];
        while let Some(b) = bwork.pop() {
            if body_blocks.len() > 64
                || !self.inp.loop_blocks.contains(&b)
                || !doms.dominates(body_entry, b)
            {
                return None;
            }
            if b == self.inp.anchor_bb
                || b == guard_entry
                || self.inp.claimed_sunk_blocks.contains(&b)
                || self.inp.existing_sunk.iter().any(|sr| {
                    sr.guard_blocks.contains(&b) || sr.body_blocks.contains(&b) || sr.merge_bb == b
                })
            {
                return None;
            }
            match &func.blocks[b].term {
                RTerm::Goto(t) => {
                    if t.block != merge_bb && body_blocks.insert(t.block) {
                        bwork.push(t.block);
                    }
                }
                RTerm::Switch { cases, default, .. } => {
                    for c in cases {
                        if c.target.block != merge_bb && body_blocks.insert(c.target.block) {
                            bwork.push(c.target.block);
                        }
                    }
                    if default.block != merge_bb && body_blocks.insert(default.block) {
                        bwork.push(default.block);
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    if self.inp.can_reach_ret[unwind.block.0 as usize] {
                        return None;
                    }
                    if normal.block != merge_bb && body_blocks.insert(normal.block) {
                        bwork.push(normal.block);
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return None,
            }
        }
        Some(body_blocks)
    }

    fn verify_body_sese(&self, body_entry: RBlockId, body_blocks: &BTreeSet<RBlockId>) -> bool {
        let doms = &self.inp.cfg.doms;
        for &b in body_blocks {
            if b != body_entry
                && doms.preds[b]
                    .iter()
                    .any(|&p| doms.is_reachable(p) && !body_blocks.contains(&p))
            {
                return false;
            }
            let blk = &self.inp.ctx.func.blocks[b];
            let max_o = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
            for oi in 0..max_o {
                if self.inp.slice_set.contains(&(b, oi))
                    || self.inp.claimed.contains(&(b, oi))
                    || self.inp.key_protected.contains(&(b, oi))
                {
                    return false;
                }
            }
        }
        true
    }

    fn collect_guard_blocks(
        &self,
        guard_entry: RBlockId,
        body_entry: RBlockId,
        merge_bb: RBlockId,
        body_blocks: &BTreeSet<RBlockId>,
    ) -> Option<BTreeSet<RBlockId>> {
        let func = self.inp.ctx.func;
        let doms = &self.inp.cfg.doms;
        let mut guard_blocks = BTreeSet::from([guard_entry]);
        let mut gwork = vec![guard_entry];
        let mut saw_to_body = false;
        let mut saw_to_merge = false;

        while let Some(g) = gwork.pop() {
            if guard_blocks.len() > 8
                || !self.inp.loop_blocks.contains(&g)
                || !doms.dominates(guard_entry, g)
                || body_blocks.contains(&g)
                || self.inp.claimed_sunk_blocks.contains(&g)
                || self
                    .inp
                    .existing_sunk
                    .iter()
                    .any(|sr| sr.guard_blocks.contains(&g) || sr.body_blocks.contains(&g))
            {
                return None;
            }
            let mut handle_target = |t: &crate::jir::repr::BlockTarget| -> bool {
                if t.block == body_entry {
                    if !t.args.is_empty() {
                        return false;
                    }
                    saw_to_body = true;
                } else if t.block == merge_bb {
                    if !t.args.is_empty() {
                        return false;
                    }
                    saw_to_merge = true;
                } else if guard_blocks.insert(t.block) {
                    gwork.push(t.block);
                }
                true
            };
            match &func.blocks[g].term {
                RTerm::Goto(t) => {
                    if !handle_target(t) {
                        return None;
                    }
                }
                RTerm::Switch { cases, default, .. } => {
                    for c in cases {
                        if !handle_target(&c.target) {
                            return None;
                        }
                    }
                    if !handle_target(default) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        (saw_to_body && saw_to_merge).then_some(guard_blocks)
    }

    fn guard_is_dag(&self, guard_blocks: &BTreeSet<RBlockId>) -> bool {
        let func = self.inp.ctx.func;
        let mut indeg: BTreeMap<RBlockId, usize> = guard_blocks.iter().map(|&g| (g, 0)).collect();
        for &g in guard_blocks {
            func.blocks[g].term.for_each_succ(|s| {
                if let Some(d) = indeg.get_mut(&s) {
                    *d += 1;
                }
            });
        }
        let mut q: Vec<RBlockId> = indeg
            .iter()
            .filter(|&(_, &d)| d == 0)
            .map(|(&g, _)| g)
            .collect();
        let mut visited_dag = 0usize;
        while let Some(u) = q.pop() {
            visited_dag += 1;
            func.blocks[u].term.for_each_succ(|s| {
                if let Some(d) = indeg.get_mut(&s) {
                    *d -= 1;
                    if *d == 0 {
                        q.push(s);
                    }
                }
            });
        }
        visited_dag == guard_blocks.len()
    }

    fn verify_guard_ops(&self, guard_entry: RBlockId, guard_blocks: &BTreeSet<RBlockId>) -> bool {
        let func = self.inp.ctx.func;
        let interns = self.inp.ctx.interns;
        let doms = &self.inp.cfg.doms;
        let v = self.inp.container_val;
        for &g in guard_blocks {
            let mut uses_v = false;
            for op in func.blocks[g].all_ops() {
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
            }
            func.blocks[g].term.for_each_use(|u| {
                if u == v {
                    uses_v = true;
                }
            });
            if uses_v {
                return false;
            }
            if g != guard_entry {
                for op in &func.blocks[g].plain_ops {
                    let disallowed_call = matches!(op.kind, OpKind::Call { .. })
                        && !matches!(
                            call_host_intrinsic(op, interns),
                            Some(
                                HostIntrinsic::StrictEq
                                    | HostIntrinsic::IsUndefined
                                    | HostIntrinsic::IsNull
                                    | HostIntrinsic::Truthy
                                    | HostIntrinsic::PropGet
                                    | HostIntrinsic::SlotGet
                                    | HostIntrinsic::Read
                                    | HostIntrinsic::Erase
                            )
                        );
                    if !op_is_keyed_absorbable(op, &self.inp.ctx)
                        || disallowed_call
                        || matches!(
                            op.kind,
                            OpKind::CellAlloc(_)
                                | OpKind::CellStore { .. }
                                | OpKind::SetField { .. }
                                | OpKind::SetDiscriminant { .. }
                                | OpKind::StoreThrough { .. }
                        )
                    {
                        return false;
                    }
                    if let Some(res) = op.result {
                        if self.inp.ctx.du.uses[res]
                            .iter()
                            .any(|&(ub, _)| doms.is_reachable(ub) && !guard_blocks.contains(&ub))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn verify_body_no_live_out(&self, body_blocks: &BTreeSet<RBlockId>) -> bool {
        let func = self.inp.ctx.func;
        let doms = &self.inp.cfg.doms;
        let du = self.inp.ctx.du;
        let escapes = |val: ValueId| -> bool {
            du.uses[val].iter().any(|&(ub, uo)| {
                doms.is_reachable(ub)
                    && !body_blocks.contains(&ub)
                    && !self.is_noop_drop_loc(ub, uo)
            }) || (du.term_uses[val]
                && func.blocks.iter_enumerated().any(|(tb, tblk)| {
                    doms.is_reachable(tb) && !body_blocks.contains(&tb) && {
                        let mut used = false;
                        tblk.term.for_each_use(|u| {
                            if u == val {
                                used = true;
                            }
                        });
                        used
                    }
                }))
        };

        for &b in body_blocks {
            for &p in &func.blocks[b].params {
                if escapes(p) {
                    return false;
                }
            }
            for op in func.blocks[b].all_ops() {
                if let Some(res) = op.result {
                    if escapes(res) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

pub(super) fn add_value_or_ref_dep(
    ctx: &SliceFuncCtx<'_>,
    v: ValueId,
    anchor: (RBlockId, usize),
    dep_set: &mut BTreeSet<KeyedDep>,
    worklist: &mut Vec<ValueId>,
) -> Result<(), &'static str> {
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let doms = ctx.doms;
    let (bi, anchor_oi) = anchor;

    if super::super::common::val_mutated_after_anchor(
        func,
        du,
        v,
        &ctx.mut_info.val_mut_locs[v],
        bi,
        anchor_oi,
    ) {
        return Err("ext-dep-val-mutated");
    }
    let types = &interns.types;
    let v_ty = func.values[v].ty;

    let eq = eq_class_of_with_rcfree(interns, ctx.heap, &ctx.facts.committed_rcfree, v_ty);
    if eq.is_comparable()
        && !ctx.mut_info.val_mut_fields.contains_key(&v)
        && !(matches!(eq, EqClass::HandleStrictEq | EqClass::RcFreeStrictEq)
            && !ctx.mut_info.val_mut_locs[v].is_empty())
    {
        dep_set.insert(KeyedDep::Val(v, v_ty));
        return Ok(());
    }
    if !ctx.mut_info.val_mut_locs[v].is_empty() || ctx.mut_info.val_mut_fields.contains_key(&v) {
        return Err("ext-dep-mutated-val-incomparable");
    }

    // Peel transparent/copy/view/slice/cell wrappers.
    if let Some((db, do_)) = du.defs[v] {
        if doms.dominates(db, bi) && (db != bi || do_ < anchor_oi) {
            if let Some(dop) = func.blocks[db].op(do_) {
                match &dop.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        worklist.push(*s);
                        return Ok(());
                    }
                    OpKind::BorrowView {
                        root: Root::Value(base),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(base),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        worklist.push(*base);
                        return Ok(());
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        path,
                        mutable: false,
                    } if path.is_empty()
                        && !ctx.mut_info.cell_mutated_in_place[*cell]
                        && ctx.mut_info.cell_stores[*cell].len() == 1 =>
                    {
                        let (sbi, soi, sv) = ctx.mut_info.cell_stores[*cell][0];
                        if doms.dominates(sbi, bi) && (sbi != bi || soi < anchor_oi) {
                            if eq_class_of_with_rcfree(
                                interns,
                                ctx.heap,
                                &ctx.facts.committed_rcfree,
                                func.cells[*cell].ty,
                            )
                            .is_comparable()
                            {
                                dep_set.insert(KeyedDep::CellLoad(*cell, func.cells[*cell].ty));
                            } else {
                                worklist.push(sv);
                            }
                            return Ok(());
                        }
                    }
                    OpKind::Call {
                        args,
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    } if matches!(
                        std_op,
                        StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::StringAsStr
                            | StandardOperation::NativeStrAsStr
                    ) && args.len() == 1 =>
                    {
                        worklist.push(args[0]);
                        return Ok(());
                    }
                    OpKind::NativeVec(nv)
                        if matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        ) =>
                    {
                        if let mires_jir_ssa::repr::NativeVecAction::AsSlice { vec } = nv.action {
                            worklist.push(vec);
                            return Ok(());
                        }
                    }
                    OpKind::SoaVec(soa)
                        if matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        ) =>
                    {
                        if let mires_jir_ssa::repr::SoaVecAction::AsSlice { vec } = soa.action {
                            worklist.push(vec);
                            return Ok(());
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        for &f in fields {
                            if !types.is_zst(func.values[f].ty) {
                                worklist.push(f);
                            }
                        }
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
    }

    // Reference / raw pointer to a comparable pointee (`&String`, `&Item`, `&Vec<u32>`, `&u32`,
    // `&Status`, `&Option<String>`, `&Callback`, etc.): dereference at check time with zero clone!
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        types.get(types.peeled(v_ty)).map(|d| &d.kind)
    {
        let pty = *pointee;
        if eq_class_of_with_rcfree(interns, ctx.heap, &ctx.facts.committed_rcfree, pty)
            .is_comparable()
        {
            dep_set.insert(KeyedDep::RefDeref(v, pty));
            return Ok(());
        }
    }

    // Single non-ZST upvar `Closure` capturing a comparable `T` or immutable `&T` / `*const T`
    // where `T` is comparable: project `Field(v, field_idx)` (and `Deref` if ref).
    if let Some(TypeKind::Closure { upvars, .. }) = types.get(types.peeled(v_ty)).map(|d| &d.kind) {
        let mut single: Option<(u32, TypeId)> = None;
        let mut multi = false;
        for (idx, &uty) in upvars.iter().enumerate() {
            if types.is_zst(uty) {
                continue;
            }
            if single.is_some() {
                multi = true;
                break;
            }
            single = Some((idx as u32, uty));
        }
        if !multi {
            if let Some((field, field_ty)) = single {
                if eq_class_of_with_rcfree(interns, ctx.heap, &ctx.facts.committed_rcfree, field_ty)
                    .is_comparable()
                {
                    dep_set.insert(KeyedDep::ClosureUpvar {
                        base: v,
                        field,
                        field_ty,
                        deref_ty: None,
                    });
                    return Ok(());
                }
                if let Some(
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                    | TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    },
                ) = types.get(types.peeled(field_ty)).map(|d| &d.kind)
                {
                    if eq_class_of_with_rcfree(
                        interns,
                        ctx.heap,
                        &ctx.facts.committed_rcfree,
                        *pointee,
                    )
                    .is_comparable()
                    {
                        dep_set.insert(KeyedDep::ClosureUpvar {
                            base: v,
                            field,
                            field_ty,
                            deref_ty: Some(*pointee),
                        });
                        return Ok(());
                    }
                }
            }
        }
    }

    Err("ext-dep-incomparable")
}

pub(super) enum DiamondPeelResult {
    SingleConst,
    ArmTag(PlannedDiamondArmTag),
    FreeDeps(Vec<ValueId>),
}

fn const_leaf_key(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<ConstLeafKey> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Const(ConstTree::Str(sid)) => {
                return interns.str(*sid).map(|s| ConstLeafKey::Str(s.to_owned()));
            }
            OpKind::Const(ConstTree::Reference(inner)) => match inner.as_ref() {
                ConstTree::Str(sid) => {
                    return interns.str(*sid).map(|s| ConstLeafKey::Str(s.to_owned()));
                }
                ConstTree::Scalar { bits, width } => {
                    return Some(ConstLeafKey::Scalar {
                        bits: *bits,
                        bytes: width.bytes(),
                    });
                }
                _ => return None,
            },
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                return Some(ConstLeafKey::Scalar {
                    bits: *bits,
                    bytes: width.bytes(),
                });
            }
            OpKind::Const(ConstTree::Variant { variant, fields }) if fields.is_empty() => {
                return Some(ConstLeafKey::UnitVariant(variant.0));
            }
            OpKind::Const(ConstTree::Unit) => return Some(ConstLeafKey::Unit),
            OpKind::Call { .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Null) => return Some(ConstLeafKey::Null),
                Some(HostIntrinsic::Undefined) => return Some(ConstLeafKey::Undefined),
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

/// Checks if block parameter `(join_bb, param_pos)` is the output of a pure `Switch` diamond
/// (`split_bb = idom[join_bb] -> { pure arms } -> join_bb`). When every incoming arm passes a
/// compile-time constant, narrows to a compact scalar arm tag on `join_bb` instead of leaking
/// free diamond inputs; otherwise returns the `Switch` scrutinee plus non-constant free values
/// (rejecting any value defined as a block param inside `diamond_blocks`).
pub(super) fn peel_pure_switch_diamond(
    ctx: &SliceFuncCtx<'_>,
    in_loop: &[bool],
    anchor_bb: RBlockId,
    join_bb: RBlockId,
    param_pos: usize,
) -> Option<DiamondPeelResult> {
    let func = ctx.func;
    let interns = ctx.interns;
    let doms = ctx.doms;
    let du = ctx.du;
    let param_block = &ctx.mut_info.param_block;

    let split_bb = doms.idom[join_bb]?;
    if split_bb == join_bb || in_loop[split_bb.0 as usize] != in_loop[join_bb.0 as usize] {
        return None;
    }
    let RTerm::Switch { scrut, .. } = &func.blocks[split_bb].term else {
        return None;
    };

    // Collect every block reachable from `split_bb`'s successors without crossing `join_bb`.
    let mut diamond_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: Vec<RBlockId> = Vec::new();
    func.blocks[split_bb].term.for_each_target(|t| {
        if t.block != join_bb && diamond_blocks.insert(t.block) {
            work.push(t.block);
        }
    });
    while let Some(b) = work.pop() {
        if diamond_blocks.len() > 8 || !doms.dominates(split_bb, b) {
            return None;
        }
        match &func.blocks[b].term {
            RTerm::Goto(t) => {
                if t.block != join_bb && diamond_blocks.insert(t.block) {
                    work.push(t.block);
                }
            }
            RTerm::Switch { .. } => {
                func.blocks[b].term.for_each_target(|t| {
                    if t.block != join_bb && diamond_blocks.insert(t.block) {
                        work.push(t.block);
                    }
                });
            }
            _ => return None,
        }
    }

    // Verify every reachable predecessor of `join_bb` is either `split_bb` or in `diamond_blocks`.
    for &pred in &doms.preds[join_bb] {
        if doms.is_reachable(pred) && pred != split_bb && !diamond_blocks.contains(&pred) {
            return None;
        }
    }

    if let Some(narrowed) = try_diamond_arm_tag_narrowing(ctx, anchor_bb, join_bb, param_pos) {
        return Some(narrowed);
    }

    let is_param_inside_diamond = |u: ValueId| -> bool {
        param_block
            .get(&u)
            .is_some_and(|&(pb, _)| diamond_blocks.contains(&pb))
    };

    // Verify all ops inside `diamond_blocks` are pure and collect external values flowing into
    // `join_bb.params[param_pos]` or nested switches.
    let mut free_deps: Vec<ValueId> = vec![*scrut];
    for &b in &diamond_blocks {
        for op in &func.blocks[b].plain_ops {
            if !op_is_keyed_absorbable(op, ctx) {
                return None;
            }
            let mut bad_param = false;
            op.kind.for_each_use(|u| {
                if is_param_inside_diamond(u) {
                    bad_param = true;
                    return;
                }
                let inside = du.defs[u].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
                if !inside && !is_const_or_leaf(func, interns, du, u) {
                    free_deps.push(u);
                }
            });
            if bad_param {
                return None;
            }
        }
        if let RTerm::Switch { scrut: s2, .. } = &func.blocks[b].term {
            if is_param_inside_diamond(*s2) {
                return None;
            }
            let inside = du.defs[*s2].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
            if !inside && !is_const_or_leaf(func, interns, du, *s2) {
                free_deps.push(*s2);
            }
        }
        let mut bad_edge_param = false;
        func.blocks[b].term.for_each_target(|t| {
            if t.block == join_bb {
                if let Some(&arg) = t.args.get(param_pos) {
                    if is_param_inside_diamond(arg) {
                        bad_edge_param = true;
                        return;
                    }
                    let inside = du.defs[arg].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
                    if !inside && !is_const_or_leaf(func, interns, du, arg) {
                        free_deps.push(arg);
                    }
                }
            }
        });
        if bad_edge_param {
            return None;
        }
    }
    func.blocks[split_bb].term.for_each_target(|t| {
        if t.block == join_bb {
            if let Some(&arg) = t.args.get(param_pos) {
                if !is_const_or_leaf(func, interns, du, arg) {
                    free_deps.push(arg);
                }
            }
        }
    });

    Some(DiamondPeelResult::FreeDeps(free_deps))
}

fn try_diamond_arm_tag_narrowing(
    ctx: &SliceFuncCtx<'_>,
    anchor_bb: RBlockId,
    join_bb: RBlockId,
    param_pos: usize,
) -> Option<DiamondPeelResult> {
    let func = ctx.func;
    let doms = ctx.doms;
    if !doms.dominates(join_bb, anchor_bb) {
        return None;
    }
    let any_invoke_pred = func.blocks.iter().any(|blk| {
        matches!(
            &blk.term,
            RTerm::Invoke { normal, unwind, .. } if normal.block == join_bb || unwind.block == join_bb
        )
    });
    if any_invoke_pred {
        return None;
    }
    let mut edge_keys: BTreeMap<(RBlockId, usize), ConstLeafKey> = BTreeMap::new();
    let mut distinct_keys: BTreeSet<ConstLeafKey> = BTreeSet::new();
    let mut all_const = true;
    for &pred in &doms.preds[join_bb] {
        if !doms.is_reachable(pred) {
            continue;
        }
        let mut edge_ord = 0usize;
        func.blocks[pred].term.for_each_target(|t| {
            if t.block == join_bb {
                if let Some(key) = t
                    .args
                    .get(param_pos)
                    .and_then(|&a| const_leaf_key(func, ctx.interns, &ctx.du.defs, a))
                {
                    distinct_keys.insert(key.clone());
                    edge_keys.insert((pred, edge_ord), key);
                } else {
                    all_const = false;
                }
                edge_ord += 1;
            }
        });
    }
    if !all_const || edge_keys.is_empty() {
        return None;
    }
    if distinct_keys.len() <= 1 {
        return Some(DiamondPeelResult::SingleConst);
    }
    let key_to_tag: BTreeMap<ConstLeafKey, u32> = distinct_keys
        .into_iter()
        .enumerate()
        .map(|(i, k)| (k, i as u32))
        .collect();
    let edge_tags: BTreeMap<(RBlockId, usize), u32> = edge_keys
        .into_iter()
        .map(|(e, k)| (e, key_to_tag[&k]))
        .collect();
    Some(DiamondPeelResult::ArmTag(PlannedDiamondArmTag {
        join_bb,
        param_pos,
        edge_tags,
    }))
}

fn is_const_or_leaf(func: &Func, interns: &Interns, du: &DefsAndUses, v: ValueId) -> bool {
    is_zero_cost_leaf_val(func, interns, du, v)
}

pub(super) fn is_zero_cost_leaf_val(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    v: ValueId,
) -> bool {
    let Some((b, o)) = du.defs[v] else {
        return false;
    };
    let Some(op) = func.blocks[b].op(o) else {
        return false;
    };
    if is_zero_cost_leaf_op(op, interns) {
        return true;
    }
    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::Erase) {
        if let OpKind::Call { args, .. } = &op.kind {
            if args.len() == 1 && static_str_of(func, interns, &du.defs, args[0]).is_some() {
                return true;
            }
        }
    }
    false
}

fn is_zero_cost_leaf_op(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Const(_) => true,
        OpKind::Call { .. } => matches!(
            call_host_intrinsic(op, interns),
            Some(
                HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::Init
                    | HostIntrinsic::Once
            )
        ),
        _ => false,
    }
}

pub(super) fn is_valid_map_key_ty(interns: &Interns, heap: &HeapPlan, ty: TypeId) -> bool {
    let empty = BTreeSet::new();
    let mut cur = ty;
    for _ in 0..4 {
        match eq_class_of_with_rcfree(interns, heap, &empty, cur) {
            EqClass::ScalarEq
            | EqClass::FloatEq
            | EqClass::HandleStrictEq
            | EqClass::StrStrictEq
            | EqClass::NativeString => return true,
            _ => {
                if let Some((_, inner)) = single_non_zst_field(&interns.types, cur) {
                    if inner != cur {
                        cur = inner;
                        continue;
                    }
                }
                return false;
            }
        }
    }
    false
}

pub(super) fn find_innermost_loop_containing(
    cfg: &Cfg,
    target: RBlockId,
) -> Option<(RBlockId, BTreeSet<RBlockId>)> {
    let mut best: Option<(RBlockId, BTreeSet<RBlockId>)> = None;
    for (bi, _) in cfg.doms.preds.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) {
            continue;
        }
        let has_backedge = cfg.reachable_preds(bi).any(|p| cfg.doms.dominates(bi, p));
        if !has_backedge {
            continue;
        }
        let lset = cfg.natural_loop(bi);
        if lset.contains(&target) {
            let replace = best
                .as_ref()
                .is_none_or(|(_, prev)| lset.len() < prev.len());
            if replace {
                best = Some((bi, lset));
            }
        }
    }
    best
}

pub(super) fn op_is_keyed_absorbable(op: &Op, ctx: &SliceFuncCtx<'_>) -> bool {
    let func = ctx.func;
    let interns = ctx.interns;
    let facts = ctx.facts;
    let mut_info = ctx.mut_info;
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Unary { .. }
        | OpKind::Binary { .. }
        | OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::Deref(_)
        | OpKind::SliceView { .. } => true,
        OpKind::BorrowView { mutable: false, .. } | OpKind::RawView { mutable: false, .. } => true,
        OpKind::BorrowView {
            root: Root::Cell(_),
            mutable: true,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(_),
            mutable: true,
            ..
        } => true,
        OpKind::BorrowView {
            root: Root::Value(_),
            path,
            mutable: true,
        }
        | OpKind::RawView {
            root: Root::Value(_),
            path,
            mutable: true,
        } if path.is_empty() => true,
        OpKind::CellStore { .. } | OpKind::CellLoad(_) => true,
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if is_memo_cache_alloc(op, interns).is_some() || is_direct_react_hook_call(op, interns)
            {
                return false;
            }
            let check_ctx = BoxReadCheckCtx {
                func,
                interns,
                items: ctx.items,
                mb_facts: &facts.mutable_box,
                du: ctx.du,
                stable_values: None,
            };
            if mut_info
                .mutable_box
                .op_reads_mutable_host_box(op, &check_ctx)
            {
                return false;
            }
            if let Some(intr) = call_host_intrinsic(op, interns) {
                return match intr {
                    HostIntrinsic::PropGet | HostIntrinsic::SlotGet => args
                        .first()
                        .is_some_and(|&base| mut_info.val_mut_locs[base].is_empty()),
                    HostIntrinsic::BoxNew => {
                        args.len() == 1 && op.result.is_none_or(|r| !mut_info.mutable_box.vals[r])
                    }
                    HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::IsUndefined
                    | HostIntrinsic::IsNull
                    | HostIntrinsic::Truthy
                    | HostIntrinsic::StrictEq
                    | HostIntrinsic::Add
                    | HostIntrinsic::Erase
                    | HostIntrinsic::Read
                    | HostIntrinsic::ObjLit
                    | HostIntrinsic::ArrLit
                    | HostIntrinsic::VecArr
                    | HostIntrinsic::RawToJs
                    | HostIntrinsic::RawFromJs
                    | HostIntrinsic::OpaqueToJs
                    | HostIntrinsic::OpaqueFromJs
                    | HostIntrinsic::Init
                    | HostIntrinsic::Once => true,
                    HostIntrinsic::Callback0
                    | HostIntrinsic::Callback1
                    | HostIntrinsic::Callback2
                    | HostIntrinsic::Callback3
                    | HostIntrinsic::Callback4 => args.len() == 1,
                    _ => false,
                };
            }
            if is_jsx_element_creation_call(op, interns)
                || is_react_element_ctor_call(op, interns, &facts.element_ctors)
            {
                return true;
            }
            if matches!(semantic, CallSemantic::GlobalAllocator) {
                return true;
            }
            if matches!(semantic, CallSemantic::Standard(_)) {
                return !args
                    .iter()
                    .any(|&a| is_mut_ref_or_mut_ptr(&interns.types, func.values[a].ty));
            }
            if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee)
            {
                if let Some(cname) = interns.str(*link_name) {
                    return facts.render_pure.contains(&JsName::new(cname.to_owned()));
                }
            }
            false
        }
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        _ => false,
    }
}
