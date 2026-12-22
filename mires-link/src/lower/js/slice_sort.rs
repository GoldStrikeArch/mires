//! Host-delegated and monomorphized slice sorting lowering (`StandardOperation::SliceSort`).
//!
//! Replaces `core::slice::sort::{stable,unstable}::sort` with:
//! - a bare `return;` for ZST elements,
//! - `TypedArray.prototype.sort()` with `__rt.slice_sort_val` fallback for bare 8/16/32-bit
//!   primitive integer slices under standard `PartialOrd::lt`,
//! - `__rt.slice_sort_str` for `&str` / `NativeString` under `Bytes` + `PartialOrd::lt`,
//! - monomorphized spec-stable, panic-safe, re-entrant inline insertion + bottom-up merge sort
//!   under optimized profiles, or
//! - `__rt.slice_sort_val` / `__rt.slice_sort_ind` fallback helpers.

use mires_jir_ssa::repr::Func;
use mires_jsast::jsast::{self, AssignTarget, BinOp, CompoundOp, Expr, Stmt};
use mires_jsast::ptr::{BUF, LEN, OFF};
use mires_object::jir::semantic::StandardOperation;

use crate::jir::decline::Decline;
use crate::opt::dynamic_witness::{self, WitnessPass};

use super::super::{LowerInput, LoweringPhase};
use super::function::{finish, LoweredOutput};

#[cfg(test)]
use super::super::LoweredItem;

#[cfg(test)]
fn try_lower_slice_sort(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredItem>, Decline> {
    try_lower_slice_sort_verified(input, func, phase, physical).map(|opt| opt.map(|out| out.item))
}

fn is_flat_single_lane_sig(sig: &crate::plan::abi_flat::FlatSig) -> bool {
    sig.result.is_none()
        && sig.spill == 0
        && !sig.returns_out_field
        && sig.slice_jir_positions().is_empty()
        && sig.off_zero_slice_jir_positions().is_empty()
        && sig.byte_str_jir_positions().is_empty()
        && sig.tagged_jir_positions().is_empty()
        && sig.recursive_jir_positions().is_empty()
        && sig.i64_pair_jir_positions().is_empty()
}

struct ValidatedSliceSortSig<'a> {
    elem_ty: mires_object::jir::types::TypeId,
    elem_desc: &'a mires_object::jir::types::TypeDescriptor,
    capture_count: usize,
    capture_params: Vec<String>,
    params: Vec<String>,
}

fn validate_slice_sort_sig<'a>(
    input: &LowerInput<'a>,
    func: &Func,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Option<ValidatedSliceSortSig<'a>> {
    use mires_object::jir::types::TypeKind;

    let physical_ok = match physical {
        None => true,
        Some(sig) => is_flat_single_lane_sig(sig) && sig.params.first().is_none_or(Option::is_none),
    };
    if !physical_ok
        || func.params().is_empty()
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
    {
        return None;
    }
    let capture_count = func.params().len() - 1;
    let &slice_ref_ty = func.sig.arguments.first()?;
    let TypeKind::Reference {
        pointee,
        mutable: true,
    } = input.table.get(slice_ref_ty).map(|d| &d.kind)?
    else {
        return None;
    };
    let TypeKind::Slice(elem_ty) = input.table.get(*pointee).map(|d| &d.kind)? else {
        return None;
    };
    let elem_desc = input.table.get(*elem_ty)?;
    if !elem_desc.layout.is_sized() {
        return None;
    }
    let capture_params: Vec<String> = if capture_count == 1 {
        vec!["_is_less".to_owned()]
    } else {
        (0..capture_count)
            .map(|i| format!("_is_less_{i}"))
            .collect()
    };
    let params: Vec<String> = std::iter::once("_v".to_owned())
        .chain(capture_params.iter().cloned())
        .collect();
    Some(ValidatedSliceSortSig {
        elem_ty: *elem_ty,
        elem_desc,
        capture_count,
        capture_params,
        params,
    })
}

fn resolve_slice_sort_cmp_name(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
    capture_count: usize,
) -> Option<String> {
    use mires_jir_ssa::repr::{OpKind, RCallee};
    use mires_object::jir::semantic::{CallSemantic, StandardOperation};

    let mut cmp_target = None;
    'search: for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                ..
            } = &op.kind
            {
                cmp_target = Some((*item, *link_name, args.clone()));
                break 'search;
            }
        }
    }
    let (cmp_item, cmp_link_name, cmp_args) = cmp_target?;
    // Verify `SliceSortCmp` expects the exact 1:1 capture parameters from `SliceSort` followed by
    // `(a, b)` and has no Phase-C JS parameter lane splits so flattened comparator signatures
    // never mismatch arity or argument order.
    let cmp_physical_ok = phase
        .abi()
        .and_then(|abi| abi.plan().call_signature(cmp_item))
        .is_none_or(|sig| {
            is_flat_single_lane_sig(sig)
                && sig.params.len() >= 2
                && sig.params[sig.params.len() - 2..]
                    .iter()
                    .all(Option::is_none)
        });
    if !cmp_physical_ok {
        return None;
    }
    let cmp_args_ok = if capture_count == 1 && cmp_args.is_empty() {
        true
    } else {
        cmp_args.len() == capture_count + 2
            && slice_sort_capture_args_match_params(func, input.table, &cmp_args[..capture_count])
    };
    if !cmp_args_ok {
        return None;
    }
    match input.call_retargets.get(&cmp_item) {
        Some(name) => Some(name.as_str().to_owned()),
        None => input.interns.str(cmp_link_name).map(str::to_owned),
    }
}

fn build_int_typed_array_sort_body(ctor: &str, cmp_name: String) -> Vec<Stmt> {
    // Unboxed integer TypedArray fast path: `TypedArray.prototype.sort()` uses numerical
    // ascending order in C++/Torque, which is 100% spec-identical to Rust `Ord::cmp` for all
    // 8/16/32-bit signed and unsigned integer TypedArrays (no NaN / -0). Plain JS arrays or
    // mismatched buffer views fall back cleanly to `__rt.slice_sort_val`.
    let v_off = jsast::member(jsast::id("_v"), OFF);
    let fast_cond = jsast::binary(
        BinOp::And,
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![jsast::id("_b")]),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(jsast::id("_b"), "constructor"),
            jsast::id(ctor),
        ),
    );
    let fast_sort = jsast::method_call(
        jsast::method_call(
            jsast::id("_b"),
            "subarray",
            vec![
                v_off.clone(),
                jsast::binary(BinOp::Add, v_off.clone(), jsast::id("_l")),
            ],
        ),
        "sort",
        Vec::new(),
    );
    let fallback = jsast::rt_call(
        "slice_sort_val",
        vec![
            jsast::id("_b"),
            v_off,
            jsast::id("_l"),
            jsast::id("_is_less"),
            jsast::id(cmp_name),
        ],
    );
    vec![
        jsast::let_("_l", jsast::member(jsast::id("_v"), LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, jsast::id("_l"), jsast::num(2.0)),
            vec![jsast::ret_void()],
        ),
        jsast::let_("_b", jsast::member(jsast::id("_v"), BUF)),
        jsast::if_(
            fast_cond,
            vec![jsast::expr_stmt(fast_sort), jsast::ret_void()],
        ),
        jsast::expr_stmt(fallback),
    ]
}

fn build_str_sort_body(is_native_str: bool) -> Vec<Stmt> {
    let call = jsast::rt_call(
        "slice_sort_str",
        vec![
            jsast::member(jsast::id("_v"), BUF),
            jsast::member(jsast::id("_v"), OFF),
            jsast::id("_sl"),
            jsast::boolean(is_native_str),
        ],
    );
    vec![
        jsast::let_("_sl", jsast::member(jsast::id("_v"), LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, jsast::id("_sl"), jsast::num(2.0)),
            vec![jsast::ret_void()],
        ),
        jsast::expr_stmt(call),
    ]
}

fn build_runtime_helper_sort_body(
    is_indirect: bool,
    capture_count: usize,
    capture_params: &[String],
    cmp_name: String,
) -> Vec<Stmt> {
    let helper = if is_indirect {
        "slice_sort_ind"
    } else {
        "slice_sort_val"
    };
    let (rt_env, rt_cmp) = if capture_count == 1 {
        (jsast::id("_is_less"), jsast::id(cmp_name))
    } else {
        let mut call_args: Vec<Expr> = capture_params.iter().map(jsast::id).collect();
        call_args.push(jsast::id("_a"));
        call_args.push(jsast::id("_b"));
        (
            jsast::null(),
            jsast::arrow(
                vec!["_".to_owned(), "_a".to_owned(), "_b".to_owned()],
                jsast::call(jsast::id(cmp_name), call_args),
            ),
        )
    };
    let call = jsast::rt_call(
        helper,
        vec![
            jsast::member(jsast::id("_v"), BUF),
            jsast::member(jsast::id("_v"), OFF),
            jsast::id("_sl"),
            rt_env,
            rt_cmp,
        ],
    );
    vec![
        jsast::let_("_sl", jsast::member(jsast::id("_v"), LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, jsast::id("_sl"), jsast::num(2.0)),
            vec![jsast::ret_void()],
        ),
        jsast::expr_stmt(call),
    ]
}

/// Host-delegated lowering for `core::slice::sort::{stable,unstable}::sort`
/// (`StandardOperation::SliceSort`). Replaces the fallback insertion-sort body with a direct call
/// to a monomorphic runtime helper (`__rt.slice_sort_val`, `__rt.slice_sort_ind`, or
/// `__rt.slice_sort_str` for `&str`/`NativeString` under `Ord::lt`), or a bare `return;` for ZST
/// element types.
pub(super) fn try_lower_slice_sort_verified(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredOutput>, Decline> {
    let Some(sig) = validate_slice_sort_sig(input, func, physical) else {
        return Ok(None);
    };
    if sig.elem_desc.layout.is_zst() {
        let decl = jsast::function(input.name.as_str(), sig.params, vec![jsast::ret_void()]);
        return finish(
            input,
            phase,
            decl,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            &super::loop_opt::ImmutableSliceFacts::default(),
            std::collections::BTreeMap::new(),
        )
        .map(Some);
    }
    let Some(cmp_name) = resolve_slice_sort_cmp_name(input, func, phase, sig.capture_count) else {
        return Ok(None);
    };
    let is_std_lt = sig.capture_count == 1
        && func
            .sig
            .arguments
            .get(1)
            .is_some_and(|&cmp_ty| is_standard_partial_ord_lt(input, cmp_ty));
    let is_indirect = input.table.is_indirect(sig.elem_ty);
    let body = if let Some(ctor) = int_typed_array_ctor(sig.elem_desc).filter(|_| is_std_lt) {
        build_int_typed_array_sort_body(ctor, cmp_name)
    } else if let Some(is_native_str) =
        str_slice_sort_kind(input, sig.elem_desc).filter(|_| is_std_lt)
    {
        build_str_sort_body(is_native_str)
    } else if !is_indirect && input.opts.is_optimized() {
        build_monomorphized_direct_slice_sort(&cmp_name, &sig.capture_params)
    } else if is_indirect
        && input.opts.is_optimized()
        && input.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
    {
        build_monomorphized_indirect_slice_sort(&cmp_name, &sig.capture_params)
    } else {
        build_runtime_helper_sort_body(
            is_indirect,
            sig.capture_count,
            &sig.capture_params,
            cmp_name,
        )
    };
    let decl = jsast::function(input.name.as_str(), sig.params, body);
    finish(
        input,
        phase,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        &super::loop_opt::ImmutableSliceFacts::default(),
        std::collections::BTreeMap::new(),
    )
    .map(Some)
}

/// Verifies that the leading `cmp_args` passed to `SliceSortCmp` trace 1:1 in exact order to
/// `func.params()[1..]` (supporting pass-through `Copy`/`Move`, reborrows, and un-simplified
/// `abi_flat` `Aggregate`+`BorrowView`+`Deref`+`Field` / `CellAlloc`+`CellStore`+`Deref` chains).
fn slice_sort_capture_args_match_params(
    func: &Func,
    table: &mires_object::jir::types::TypeTable,
    cmp_args: &[mires_jir_ssa::repr::ValueId],
) -> bool {
    use mires_jir_ssa::repr::{CellId, OpKind, Proj, Root, ValueId};

    let expected_params = &func.params()[1..];
    if cmp_args.len() != expected_params.len() {
        return false;
    }
    if cmp_args == expected_params {
        return true;
    }
    let mut def_op: std::collections::BTreeMap<ValueId, &mires_jir_ssa::repr::Op> =
        std::collections::BTreeMap::new();
    let mut single_cell_store: std::collections::BTreeMap<CellId, Option<ValueId>> =
        std::collections::BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_op.insert(res, op);
            }
            if let OpKind::CellStore { cell, v } = op.kind {
                single_cell_store
                    .entry(cell)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(v));
            }
        }
    }
    let trace_to_param = |mut v: ValueId| -> Option<ValueId> {
        for _ in 0..16 {
            if expected_params.contains(&v) {
                return Some(v);
            }
            let op = *def_op.get(&v)?;
            v = match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref] => *src,
                OpKind::Deref(ptr) => {
                    let ptr_op = *def_op.get(ptr)?;
                    match &ptr_op.kind {
                        OpKind::BorrowView {
                            root: Root::Value(agg),
                            path,
                            ..
                        } if path.is_empty() => *agg,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        } if path.is_empty() => (*single_cell_store.get(cell)?)?,
                        _ => return None,
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let mut cur = *base;
                    for _ in 0..8 {
                        let base_op = *def_op.get(&cur)?;
                        match &base_op.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                            OpKind::Deref(ptr) => {
                                let ptr_op = *def_op.get(ptr)?;
                                if let OpKind::BorrowView {
                                    root: Root::Value(agg),
                                    path,
                                    ..
                                } = &ptr_op.kind
                                {
                                    if path.is_empty() {
                                        cur = *agg;
                                        continue;
                                    }
                                }
                                return None;
                            }
                            OpKind::Aggregate { fields, .. } => {
                                cur = *fields.get(*field as usize)?;
                                break;
                            }
                            _ => return None,
                        }
                    }
                    cur
                }
                OpKind::CellLoad(cell) => (*single_cell_store.get(cell)?)?,
                _ => return None,
            };
        }
        expected_params.contains(&v).then_some(v)
    };
    cmp_args
        .iter()
        .zip(expected_params.iter())
        .all(|(&arg, &expected)| {
            trace_to_param(arg) == Some(expected)
                || func
                    .ty(arg)
                    .zip(func.ty(expected))
                    .is_some_and(|(a_ty, e_ty)| a_ty == e_ty && table.is_zst(a_ty))
        })
}

fn id(s: &str) -> Expr {
    jsast::id(s)
}

fn set_id(var: &str, rhs: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::ident(var), rhs)
}

fn set_idx(arr: &str, i: Expr, rhs: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::index(id(arr), i), rhs)
}

fn add_assign(var: &str, rhs: Expr) -> Stmt {
    jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Add,
        AssignTarget::ident(var),
        rhs,
    ))
}

fn sub_assign(var: &str, rhs: Expr) -> Stmt {
    jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Sub,
        AssignTarget::ident(var),
        rhs,
    ))
}

fn set_ra(off_expr: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::member(id("_sra"), OFF), off_expr)
}

fn set_rb(off_expr: Expr) -> Stmt {
    jsast::assign_stmt(AssignTarget::member(id("_srb"), OFF), off_expr)
}

fn sync_boxes(len_expr: Expr) -> Stmt {
    jsast::expr_stmt(jsast::rt_call(
        mires_runtime::rt_helper::ShimHelper::SyncBoxes.js_name(),
        vec![id("_sb"), id("_so"), len_expr],
    ))
}

/// Shared AST builder for monomorphized direct and indirect slice-sort bodies.
struct SortEmit<'a> {
    cmp_name: &'a str,
    capture_params: &'a [String],
    emit_dw: bool,
    bounds_msg: &'static str,
    invariant_msg: &'static str,
}

impl<'a> SortEmit<'a> {
    fn cmp_call(&self, a: Expr, b: Expr) -> Expr {
        let mut args: Vec<Expr> = self.capture_params.iter().map(|p| id(p)).collect();
        args.push(a);
        args.push(b);
        jsast::call(id(self.cmp_name), args)
    }

    fn cmp_vars(&self, a: &str, b: &str) -> Expr {
        self.cmp_call(id(a), id(b))
    }

    fn entry_bounds_check(&self) -> Stmt {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            self.bounds_msg,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ne, id("_sb"), Expr::Null),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, id("_so"), jsast::num(0.0)),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    }

    fn post_invariant_check(&self) -> Stmt {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            self.invariant_msg,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, jsast::member(id("_v"), BUF), id("_sb")),
                    jsast::binary(BinOp::StrictEq, jsast::member(id("_v"), OFF), id("_so")),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, jsast::member(id("_v"), LEN), id("_sl")),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    }

    fn prelude(&self) -> Vec<Stmt> {
        let mut stmts = vec![
            jsast::let_("_sl", jsast::member(id("_v"), LEN)),
            jsast::if_(
                jsast::binary(BinOp::Lt, id("_sl"), jsast::num(2.0)),
                vec![jsast::ret_void()],
            ),
            jsast::let_("_sb", jsast::member(id("_v"), BUF)),
            jsast::let_("_so", jsast::member(id("_v"), OFF)),
        ];
        if self.emit_dw {
            stmts.push(self.entry_bounds_check());
        }
        stmts
    }

    fn direct_len2_if(&self) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        let mut len2_body = vec![jsast::if_(
            self.cmp_vars("_srb", "_sra"),
            vec![
                jsast::let_("_st", idx(id("_sb"), id("_so"))),
                set_idx(
                    "_sb",
                    id("_so"),
                    idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0))),
                ),
                set_idx("_sb", bin(BinOp::Add, id("_so"), num(1.0)), id("_st")),
            ],
        )];
        if self.emit_dw {
            len2_body.push(self.post_invariant_check());
        }
        len2_body.push(jsast::ret_void());
        jsast::if_(bin(BinOp::StrictEq, id("_sl"), num(2.0)), len2_body)
    }

    fn direct_small_if(&self) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        // len <= 16 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on throw)
        let mut small_body = vec![
            jsast::let_("_se", bin(BinOp::Add, id("_so"), id("_sl"))),
            jsast::let_("_si", bin(BinOp::Add, id("_so"), num(1.0))),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_se")),
                vec![
                    set_ra(id("_si")),
                    set_rb(bin(BinOp::Sub, id("_si"), num(1.0))),
                    jsast::if_(
                        self.cmp_vars("_sra", "_srb"),
                        vec![
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(2.0))),
                            jsast::while_(
                                bin(BinOp::Ge, id("_sj"), id("_so")),
                                vec![
                                    set_rb(id("_sj")),
                                    jsast::if_(
                                        jsast::not(self.cmp_vars("_sra", "_srb")),
                                        vec![Stmt::Break(None)],
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                ],
                            ),
                            jsast::let_("_st", idx(id("_sb"), id("_si"))),
                            jsast::let_("_sk", id("_si")),
                            jsast::while_(
                                bin(BinOp::Gt, id("_sk"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                vec![
                                    set_idx(
                                        "_sb",
                                        id("_sk"),
                                        idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                                    ),
                                    sub_assign("_sk", num(1.0)),
                                ],
                            ),
                            set_idx("_sb", bin(BinOp::Add, id("_sj"), num(1.0)), id("_st")),
                        ],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ];
        if self.emit_dw {
            small_body.push(self.post_invariant_check());
        }
        small_body.push(jsast::ret_void());
        jsast::if_(bin(BinOp::Le, id("_sl"), num(16.0)), small_body)
    }

    fn direct_sorted_precheck(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let num = jsast::num;
        // len > 16: O(N) zero-alloc already-sorted pre-check before allocating Int32Array buffers
        vec![
            jsast::let_("_sord", jsast::boolean(true)),
            jsast::let_("_si", num(1.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    jsast::let_("_sp", bin(BinOp::Add, id("_so"), id("_si"))),
                    set_ra(id("_sp")),
                    set_rb(bin(BinOp::Sub, id("_sp"), num(1.0))),
                    jsast::if_(
                        self.cmp_vars("_sra", "_srb"),
                        vec![set_id("_sord", jsast::boolean(false)), Stmt::Break(None)],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::if_(
                id("_sord"),
                if self.emit_dw {
                    vec![self.post_invariant_check(), jsast::ret_void()]
                } else {
                    vec![jsast::ret_void()]
                },
            ),
        ]
    }

    fn direct_init_indices(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let num = jsast::num;
        vec![
            jsast::let_("_sa", jsast::new(id("Int32Array"), vec![id("_sl")])),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx("_sa", id("_si"), bin(BinOp::Add, id("_so"), id("_si"))),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ]
    }

    fn direct_run_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sch", jsast::boolean(false)),
            jsast::let_("_ss", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_ss"), id("_sl")),
                vec![
                    jsast::let_(
                        "_se",
                        jsast::cond(
                            bin(BinOp::Lt, bin(BinOp::Add, id("_ss"), num(16.0)), id("_sl")),
                            bin(BinOp::Add, id("_ss"), num(16.0)),
                            id("_sl"),
                        ),
                    ),
                    jsast::let_("_si", bin(BinOp::Add, id("_ss"), num(1.0))),
                    jsast::while_(
                        bin(BinOp::Lt, id("_si"), id("_se")),
                        vec![
                            jsast::let_("_soi", idx(id("_sa"), id("_si"))),
                            set_ra(id("_soi")),
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(1.0))),
                            jsast::let_("_soj", idx(id("_sa"), id("_sj"))),
                            set_rb(id("_soj")),
                            jsast::if_(
                                self.cmp_vars("_sra", "_srb"),
                                vec![
                                    set_id("_sch", jsast::boolean(true)),
                                    set_idx(
                                        "_sa",
                                        bin(BinOp::Add, id("_sj"), num(1.0)),
                                        id("_soj"),
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                    jsast::while_(
                                        bin(BinOp::Ge, id("_sj"), id("_ss")),
                                        vec![
                                            set_id("_soj", idx(id("_sa"), id("_sj"))),
                                            set_rb(id("_soj")),
                                            jsast::if_(
                                                jsast::not(self.cmp_vars("_sra", "_srb")),
                                                vec![Stmt::Break(None)],
                                            ),
                                            set_idx(
                                                "_sa",
                                                bin(BinOp::Add, id("_sj"), num(1.0)),
                                                id("_soj"),
                                            ),
                                            sub_assign("_sj", num(1.0)),
                                        ],
                                    ),
                                    set_idx(
                                        "_sa",
                                        bin(BinOp::Add, id("_sj"), num(1.0)),
                                        id("_soi"),
                                    ),
                                ],
                            ),
                            add_assign("_si", num(1.0)),
                        ],
                    ),
                    add_assign("_ss", num(16.0)),
                ],
            ),
        ]
    }

    fn direct_merge_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sc", jsast::new(id("Int32Array"), vec![id("_sl")])),
            jsast::let_("_sw", num(16.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_sw"), id("_sl")),
                vec![
                    jsast::let_("_s2w", bin(BinOp::Mul, id("_sw"), num(2.0))),
                    jsast::let_("_slo", num(0.0)),
                    jsast::while_(
                        bin(BinOp::Lt, id("_slo"), id("_sl")),
                        vec![
                            jsast::let_(
                                "_smid",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_sw")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_sw")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_(
                                "_shi",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_s2w")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_s2w")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_("_si", id("_slo")),
                            jsast::let_("_sj", id("_smid")),
                            jsast::let_("_sk", id("_slo")),
                            jsast::if_(
                                bin(BinOp::Lt, id("_smid"), id("_shi")),
                                vec![
                                    set_ra(idx(id("_sa"), id("_smid"))),
                                    set_rb(idx(id("_sa"), bin(BinOp::Sub, id("_smid"), num(1.0)))),
                                    jsast::if_(
                                        self.cmp_vars("_sra", "_srb"),
                                        vec![
                                            set_id("_sch", jsast::boolean(true)),
                                            jsast::let_("_sai", idx(id("_sa"), id("_si"))),
                                            jsast::let_("_saj", idx(id("_sa"), id("_sj"))),
                                            set_ra(id("_saj")),
                                            set_rb(id("_sai")),
                                            Stmt::LoopForever(vec![jsast::if_else(
                                                self.cmp_vars("_sra", "_srb"),
                                                vec![
                                                    set_idx("_sc", id("_sk"), id("_saj")),
                                                    add_assign("_sk", num(1.0)),
                                                    add_assign("_sj", num(1.0)),
                                                    jsast::if_(
                                                        bin(BinOp::Ge, id("_sj"), id("_shi")),
                                                        vec![Stmt::Break(None)],
                                                    ),
                                                    set_id("_saj", idx(id("_sa"), id("_sj"))),
                                                    set_ra(id("_saj")),
                                                ],
                                                vec![
                                                    set_idx("_sc", id("_sk"), id("_sai")),
                                                    add_assign("_sk", num(1.0)),
                                                    add_assign("_si", num(1.0)),
                                                    jsast::if_(
                                                        bin(BinOp::Ge, id("_si"), id("_smid")),
                                                        vec![Stmt::Break(None)],
                                                    ),
                                                    set_id("_sai", idx(id("_sa"), id("_si"))),
                                                    set_rb(id("_sai")),
                                                ],
                                            )]),
                                        ],
                                    ),
                                ],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_si"), id("_smid")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_si"))),
                                    add_assign("_si", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_sj"), id("_shi")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_sj"))),
                                    add_assign("_sj", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            add_assign("_slo", id("_s2w")),
                        ],
                    ),
                    jsast::let_("_st", id("_sa")),
                    set_id("_sa", id("_sc")),
                    set_id("_sc", id("_st")),
                    set_id("_sw", id("_s2w")),
                ],
            ),
        ]
    }

    fn direct_writeback(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::if_(jsast::not(id("_sch")), vec![jsast::ret_void()]),
            jsast::let_(
                "_siv",
                bin(
                    BinOp::And,
                    jsast::method_call(id("ArrayBuffer"), "isView", vec![id("_sb")]),
                    bin(
                        BinOp::Gt,
                        jsast::member(id("_sb"), "BYTES_PER_ELEMENT"),
                        num(0.0),
                    ),
                ),
            ),
            jsast::let_(
                "_stp",
                jsast::cond(
                    id("_siv"),
                    jsast::new(jsast::member(id("_sb"), "constructor"), vec![id("_sl")]),
                    jsast::new(id("Array"), vec![id("_sl")]),
                ),
            ),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx("_stp", id("_si"), idx(id("_sb"), idx(id("_sa"), id("_si")))),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::if_else(
                id("_siv"),
                vec![jsast::expr_stmt(jsast::method_call(
                    id("_sb"),
                    "set",
                    vec![id("_stp"), id("_so")],
                ))],
                vec![
                    set_id("_si", num(0.0)),
                    jsast::while_(
                        bin(BinOp::Lt, id("_si"), id("_sl")),
                        vec![
                            set_idx(
                                "_sb",
                                bin(BinOp::Add, id("_so"), id("_si")),
                                idx(id("_stp"), id("_si")),
                            ),
                            add_assign("_si", num(1.0)),
                        ],
                    ),
                ],
            ),
        ]
    }

    fn indirect_len2_if(&self) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        let mut len2_body = vec![
            jsast::let_("_s0", idx(id("_sb"), id("_so"))),
            jsast::let_("_s1", idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0)))),
            jsast::if_(
                self.cmp_call(id("_s1"), id("_s0")),
                vec![
                    set_idx("_sb", id("_so"), id("_s1")),
                    set_idx("_sb", bin(BinOp::Add, id("_so"), num(1.0)), id("_s0")),
                    sync_boxes(num(2.0)),
                ],
            ),
        ];
        if self.emit_dw {
            len2_body.push(self.post_invariant_check());
        }
        len2_body.push(jsast::ret_void());
        jsast::if_(bin(BinOp::StrictEq, id("_sl"), num(2.0)), len2_body)
    }

    fn indirect_small_if(&self) -> Stmt {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        // len <= 16 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on
        // throw; syncs `_boxes` only when mutated, including on unwind before rethrowing).
        let small_loop = vec![
            jsast::let_("_si", bin(BinOp::Add, id("_so"), num(1.0))),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_se")),
                vec![
                    jsast::let_("_sv", idx(id("_sb"), id("_si"))),
                    jsast::if_(
                        self.cmp_call(
                            id("_sv"),
                            idx(id("_sb"), bin(BinOp::Sub, id("_si"), num(1.0))),
                        ),
                        vec![
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(2.0))),
                            jsast::while_(
                                bin(BinOp::Ge, id("_sj"), id("_so")),
                                vec![
                                    jsast::if_(
                                        jsast::not(
                                            self.cmp_call(id("_sv"), idx(id("_sb"), id("_sj"))),
                                        ),
                                        vec![Stmt::Break(None)],
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                ],
                            ),
                            set_id("_sch", jsast::boolean(true)),
                            jsast::let_("_sk", id("_si")),
                            jsast::while_(
                                bin(BinOp::Gt, id("_sk"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                vec![
                                    set_idx(
                                        "_sb",
                                        id("_sk"),
                                        idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                                    ),
                                    sub_assign("_sk", num(1.0)),
                                ],
                            ),
                            set_idx("_sb", bin(BinOp::Add, id("_sj"), num(1.0)), id("_sv")),
                        ],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ];
        let mut small_body = vec![
            jsast::let_("_se", bin(BinOp::Add, id("_so"), id("_sl"))),
            jsast::let_("_sch", jsast::boolean(false)),
            Stmt::TryCatch {
                body: small_loop,
                binding: "_sex".to_owned(),
                handler: vec![
                    jsast::if_(id("_sch"), vec![sync_boxes(id("_sl"))]),
                    jsast::throw(id("_sex")),
                ],
            },
            jsast::if_(id("_sch"), vec![sync_boxes(id("_sl"))]),
        ];
        if self.emit_dw {
            small_body.push(self.post_invariant_check());
        }
        small_body.push(jsast::ret_void());
        jsast::if_(bin(BinOp::Le, id("_sl"), num(16.0)), small_body)
    }

    fn indirect_sorted_precheck(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        // len > 16: O(N) zero-alloc already-sorted pre-check before allocating element arrays
        vec![
            jsast::let_("_sord", jsast::boolean(true)),
            jsast::let_("_si", num(1.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    jsast::let_("_sp", bin(BinOp::Add, id("_so"), id("_si"))),
                    jsast::if_(
                        self.cmp_call(
                            idx(id("_sb"), id("_sp")),
                            idx(id("_sb"), bin(BinOp::Sub, id("_sp"), num(1.0))),
                        ),
                        vec![set_id("_sord", jsast::boolean(false)), Stmt::Break(None)],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::if_(
                id("_sord"),
                if self.emit_dw {
                    vec![self.post_invariant_check(), jsast::ret_void()]
                } else {
                    vec![jsast::ret_void()]
                },
            ),
        ]
    }

    fn indirect_init_elems(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sa", jsast::new(id("Array"), vec![id("_sl")])),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx(
                        "_sa",
                        id("_si"),
                        idx(id("_sb"), bin(BinOp::Add, id("_so"), id("_si"))),
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
        ]
    }

    fn indirect_run_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sch", jsast::boolean(false)),
            jsast::let_("_ss", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_ss"), id("_sl")),
                vec![
                    jsast::let_(
                        "_se",
                        jsast::cond(
                            bin(BinOp::Lt, bin(BinOp::Add, id("_ss"), num(16.0)), id("_sl")),
                            bin(BinOp::Add, id("_ss"), num(16.0)),
                            id("_sl"),
                        ),
                    ),
                    jsast::let_("_si", bin(BinOp::Add, id("_ss"), num(1.0))),
                    jsast::while_(
                        bin(BinOp::Lt, id("_si"), id("_se")),
                        vec![
                            jsast::let_("_sv", idx(id("_sa"), id("_si"))),
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(1.0))),
                            jsast::if_(
                                self.cmp_call(id("_sv"), idx(id("_sa"), id("_sj"))),
                                vec![
                                    set_id("_sch", jsast::boolean(true)),
                                    set_idx(
                                        "_sa",
                                        bin(BinOp::Add, id("_sj"), num(1.0)),
                                        idx(id("_sa"), id("_sj")),
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                    jsast::while_(
                                        bin(BinOp::Ge, id("_sj"), id("_ss")),
                                        vec![
                                            jsast::if_(
                                                jsast::not(self.cmp_call(
                                                    id("_sv"),
                                                    idx(id("_sa"), id("_sj")),
                                                )),
                                                vec![Stmt::Break(None)],
                                            ),
                                            set_idx(
                                                "_sa",
                                                bin(BinOp::Add, id("_sj"), num(1.0)),
                                                idx(id("_sa"), id("_sj")),
                                            ),
                                            sub_assign("_sj", num(1.0)),
                                        ],
                                    ),
                                    set_idx("_sa", bin(BinOp::Add, id("_sj"), num(1.0)), id("_sv")),
                                ],
                            ),
                            add_assign("_si", num(1.0)),
                        ],
                    ),
                    add_assign("_ss", num(16.0)),
                ],
            ),
        ]
    }

    fn indirect_merge_sort(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::let_("_sc", jsast::new(id("Array"), vec![id("_sl")])),
            jsast::let_("_sw", num(16.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_sw"), id("_sl")),
                vec![
                    jsast::let_("_s2w", bin(BinOp::Mul, id("_sw"), num(2.0))),
                    jsast::let_("_slo", num(0.0)),
                    jsast::while_(
                        bin(BinOp::Lt, id("_slo"), id("_sl")),
                        vec![
                            jsast::let_(
                                "_smid",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_sw")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_sw")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_(
                                "_shi",
                                jsast::cond(
                                    bin(
                                        BinOp::Lt,
                                        bin(BinOp::Add, id("_slo"), id("_s2w")),
                                        id("_sl"),
                                    ),
                                    bin(BinOp::Add, id("_slo"), id("_s2w")),
                                    id("_sl"),
                                ),
                            ),
                            jsast::let_("_si", id("_slo")),
                            jsast::let_("_sj", id("_smid")),
                            jsast::let_("_sk", id("_slo")),
                            jsast::if_(
                                bin(BinOp::Lt, id("_smid"), id("_shi")),
                                vec![jsast::if_(
                                    self.cmp_call(
                                        idx(id("_sa"), id("_smid")),
                                        idx(id("_sa"), bin(BinOp::Sub, id("_smid"), num(1.0))),
                                    ),
                                    vec![
                                        set_id("_sch", jsast::boolean(true)),
                                        jsast::let_("_sai", idx(id("_sa"), id("_si"))),
                                        jsast::let_("_saj", idx(id("_sa"), id("_sj"))),
                                        Stmt::LoopForever(vec![jsast::if_else(
                                            self.cmp_call(id("_saj"), id("_sai")),
                                            vec![
                                                set_idx("_sc", id("_sk"), id("_saj")),
                                                add_assign("_sk", num(1.0)),
                                                add_assign("_sj", num(1.0)),
                                                jsast::if_(
                                                    bin(BinOp::Ge, id("_sj"), id("_shi")),
                                                    vec![Stmt::Break(None)],
                                                ),
                                                set_id("_saj", idx(id("_sa"), id("_sj"))),
                                            ],
                                            vec![
                                                set_idx("_sc", id("_sk"), id("_sai")),
                                                add_assign("_sk", num(1.0)),
                                                add_assign("_si", num(1.0)),
                                                jsast::if_(
                                                    bin(BinOp::Ge, id("_si"), id("_smid")),
                                                    vec![Stmt::Break(None)],
                                                ),
                                                set_id("_sai", idx(id("_sa"), id("_si"))),
                                            ],
                                        )]),
                                    ],
                                )],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_si"), id("_smid")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_si"))),
                                    add_assign("_si", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            jsast::while_(
                                bin(BinOp::Lt, id("_sj"), id("_shi")),
                                vec![
                                    set_idx("_sc", id("_sk"), idx(id("_sa"), id("_sj"))),
                                    add_assign("_sj", num(1.0)),
                                    add_assign("_sk", num(1.0)),
                                ],
                            ),
                            add_assign("_slo", id("_s2w")),
                        ],
                    ),
                    jsast::let_("_st", id("_sa")),
                    set_id("_sa", id("_sc")),
                    set_id("_sc", id("_st")),
                    set_id("_sw", id("_s2w")),
                ],
            ),
        ]
    }

    fn indirect_writeback(&self) -> Vec<Stmt> {
        let bin = jsast::binary;
        let idx = jsast::index;
        let num = jsast::num;
        vec![
            jsast::if_(jsast::not(id("_sch")), vec![jsast::ret_void()]),
            set_id("_si", num(0.0)),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_sl")),
                vec![
                    set_idx(
                        "_sb",
                        bin(BinOp::Add, id("_so"), id("_si")),
                        idx(id("_sa"), id("_si")),
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
            sync_boxes(id("_sl")),
        ]
    }
}

/// Emits a monomorphized, spec-stable, panic-safe, re-entrant inline sort for direct
/// (`!is_indirect`) slices with a custom comparator `cmp_name`.
///
/// Calling `cmp_name` directly (instead of passing it as an opaque callback to the shared
/// `__rt.slice_sort`) gives V8/JSC a monomorphic call site so TurboFan inlines `cmp_name`,
/// escape-analyzes the reusable `{ $b, $o }` slot views into registers, and hoists closure/vtable
/// loads out of the comparison loops.
pub(crate) fn build_monomorphized_direct_slice_sort(
    cmp_name: &str,
    capture_params: &[String],
) -> Vec<Stmt> {
    let emit = SortEmit {
        cmp_name,
        capture_params,
        emit_dw: dynamic_witness::enabled(),
        bounds_msg: "monomorphized direct slice_sort bounds violated",
        invariant_msg: "monomorphized direct slice_sort length/buffer invariant violated",
    };
    let mut stmts = emit.prelude();
    stmts.extend([
        jsast::let_(
            "_sra",
            jsast::object_of(vec![(BUF, id("_sb")), (OFF, id("_so"))]),
        ),
        jsast::let_(
            "_srb",
            jsast::object_of(vec![
                (BUF, id("_sb")),
                (OFF, jsast::binary(BinOp::Add, id("_so"), jsast::num(1.0))),
            ]),
        ),
        emit.direct_len2_if(),
        emit.direct_small_if(),
    ]);
    stmts.extend(emit.direct_sorted_precheck());
    stmts.extend(emit.direct_init_indices());
    stmts.extend(emit.direct_run_sort());
    stmts.extend(emit.direct_merge_sort());
    stmts.extend(emit.direct_writeback());
    if emit.emit_dw {
        stmts.push(emit.post_invariant_check());
    }
    stmts
}

/// Emits a monomorphized, spec-stable, panic-safe, re-entrant inline sort for indirect
/// (`is_indirect`) slices under optimized non-`ReleaseSize` profiles, passing direct element
/// object references (`_sb[i]`) straight to `cmp_name` with zero `{ $b, $o }` wrapper allocations
/// and syncing `_boxes` via `__rt.sync_boxes`.
pub(crate) fn build_monomorphized_indirect_slice_sort(
    cmp_name: &str,
    capture_params: &[String],
) -> Vec<Stmt> {
    let emit = SortEmit {
        cmp_name,
        capture_params,
        emit_dw: dynamic_witness::enabled(),
        bounds_msg: "monomorphized indirect slice_sort bounds violated",
        invariant_msg: "monomorphized indirect slice_sort length/buffer invariant violated",
    };
    let mut stmts = emit.prelude();
    stmts.extend([emit.indirect_len2_if(), emit.indirect_small_if()]);
    stmts.extend(emit.indirect_sorted_precheck());
    stmts.extend(emit.indirect_init_elems());
    stmts.extend(emit.indirect_run_sort());
    stmts.extend(emit.indirect_merge_sort());
    stmts.extend(emit.indirect_writeback());
    if emit.emit_dw {
        stmts.push(emit.post_invariant_check());
    }
    stmts
}

/// JS comparison follows Rust ordering when each code unit holds one UTF-8 byte.
/// Transparent wrappers may define their own `Ord`. A true result indicates
/// an owned string whose payload must be extracted.
fn str_slice_sort_kind(
    input: &LowerInput<'_>,
    desc: &mires_object::jir::types::TypeDescriptor,
) -> Option<bool> {
    use mires_object::jir::types::{RepresentationCandidate, TypeKind};
    if !input.str_repr.is_bytes()
        || desc.js.transparent.is_some()
        || desc.layout.is_zst()
        || !desc.layout.is_sized()
    {
        return None;
    }
    if let TypeKind::Reference {
        pointee,
        mutable: false,
    } = desc.kind
    {
        if input
            .table
            .get(pointee)
            .is_some_and(|p| p.js.transparent.is_none() && matches!(p.kind, TypeKind::Str))
        {
            return Some(false);
        }
    }
    if input.plans.heap.native_string_enabled()
        && desc.candidate() == RepresentationCandidate::String
    {
        return Some(true);
    }
    None
}

/// Returns the matching JavaScript integer TypedArray constructor for bare primitive 8/16/32-bit
/// Rust integers (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `isize`, `usize`). Deliberately does NOT
/// peel transparent newtypes (which may define custom `Ord`) and excludes floats (`-0`/`NaN`) and
/// 64/128-bit BigInt integers.
fn int_typed_array_ctor(desc: &mires_object::jir::types::TypeDescriptor) -> Option<&'static str> {
    use mires_object::jir::types::TypeKind;
    if desc.js.transparent.is_some() || desc.layout.is_zst() || !desc.layout.is_sized() {
        return None;
    }
    match desc.kind {
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        } => Some("Uint8Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W8,
        } => Some("Int8Array"),
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        } => Some("Uint16Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W16,
        } => Some("Int16Array"),
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        } => Some("Uint32Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        } => Some("Int32Array"),
        _ => None,
    }
}

/// Checks whether `cmp_arg_ty` (`&mut F` in `slice::sort::{stable,unstable}::sort<T, F>`) is a
/// zero-sized `FnDef` resolving directly to `core::cmp::PartialOrd::lt` (or its primitive impl in
/// `core::cmp::impls`), ruling out closures, function pointers, and custom comparators.
fn is_standard_partial_ord_lt(
    input: &LowerInput<'_>,
    cmp_arg_ty: mires_object::jir::semantic::TypeId,
) -> bool {
    use mires_object::jir::types::TypeKind;
    let Some(TypeKind::Reference {
        pointee: fn_ty,
        mutable: true,
    }) = input.table.get(cmp_arg_ty).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(f_desc) = input.table.get(*fn_ty) else {
        return false;
    };
    if !f_desc.layout.is_zst() {
        return false;
    }
    let TypeKind::FnDef {
        instance: Some(direct),
        ..
    } = &f_desc.kind
    else {
        return false;
    };
    let Some(entry) = input.plans.items.get(&direct.item) else {
        return false;
    };
    entry.is_core && entry.standard == Some(StandardOperation::PartialOrdLt)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::{Interns, SigId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, DirectItemRef, ItemId,
        Signature, StandardOperation, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldIdx, FieldKey, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind,
    };
    use mires_object::opts::Opts;

    use super::*;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::{CallRetargets, LoweringPhase, WholeProgramPlans};

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs self-contained JIR fixtures covering positive and negative slice_sort cases"
    )]
    fn slice_sort_emits_typed_array_fast_path_for_primitive_ints_and_rejects_others() {
        const UNIT: TypeId = TypeId(1);
        const ELEM: TypeId = TypeId(2);
        const SLICE: TypeId = TypeId(3);
        const MUT_SLICE: TypeId = TypeId(4);
        const CMP_FN: TypeId = TypeId(5);
        const MUT_CMP_FN: TypeId = TypeId(6);
        const INNER_I32: TypeId = TypeId(7);

        let base_js = JsFacts::plain;

        let run_case = |elem_desc: TypeDescriptor,
                        cmp_kind: TypeKind,
                        cmp_zst: bool,
                        is_core: bool,
                        cmp_item: ItemId,
                        cmp_link: &str,
                        cmp_standard: Option<StandardOperation>|
         -> String {
            let mut interns = Interns::new();
            let cmp_str = interns.intern_str(cmp_link);
            let sort_cmp_str = interns.intern_str("mires_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_I32,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(INNER_I32),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unknown(false),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_SLICE),
            });
            let fn_kind = match cmp_kind {
                TypeKind::FnDef { def, sig, .. } => TypeKind::FnDef {
                    def,
                    sig,
                    instance: Some(DirectItemRef {
                        item: cmp_item,
                        link_name: cmp_str,
                    }),
                },
                other => other,
            };
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: fn_kind,
                layout: if cmp_zst {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::unknown(true)
                },
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_CMP_FN),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                cmp_item,
                ItemEntry {
                    name: cmp_link.to_owned(),
                    params: Some(2),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: cmp_standard,
                },
            );
            let name = JsName::new("test_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = Opts::default();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let lowered = try_lower_slice_sort(
                &input,
                &func,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                None,
            )
            .expect("lowering succeeds")
            .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let cmp_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 50,
            },
            instantiation: 0,
        };
        let fn_def = TypeKind::FnDef {
            def: cmp_item.definition,
            sig: SigId(0),
            instance: None,
        };
        let int_desc = |signed, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(
                    u64::from(width.bytes()),
                    std::num::NonZeroU64::new(u64::from(width.bytes())).unwrap(),
                ),
                js: base_js(ELEM),
            }
        };

        // Positive: all 8/16/32-bit signed and unsigned integer slices with core PartialOrd::lt.
        for (signed, bits, ctor, link) in [
            (
                false,
                8,
                "Uint8Array",
                "core$cmp$impls$_impl_1$lt$h0123456789abcdef",
            ),
            (
                true,
                8,
                "Int8Array",
                "core$cmp$impls$_impl_2$lt$h0123456789abcdef",
            ),
            (
                false,
                16,
                "Uint16Array",
                "core$cmp$impls$_impl_3$lt$h0123456789abcdef",
            ),
            (
                true,
                16,
                "Int16Array",
                "core$cmp$impls$_impl_4$lt$h0123456789abcdef",
            ),
            (
                false,
                32,
                "Uint32Array",
                "core$cmp$PartialOrd$lt$h0123456789abcdef",
            ),
            (
                true,
                32,
                "Int32Array",
                "core$cmp$impls$_impl_5$lt$h0123456789abcdef",
            ),
        ] {
            let js = run_case(
                int_desc(signed, bits),
                fn_def.clone(),
                true,
                true,
                cmp_item,
                link,
                Some(StandardOperation::PartialOrdLt),
            );
            assert!(
                js.contains(&format!("constructor === {ctor}"))
                    && js.contains("ArrayBuffer.isView(_b)")
                    && js.contains(".subarray(_v.$o, _v.$o + _l).sort()")
                    && js.contains("__rt.slice_sort_val("),
                "expected {ctor} fast path with slice_sort_val fallback, got:\n{js}"
            );
        }

        // Negative 1: f64 must NOT emit Float64Array.sort (NaN / -0 semantics).
        let f64_desc = TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM),
        };
        let js_f64 = run_case(
            f64_desc,
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_f64.contains("subarray") && js_f64.contains("__rt.slice_sort_val("),
            "f64 must stay on __rt.slice_sort_val:\n{js_f64}"
        );

        // Negative 2: u64 must NOT emit BigUint64Array fast path.
        let js_u64 = run_case(
            int_desc(false, 64),
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_u64.contains("subarray") && js_u64.contains("__rt.slice_sort_val("),
            "u64 must stay on __rt.slice_sort_val:\n{js_u64}"
        );

        // Negative 3: transparent newtype over i32 (may have custom Ord) must NOT take fast path.
        let rev_desc = TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::interns::StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: INNER_I32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: INNER_I32,
                }),
                peeled: INNER_I32,
                ..base_js(ELEM)
            },
        };
        let js_rev = run_case(
            rev_desc,
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_rev.contains("subarray") && js_rev.contains("__rt.slice_sort_val("),
            "transparent newtype must stay on __rt.slice_sort_val:\n{js_rev}"
        );

        // Negative 4: custom Closure comparator on i32 must NOT take fast path.
        let closure_kind = TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 88,
            },
            upvars: Vec::new(),
            fn_pointer_shim: None,
        };
        let js_closure = run_case(
            int_desc(true, 32),
            closure_kind,
            true,
            false,
            cmp_item,
            "my_crate$closure$h0123456789abcdef",
            None,
        );
        assert!(
            !js_closure.contains("subarray") && js_closure.contains("__rt.slice_sort_val("),
            "custom closure comparator must stay on __rt.slice_sort_val:\n{js_closure}"
        );

        // Negative 5: non-core FnDef or PartialOrd::gt must NOT take fast path.
        let js_non_core = run_case(
            int_desc(true, 32),
            fn_def.clone(),
            true,
            false,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
            Some(StandardOperation::PartialOrdLt),
        );
        assert!(
            !js_non_core.contains("subarray") && js_non_core.contains("__rt.slice_sort_val("),
            "non-core FnDef must stay on __rt.slice_sort_val:\n{js_non_core}"
        );
        let js_gt = run_case(
            int_desc(true, 32),
            fn_def,
            true,
            true,
            cmp_item,
            "core$cmp$impls$_impl_5$gt$h0123456789abcdef",
            None,
        );
        assert!(
            !js_gt.contains("subarray") && js_gt.contains("__rt.slice_sort_val("),
            "PartialOrd::gt must stay on __rt.slice_sort_val:\n{js_gt}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs JIR fixtures testing slice_sort_ind and slice_sort_str positive/negative cases"
    )]
    fn slice_sort_dispatches_specialized_val_ind_and_str_helpers() {
        const UNIT: TypeId = TypeId(1);
        const ELEM: TypeId = TypeId(2);
        const SLICE: TypeId = TypeId(3);
        const MUT_SLICE: TypeId = TypeId(4);
        const CMP_FN: TypeId = TypeId(5);
        const MUT_CMP_FN: TypeId = TypeId(6);
        const STR_TY: TypeId = TypeId(7);
        const WRAP_STR_TY: TypeId = TypeId(8);
        const INNER_STRING: TypeId = TypeId(9);

        let base_js = |id, is_indirect| JsFacts {
            is_indirect,
            ..JsFacts::plain(id)
        };

        struct CaseCfg {
            fat_str: bool,
            native_string: bool,
            custom_closure: bool,
        }

        let run_case = |elem_desc: TypeDescriptor, cfg: CaseCfg| -> String {
            let mut interns = Interns::new();
            let cmp_link = if cfg.custom_closure {
                "my_crate$closure$h0123456789abcdef"
            } else {
                "core$cmp$PartialOrd$lt$h0123456789abcdef"
            };
            let cmp_str = interns.intern_str(cmp_link);
            let sort_cmp_str = interns.intern_str("mires_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT, false),
            });
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unknown(false),
                js: base_js(STR_TY, false),
            });
            interns.intern_type(TypeDescriptor {
                id: WRAP_STR_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 91,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::interns::StrId(0),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: STR_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::unknown(false),
                js: JsFacts {
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: STR_TY,
                    }),
                    peeled: STR_TY,
                    ..base_js(WRAP_STR_TY, false)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_STRING,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 92,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
                js: base_js(INNER_STRING, true),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unknown(false),
                js: base_js(SLICE, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_SLICE, false),
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                instantiation: 0,
            };
            let cmp_kind = if cfg.custom_closure {
                TypeKind::Closure {
                    def: cmp_item.definition,
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                }
            } else {
                TypeKind::FnDef {
                    def: cmp_item.definition,
                    sig: SigId(0),
                    instance: Some(DirectItemRef {
                        item: cmp_item,
                        link_name: cmp_str,
                    }),
                }
            };
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: cmp_kind,
                layout: LayoutFacts::zst(),
                js: base_js(CMP_FN, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
                js: base_js(MUT_CMP_FN, false),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                cmp_item,
                ItemEntry {
                    name: cmp_link.to_owned(),
                    params: Some(2),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: !cfg.custom_closure,
                    is_zst_closure_receiver: false,
                    standard: (!cfg.custom_closure).then_some(StandardOperation::PartialOrdLt),
                },
            );
            let name = JsName::new("test_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = Opts::default();
            let heap_plan = crate::analysis::heap::DEFAULT_HEAP_PLAN
                .clone()
                .with_native_string(cfg.native_string);
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &heap_plan,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::from_fat(cfg.fat_str),
                ascii: None,
            };
            let lowered = try_lower_slice_sort(
                &input,
                &func,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                None,
            )
            .expect("lowering succeeds")
            .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let ref_str_desc = |pointee| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM, false),
        };
        let string_desc = |candidate| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 93,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM, true),
        };

        // 1. Plain indirect struct -> __rt.slice_sort_ind
        let js_ind = run_case(
            string_desc(StructCandidate::None),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_ind.contains("__rt.slice_sort_ind(") && !js_ind.contains("slice_sort_str"),
            "indirect struct must dispatch to slice_sort_ind:\n{js_ind}"
        );

        // 2. `&str` under Bytes + !fat_str + Ord::lt -> __rt.slice_sort_str(..., false)
        let js_str = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_str.contains("if (_sl < 2)")
                && js_str.contains("__rt.slice_sort_str(_v.$b, _v.$o, _sl, false)"),
            "&str Ord::lt must guard len < 2 and dispatch to slice_sort_str(..., false):\n{js_str}"
        );

        // 3. NativeString (`String`) under Bytes + !fat_str + native_string_enabled -> slice_sort_str(..., true)
        let js_nstr = run_case(
            string_desc(StructCandidate::String),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_nstr.contains("if (_sl < 2)")
                && js_nstr.contains("__rt.slice_sort_str(_v.$b, _v.$o, _sl, true)"),
            "NativeString Ord::lt must guard len < 2 and dispatch to slice_sort_str(..., true):\n{js_nstr}"
        );

        // 4. Negative: `&str` with fat_str=true must NOT use slice_sort_str.
        let js_fat = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: true,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_fat.contains("__rt.slice_sort_val(") && !js_fat.contains("slice_sort_str"),
            "fat_str &str must fall back to slice_sort_val:\n{js_fat}"
        );

        // 5. Negative: `String` with native_string_enabled=false must use slice_sort_ind.
        let js_non_native = run_case(
            string_desc(StructCandidate::String),
            CaseCfg {
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_non_native.contains("__rt.slice_sort_ind(")
                && !js_non_native.contains("slice_sort_str"),
            "non-native String must fall back to slice_sort_ind:\n{js_non_native}"
        );

        // 7. Negative: `&MyStr` (transparent DST wrapper around `str`) must NOT use slice_sort_str.
        let js_wrap_str = run_case(
            ref_str_desc(WRAP_STR_TY),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_wrap_str.contains("__rt.slice_sort_val(") && !js_wrap_str.contains("slice_sort_str"),
            "&MyStr transparent wrapper must NOT use slice_sort_str:\n{js_wrap_str}"
        );

        // 8. Negative: transparent newtype over `String` must NOT use slice_sort_str.
        let mut wrap_string = string_desc(StructCandidate::String);
        wrap_string.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: INNER_STRING,
        });
        wrap_string.js.peeled = INNER_STRING;
        let js_wrap_string = run_case(
            wrap_string,
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_wrap_string.contains("__rt.slice_sort_ind(")
                && !js_wrap_string.contains("slice_sort_str"),
            "transparent newtype over String must NOT use slice_sort_str:\n{js_wrap_string}"
        );

        // 9. Negative: custom closure comparator on `&str` must NOT use slice_sort_str.
        let js_custom = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: true,
            },
        );
        assert!(
            js_custom.contains("__rt.slice_sort_val(") && !js_custom.contains("slice_sort_str"),
            "custom closure on &str must fall back to slice_sort_val:\n{js_custom}"
        );
    }

    #[test]
    fn monomorphized_direct_slice_sort_respects_opt_mode_and_indirect() {
        use mires_object::opts::OptimizerMode;

        let base_js = JsFacts::plain;

        let run_case = |is_indirect: bool,
                        optimizer: OptimizerMode,
                        profile: Option<crate::opts::Profile>|
         -> String {
            let mut interns = Interns::new();
            let sort_cmp_str = interns.intern_str("mires_sort_cmp");

            const UNIT: TypeId = TypeId(1);
            const ELEM: TypeId = TypeId(2);
            const SLICE: TypeId = TypeId(3);
            const MUT_SLICE: TypeId = TypeId(4);
            const CMP_FN: TypeId = TypeId(5);
            const MUT_CMP_FN: TypeId = TypeId(6);

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect,
                    ..base_js(ELEM)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(MUT_SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 91,
                    },
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(MUT_CMP_FN),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                sort_cmp_item,
                ItemEntry {
                    name: "custom_direct_cmp".to_owned(),
                    params: Some(3),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let name = JsName::new("test_direct_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = crate::opts::Opts::default()
                .with_optimizer(if optimizer == OptimizerMode::On {
                    crate::opts::OptimizerConfig::on()
                } else {
                    crate::opts::OptimizerConfig::default()
                })
                .with_profile(profile);
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let lowered = try_lower_slice_sort(
                &input,
                &func,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                None,
            )
            .expect("lowering succeeds")
            .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        // Positive 1: non-indirect element with OptimizerMode::On emits monomorphized direct sort
        // with zero-alloc already-sorted pre-check before `Int32Array`.
        let opt_direct = run_case(false, OptimizerMode::On, None);
        assert!(
            opt_direct.contains("mires_sort_cmp(_is_less,")
                && !opt_direct.contains("__rt.slice_sort(")
                && opt_direct.contains("new Int32Array(")
                && opt_direct.contains("_sord"),
            "expected monomorphized direct slice sort with sorted pre-check, got:\n{opt_direct}"
        );

        // Positive 2: indirect element with OptimizerMode::On (non-ReleaseSize / ReleaseSpeed)
        // emits monomorphized indirect sort with direct comparator calls and `__rt.sync_boxes`.
        for prof in [None, Some(crate::opts::Profile::ReleaseSpeed)] {
            let opt_indirect = run_case(true, OptimizerMode::On, prof);
            assert!(
                opt_indirect.contains("mires_sort_cmp(_is_less,")
                    && opt_indirect.contains("__rt.sync_boxes(")
                    && !opt_indirect.contains("__rt.slice_sort_ind(")
                    && !opt_indirect.contains("new Int32Array("),
                "expected monomorphized indirect slice sort for profile={prof:?}, got:\n{opt_indirect}"
            );
        }

        // Negative 1: OptimizerMode::Off stays on __rt.slice_sort_val / __rt.slice_sort_ind.
        let unopt = run_case(false, OptimizerMode::Off, None);
        assert!(
            unopt.contains("__rt.slice_sort_val("),
            "unoptimized direct sort must stay on __rt.slice_sort_val:\n{unopt}"
        );
        let unopt_ind = run_case(true, OptimizerMode::Off, None);
        assert!(
            unopt_ind.contains("__rt.slice_sort_ind("),
            "unoptimized indirect sort must stay on __rt.slice_sort_ind:\n{unopt_ind}"
        );

        // Negative 2: ReleaseSize keeps indirect element sort compact on __rt.slice_sort_ind.
        let size_indirect = run_case(
            true,
            OptimizerMode::On,
            Some(crate::opts::Profile::ReleaseSize),
        );
        assert!(
            size_indirect.contains("__rt.slice_sort_ind(")
                && !size_indirect.contains("__rt.sync_boxes("),
            "ReleaseSize indirect element sort must stay on __rt.slice_sort_ind:\n{size_indirect}"
        );
    }

    #[test]
    fn flattened_slice_sort_forwards_capture_lanes_directly_and_adapts_indirect() {
        // Flattened multi-capture comparator (`capture_count == 2`): forwards both capture
        // lanes directly into `my_flat_cmp(_is_less_0, _is_less_1, ...)` with zero adapter in
        // optimized direct and non-ReleaseSize indirect modes, and adapts cleanly for ReleaseSize.
        let run_flat_cmp_case =
            |indirect_elem: bool, profile: Option<crate::opts::Profile>| -> String {
                use mires_object::jir::types::{IntFacts, IntWidth};
                const F_UNIT: TypeId = TypeId(1);
                const F_ELEM: TypeId = TypeId(2);
                const F_SLICE: TypeId = TypeId(3);
                const F_MUT_SLICE: TypeId = TypeId(4);
                let f_plain_js = |id: TypeId, is_indirect: bool| JsFacts {
                    is_indirect,
                    ..JsFacts::plain(id)
                };
                let mut interns = Interns::new();
                let sort_cmp_str = interns.intern_str("my_flat_cmp");
                interns.intern_type(TypeDescriptor {
                    id: F_UNIT,
                    name: None,
                    kind: TypeKind::Tuple(Vec::new()),
                    layout: LayoutFacts::zst(),
                    js: f_plain_js(F_UNIT, false),
                });
                interns.intern_type(TypeDescriptor {
                    id: F_ELEM,
                    name: None,
                    kind: if indirect_elem {
                        TypeKind::Tuple(vec![F_UNIT])
                    } else {
                        TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W32,
                        }
                    },
                    layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                    js: JsFacts {
                        shape: if indirect_elem {
                            JsShape::Plain
                        } else {
                            JsShape::Int(IntFacts {
                                signed: true,
                                width: IntWidth::W32,
                            })
                        },
                        ..f_plain_js(F_ELEM, indirect_elem)
                    },
                });
                interns.intern_type(TypeDescriptor {
                    id: F_SLICE,
                    name: None,
                    kind: TypeKind::Slice(F_ELEM),
                    layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                    js: f_plain_js(F_SLICE, false),
                });
                interns.intern_type(TypeDescriptor {
                    id: F_MUT_SLICE,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: F_SLICE,
                        mutable: true,
                    },
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                    js: f_plain_js(F_MUT_SLICE, false),
                });
                let sort_item = ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 201,
                    },
                    instantiation: 0,
                };
                let cmp_item = ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 202,
                    },
                    instantiation: 0,
                };
                let sig = Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![F_MUT_SLICE, F_ELEM, F_ELEM],
                    result: F_UNIT,
                };
                let mut b = FuncBuilder::new(sort_item, sig.clone());
                let entry = FuncBuilder::ENTRY;
                let _v = b.param(F_MUT_SLICE, OriginId(0));
                let c0 = b.param(F_ELEM, OriginId(0));
                let c1 = b.param(F_ELEM, OriginId(0));
                let dummy = b.op(
                    entry,
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    F_ELEM,
                    OriginId(0),
                );
                b.effect(
                    entry,
                    OpKind::Call {
                        callee: crate::jir::repr::RCallee::Direct {
                            item: cmp_item,
                            link_name: sort_cmp_str,
                        },
                        args: vec![c0, c1, dummy, dummy],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                    },
                    OriginId(0),
                );
                b.terminate(entry, RTerm::Return(None));
                let func = b.finish();
                let name = JsName::new("test_flat_sort".to_owned());
                let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                    .with_abi(Some(sig.abi));
                let body = Body::Function(mires_object::jir::semantic::FnBody {
                    item: sort_item,
                    signature: sig,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Standard(StandardOperation::SliceSort),
                });
                let opts = Opts::default().with_optimized().with_profile(profile);
                let items: ItemIndex = BTreeMap::new();
                let drop_glue = DropGlueIndex::default();
                let vtables = VtableIndex::default();
                let call_retargets = CallRetargets::default();
                let plans = WholeProgramPlans {
                    items: &items,
                    drop_glue: &drop_glue,
                    vtables: &vtables,
                    ..WholeProgramPlans::default()
                };
                let input = LowerInput {
                    name: &name,
                    summary: &summary,
                    body: crate::item::BodyRef::Decoded(&body),
                    origins: None,
                    origin_object: None,
                    interns: &interns,
                    table: &interns.types,
                    opts: &opts,
                    plans: &plans,
                    call_retargets: &call_retargets,
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    ascii: None,
                };
                let lowered = try_lower_slice_sort(
                    &input,
                    &func,
                    LoweringPhase::Final {
                        abi: None,
                        bigints: None,
                    },
                    None,
                )
                .expect("lowering succeeds")
                .expect("flattened slice_sort produces lowered item");
                jsast::stmt_to_string(&lowered.decl)
            };

        let flat_opt_js = run_flat_cmp_case(false, None);
        assert!(
            flat_opt_js.contains("function test_flat_sort(_v, _is_less_0, _is_less_1)")
                && flat_opt_js.contains("my_flat_cmp(_is_less_0, _is_less_1, _sra, _srb)"),
            "optimized flattened slice sort must pass capture lanes directly:\n{flat_opt_js}"
        );
        let flat_ind_speed_js = run_flat_cmp_case(true, Some(crate::opts::Profile::ReleaseSpeed));
        assert!(
            flat_ind_speed_js.contains("my_flat_cmp(_is_less_0, _is_less_1,")
                && flat_ind_speed_js.contains("__rt.sync_boxes(")
                && !flat_ind_speed_js.contains("__rt.slice_sort_ind("),
            "ReleaseSpeed indirect flattened slice sort must monomorphize directly:\n{flat_ind_speed_js}"
        );
        let flat_ind_size_js = run_flat_cmp_case(true, Some(crate::opts::Profile::ReleaseSize));
        assert!(
            flat_ind_size_js.contains("__rt.slice_sort_ind(")
                && flat_ind_size_js.contains("my_flat_cmp(_is_less_0, _is_less_1, _a, _b)"),
            "ReleaseSize indirect flattened slice sort must forward capture lanes through adapter:\n{flat_ind_size_js}"
        );
    }

    #[test]
    fn monomorphized_direct_and_indirect_slice_sort_execute_soundly_in_node() {
        let dir_decl = jsast::function(
            "sort_dir",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            build_monomorphized_direct_slice_sort("cmp_dir", &["_is_less".to_owned()]),
        );
        let ind_decl = jsast::function(
            "sort_ind",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            build_monomorphized_indirect_slice_sort("cmp_ind", &["_is_less".to_owned()]),
        );
        crate::lower::js::verify_ast::verify_decl(
            &dir_decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("monomorphized direct sort AST verifies");
        crate::lower::js::verify_ast::verify_decl(
            &ind_decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("monomorphized indirect sort AST verifies");

        let dir_js = jsast::stmt_to_string(&dir_decl);
        let ind_js = jsast::stmt_to_string(&ind_decl);
        let shim_js = mires_runtime::runtime_emit::emit_full_shim(false);
        let script = format!(
            "{shim_js}\n\
             const __rt = globalThis.__rt;\n\
             let dirCmps = 0;\n\
             function cmp_dir(_il, a, b) {{ dirCmps++; return a.$b[a.$o] < b.$b[b.$o]; }}\n\
             let indCmps = 0;\n\
             let indThrowAt = 0;\n\
             function cmp_ind(_il, a, b) {{\n\
               indCmps++;\n\
               if (indThrowAt > 0 && indCmps === indThrowAt) throw new Error('cmp-boom');\n\
               return a.k < b.k;\n\
             }}\n\
             {dir_js}\n\
             {ind_js}\n\
             // 1. Direct sort across all sizes + already-sorted pre-check.\n\
             for (const len of [0, 1, 2, 5, 16, 17, 36]) {{\n\
               const raw = Array.from({{ length: len }}, (_, i) => ((len - i) * 7) % 13);\n\
               const buf = [999, ...raw, -999];\n\
               sort_dir({{ $b: buf, $o: 1, $l: len }}, null);\n\
               const want = [...raw].sort((x, y) => x - y);\n\
               if (buf[0] !== 999 || buf[len + 1] !== -999) throw new Error('dir sentinel');\n\
               for (let i = 0; i < len; i++) if (buf[1 + i] !== want[i]) throw new Error('dir order ' + len);\n\
             }}\n\
             const preDir = Array.from({{ length: 32 }}, (_, i) => i);\n\
             dirCmps = 0;\n\
             sort_dir({{ $b: preDir, $o: 0, $l: 32 }}, null);\n\
             if (dirCmps !== 31) throw new Error('dir precheck cmps=' + dirCmps);\n\
             // 2. Indirect sort stability, tracked _boxes, untracked zero-symbol, already-sorted, and panic safety.\n\
             for (const len of [0, 1, 2, 6, 16, 17, 40]) {{\n\
               const pad = {{ k: -999, id: -1 }};\n\
               const items = Array.from({{ length: len }}, (_, i) => ({{ k: (len - i) % 5, id: i }}));\n\
               const buf = [pad, ...items, pad];\n\
               sort_ind({{ $b: buf, $o: 1, $l: len }}, null);\n\
               if (buf[0] !== pad || buf[len + 1] !== pad) throw new Error('ind sentinel');\n\
               for (let i = 0; i < len; i++) {{\n\
                 if (Object.getOwnPropertySymbols(buf[1 + i]).length !== 0) throw new Error('untracked sym');\n\
                 if (i > 0) {{\n\
                   const p = buf[i], c = buf[1 + i];\n\
                   if (!(p.k < c.k || (p.k === c.k && p.id < c.id))) throw new Error('ind unstable ' + len);\n\
                 }}\n\
               }}\n\
             }}\n\
             for (const len of [2, 6, 20]) {{\n\
               let seq = 0;\n\
               const nv = __rt.nv_zeroed_arr_fn_tracked(len, 8, 100, () => ({{ k: len - seq, id: seq++ }}));\n\
               __rt.erase_indirect({{ $b: nv.buf, $o: 1 }}, 16);\n\
               sort_ind({{ $b: nv.buf, $o: 0, $l: len }}, null);\n\
               for (let i = 0; i < len; i++) {{\n\
                 const slot = __rt._boxes.get(nv.buf[i]);\n\
                 if (!slot || slot.$b !== nv.buf || slot.$o !== i || slot.$es !== 16) throw new Error('ind boxes ' + len);\n\
               }}\n\
             }}\n\
             const preInd = Array.from({{ length: 32 }}, (_, i) => ({{ k: i >> 1, id: i }}));\n\
             indCmps = 0;\n\
             sort_ind({{ $b: preInd, $o: 0, $l: 32 }}, null);\n\
             if (indCmps !== 31) throw new Error('ind precheck cmps=' + indCmps);\n\
             let pSeq = 0;\n\
             const panicVec = __rt.nv_zeroed_arr_fn_tracked(8, 8, 100, () => ({{ k: 8 - pSeq, id: pSeq++ }}));\n\
             indCmps = 0; indThrowAt = 5;\n\
             let caught = false;\n\
             try {{ sort_ind({{ $b: panicVec.buf, $o: 0, $l: 8 }}, null); }} catch (e) {{ caught = String(e).includes('cmp-boom'); }}\n\
             indThrowAt = 0;\n\
             if (!caught) throw new Error('ind panic not thrown');\n\
             const ids = panicVec.buf.map((x) => x.id).sort((a, b) => a - b);\n\
             for (let i = 0; i < 8; i++) {{\n\
               if (ids[i] !== i) throw new Error('ind panic perm');\n\
               const slot = __rt._boxes.get(panicVec.buf[i]);\n\
               if (!slot || slot.$b !== panicVec.buf || slot.$o !== i) throw new Error('ind panic boxes');\n\
             }}\n"
        );
        let output = test_node::run(test_node::Node::Stdin(&script)).expect("spawn node");
        assert!(
            output.status.success(),
            "node verification of monomorphized slice_sort failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
